"""Per-key rate limits: token buckets in Redis, updated by one atomic Lua script.

Each caller (API key name, or client address when auth is off) has two buckets:
- "expensive": queries and uploads, which spend LLM calls or an hour of CPU;
  RATE_LIMIT_QUERY_PER_MINUTE, bursts up to RATE_LIMIT_QUERY_BURST.
- "default": everything else (library, pages, jobs, feedback);
  RATE_LIMIT_PER_MINUTE, bursts up to RATE_LIMIT_BURST.

A bucket holds up to its burst in tokens and refills continuously at its rate;
a request takes one token or is refused with the seconds until one is back.
The script reads, refills, takes and writes in one step, so concurrent
requests (and several API processes) cannot overspend a bucket.

If Redis is unreachable the request is allowed (fail open, WARNING): sessions
and the cache depend on the same Redis, and locking the reader out of their
own library during an outage is worse than an unmetered minute.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import Settings, get_logger

logger = get_logger(__name__)

Bucket = Literal["expensive", "default"]
KEY_PREFIX = "rag:ratelimit:"

# POST routes that spend LLM calls (queries) or CPU for an hour (uploads).
_EXPENSIVE = {("POST", "/api/query"), ("POST", "/api/query/sync"), ("POST", "/api/ingest")}

# KEYS[1] bucket; ARGV: capacity, refill per second, now (s), cost.
# Returns {allowed (0/1), tokens left, seconds until enough tokens}.
_TOKEN_BUCKET = """
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1]) or capacity
local ts = tonumber(state[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed = 0
local wait = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  wait = (cost - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 60)
return {allowed, tostring(tokens), tostring(wait)}
"""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int  # whole tokens left in the bucket
    retry_after: int  # seconds until the next request would be allowed (0 if allowed)
    limit_per_minute: int


def bucket_for(method: str, path: str) -> Bucket:
    return "expensive" if (method, path.rstrip("/") or "/") in _EXPENSIVE else "default"


class RateLimiter:
    """Token buckets per caller and bucket kind, in Redis."""

    def __init__(
        self, redis: Redis, settings: Settings, clock: Callable[[], float] = time.time
    ) -> None:
        self._redis = redis
        self._script = redis.register_script(_TOKEN_BUCKET)
        self._limits: dict[Bucket, tuple[int, int]] = {
            "expensive": (settings.rate_limit_query_per_minute, settings.rate_limit_query_burst),
            "default": (settings.rate_limit_per_minute, settings.rate_limit_burst),
        }
        self._clock = clock
        self._last_warning = 0.0

    async def hit(self, caller: str, bucket: Bucket) -> Decision:
        """Take one token from *caller*'s *bucket*; allowed when Redis is down."""
        per_minute, burst = self._limits[bucket]
        try:
            allowed, tokens, wait = await self._script(
                keys=[f"{KEY_PREFIX}{bucket}:{caller}"],
                args=[burst, per_minute / 60.0, self._clock(), 1],
            )
        except (RedisError, OSError) as exc:
            self._warn(exc)
            return Decision(True, burst, 0, per_minute)
        retry = 0 if allowed else max(1, int(float(wait) + 0.999))
        return Decision(bool(allowed), int(float(tokens)), retry, per_minute)

    def _warn(self, exc: BaseException) -> None:
        now = time.monotonic()
        if now - self._last_warning > 60:  # once a minute, not once a request
            self._last_warning = now
            logger.warning(
                "Rate limits not enforced: Redis failed (%s: %s).", type(exc).__name__, exc
            )
