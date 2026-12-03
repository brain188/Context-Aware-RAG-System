"""API-key auth and per-key rate limits (TASKLIST 1.9).

Done when: unauthenticated calls get 401; bursts get 429 with the standard
ErrorResponse. The token bucket runs its real Lua script on fakeredis (lupa).
"""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from fastapi.testclient import TestClient
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from app.config import Settings
from app.main import create_app
from app.security.auth import (
    ApiKeyAuthenticator,
    ApiKeyConfigError,
    _cli,
    hash_key,
    new_key,
    parse_api_keys,
)
from app.security.middleware import ApiKeyRequiredError, check_auth_config
from app.security.rate_limit import RateLimiter, bucket_for
from conftest import FakeLLM, build_test_services, make_settings

UI_KEY, LAPTOP_KEY = "ui-key-" + "a" * 40, "laptop-key-" + "b" * 40
API_KEYS = f"ui:{hash_key(UI_KEY)},laptop:{hash_key(LAPTOP_KEY)}"
QUESTION = {"question": "What is the KL divergence?"}


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


class TestKeys:
    def test_parse_names_and_hashes(self) -> None:
        keys = parse_api_keys(f" ui:{hash_key('k1')} , laptop:{hash_key('k2').upper()} ,")
        assert keys == {"ui": hash_key("k1"), "laptop": hash_key("k2")}
        assert parse_api_keys("") == {}

    @pytest.mark.parametrize(
        "spec",
        [
            "ui",  # no hash
            "ui:abc",  # not a sha256
            f"UI Key:{hash_key('k')}",  # bad name
            f"ui:{hash_key('k')},ui:{hash_key('j')}",  # name twice
            f"ui:{hash_key('k')},cli:{hash_key('k')}",  # same key twice
            "ui:" + "z" * 64,
        ],
    )
    def test_malformed_specs_are_refused(self, spec: str) -> None:
        with pytest.raises(ApiKeyConfigError):
            parse_api_keys(spec)

    def test_settings_refuse_a_malformed_spec_at_startup(self) -> None:
        with pytest.raises(ValidationError, match="api_keys"):
            Settings(_env_file=None, gemini_api_key="x", api_keys="ui:nothex")

    def test_identify(self) -> None:
        auth = ApiKeyAuthenticator(parse_api_keys(API_KEYS))
        assert auth.enabled
        assert auth.identify(UI_KEY) == "ui" and auth.identify(LAPTOP_KEY) == "laptop"
        assert auth.identify("wrong") is None and auth.identify("") is None
        assert auth.identify(None) is None
        assert not ApiKeyAuthenticator({}).enabled

    def test_new_keys_are_random_and_long(self) -> None:
        first, second = new_key(), new_key()
        assert first != second and len(first) >= 43

    def test_cli_prints_a_working_entry(self, capsys: pytest.CaptureFixture) -> None:
        assert _cli(["new-key", "ui"]) == 0
        out = capsys.readouterr().out.splitlines()
        key, entry = out[1].strip(), out[3].strip()
        assert ApiKeyAuthenticator(parse_api_keys(entry)).identify(key) == "ui"
        assert _cli(["hash", "ui", key]) == 0
        assert entry in capsys.readouterr().out
        assert _cli(["new-key", "Bad Name"]) == 2

    def test_prod_needs_keys(self, tmp_path: Path) -> None:
        with pytest.raises(ApiKeyRequiredError, match="API_KEYS"):
            check_auth_config(make_settings(tmp_path, environment="prod"))
        assert check_auth_config(make_settings(tmp_path, environment="prod", api_keys=API_KEYS))
        assert not check_auth_config(make_settings(tmp_path)).enabled  # dev: allowed, warned


# ---------------------------------------------------------------------------
# Auth on the API
# ---------------------------------------------------------------------------


def _client(settings: Settings, llm: FakeLLM, redis: FakeAsyncRedis | None = None) -> TestClient:
    redis = redis or FakeAsyncRedis(server=FakeServer())
    services = asyncio.run(build_test_services(settings, llm, redis))
    return TestClient(create_app(settings=settings, services=services))


@pytest.fixture
def secured(tmp_path: Path, llm: FakeLLM) -> Iterator[TestClient]:
    settings = make_settings(tmp_path, api_keys=API_KEYS)
    with _client(settings, llm) as client:
        yield client


class TestAuth:
    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("POST", "/api/query", QUESTION),
            ("POST", "/api/query/sync", QUESTION),
            ("GET", "/api/library", None),
            ("GET", "/api/info", None),
            ("GET", "/api/pages?source_id=book:x&page=1", None),
            ("POST", "/api/feedback", {"request_id": "r", "rating": "up"}),
            ("GET", "/api/jobs/abc", None),
            ("GET", "/api/does-not-exist", None),  # no route list leaks without a key
        ],
    )
    def test_unauthenticated_calls_get_401(
        self, secured: TestClient, method: str, path: str, body: dict | None
    ) -> None:
        response = secured.request(method, path, json=body)
        assert response.status_code == 401
        payload = response.json()
        assert payload["error"] == "unauthorized" and "X-API-Key" in payload["detail"]
        assert payload["request_id"] == response.headers["x-request-id"]
        assert response.headers["www-authenticate"].startswith("ApiKey")

    def test_a_wrong_key_gets_401(self, secured: TestClient) -> None:
        response = secured.get("/api/library", headers={"X-API-Key": UI_KEY + "x"})
        assert response.status_code == 401

    def test_a_valid_key_gets_through(self, secured: TestClient) -> None:
        assert secured.get("/api/library", headers={"X-API-Key": UI_KEY}).status_code == 200
        response = secured.post("/api/query/sync", json=QUESTION, headers={"X-API-Key": LAPTOP_KEY})
        assert response.status_code == 200 and response.json()["answer"]["status"] == "answered"

    def test_health_needs_no_key(self, secured: TestClient) -> None:
        assert secured.get("/health/live").status_code == 200
        assert secured.get("/health").status_code in (200, 503)  # never 401

    def test_docs_are_public_in_dev_only(self, tmp_path: Path, llm: FakeLLM) -> None:
        with _client(make_settings(tmp_path, api_keys=API_KEYS), llm) as dev:
            assert dev.get("/openapi.json").status_code == 200
        prod = make_settings(tmp_path, api_keys=API_KEYS, environment="prod")
        with _client(prod, llm) as client:
            assert client.get("/openapi.json").status_code == 401
            assert client.get("/docs").status_code == 401
            ok = client.get("/openapi.json", headers={"X-API-Key": UI_KEY})
            assert ok.status_code == 200

    def test_prod_without_keys_does_not_start(self, tmp_path: Path, llm: FakeLLM) -> None:
        with pytest.raises(ApiKeyRequiredError):
            with _client(make_settings(tmp_path, environment="prod"), llm):
                pass

    def test_without_keys_dev_lets_everyone_in(self, tmp_path: Path, llm: FakeLLM) -> None:
        with _client(make_settings(tmp_path), llm) as client:
            assert client.get("/api/library").status_code == 200


# ---------------------------------------------------------------------------
# Rate limits
# ---------------------------------------------------------------------------


def _limited(tmp_path: Path, **overrides) -> Settings:
    values = {
        "api_keys": API_KEYS,
        "rate_limit_enabled": True,
        "rate_limit_query_per_minute": 1,
        "rate_limit_query_burst": 2,
        "rate_limit_per_minute": 60,
        "rate_limit_burst": 3,
    }
    return make_settings(tmp_path, **{**values, **overrides})


class TestRateLimitApi:
    def test_a_burst_of_queries_gets_429(self, tmp_path: Path, llm: FakeLLM) -> None:
        ui = {"X-API-Key": UI_KEY}
        with _client(_limited(tmp_path), llm) as client:
            for _ in range(2):  # the burst
                assert client.post("/api/query/sync", json=QUESTION, headers=ui).status_code == 200
            refused = client.post("/api/query/sync", json=QUESTION, headers=ui)
            assert refused.status_code == 429
            body = refused.json()
            assert body["error"] == "rate_limited"
            assert body["request_id"] == refused.headers["x-request-id"]
            assert 1 <= int(refused.headers["retry-after"]) <= 60
            assert f"{refused.headers['retry-after']} s" in body["detail"]
            # The streaming route shares the bucket; other routes have their own.
            assert client.post("/api/query", json=QUESTION, headers=ui).status_code == 429
            assert client.get("/api/library", headers=ui).status_code == 200
            # Another key has its own buckets.
            other = {"X-API-Key": LAPTOP_KEY}
            assert client.post("/api/query/sync", json=QUESTION, headers=other).status_code == 200

    def test_cheap_routes_have_a_larger_bucket(self, tmp_path: Path, llm: FakeLLM) -> None:
        ui = {"X-API-Key": UI_KEY}
        with _client(_limited(tmp_path), llm) as client:
            codes = [client.get("/api/info", headers=ui).status_code for _ in range(4)]
            assert codes == [200, 200, 200, 429]
            assert client.get("/health/live").status_code == 200  # never limited

    def test_without_keys_callers_are_limited_by_address(
        self, tmp_path: Path, llm: FakeLLM
    ) -> None:
        with _client(_limited(tmp_path, api_keys=""), llm) as client:
            codes = [client.get("/api/info").status_code for _ in range(4)]
            assert codes[-1] == 429

    def test_off_means_off(self, tmp_path: Path, llm: FakeLLM) -> None:
        settings = _limited(tmp_path, rate_limit_enabled=False)
        with _client(settings, llm) as client:
            codes = {
                client.get("/api/info", headers={"X-API-Key": UI_KEY}).status_code for _ in range(6)
            }
            assert codes == {200}


class TestTokenBucket:
    def test_refills_over_time(self, tmp_path: Path) -> None:
        now = [1000.0]
        settings = _limited(tmp_path)  # expensive: 1/min, burst 2
        limiter = RateLimiter(FakeAsyncRedis(server=FakeServer()), settings, clock=lambda: now[0])

        async def run() -> list[tuple[bool, int]]:
            seen = []
            for advance in (0, 0, 0, 30, 30, 0):
                now[0] += advance
                decision = await limiter.hit("ui", "expensive")
                seen.append((decision.allowed, decision.retry_after))
            return seen

        assert asyncio.run(run()) == [
            (True, 0),
            (True, 0),
            (False, 60),  # empty: one token per minute
            (False, 30),  # half a token back
            (True, 0),  # a full token after 60 s
            (False, 60),
        ]

    def test_a_redis_outage_lets_requests_through(self, tmp_path: Path) -> None:
        class DownRedis(FakeAsyncRedis):
            def register_script(self, script):
                async def fail(**kwargs):
                    raise RedisConnectionError("down")

                return fail

        limiter = RateLimiter(DownRedis(server=FakeServer()), _limited(tmp_path))
        assert asyncio.run(limiter.hit("ui", "expensive")).allowed

    @pytest.mark.parametrize(
        ("method", "path", "bucket"),
        [
            ("POST", "/api/query", "expensive"),
            ("POST", "/api/query/sync/", "expensive"),
            ("POST", "/api/ingest", "expensive"),
            ("GET", "/api/jobs/x", "default"),
            ("POST", "/api/feedback", "default"),
            ("GET", "/api/query", "default"),
        ],
    )
    def test_buckets(self, method: str, path: str, bucket: str) -> None:
        assert bucket_for(method, path) == bucket
