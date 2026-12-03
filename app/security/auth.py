"""API-key authentication: clients send X-API-Key; the config holds only key hashes.

API_KEYS lists named keys as "name:sha256hex" pairs, comma-separated, e.g.
    API_KEYS=ui:3f2a...,laptop:9b1c...
The name identifies the caller in logs and in its rate-limit buckets; the key
itself is never stored or logged. Keys are 256-bit random tokens, so a plain
SHA-256 is enough (there is nothing to brute-force, unlike a password).

A presented key is hashed and compared with every configured hash using
hmac.compare_digest, without stopping at the first match, so the time taken
says nothing about how close a guess was or which key it matched.

Make a key (prints the key once, and the entry for API_KEYS):
    python -m app.security.auth new-key ui
"""

import argparse
import hashlib
import hmac
import re
import secrets
import sys

API_KEY_HEADER = "X-API-Key"
_NAME = re.compile(r"^[a-z0-9_-]{1,32}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")


class ApiKeyConfigError(ValueError):
    """API_KEYS is malformed."""


def hash_key(key: str) -> str:
    """The hex SHA-256 of a key, as API_KEYS stores it."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def new_key() -> str:
    """A fresh random key (256 bits, URL-safe)."""
    return secrets.token_urlsafe(32)


def parse_api_keys(spec: str) -> dict[str, str]:
    """{name: sha256 hex} from "name:hash,name:hash"; {} for an empty spec.

    Raises:
        ApiKeyConfigError: for a malformed entry, a repeated name, or a repeated hash.
    """
    keys: dict[str, str] = {}
    for raw in spec.split(","):
        entry = raw.strip()
        if not entry:
            continue
        name, sep, digest = entry.partition(":")
        name, digest = name.strip(), digest.strip().lower()
        if not sep or not _NAME.match(name) or not _HASH.match(digest):
            raise ApiKeyConfigError(
                f"API_KEYS entry {entry[:20]!r}... must be name:sha256hex (name: a-z 0-9 _ -, "
                "at most 32 chars). Make one with `python -m app.security.auth new-key NAME`."
            )
        if name in keys:
            raise ApiKeyConfigError(f"API_KEYS names '{name}' twice.")
        if digest in keys.values():
            raise ApiKeyConfigError(f"API_KEYS lists the key of '{name}' under two names.")
        keys[name] = digest
    return keys


class ApiKeyAuthenticator:
    """Tell which configured key a request presents, in constant time."""

    def __init__(self, keys: dict[str, str]) -> None:
        self._keys = [(name, bytes.fromhex(digest)) for name, digest in keys.items()]

    @property
    def enabled(self) -> bool:
        """False when no key is configured: every request is let through."""
        return bool(self._keys)

    def identify(self, presented: str | None) -> str | None:
        """The name of the key *presented* matches, or None."""
        if not presented:
            return None
        digest = hashlib.sha256(presented.encode("utf-8")).digest()
        match = None
        for name, expected in self._keys:  # no early exit: same time for every key
            if hmac.compare_digest(digest, expected):
                match = name
        return match


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make and hash API keys for API_KEYS.")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("new-key", help="make a random key named NAME")
    make.add_argument("name")
    digest = commands.add_parser("hash", help="the API_KEYS entry for an existing key")
    digest.add_argument("name")
    digest.add_argument("key")
    args = parser.parse_args(argv)
    if not _NAME.match(args.name):
        print("Error: the name must be a-z, 0-9, _ or -, at most 32 characters.", file=sys.stderr)
        return 2
    key = new_key() if args.command == "new-key" else args.key
    if args.command == "new-key":
        print(f"Key (give it to the client as {API_KEY_HEADER}; it is not stored anywhere):")
        print(f"  {key}")
    print("Add to API_KEYS in infra/.env (comma-separate several):")
    print(f"  {args.name}:{hash_key(key)}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
