"""Daily chapter limits, per visitor and for the whole demo.

Visitors are counted by an HMAC of their IP address with a random salt that changes every UTC day.
The raw address is never stored or logged; once a day's salt is deleted, that day's hashes can't
be linked to an address or to the same visitor on another day.
"""
import hashlib
import hmac
import ipaddress
import logging
import secrets
import threading
from datetime import UTC, datetime, timedelta

logger = logging.getLogger(__name__)

VISITOR, EVERYONE = "visitor", "everyone"
SALT_DAYS_KEPT = 7  # older salts are deleted when a new day's salt is made, if still there


def utc_today():
    return datetime.now(UTC).date()


class MemoryStore:
    """In-process store with the same methods as modal.Dict; for local runs and tests."""

    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        self.data[key] = value

    def pop(self, key, default=None):
        return self.data.pop(key, default)


def modal_store(name):
    """A modal.Dict, which survives container restarts.

    Entries expire after 7 days without reads or writes, so old counters clean themselves up.
    Dict has no atomic increment: counting is read-then-write. That is safe here because
    deploy/modal_app.py runs at most one container, and DailyLimits serialises writes with a lock.
    """
    import modal

    return modal.Dict.from_name(name, create_if_missing=True)


def client_address(request, trusted_proxy_hops=0):
    """The visitor's IP address, for hashing only.

    By default this is the connection's address (`request.client.host`), which Modal's docs give
    as the client IP to use for rate limits. X-Forwarded-For is ignored, because its entries can be
    sent by the client. Behind proxies you control, set `trusted_proxy_hops` to the number of
    proxies: each one appends the address it saw, so the entry that many places from the right is
    the last one a trusted proxy wrote, and anything to its left could be forged.
    """
    if request is None:
        return None
    if trusted_proxy_hops:
        forwarded = [e.strip() for e in request.headers.get("x-forwarded-for", "").split(",") if e.strip()]
        if len(forwarded) >= trusted_proxy_hops:
            return forwarded[-trusted_proxy_hops]
    return request.client.host if request.client else None


def looks_like_a_proxy(address):
    """True for private, loopback or missing addresses: likely a proxy, not a visitor."""
    try:
        ip = ipaddress.ip_address(address)
    except (TypeError, ValueError):
        return True
    return ip.is_private or ip.is_loopback


class DailyLimits:
    """Chapters per visitor per day, and a cap for everyone together. 0 turns a limit off."""

    def __init__(self, store, per_visitor, everyone, today=utc_today, namespace=""):
        self.store, self.per_visitor, self.everyone, self.today = store, per_visitor, everyone, today
        # Separate counters in the same store (e.g. "byo" for own-key visitors); the salt is shared,
        # so a visitor has the same hash for both on a given day.
        self.counts = f"count:{namespace}:" if namespace else "count:"
        self.lock = threading.Lock()
        self._warned = False

    def visitor_key(self, address):
        if looks_like_a_proxy(address) and not self._warned:
            # Says what kind of address arrived, never the address itself.
            logger.warning("Visitor address is private or missing; visitors may share one limit. "
                           "If this server is behind a proxy, set TRUSTED_PROXY_HOPS.")
            self._warned = True
        return hmac.new(self._salt(), (address or "unknown").encode(), hashlib.sha256).hexdigest()[:32]

    def _salt(self):
        day = self.today()
        with self.lock:
            salt = self.store.get(f"salt:{day}")
            if salt is None:
                salt = secrets.token_hex(32)
                self.store.put(f"salt:{day}", salt)
                for days_ago in range(1, SALT_DAYS_KEPT + 1):
                    self.store.pop(f"salt:{day - timedelta(days=days_ago)}", None)
        return bytes.fromhex(salt)

    def blocked(self, visitor):
        """Which limit stops this visitor now (VISITOR or EVERYONE), or None."""
        day = self.today()
        if self.everyone and self.store.get(f"{self.counts}{day}:all", 0) >= self.everyone:
            return EVERYONE
        if self.per_visitor and self.store.get(f"{self.counts}{day}:{visitor}", 0) >= self.per_visitor:
            return VISITOR
        return None

    def record(self, visitor):
        """Count one finished chapter."""
        day = self.today()
        with self.lock:
            for key in (f"{self.counts}{day}:all", f"{self.counts}{day}:{visitor}"):
                self.store.put(key, self.store.get(key, 0) + 1)


class GuardedLimits:
    """Shared limits, with an in-memory cap for this container whenever the shared store fails.

    A store that can't be reached must never mean no limit: the fallback has its own daily cap for
    everyone using this container, and counts every chapter the shared store couldn't.
    """

    def __init__(self, shared, fallback, on_fallback=None):
        self.shared, self.fallback, self.on_fallback = shared, fallback, on_fallback
        self.fell_back = False  # set once per container, the first time the store fails

    def _use_fallback(self, error):
        if not self.fell_back:
            # The error's type only: no addresses, hashes or store contents.
            logger.warning("Limit store failed (%s); using this container's in-memory cap of %s chapters a day",
                           type(error).__name__, self.fallback.everyone)
            self.fell_back = True
            if self.on_fallback:
                self.on_fallback()

    def check(self, address):
        """Return (limits, visitor hash, which limit is reached or None)."""
        try:
            visitor = self.shared.visitor_key(address)
            return self.shared, visitor, self.shared.blocked(visitor)
        except Exception as e:
            self._use_fallback(e)
            visitor = self.fallback.visitor_key(address)
            return self.fallback, visitor, self.fallback.blocked(visitor)

    def visitor(self, address):
        """Just the visitor's daily hash (for logging a visit), with the same fallback as check()."""
        try:
            return self.shared.visitor_key(address)
        except Exception as e:
            self._use_fallback(e)
            return self.fallback.visitor_key(address)

    def record(self, limits, visitor):
        try:
            limits.record(visitor)
        except Exception as e:
            self._use_fallback(e)
            self.fallback.record(visitor)
