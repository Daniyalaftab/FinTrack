"""Password verification and a persistent, atomic login throttle."""
import hashlib
import hmac
import math
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from threading import BoundedSemaphore

from .database import Database
from .transactions import ValidationError

WINDOW_SECONDS = 15 * 60
ACCOUNT_LIMIT = 5
INSTANCE_LOGIN_LIMIT = 60
REGISTRATION_LIMIT = 30
IDLE_SECONDS = 30 * 60
ABSOLUTE_SECONDS = 8 * 60 * 60
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
DUMMY_SALT = secrets.token_bytes(16)
DUMMY_HASH = bytes(32)
HASH_SLOTS = BoundedSemaphore(1)


class RateLimited(Exception):
    def __init__(self, retry_after: int):
        self.retry_after = retry_after
        minutes = math.ceil(retry_after / 60)
        super().__init__(f"Too many attempts. Try again in about {minutes} min.")


@dataclass(frozen=True)
class Account:
    id: int
    email: str


@dataclass
class AuthenticatedSession:
    account: Account
    started: float
    last_active: float
    revoked: bool = False

    def permits_access(self, now):
        return not self.revoked and not session_expired(self.started, self.last_active, now)


def normalize_email(raw: str) -> str:
    email = raw.strip().lower()
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        raise ValidationError("Enter a valid email address.")
    local, domain = email.split("@", 1)
    invalid_local = len(local) > 64 or local.startswith(".") or local.endswith(".") or ".." in local
    invalid_domain = any(len(label) > 63 or label.startswith("-") or label.endswith("-")
                         for label in domain.split("."))
    if invalid_local or invalid_domain:
        raise ValidationError("Enter a valid email address.")
    return email


def check_password(password: str, *, minimum: int):
    if not minimum <= len(password) <= 128:
        raise ValidationError(f"Password must have {minimum}–128 characters.")


def password_hash(password: str, salt: bytes) -> bytes:
    with HASH_SLOTS:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1,
                              maxmem=160 * 1024 * 1024, dklen=32)


def reserve_attempt(database: Database, limits: dict[str, int], now: int | None = None):
    with database.connect(write=True) as connection:
        database.lock_auth(connection)
        current = int(time.time()) if now is None else now
        cutoff = current - WINDOW_SECONDS
        connection.execute("DELETE FROM auth_attempts WHERE attempted_at <= ?", (cutoff,))
        retry_after = 0
        for scope, limit in limits.items():
            row = connection.execute(
                "SELECT COUNT(*), MIN(attempted_at) FROM auth_attempts WHERE scope=?", (scope,)
            ).fetchone()
            if row[0] >= limit:
                retry_after = max(retry_after, row[1] + WINDOW_SECONDS - current)
        if retry_after == 0:
            connection.executemany("INSERT INTO auth_attempts VALUES (?, ?)",
                                   [(scope, current) for scope in limits])
    if retry_after:
        raise RateLimited(retry_after)


def register(database: Database, raw_email: str, password: str, confirmation: str) -> Account:
    email = normalize_email(raw_email)
    check_password(password, minimum=12)
    if password != confirmation:
        raise ValidationError("Passwords must match.")
    reserve_attempt(database, {"registration": REGISTRATION_LIMIT})
    salt = secrets.token_bytes(16)
    digest = password_hash(password, salt)
    try:
        with database.connect(write=True) as connection:
            cursor = connection.execute(
                "INSERT INTO users (email, salt, password_hash) VALUES (?, ?, ?) RETURNING id", (email, salt, digest)
            )
            return Account(cursor.fetchone()[0], email)
    except sqlite3.IntegrityError:
        raise ValidationError("Could not create this account. Try signing in or use a different email.") from None


def login(database: Database, raw_email: str, password: str) -> Account | None:
    try:
        email = normalize_email(raw_email)
        check_password(password, minimum=1)
    except ValidationError:
        return None
    scope = hashlib.sha256(email.encode()).hexdigest()
    reserve_attempt(database, {"login": INSTANCE_LOGIN_LIMIT, f"login:{scope}": ACCOUNT_LIMIT})
    with database.connect() as connection:
        row = connection.execute(
            "SELECT id, email, salt, password_hash FROM users WHERE email=?", (email,)
        ).fetchone()
    digest = password_hash(password, row["salt"] if row else DUMMY_SALT)
    matches = hmac.compare_digest(digest, row["password_hash"] if row else DUMMY_HASH)
    return Account(row["id"], row["email"]) if row and matches else None


def session_expired(started: float, last_active: float, now: float) -> bool:
    return now - started >= ABSOLUTE_SECONDS or now - last_active >= IDLE_SECONDS
