"""Users, password hashing, server-side sessions and login throttling.

  * Passwords: scrypt (memory-hard) with a per-user random salt; compared in constant time. Unknown or
    disabled users still pay the same hashing cost, so response time does not reveal which usernames exist.
  * Sessions: random 256-bit tokens; only their SHA-256 is stored, so a leaked database cannot be replayed.
    Sessions expire after a fixed lifetime AND after an idle period, and can be revoked (logout, password
    change, user removal).
  * Throttling: repeated failures lock out the (ip, username) pair and, more loosely, the ip.
  * Every login/logout/lockout is written to an audit table.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager

ROLES = ("viewer", "admin")
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{2,63}$")
MIN_PASSWORD, MAX_PASSWORD = 10, 256          # the cap stops multi-megabyte passwords being used to burn CPU
COMMON = {"password", "password1", "password123", "1234567890", "qwertyuiop", "letmein123", "admin12345",
          "welcome123", "changeme123", "iloveyou123"}
_N, _R, _P = 2 ** 14, 8, 1


class PolicyError(ValueError):
    """Raised for an invalid username, role or password."""


# --------------------------------------------------------------------------- passwords
def check_password_policy(password, username=""):
    if not isinstance(password, str) or not (MIN_PASSWORD <= len(password) <= MAX_PASSWORD):
        raise PolicyError(f"password must be {MIN_PASSWORD}-{MAX_PASSWORD} characters")
    low = password.lower()
    if low in COMMON or (username and username.lower() in low) or len(set(password)) < 4:
        raise PolicyError("password is too easy to guess")


def hash_password(password):
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${h.hex()}"


def verify_password(password, stored):
    try:
        scheme, n, r, p, salt, h = stored.split("$")
        n, r, p = int(n), int(r), int(p)
        if scheme != "scrypt" or not (2 <= n <= 2 ** 17 and 1 <= r <= 16 and 1 <= p <= 4):
            return False                       # a tampered row must not be able to demand gigabytes of memory
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=n, r=r, p=p, dklen=32)
        return hmac.compare_digest(got, bytes.fromhex(h))
    except (ValueError, TypeError, AttributeError):
        return False


_DUMMY = hash_password(secrets.token_hex(8))


def _digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


# --------------------------------------------------------------------------- store
class AuthStore:
    def __init__(self, path, session_hours=12.0, idle_minutes=120.0):
        self.path, self.session_s, self.idle_s = str(path), session_hours * 3600, idle_minutes * 60
        with self._c() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY COLLATE NOCASE, pw_hash TEXT NOT NULL,
                    role TEXT NOT NULL, disabled INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, username TEXT NOT NULL COLLATE NOCASE,
                    created REAL NOT NULL, expires REAL NOT NULL, last_seen REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS auth_log(ts REAL NOT NULL, username TEXT, ip TEXT, event TEXT NOT NULL);
            """)

    @contextmanager
    def _c(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ---- users
    def has_users(self):
        with self._c() as c:
            return c.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None

    def add_user(self, username, password, role="viewer"):
        if not USERNAME_RE.match(username or ""):
            raise PolicyError("username: 3-64 chars, letters/digits and . _ @ -, starting with a letter or digit")
        if role not in ROLES:
            raise PolicyError(f"role must be one of {ROLES}")
        check_password_policy(password, username)
        try:
            with self._c() as c:
                c.execute("INSERT INTO users VALUES (?,?,?,0,?)", (username, hash_password(password), role, time.time()))
        except sqlite3.IntegrityError:
            raise PolicyError(f"user {username!r} already exists") from None

    def set_password(self, username, password):
        check_password_policy(password, username)
        with self._c() as c:
            n = c.execute("UPDATE users SET pw_hash=? WHERE username=?", (hash_password(password), username)).rowcount
        if not n:
            raise PolicyError(f"no such user {username!r}")
        self.revoke_user(username)                       # old sessions must not survive a password change

    def delete_user(self, username):
        with self._c() as c:
            n = c.execute("DELETE FROM users WHERE username=?", (username,)).rowcount
        self.revoke_user(username)
        return bool(n)

    def set_disabled(self, username, disabled=True):
        with self._c() as c:
            n = c.execute("UPDATE users SET disabled=? WHERE username=?", (int(disabled), username)).rowcount
        if disabled:
            self.revoke_user(username)
        return bool(n)

    def list_users(self):
        with self._c() as c:
            return [dict(username=u, role=r, disabled=bool(d)) for u, r, d in
                    c.execute("SELECT username, role, disabled FROM users ORDER BY username")]

    def authenticate(self, username, password):
        """Returns the user dict on success, else None. Always does one scrypt, whatever the username."""
        if not isinstance(username, str) or not isinstance(password, str) or len(password) > MAX_PASSWORD:
            verify_password("x", _DUMMY)
            return None
        with self._c() as c:
            row = c.execute("SELECT username, pw_hash, role, disabled FROM users WHERE username=?", (username,)).fetchone()
        ok = verify_password(password, row[1] if row else _DUMMY)
        if row and ok and not row[3]:
            return dict(username=row[0], role=row[2])
        return None

    # ---- sessions
    def create_session(self, username):
        token, now = secrets.token_urlsafe(32), time.time()
        with self._c() as c:
            c.execute("DELETE FROM sessions WHERE expires < ?", (now,))
            c.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (_digest(token), username, now, now + self.session_s, now))
        return token

    def user_for_token(self, token):
        if not token or not isinstance(token, str) or len(token) > 200:
            return None
        now, h = time.time(), _digest(token)
        with self._c() as c:
            row = c.execute("SELECT s.username, s.expires, s.last_seen, u.role, u.disabled FROM sessions s "
                            "JOIN users u ON u.username = s.username WHERE s.token_hash=?", (h,)).fetchone()
            if not row:
                return None
            username, expires, last_seen, role, disabled = row
            if disabled or now > expires or now - last_seen > self.idle_s:
                c.execute("DELETE FROM sessions WHERE token_hash=?", (h,))
                return None
            if now - last_seen > 60:                      # sliding idle window, written at most once a minute
                c.execute("UPDATE sessions SET last_seen=? WHERE token_hash=?", (now, h))
        return dict(username=username, role=role)

    def revoke(self, token):
        if token:
            with self._c() as c:
                c.execute("DELETE FROM sessions WHERE token_hash=?", (_digest(token),))

    def revoke_user(self, username):
        with self._c() as c:
            c.execute("DELETE FROM sessions WHERE username=?", (username,))

    # ---- audit
    def log(self, event, username=None, ip=None):
        with self._c() as c:
            c.execute("INSERT INTO auth_log VALUES (?,?,?,?)", (time.time(), username, ip, event))

    def recent_log(self, n=50):
        with self._c() as c:
            return c.execute("SELECT ts, username, ip, event FROM auth_log ORDER BY ts DESC LIMIT ?", (n,)).fetchall()


# --------------------------------------------------------------------------- throttling
class LoginLimiter:
    """In-memory. Locks an (ip, username) pair after `max_pair` failures within `window` seconds, and an
    ip after `max_ip`. A successful login clears the pair. State resets on restart (acceptable: it is a
    brake on online guessing, not an audit trail; the audit table keeps the history)."""

    def __init__(self, max_pair=5, max_ip=30, window=900.0, lockout=900.0, clock=time.time):
        self.max_pair, self.max_ip, self.window, self.lockout, self.clock = max_pair, max_ip, window, lockout, clock
        self._f, self._lock_until, self._mu = {}, {}, threading.Lock()

    @staticmethod
    def _keys(ip, user):
        return ("pair", ip, (user or "").lower()), ("ip", ip)

    def retry_after(self, ip, user):
        """Seconds the caller must wait, or 0 if allowed."""
        now = self.clock()
        with self._mu:
            return int(max([self._lock_until.get(k, 0) - now for k in self._keys(ip, user)] + [0]) + 0.999)

    def failure(self, ip, user):
        now = self.clock()
        with self._mu:
            for k, limit in zip(self._keys(ip, user), (self.max_pair, self.max_ip)):
                hits = [t for t in self._f.get(k, []) if now - t < self.window] + [now]
                self._f[k] = hits
                if len(hits) >= limit:
                    self._lock_until[k] = now + self.lockout
                    self._f[k] = []
            if len(self._f) > 50_000:                      # bound memory under a spray of random usernames
                self._f.clear()

    def success(self, ip, user):
        with self._mu:
            k = self._keys(ip, user)[0]
            self._f.pop(k, None)
            self._lock_until.pop(k, None)
