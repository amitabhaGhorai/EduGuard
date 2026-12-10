"""Authentication helpers: password hashing, CSRF, sign-in lockout, access control."""

import re
import secrets
from datetime import datetime, timedelta
from functools import wraps
from urllib.parse import urlparse

from flask import abort, g, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import db as database

ROLES = ("student", "faculty", "admin")
STAFF = ("faculty", "admin")
DEFAULT_ADMIN = ("admin", "Admin@123")
USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,30}$")
LOCK_FAILS = 5        # failed sign-ins for one username ...
LOCK_MINUTES = 10     # ... within this many minutes lock it for the rest of the window
IP_LOCK_FAILS = 30

_METHOD = "pbkdf2:sha256"
_DUMMY_HASH = generate_password_hash("not-a-real-password", method=_METHOD)


# ----------------------------------------------------------------------------
# Passwords
# ----------------------------------------------------------------------------
def hash_password(password):
    return generate_password_hash(password, method=_METHOD)


def verify_password(pw_hash, password):
    try:
        return check_password_hash(pw_hash, password)
    except Exception:
        return False


def burn_time():
    """Spend the same time as a real check so unknown usernames are not detectable."""
    check_password_hash(_DUMMY_HASH, "x")


def password_problems(password, username=""):
    problems = []
    if len(password) < 8:
        problems.append("at least 8 characters")
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        problems.append("a mix of letters and numbers")
    if username and len(username) >= 3 and username.lower() in password.lower():
        problems.append("no part of your username")
    return problems


def password_error(password, username=""):
    p = password_problems(password, username)
    return ("Choose a stronger password: " + ", ".join(p) + ".") if p else None


def temporary_password():
    while True:
        pw = secrets.token_urlsafe(9)
        if not password_problems(pw):
            return pw


# ----------------------------------------------------------------------------
# Sign-in lockout
# ----------------------------------------------------------------------------
def _ts(minutes_ago):
    return (datetime.now() - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%d %H:%M:%S")


def is_locked(conn, username, ip):
    since = _ts(LOCK_MINUTES)
    last_ok = conn.execute(
        "SELECT MAX(created_at) FROM login_attempts WHERE username = ? AND success = 1",
        (username.lower(),)).fetchone()[0]
    if last_ok and last_ok > since:
        since = last_ok
    by_user = conn.execute(
        "SELECT COUNT(*) FROM login_attempts WHERE username = ? AND success = 0 AND created_at >= ?",
        (username.lower(), since)).fetchone()[0]
    by_ip = conn.execute(
        "SELECT COUNT(*) FROM login_attempts WHERE ip = ? AND success = 0 AND created_at >= ?",
        (ip, _ts(LOCK_MINUTES))).fetchone()[0]
    return by_user >= LOCK_FAILS or by_ip >= IP_LOCK_FAILS


def record_attempt(conn, username, ip, success):
    conn.execute("INSERT INTO login_attempts (username, ip, created_at, success) VALUES (?,?,?,?)",
                 (username.lower(), ip, database.now(), 1 if success else 0))


# ----------------------------------------------------------------------------
# First-run admin account
# ----------------------------------------------------------------------------
def ensure_admin():
    """Create the default admin when there are no users yet. Returns True if created."""
    with database.connect() as conn:
        if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]:
            return False
        conn.execute(
            "INSERT INTO users (username, full_name, email, password_hash, role, active, "
            "must_change_password, created_at) VALUES (?,?,?,?,?,1,1,?)",
            (DEFAULT_ADMIN[0], "Administrator", "", hash_password(DEFAULT_ADMIN[1]),
             "admin", database.now()))
        database.audit(conn, "user_created", "Default administrator account created", username="system")
        return True


def default_admin_untouched():
    """True while the default admin still has its first-run password (shown as a hint on the login page)."""
    with database.connect() as conn:
        row = conn.execute("SELECT must_change_password FROM users WHERE username = ?",
                           (DEFAULT_ADMIN[0],)).fetchone()
    return bool(row and row["must_change_password"])


# ----------------------------------------------------------------------------
# CSRF
# ----------------------------------------------------------------------------
def csrf_token():
    token = session.get("_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf"] = token
    return token


def csrf_ok():
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
    expected = session.get("_csrf") or ""
    try:
        return bool(sent) and secrets.compare_digest(sent, expected)
    except TypeError:
        return False


# ----------------------------------------------------------------------------
# Access control
# ----------------------------------------------------------------------------
def safe_next(target):
    """Only allow redirects to a path on this site."""
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return None
    parsed = urlparse(target)
    return None if parsed.scheme or parsed.netloc else target


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            if request.method == "GET":
                nxt = request.full_path.rstrip("?")
                return redirect(url_for("login", next=nxt))
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def roles_required(*roles):
    def decorator(view):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if g.user["role"] not in roles:
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return decorator
