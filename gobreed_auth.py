"""SQLite sign-in for the local GoBreed app."""

from contextlib import closing
import hashlib
import hmac
from pathlib import Path
import secrets
import sqlite3
import time

from fastapi import FastAPI, Form, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool


DATABASE = Path(__file__).resolve().parent / "data" / "gobreed.sqlite3"
COOKIE = "gobreed_session"
SESSION_SECONDS = 8 * 60 * 60
ITERATIONS = 600_000


def connect():
    db = sqlite3.connect(DATABASE)
    db.execute("PRAGMA foreign_keys = ON")
    return db


def initialize():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect()) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                salt BLOB NOT NULL,
                iterations INTEGER NOT NULL,
                password_hash BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash BLOB PRIMARY KEY NOT NULL,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS session_expiry ON sessions(expires_at);
        """)
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (int(time.time()),))


def password_hash(password, salt, iterations):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)


def create_demo():
    """Provision once from the command line. Never reset a user at startup."""
    initialize()
    password = secrets.token_urlsafe(12)
    salt = secrets.token_bytes(16)
    with closing(connect()) as db, db:
        result = db.execute(
            """INSERT INTO users (username, salt, iterations, password_hash)
               VALUES (?, ?, ?, ?) ON CONFLICT(username) DO NOTHING""",
            ("demo", salt, ITERATIONS, password_hash(password, salt, ITERATIONS)),
        )
        if not result.rowcount:
            raise SystemExit("The demo account already exists. No changes made.")
    return password


def authenticate(username, password):
    if not username or not password or len(username) > 80 or len(password) > 1024:
        return None
    with closing(connect()) as db:
        row = db.execute(
            "SELECT id, salt, iterations, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    # Do the same password derivation even when the username is unknown.
    user_id, salt, rounds, expected = row or (None, bytes(16), ITERATIONS, bytes(32))
    actual = password_hash(password, salt, rounds)
    return user_id if hmac.compare_digest(actual, expected) else None


def digest(token):
    return hashlib.sha256(token.encode()).digest()


def session_user(token):
    if not token:
        return None
    with closing(connect()) as db:
        row = db.execute(
            "SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?",
            (digest(token), int(time.time())),
        ).fetchone()
    return row[0] if row else None


def start_session(user_id, previous):
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with closing(connect()) as db, db:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        if previous:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (digest(previous),))
        db.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (digest(token), user_id, now + SESSION_SECONDS),
        )
    return token


def install_auth(app: FastAPI, templates: Jinja2Templates):
    initialize()

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path.rstrip("/") or "/"
        if path.startswith(("/css/", "/images/")) or path in {"/", "/learn-more", "/favicon.ico"}:
            return await call_next(request)

        if request.method == "POST":
            origin = request.headers.get("origin")
            if request.headers.get("sec-fetch-site") == "cross-site" or (
                origin and origin != str(request.base_url).rstrip("/")
            ):
                return JSONResponse({"error": "Invalid request origin."}, status_code=403)

        if path not in {"/login", "/logout"} or request.method == "GET":
            user_id = await run_in_threadpool(session_user, request.cookies.get(COOKIE))
            if not user_id and path != "/login":
                if request.method == "GET":
                    return RedirectResponse("/login", status_code=303)
                return JSONResponse({"error": "Please sign in first."}, status_code=401)
            if user_id and path == "/login":
                return RedirectResponse("/dashboard", status_code=303)
            request.state.user_id = user_id

        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/login", include_in_schema=False)
    def login(request: Request, username: str = Form(""), password: str = Form("")):
        username = username.strip()
        user_id = authenticate(username, password)
        if user_id is None:
            return templates.TemplateResponse(
                request=request,
                name="login.html",
                context={"username": username[:80], "error": "Incorrect username or password."},
                status_code=401,
            )

        token = start_session(user_id, request.cookies.get(COOKIE))
        response = RedirectResponse("/dashboard", status_code=303)
        response.set_cookie(
            COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
            secure=request.url.scheme == "https", samesite="lax",
        )
        return response

    @app.post("/logout", include_in_schema=False)
    def logout(request: Request):
        token = request.cookies.get(COOKIE)
        if token:
            with closing(connect()) as db, db:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (digest(token),))
        response = RedirectResponse("/", status_code=303)
        response.delete_cookie(COOKIE, httponly=True, samesite="lax")
        return response


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["create-demo"])
    parser.parse_args()
    print("demo", create_demo())
