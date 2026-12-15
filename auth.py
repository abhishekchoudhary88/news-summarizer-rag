"""
Authentication Module
----------------------
Email + password authentication backed by SQLite using PBKDF2-HMAC-SHA256
with per-user random salt and constant-time digest comparison.
"""

import hashlib
import hmac
import os
import re
import sqlite3

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db")


def _get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    """Create the users table if it does not already exist."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def is_valid_email(email: str) -> bool:
    """Validate basic email format."""
    pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    return re.match(pattern, email) is not None


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 (100,000 iterations)."""
    if salt is None:
        salt = os.urandom(16).hex()
    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        100_000,
    )
    return hashed.hex(), salt


def signup(email: str, password: str) -> tuple[bool, str]:
    """Register a new user account."""
    email = (email or "").strip().lower()

    if not is_valid_email(email):
        return False, "Please enter a valid email address."
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters long."

    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT email FROM users WHERE email = ?", (email,)).fetchone()
        if row:
            return False, "An account with this email already exists. Please log in instead."

        password_hash, salt = hash_password(password)
        conn.execute(
            "INSERT INTO users (email, password_hash, salt) VALUES (?, ?, ?)",
            (email, password_hash, salt),
        )
        conn.commit()

    return True, "Account created successfully!"


def login(email: str, password: str) -> tuple[bool, str]:
    """Verify user credentials using constant-time hash comparison."""
    email = (email or "").strip().lower()
    if not email or not password:
        return False, "Please enter both email and password."

    init_db()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT password_hash, salt FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if not row:
        return False, "No account found with this email. Please sign up first."

    stored_hash, salt = row
    attempted_hash, _ = hash_password(password, salt)

    if hmac.compare_digest(attempted_hash, stored_hash):
        return True, "Login successful!"
    return False, "Incorrect password. Please try again."
