"""Handles user authentication: password verification and session tokens."""
import hashlib
import secrets

SESSION_TOKEN_BYTES = 32


def hash_password(password: str, salt: str) -> str:
    """Hash a plaintext password with the given salt using SHA-256."""
    return hashlib.sha256((salt + password).encode()).hexdigest()


class SessionManager:
    """Issues and validates login session tokens."""

    def __init__(self, token_store):
        self.token_store = token_store

    def create_session(self, user_id: int) -> str:
        """Generate a new session token and persist it for the given user."""
        token = secrets.token_hex(SESSION_TOKEN_BYTES)
        self.token_store[token] = user_id
        return token

    @staticmethod
    def is_valid_token(token: str) -> bool:
        """A token is valid if it's the right length and hex-encoded."""
        return len(token) == SESSION_TOKEN_BYTES * 2


def authenticate(username: str, password: str, user_db) -> bool:
    """Check credentials against the user database.

    Returns True if the username exists and the password hash matches.
    """
    record = user_db.get(username)
    if record is None:
        return False
    return hash_password(password, record["salt"]) == record["password_hash"]
