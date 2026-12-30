"""The password-protected admin login of the annotation page (decision 037).

``WORKSPACE/admin.json`` names the admin and holds a salted hash of the
password; ``scripts/sync.sh set-admin`` writes it on the server. The password
itself is stored nowhere, and neither file nor password belongs in the
repository. Without the file there is no admin and no admin page.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from pathlib import Path

ADMIN_FILE = "admin.json"
MAX_WRONG = 10  # wrong passwords in a row before a pause
PAUSE_SECONDS = 300


class LoginRefused(Exception):
    """The admin name was used without the right password."""


def _hash(password: str, salt: str) -> str:
    raw = hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1, dklen=32
    )
    return raw.hex()


def admin_record(name: str, password: str) -> dict:
    """What ``admin.json`` holds."""
    name = " ".join(name.split())
    if not name or not password:
        raise ValueError("The admin needs a name and a password")
    salt = secrets.token_hex(16)
    return {"name": name, "salt": salt, "scrypt": _hash(password, salt)}


class Admin:
    """Checks the admin login and remembers which sessions passed it."""

    def __init__(self, workspace: Path):
        self.path = workspace / ADMIN_FILE
        self.lock = threading.Lock()
        self.keys: dict[int, str] = {}  # session -> secret key given at login
        self.wrong = 0
        self.paused_until = 0.0

    def record(self) -> dict | None:
        """Read each time, so a new password needs no restart. A damaged file
        raises: the admin name must not become an ordinary one."""
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def is_admin(self, name: str) -> bool:
        rec = self.record()
        return rec is not None and name.casefold() == rec["name"].casefold()

    def check(self, password) -> str:
        """The admin's name as stored; raises LoginRefused."""
        rec = self.record()
        if not password:
            raise LoginRefused("This name needs a password")
        with self.lock:
            if time.time() < self.paused_until:
                raise LoginRefused("Too many wrong passwords; try again in 5 minutes")
            if hmac.compare_digest(_hash(str(password), rec["salt"]), rec["scrypt"]):
                self.wrong = 0
                return rec["name"]
            self.wrong += 1
            if self.wrong >= MAX_WRONG:
                self.wrong = 0
                self.paused_until = time.time() + PAUSE_SECONDS
        raise LoginRefused("Wrong password")

    def open(self, session_id: int) -> str:
        key = secrets.token_urlsafe(24)
        self.keys[int(session_id)] = key
        return key

    def allowed(self, session_id, key) -> bool:
        """Session ids are guessable numbers, so the key is needed as well."""
        try:
            have = self.keys.get(int(session_id))
        except (TypeError, ValueError):
            return False
        return bool(have and key) and hmac.compare_digest(
            have.encode(), str(key).encode()
        )
