from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nmr_workbench.auth import AuthSettings  # noqa: E402


class AuthenticationTests(unittest.TestCase):
    SETTINGS = AuthSettings(
        username="exile",
        password_hash=(
            "pbkdf2_sha256$600000$9468b3c00ec90678b1ad5de6c0dec3e0$"
            "250d792ad90bce80ae8e469501618a50fe5d78deedee488f83e5173ba39b27c4"
        ),
        session_secret="test-session-secret",
        session_ttl_seconds=3600,
    )

    def test_password_is_verified_from_pbkdf2_hash(self) -> None:
        self.assertTrue(self.SETTINGS.verify_password("123"))
        self.assertFalse(self.SETTINGS.verify_password("wrong"))

    def test_signed_session_expires_and_rejects_tampering(self) -> None:
        token = self.SETTINGS.issue_session(now=1000)
        self.assertTrue(self.SETTINGS.valid_session(token, now=2000))
        self.assertFalse(self.SETTINGS.valid_session(token, now=5000))
        self.assertFalse(self.SETTINGS.valid_session(token + "x", now=2000))

    def test_partial_environment_configuration_is_rejected(self) -> None:
        environment = {
            "NMR_WORKBENCH_USERNAME": "exile",
            "NMR_WORKBENCH_PASSWORD_HASH": "",
            "NMR_WORKBENCH_SESSION_SECRET": "",
        }
        with patch.dict(os.environ, environment, clear=False):
            with self.assertRaises(RuntimeError):
                AuthSettings.from_environment()

