from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from backend.voice_studio.app import app
from backend.voice_studio.security import require_token
from backend.voice_studio.storage import valid_id


class ApiSecurityTests(unittest.TestCase):
    def test_health_is_public(self) -> None:
        route = next(r for r in app.routes if getattr(r, "path", None) == "/api/health")
        self.assertEqual(route.endpoint()["status"], "ok")
        self.assertFalse(any(dep.call is require_token for dep in route.dependant.dependencies))

    def test_private_voice_routes_require_bearer_token(self) -> None:
        with patch.dict("os.environ", {"VOICE_STUDIO_API_TOKEN": "test-token-not-a-secret"}):
            with self.assertRaises(HTTPException) as missing:
                require_token(None)
            self.assertEqual(missing.exception.status_code, 401)
            with self.assertRaises(HTTPException) as wrong:
                require_token(HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong"))
            self.assertEqual(wrong.exception.status_code, 401)
            self.assertIsNone(require_token(HTTPAuthorizationCredentials(
                scheme="Bearer", credentials="test-token-not-a-secret"
            )))
        route = next(r for r in app.routes if getattr(r, "path", None) == "/api/voices")
        self.assertTrue(any(dep.call is require_token for dep in route.dependant.dependencies))

    def test_invalid_artifact_id_is_not_retrievable(self) -> None:
        self.assertFalse(valid_id("../.env"))
        self.assertFalse(valid_id("not-a-valid-id"))
        route = next(r for r in app.routes if getattr(r, "path", None) == "/api/artifacts/{artifact_id}/download")
        self.assertTrue(any(dep.call is require_token for dep in route.dependant.dependencies))
