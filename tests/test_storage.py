from __future__ import annotations

import unittest
from backend.voice_studio.storage import valid_id


class StorageTests(unittest.TestCase):
    def test_artifact_identifiers_are_fixed_hex(self) -> None:
        self.assertTrue(valid_id("0123456789abcdef0123456789abcdef"))
        self.assertFalse(valid_id("../.env"))
        self.assertFalse(valid_id("A" * 32))
        self.assertFalse(valid_id("short"))
