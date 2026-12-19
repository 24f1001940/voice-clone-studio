from __future__ import annotations

import unittest
from pydantic import ValidationError

from backend.voice_studio.schemas import SpeechRequest, StoryRequest


class SchemaTests(unittest.TestCase):
    def test_speech_request_trims_text_and_bounds_speed(self) -> None:
        request = SpeechRequest(voice_id="a" * 32, text="  Hello there.  ", speed=1.1)
        self.assertEqual(request.text, "Hello there.")
        with self.assertRaises(ValidationError):
            SpeechRequest(voice_id="a" * 32, text="Hello", speed=3)

    def test_story_schema_supports_dialogue_pause_and_narration(self) -> None:
        story = StoryRequest(title="Scene", lines=[
            {"kind": "narration", "voice_id": "b" * 32, "text": "At dawn, the door opened."},
            {"kind": "pause", "pause_ms": 400},
            {"kind": "dialogue", "voice_id": "c" * 32, "text": "We should go."},
        ])
        self.assertEqual(len(story.lines), 3)
        self.assertEqual(story.lines[1].pause_ms, 400)

    def test_story_total_text_is_bounded(self) -> None:
        with self.assertRaises(ValidationError):
            StoryRequest(title="Long", lines=[
                {"kind": "narration", "voice_id": "d" * 32, "text": "x" * 2000}
                for _ in range(11)
            ])
