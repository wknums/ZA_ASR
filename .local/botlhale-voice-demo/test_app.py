"""Local-only offline demo contracts; no private configuration or provider calls."""

import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import app


class DemoTests(unittest.TestCase):
    def test_selected_env_is_read_without_mutating_process_environment(self):
        with tempfile.TemporaryDirectory() as name:
            profile = Path(name) / ".env"
            profile.write_text(
                "BOTHLALE_API_TOKEN=synthetic-file\nBOTHLALE_ORG_ID=synthetic-org\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"BOTHLALE_API_TOKEN": "synthetic-shell"}, clear=True):
                before = dict(os.environ)
                self.assertEqual(app.credentials(profile, "bearer"),
                                 ("synthetic-shell", "synthetic-org"))
                self.assertEqual(dict(os.environ), before)
            with self.assertRaises(app.voice.VoiceTestError):
                app.credentials(profile.parent / "missing", "bearer")

    def test_sync_and_async_reuse_utilities_and_clean_every_file(self):
        for mode, generate in (("Sync", False), ("Async", True)):
            with self.subTest(mode=mode):
                workspaces = []

                def prepare(ffmpeg, original, recording, directory):
                    self.assertEqual(original.read_bytes(), b"synthetic-audio")
                    workspaces.append(directory)
                    paths = ([directory / "part1.mp3", directory / "part2.mp3"]
                             if mode == "Async" else [recording])
                    for path in paths:
                        path.write_bytes(b"ID3synthetic")
                    return paths

                client = MagicMock()
                client.transcribe.side_effect = ["Hello.", "Morning."]
                client.speech_segments = [app.voice.SpeechText("Hello.", "en-ZA")]
                client.detected_languages = ["en-ZA"]
                client.translate.return_value = "Sawubona."
                client.segments = [app.async_voice.SpeakerSegment(0, 1, "speaker_0", "Hello.")]
                client.download_audio.side_effect = lambda url, path: path.write_bytes(b"ID3reply")
                with patch.object(app, "credentials", return_value=("synthetic", "synthetic-org")), \
                        patch.object(app.shutil, "which", return_value="ffmpeg"), \
                        patch.object(app.voice, "VoiceClient", return_value=client) as sync, \
                        patch.object(app.async_voice, "AsyncVoiceClient", return_value=client) as async_, \
                        patch.object(app.voice, "prepare_input_mp3", side_effect=prepare) as sync_prepare, \
                        patch.object(app.async_voice, "prepare_async_input", side_effect=prepare) as async_prepare:
                    result = app.run_audio(b"synthetic-audio", ".wav", app.Settings(
                        mode=mode, target="zu-ZA", generate_voice=generate,
                    ))
                self.assertEqual(sync.call_count, mode == "Sync")
                self.assertEqual(async_.call_count, mode == "Async")
                self.assertEqual(sync_prepare.call_count, mode == "Sync")
                self.assertEqual(async_prepare.call_count, mode == "Async")
                self.assertEqual(result.transcript, "Hello. Morning." if mode == "Async" else "Hello.")
                self.assertEqual(result.translation, "Sawubona.")
                self.assertEqual(result.audio, b"ID3reply" if generate else None)
                self.assertEqual(client.synthesize.call_count, generate)
                self.assertEqual(len(result.segments), 2 if mode == "Async" else 0)
                if mode == "Async":
                    self.assertEqual([row["part"] for row in result.segments], [1, 2])
                    self.assertTrue(async_.call_args.kwargs["diarization"])
                client.authenticate.assert_called_once_with("bearer")
                client.close.assert_called_once()
                self.assertTrue(workspaces)
                self.assertTrue(all(not path.exists() for path in workspaces))

    def test_failure_does_not_translate_partial_text_and_cleans_workspace(self):
        workspaces = []
        def prepare(ffmpeg, original, recording, directory):
            workspaces.append(directory)
            return [recording, recording]
        client = MagicMock()
        client.segments = []
        client.transcribe.side_effect = ["Hello", app.voice.VoiceTestError("Part failed")]
        with patch.object(app, "credentials", return_value=("synthetic", "synthetic-org")), \
                patch.object(app.shutil, "which", return_value="ffmpeg"), \
                patch.object(app.async_voice, "prepare_async_input", side_effect=prepare), \
                patch.object(app.async_voice, "AsyncVoiceClient", return_value=client):
            with self.assertRaisesRegex(app.voice.VoiceTestError, "Part failed"):
                app.run_audio(b"synthetic", ".wav", app.Settings(mode="Async"))
        client.translate.assert_not_called()
        client.close.assert_called_once()
        self.assertTrue(all(not path.exists() for path in workspaces))

    def test_async_uses_current_retry_policy_for_each_audio_part(self):
        def response(payload, status=200):
            result = MagicMock()
            result.status = status
            result.read.return_value = json.dumps(payload).encode("utf-8")
            return result

        def prepare(ffmpeg, original, recording, directory):
            parts = [directory / "part1.mp3", directory / "part2.mp3"]
            for part in parts:
                part.write_bytes(b"ID3synthetic")
            return parts

        upload = {"url": "https://storage.example.test/upload",
                  "fields": {"key": "synthetic/recording.mp3"}}
        def transcript(text):
            return {"timestamps": [{"start": 0, "end": 1, "speaker": "speaker_0",
                                    "transcription": text, "language": "en-ZA"}]}
        api, storage1, storage2 = MagicMock(), MagicMock(), MagicMock()
        api.getresponse.side_effect = [
            response(upload), response({}, 404), response({"status": "accepted"}),
            response({"status": "complete"}), response(transcript("Hello.")),
            response(upload), response({"status": "complete"}), response(transcript("Morning.")),
            response({"translation": "Sawubona."}),
        ]
        storage1.getresponse.return_value = response({}, 204)
        storage2.getresponse.return_value = response({}, 204)
        with patch.object(app, "credentials", return_value=("synthetic", "synthetic-org")), \
                patch.object(app.shutil, "which", return_value="ffmpeg"), \
                patch.object(app.async_voice, "prepare_async_input", side_effect=prepare), \
                patch.object(app.voice, "HTTPSConnection", side_effect=[api, storage1, storage2]), \
                patch.object(app.async_voice.time, "sleep") as sleep:
            result = app.run_audio(b"synthetic", ".wav", app.Settings(mode="Async", target="zu-ZA"))
        self.assertEqual(result.transcript, "Hello. Morning.")
        self.assertEqual(result.translation, "Sawubona.")
        self.assertEqual([segment["part"] for segment in result.segments], [1, 2])
        self.assertEqual(sleep.call_args_list, [call(10), call(2), call(2), call(10)])
        self.assertEqual(sum(call.args[1] == "/asr/async/upload"
                             for call in api.request.call_args_list), 2)
        self.assertEqual([event["http_status"] for event in result.timings
                          if event["operation"] == "asr_poll"], [404, 200, 200, 200])
        storage1.request.assert_called_once()
        storage2.request.assert_called_once()

    def test_ui_sidebar_main_inputs_and_no_submission_without_upload(self):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
        self.assertFalse(ui.exception)
        self.assertEqual(ui.sidebar.radio[0].value, "Sync")
        self.assertEqual(ui.sidebar.text_input[0].value, str(app.ROOT / ".env"))
        self.assertFalse(next(item for item in ui.sidebar.checkbox if item.label == "Generate voice").value)
        self.assertEqual(len(ui.get("file_uploader")), 1)
        self.assertEqual([item.label for item in ui.main.selectbox],
                         ["Input language", "Output language"])
        self.assertIsNone(ui.main.selectbox[0].value)
        self.assertIsNone(ui.main.selectbox[1].value)
        with patch.object(app, "run_audio") as run:
            next(item for item in ui.button if item.label == "Transcribe audio").click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(ui.error)
        run.assert_not_called()
        ui.sidebar.radio[0].set_value("Async").run()
        self.assertTrue(any(item.label == "Speaker diarization" for item in ui.sidebar.checkbox))
        self.assertEqual(next(item for item in ui.sidebar.number_input
                              if item.label == "ASR timeout per part (seconds)").value, 900)

    def test_ui_displays_results_and_clear_does_not_run_provider(self):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
        ui.session_state["voice_result"] = app.Result(
            "Synthetic hello", "Synthetic translation", app.Settings(),
            [{"part": 1, "speaker": "speaker_0", "text": "Synthetic hello"}],
            [{"operation": "asr", "duration_ms": 10.0}], b"ID3synthetic",
            detected_languages=["af-ZA", "en-ZA"],
        )
        ui.run()
        self.assertFalse(ui.exception)
        self.assertEqual([item.value for item in ui.code],
                         ["Synthetic hello", "Synthetic translation"])
        self.assertEqual(len(ui.get("audio")), 1)
        self.assertEqual(len(ui.dataframe), 2)
        self.assertTrue(any("Afrikaans (af-ZA)" in item.value and "English (en-ZA)" in item.value
                            for item in ui.caption))
        with patch.object(app, "run_audio") as run:
            next(item for item in ui.button if item.label == "Clear results").click().run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.code)
        self.assertFalse(ui.get("download_button"))
        self.assertFalse(ui.get("audio"))
        run.assert_not_called()

    def test_ui_offers_separate_text_exports_with_and_without_translation(self):
        from streamlit.testing.v1 import AppTest
        transcript = "Hello.\nDumela \u0161ome.\n<script>alert('text')</script>"
        translation = "Sawubona.\nUnjani?"
        for target in ("zu-ZA", None):
            with self.subTest(target=target):
                ui = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
                ui.session_state["voice_result"] = app.Result(
                    transcript, translation if target else transcript,
                    app.Settings(target=target),
                )
                with patch.object(app, "run_audio") as run:
                    ui.run()
                self.assertFalse(ui.exception)
                self.assertEqual([item.value for item in ui.code],
                                 [transcript, translation if target else transcript])
                self.assertEqual([item.value for item in ui.subheader],
                                 ["Transcription",
                                  "Translation" if target else "Original-language text"])
                downloads = ui.get("download_button")
                self.assertEqual([item.proto.label for item in downloads],
                                 ["Download transcription", "Download translation" if target
                                  else "Download original-language text"])
                self.assertTrue(all(item.proto.ignore_rerun for item in downloads))
                self.assertTrue(all(item.proto.url for item in downloads))
                run.assert_not_called()

    def test_no_target_preserves_segment_languages_for_browser_voice(self):
        client = MagicMock()
        client.transcribe.return_value = "Hallo. Hello."
        client.speech_segments = [
            app.voice.SpeechText("Hallo.", "af-ZA"), app.voice.SpeechText("Hello.", "en-ZA"),
        ]
        client.detected_languages = ["af-ZA", "en-ZA"]
        def prepare(ffmpeg, original, recording, directory):
            recording.write_bytes(b"ID3synthetic")
        def generate(client_arg, speech, reply, directory, ffmpeg):
            self.assertEqual([part.language for part in speech], ["af-ZA", "en-ZA"])
            reply.write_bytes(b"ID3native-voices")
        with patch.object(app, "credentials", return_value=("synthetic", "synthetic-org")), \
                patch.object(app.shutil, "which", return_value="ffmpeg"), \
                patch.object(app.voice, "VoiceClient", return_value=client), \
                patch.object(app.voice, "prepare_input_mp3", side_effect=prepare), \
                patch.object(app.voice, "generate_speech", side_effect=generate):
            result = app.run_audio(b"synthetic", ".wav", app.Settings(generate_voice=True))
        client.transcribe.assert_called_once()
        self.assertIsNone(client.transcribe.call_args.args[1])
        client.translate.assert_not_called()
        self.assertEqual(result.translation, "Hallo. Hello.")
        self.assertEqual(result.detected_languages, ["af-ZA", "en-ZA"])
        self.assertEqual(result.audio, b"ID3native-voices")


if __name__ == "__main__":
    unittest.main()
