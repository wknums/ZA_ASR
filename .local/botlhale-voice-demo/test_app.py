"""Local-only offline demo contracts; no private configuration or provider calls."""

import base64
import os
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import app


class DemoTests(unittest.TestCase):
    def test_recording_releases_temporary_files_on_stop_failure_and_session_release(self):
        for outcome in ("success", "failure", "session-release", "startup-failure"):
            with self.subTest(outcome=outcome):
                process = MagicMock()
                directories = []

                def start(ffmpeg, device, audio, directory):
                    self.assertEqual(device, "Synthetic line in")
                    directories.append(directory)
                    audio.write_bytes(b"ID3synthetic-recording")
                    if outcome == "startup-failure":
                        raise app.voice.VoiceTestError("Cannot open microphone")
                    return process

                with patch.object(app.voice, "start_recording", side_effect=start), \
                        patch.object(app.voice, "stop_recording") as stop, \
                        patch.object(app.voice, "close_recording") as close:
                    if outcome == "startup-failure":
                        with self.assertRaises(app.voice.VoiceTestError):
                            app.Recording("ffmpeg", "Synthetic line in")
                    else:
                        recording = app.Recording("ffmpeg", "Synthetic line in")
                        self.assertTrue(recording.audio_path.exists())
                        if outcome == "failure":
                            stop.side_effect = app.voice.VoiceTestError("Encoder failed")
                            with self.assertRaises(app.voice.VoiceTestError):
                                recording.stop()
                        elif outcome == "success":
                            self.assertEqual(recording.stop(), b"ID3synthetic-recording")
                        else:
                            del recording
                        close.assert_called_once_with(process)
                self.assertTrue(directories)
                self.assertTrue(all(not directory.exists() for directory in directories))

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

    def test_text_speech_uses_selected_language_and_auth_without_asr_or_ffmpeg(self):
        for text, failure in (("Dumela \u0161ome.\nHello.", False), ("x" * 5000, False),
                              ("Hello.", True)):
            with self.subTest(length=len(text), failure=failure):
                client = MagicMock()
                client.synthesize.return_value = "https://audio.example.test/speech.mp3"
                paths = []

                def download(url, path):
                    paths.append(path)
                    path.write_bytes(b"ID3synthetic-speech")
                    if failure:
                        raise app.voice.VoiceTestError("Synthetic download failure")

                client.download_audio.side_effect = download
                profile = Path("synthetic.env")
                with patch.object(app, "credentials",
                                  return_value=("synthetic", "synthetic-org")) as credentials, \
                        patch.object(app.voice, "VoiceClient", return_value=client) as factory, \
                        patch.object(app.shutil, "which") as which:
                    settings = app.Settings(mode="Async", env_file=profile, auth_mode="refresh",
                                            timeout=45, asr_timeout=0)
                    if failure:
                        with self.assertRaisesRegex(app.voice.VoiceTestError, "download failure"):
                            app.run_text_speech(text, "nso-ZA", settings)
                    else:
                        self.assertEqual(app.run_text_speech(text, "nso-ZA", settings),
                                         b"ID3synthetic-speech")
                credentials.assert_called_once_with(profile, "refresh")
                self.assertEqual(factory.call_args.args[:2], ("synthetic", "synthetic-org"))
                self.assertEqual(factory.call_args.args[3], 45)
                client.connect.assert_called_once()
                client.authenticate.assert_called_once_with("refresh")
                client.synthesize.assert_called_once_with(text, "nso-ZA")
                client.download_audio.assert_called_once_with(
                    "https://audio.example.test/speech.mp3", paths[0],
                )
                client.transcribe.assert_not_called()
                client.translate.assert_not_called()
                client.close.assert_called_once()
                which.assert_not_called()
                self.assertFalse(paths[0].parent.exists())

    def test_text_speech_rejects_invalid_inputs_before_credentials_or_provider_calls(self):
        for text, language, timeout in (
            ("", "en-ZA", 120), (" \n\t", "en-ZA", 120),
            ("x" * 5001, "en-ZA", 120), ("Hello", "invalid", 120),
            ("Hello", "en-ZA", 0), ("Hello", "en-ZA", float("nan")),
        ):
            with self.subTest(text_length=len(text), language=language, timeout=timeout), \
                    patch.object(app, "credentials") as credentials, \
                    patch.object(app.voice, "VoiceClient") as factory:
                with self.assertRaises(app.voice.VoiceTestError):
                    app.run_text_speech(text, language, app.Settings(timeout=timeout))
                credentials.assert_not_called()
                factory.assert_not_called()

    def test_ui_text_speech_generates_previews_and_offers_save_as_without_rerunning(self):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_string("import app\napp.main()", default_timeout=20).run()
        self.assertFalse(ui.exception)
        ui.text_area[0].set_value("Hallo.\nGoeie more.")
        next(item for item in ui.selectbox if item.label == "Speech language").set_value("af-ZA")
        ui.sidebar.selectbox[0].set_value("refresh")
        ui.sidebar.number_input[0].set_value(45)
        with patch.object(app, "run_text_speech", return_value=b"ID3synthetic-speech") as generate, \
                patch.object(app, "run_audio") as transcribe:
            next(item for item in ui.button if item.label == "Generate speech").click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(generate.call_args.args[:2], ("Hallo.\nGoeie more.", "af-ZA"))
            self.assertEqual(generate.call_args.args[2].auth_mode, "refresh")
            self.assertEqual(generate.call_args.args[2].timeout, 45)
            self.assertEqual(len(ui.get("audio")), 1)
            self.assertFalse(ui.get("download_button"))
            save_html = ui.get("iframe")[0].proto.srcdoc
            match = re.search(
                r'<script id="audio-data" type="application/json">"([^"]+)"</script>', save_html,
            )
            assert match is not None
            self.assertEqual(base64.b64decode(match.group(1)), b"ID3synthetic-speech")
            ui.run()
            generate.assert_called_once()
            next(item for item in ui.button if item.label == "Clear generated speech").click().run()
            self.assertFalse(ui.exception)
            self.assertNotIn("text_speech_result", ui.session_state)
            self.assertFalse(ui.get("audio"))
            self.assertFalse(ui.get("iframe"))
            self.assertFalse(ui.get("download_button"))
            transcribe.assert_not_called()
            generate.assert_called_once()

    def test_save_as_embeds_audio_without_interpreting_its_bytes_as_html(self):
        audio = b'ID3</script><script>alert("synthetic")</script>\x00\xff'
        html = app.speech_save_as_html(audio)
        self.assertNotIn(audio.decode("latin1"), html)
        match = re.search(
            r'<script id="audio-data" type="application/json">"([^"]+)"</script>', html,
        )
        assert match is not None
        self.assertEqual(base64.b64decode(match.group(1)), audio)

    def test_ui_text_speech_failure_does_not_offer_stale_audio_download(self):
        from streamlit.testing.v1 import AppTest
        for text in ("", "Hello"):
            with self.subTest(text=text):
                ui = AppTest.from_string("import app\napp.main()", default_timeout=20).run()
                ui.session_state["text_speech_result"] = ("en-ZA", b"ID3previous-speech")
                ui.text_area[0].set_value(text)
                with patch.object(app, "credentials",
                                  return_value=("synthetic", "synthetic-org")) as credentials, \
                        patch.object(app.voice, "VoiceClient") as client:
                    client.return_value.synthesize.side_effect = app.voice.VoiceTestError(
                        "Synthetic synthesis failure",
                    )
                    next(item for item in ui.button if item.label == "Generate speech").click().run()
                self.assertFalse(ui.exception)
                self.assertTrue(ui.error)
                self.assertNotIn("text_speech_result", ui.session_state)
                self.assertFalse(ui.get("audio"))
                self.assertFalse(ui.get("download_button"))
                if not text:
                    credentials.assert_not_called()
                    client.assert_not_called()
                else:
                    client.return_value.close.assert_called_once()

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
                         ["Input language", "Output language", "Speech language"])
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

    def test_ui_uses_recording_without_upload_and_prefers_a_selected_file(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        recorded_audio = b"ID3synthetic-recording"
        for mode in ("Sync", "Async"):
            for uploaded in (False, True):
                with self.subTest(mode=mode, uploaded=uploaded):
                    upload = None
                    if uploaded:
                        upload = MagicMock()
                        upload.name = "synthetic-upload.wav"
                        upload.getvalue.return_value = b"synthetic-upload"
                    with patch.object(st, "file_uploader", return_value=upload), \
                            patch.object(app, "run_audio", return_value=app.Result(
                                "Synthetic transcript", "Synthetic transcript", app.Settings(mode=mode),
                            )) as run:
                        ui = AppTest.from_string("import app\napp.main()", default_timeout=20).run()
                        ui.sidebar.radio[0].set_value(mode).run()
                        ui.session_state["voice_recorded_audio"] = recorded_audio
                        next(item for item in ui.button
                             if item.label == "Transcribe audio").click().run()
                    self.assertFalse(ui.exception)
                    self.assertFalse(ui.error)
                    if not uploaded:
                        self.assertTrue(any("will use your recorded clip" in item.value
                                            for item in ui.caption))
                    run.assert_called_once()
                    self.assertEqual(run.call_args.args[:2],
                                     (b"synthetic-upload", ".wav") if uploaded
                                     else (recorded_audio, ".mp3"))
                    self.assertEqual(run.call_args.args[2].mode, mode)

    def test_ui_records_selected_input_previews_and_submits_to_existing_pipeline(self):
        from streamlit.testing.v1 import AppTest
        for mode, automatic_stop in (("Sync", False), ("Async", True)):
            with self.subTest(mode=mode):
                ui = AppTest.from_string("import app\napp.main()", default_timeout=20).run()
                ui.sidebar.radio[0].set_value(mode).run()
                recording = MagicMock()
                recording.process.poll.return_value = None
                recording.stop.return_value = b"ID3synthetic-recording"
                with patch.object(app.shutil, "which", return_value="ffmpeg"), \
                        patch.object(app.voice, "list_audio_devices",
                                     return_value=["Synthetic microphone", "Synthetic line in"]), \
                        patch.object(app, "Recording", return_value=recording) as recorder, \
                        patch.object(app, "run_audio",
                                     return_value=app.Result("Hello", "Hello", app.Settings())) as run:
                    next(item for item in ui.radio if item.label == "Audio input").set_value(
                        "Record microphone",
                    ).run()
                    self.assertFalse(ui.exception)
                    self.assertFalse(ui.get("file_uploader"))
                    next(item for item in ui.selectbox if item.label == "Microphone / audio input"
                         ).set_value("Synthetic line in").run()
                    toggle = next(item for item in ui.button if item.label == "Start recording")
                    toggle_key = toggle.key
                    self.assertFalse(any(item.label == "Stop recording" for item in ui.button))
                    toggle.click().run()
                    self.assertFalse(ui.exception)
                    recorder.assert_called_once_with("ffmpeg", "Synthetic line in")
                    stop_button = next(item for item in ui.button if item.label == "Stop recording")
                    self.assertEqual(stop_button.key, toggle_key)
                    self.assertFalse(any(item.label == "Start recording" for item in ui.button))
                    self.assertTrue(next(item for item in ui.radio
                                         if item.label == "Audio input").disabled)
                    self.assertTrue(next(item for item in ui.button
                                         if item.label == "Transcribe audio").disabled)
                    run.assert_not_called()
                    if automatic_stop:
                        recording.process.poll.return_value = 0
                        ui.run()
                    else:
                        next(item for item in ui.button
                             if item.label == "Stop recording").click().run()
                    self.assertFalse(ui.exception)
                    recording.stop.assert_called_once()
                    self.assertEqual(len(ui.get("audio")), 1)
                    toggle = next(item for item in ui.button if item.label == "Start recording")
                    self.assertFalse(toggle.disabled)
                    self.assertEqual(toggle.key, toggle_key)
                    self.assertFalse(any(item.label == "Stop recording" for item in ui.button))
                    next(item for item in ui.button if item.label == "Transcribe audio").click().run()
                    self.assertFalse(ui.exception)
                    self.assertEqual(run.call_args.args[:2], (b"ID3synthetic-recording", ".mp3"))
                    self.assertEqual(run.call_args.args[2].mode, mode)
                    next(item for item in ui.button if item.label == "Discard recording").click().run()
                    self.assertNotIn("voice_recorded_audio", ui.session_state)
                    self.assertFalse(ui.get("audio"))

    def test_ui_reports_microphone_errors_and_never_submits_without_recorded_audio(self):
        from streamlit.testing.v1 import AppTest
        for failure in ("enumeration", "startup", "stop"):
            with self.subTest(failure=failure):
                ui = AppTest.from_string("import app\napp.main()", default_timeout=20).run()
                recording = MagicMock()
                recording.process.poll.return_value = None
                error = app.voice.VoiceTestError("Synthetic microphone failure")
                with patch.object(app.shutil, "which", return_value="ffmpeg"), \
                        patch.object(app.voice, "list_audio_devices",
                                     return_value=["Synthetic microphone"]) as devices, \
                        patch.object(app, "Recording", return_value=recording) as recorder, \
                        patch.object(app, "run_audio") as run:
                    if failure == "enumeration":
                        devices.side_effect = error
                    elif failure == "startup":
                        recorder.side_effect = error
                    else:
                        recording.stop.side_effect = error
                    next(item for item in ui.radio if item.label == "Audio input").set_value(
                        "Record microphone",
                    ).run()
                    if failure != "enumeration":
                        next(item for item in ui.button
                             if item.label == "Start recording").click().run()
                    if failure == "stop":
                        next(item for item in ui.button
                             if item.label == "Stop recording").click().run()
                    self.assertFalse(ui.exception)
                    self.assertTrue(any(item.value == str(error) for item in ui.error))
                    self.assertNotIn("voice_recording", ui.session_state)
                    self.assertNotIn("voice_recorded_audio", ui.session_state)
                    self.assertFalse(any(item.label == "Stop recording" for item in ui.button))
                    next(item for item in ui.button if item.label == "Transcribe audio").click().run()
                    self.assertFalse(ui.exception)
                    self.assertTrue(any("Record audio" in item.value for item in ui.error))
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
