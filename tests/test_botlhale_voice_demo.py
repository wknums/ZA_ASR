"""Offline requirements tests; no microphone, credentials or network are used."""

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from scripts import test_botlhale_voice as demo


class VoiceDemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.timing_path = self.directory / "timings.jsonl"
        self.log = demo.TimingLog(self.timing_path)
        self.audio = self.directory / "recording.mp3"
        self.audio.write_bytes(b"ID3synthetic-audio")

    def events(self):
        return [
            json.loads(line)
            for line in self.timing_path.read_text(encoding="utf-8").splitlines()
        ]

    def client(self, responses):
        connection = MagicMock()
        connection.getresponse.side_effect = [
            self.response(payload) for payload in responses
        ]
        factory = patch.object(demo, "HTTPSConnection", return_value=connection)
        factory.start()
        self.addCleanup(factory.stop)
        client = demo.VoiceClient("synthetic-key", "synthetic-org", self.log, 45)
        self.addCleanup(client.close)
        return client, connection

    @staticmethod
    def response(payload, status=200):
        response = MagicMock()
        response.status = status
        response.read.return_value = json.dumps(payload).encode("utf-8")
        return response

    def test_connects_before_prompt_and_runs_entire_voice_workflow(self):
        client, connection = self.client([
            {"text": "Hello"},
            {"translation": "Sawubona"},
            {"speech_url": "https://audio.example.test/synthetic.mp3"},
        ])
        downloaded = MagicMock()
        downloaded.status = 200
        downloaded.read.return_value = b"ID3synthetic-reply"
        audio_connection = MagicMock()
        audio_connection.getresponse.return_value = downloaded
        order = MagicMock()
        connection.connect.side_effect = order.connect

        def record(*args):
            order.record()
            return 1.5

        def download_factory(*args, **kwargs):
            return audio_connection

        with patch.object(demo, "input", side_effect=order.prompt, create=True), \
                patch.object(demo, "record_mp3", side_effect=record), \
                patch.object(demo, "play_mp3", side_effect=order.play), \
                patch.object(demo, "HTTPSConnection", side_effect=download_factory), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            demo.run_voice_test(
                client, self.directory, "en-ZA", "zu-ZA",
                "Synthetic microphone", "ffmpeg", "ffplay", "lm",
                recording=self.audio, reply=self.directory / "reply.mp3",
            )
        self.assertEqual(order.mock_calls, [
            call.connect(),
            call.prompt("press enter to start voice translation.."),
            call.record(),
            call.play("ffplay", self.directory / "reply.mp3", self.directory),
        ])
        self.assertIn("Transcription (en-ZA): Hello", output.getvalue())
        self.assertIn("Translation (zu-ZA): Sawubona", output.getvalue())
        self.assertEqual((self.directory / "reply.mp3").read_bytes(), b"ID3synthetic-reply")
        paths = [request.args[1] for request in connection.request.call_args_list]
        self.assertEqual(paths, ["/asr", "/translate/v2", "/tts"])
        for request in connection.request.call_args_list:
            self.assertEqual(
                request.kwargs["headers"]["Authorization"], "Bearer " + "synthetic-key"
            )
        translation = json.loads(connection.request.call_args_list[1].kwargs["body"])
        self.assertEqual(translation, {
            "org_id": "synthetic-org", "text": "Hello",
            "language_code": "en-ZA", "target_code": "zu-ZA",
        })
        tts = json.loads(connection.request.call_args_list[2].kwargs["body"])
        self.assertEqual(tts, {
            "org_id": "synthetic-org", "text": "Sawubona", "language_code": "zu-ZA",
        })
        self.assertEqual(audio_connection.request.call_args.args,
                         ("GET", "/synthetic.mp3"))
        self.assertNotIn("Authorization", audio_connection.request.call_args.kwargs.get("headers", {}))
        operations = [event["operation"] for event in self.events()]
        for operation in ("asr_connect", "asr", "translation", "tts", "audio_download",
                          "recording", "playback", "response_ready"):
            self.assertIn(operation, operations)

    def test_asr_sends_mp3_multipart_and_uses_top_level_text(self):
        client, connection = self.client([{"text": "Hello", "audio_length": 2.0}])
        self.assertEqual(client.transcribe(self.audio, "en-ZA", "greedy"), "Hello")
        request = connection.request.call_args
        self.assertEqual(request.args, ("POST", "/asr"))
        self.assertIn("multipart/form-data; boundary=", request.kwargs["headers"]["Content-Type"])
        self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer synthetic-key")
        body = request.kwargs["body"]
        for value in (b'name="org_id"\r\n\r\nsynthetic-org',
                      b'name="language_code"\r\n\r\nen-ZA',
                      b'name="decoding"\r\n\r\ngreedy',
                      b'name="speech_file"; filename="recording.mp3"',
                      b"Content-Type: audio/mpeg", b"ID3synthetic-audio"):
            self.assertIn(value, body)
        self.assertEqual(self.events()[0]["http_status"], 200)

    def test_detection_default_omits_hint_and_reports_all_segment_languages(self):
        client, connection = self.client([{
            "text": "Hallo. Hello.", "language_code": "af-ZA",
            "segments": [
                {"text": "Hallo.", "language_code": "af-ZA"},
                {"text": "Hello.", "language_code": "en-ZA"},
            ],
        }])
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(client.transcribe(self.audio), "Hallo. Hello.")
        self.assertNotIn(b'name="language_code"', connection.request.call_args.kwargs["body"])
        self.assertEqual(client.detected_languages, ["af-ZA", "en-ZA"])
        self.assertEqual([(part.text, part.language) for part in client.speech_segments],
                         [("Hallo.", "af-ZA"), ("Hello.", "en-ZA")])
        self.assertIn("Detected speech languages: af-ZA, en-ZA", output.getvalue())

    def test_detection_requires_valid_metadata_without_guessing_a_source(self):
        cases = [
            {"text": "Hallo."},
            {"text": "Hallo.", "language_code": "PRIVATE_UNSUPPORTED_LANGUAGE"},
            {"text": "Hallo.", "language_code": 42},
            {"text": "Hallo.", "segments": "PRIVATE_MALFORMED_SEGMENTS"},
            {"text": "Hallo. Hello.", "segments": [
                {"text": "Hallo.", "language_code": "af-ZA"},
                {"text": "Hello."},
            ]},
            {"text": "Hallo. Hello.", "language_code": "af-ZA", "segments": [
                {"text": "Hallo.", "language_code": "af-ZA"},
                {"text": "Hello."},
            ]},
        ]
        for result in cases:
            with self.subTest(result=result):
                client, _ = self.client([result])
                with self.assertRaises(demo.VoiceTestError) as caught:
                    client.transcribe(self.audio)
                self.assertNotIn("PRIVATE", str(caught.exception))

    def test_translation_routes_each_language_to_target_or_preserves_native_text(self):
        for target in (None, "zu-ZA"):
            with self.subTest(target=target):
                client, connection = self.client([
                    {"translation": "Sawubona."}, {"translation": "Sanibonani."},
                ])
                speech = [demo.SpeechText("Hallo.", "af-ZA"),
                          demo.SpeechText("Hello.", "en-ZA")]
                result = demo.translate_segments(client, speech, target)
                self.assertEqual([part.language for part in result],
                                 ["af-ZA", "en-ZA"] if target is None else ["zu-ZA"])
                if target is None:
                    self.assertEqual(result, speech)
                    connection.request.assert_not_called()
                else:
                    self.assertEqual(" ".join(part.text for part in result), "Sawubona. Sanibonani.")
                    self.assertEqual(
                        [(json.loads(call.kwargs["body"])["language_code"],
                          json.loads(call.kwargs["body"])["target_code"])
                         for call in connection.request.call_args_list],
                        [("af-ZA", "zu-ZA"), ("en-ZA", "zu-ZA")],
                    )

    def test_native_voice_readout_synthesizes_each_language_and_merges_audio(self):
        client, _ = self.client([])
        reply = self.directory / "reply.mp3"
        speech = [demo.SpeechText("Hallo.", "af-ZA"), demo.SpeechText("Hello.", "en-ZA")]
        def merge(command, **kwargs):
            self.assertIn("concat", command)
            playlist = Path(command[command.index("-i") + 1])
            self.assertEqual(len(playlist.read_text().splitlines()), 2)
            reply.write_bytes(b"ID3merged")
            return MagicMock(returncode=0)
        with patch.object(client, "synthesize", side_effect=["https://example.test/1", "https://example.test/2"]) as tts, \
                patch.object(client, "download_audio", side_effect=lambda url, path: path.write_bytes(b"ID3part")), \
                patch.object(demo.subprocess, "run", side_effect=merge):
            demo.generate_speech(client, speech, reply, self.directory, "ffmpeg")
        self.assertEqual(tts.call_args_list, [call("Hallo.", "af-ZA"), call("Hello.", "en-ZA")])
        self.assertEqual(reply.read_bytes(), b"ID3merged")

    def test_cli_without_source_or_target_detects_and_retains_auto_named_recording(self):
        data = self.directory / "data"
        client, connection = self.client([{
            "text": "Hallo.", "language_code": "af-ZA",
            "segments": [{"text": "Hallo.", "language_code": "af-ZA"}],
        }])
        with patch.object(demo, "load_dotenv"), patch.dict(demo.os.environ, {
            "BOTHLALE_API_TOKEN": "synthetic-token", "BOTHLALE_ORG_ID": "synthetic-org",
        }, clear=True), patch.object(demo.shutil, "which", return_value="ffmpeg"), \
                patch.object(demo, "VoiceClient", return_value=client), \
                patch.object(demo, "prepare_input_mp3",
                             side_effect=lambda ffmpeg, source, dest, work: dest.write_bytes(b"ID3prepared")), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(demo.main([
                "--input-file", str(self.audio), "--output-dir", str(data),
            ]), 0)
        self.assertEqual({path.name for path in data.iterdir()}, {"auto1.mp3", "log1.txt"})
        self.assertEqual([request.args[1] for request in connection.request.call_args_list], ["/asr"])
        self.assertIn("Detected speech languages: af-ZA", output.getvalue())
        self.assertNotIn("None", output.getvalue())

    def test_refresh_authentication_is_explicit_and_timed(self):
        client, connection = self.client([{"token": "synthetic-access"}])
        client.authenticate("bearer")
        connection.request.assert_not_called()
        client.authenticate("refresh")
        request = connection.request.call_args
        self.assertEqual(request.args, ("POST", "/auth/generate"))
        self.assertNotIn("Authorization", request.kwargs["headers"])
        self.assertEqual(json.loads(request.kwargs["body"]),
                         {"refresh_token": "synthetic-key"})
        self.assertEqual(client.token, "synthetic-access")
        self.assertEqual(self.events()[0]["operation"], "auth")

    def test_preflight_and_requests_close_sockets_before_user_can_wait(self):
        client, connection = self.client([{"text": "Hello"}])
        client.connect()
        connection.close.assert_called_once()
        client.transcribe(self.audio, "en-ZA", "lm")
        self.assertEqual(connection.close.call_count, 2)

    def test_invalid_responses_and_http_errors_fail_and_are_timed_without_secrets(self):
        cases = [
            (200, {"text": ""}, "text"),
            (200, {"text": 42}, "text"),
            (200, {"transcription": "not the documented schema"}, "text"),
            (200, ["not an object"], "JSON object"),
            (401, {"secret": "PRIVATE_PROVIDER_BODY"}, "HTTP 401"),
            (504, {"secret": "PRIVATE_PROVIDER_BODY"}, "HTTP 504"),
        ]
        for status, payload, message in cases:
            with self.subTest(status=status, payload=payload):
                client, connection = self.client([])
                connection.getresponse.side_effect = None
                connection.getresponse.return_value = self.response(payload, status)
                with self.assertRaisesRegex(demo.VoiceTestError, message):
                    client.transcribe(self.audio, "en-ZA", "lm")
        content = self.timing_path.read_text(encoding="utf-8")
        for secret in ("synthetic-key", "synthetic-org", "PRIVATE_PROVIDER_BODY",
                       "not the documented schema"):
            self.assertNotIn(secret, content)
        self.assertTrue(all(event["outcome"] == "failed" for event in self.events()))

    def test_invalid_json_and_network_failure_are_logged(self):
        client, connection = self.client([])
        response = self.response({})
        response.read.return_value = b"not json"
        connection.getresponse.side_effect = None
        connection.getresponse.return_value = response
        with self.assertRaisesRegex(demo.VoiceTestError, "JSON"):
            client.transcribe(self.audio, "en-ZA", "lm")
        connection.request.side_effect = TimeoutError("PRIVATE_NETWORK_DETAIL")
        with self.assertRaisesRegex(demo.VoiceTestError, "TimeoutError"):
            client.transcribe(self.audio, "en-ZA", "lm")
        self.assertNotIn("PRIVATE_NETWORK_DETAIL", self.timing_path.read_text())
        self.assertEqual(len(self.events()), 2)

    def test_empty_audio_and_provider_limits_are_checked_before_network(self):
        client, connection = self.client([])
        for size in (0, demo.MAX_ASR_BYTES + 1):
            with self.subTest(size=size):
                with self.audio.open("wb") as audio:
                    audio.truncate(size)
                with self.assertRaises(demo.VoiceTestError):
                    client.transcribe(self.audio, "en-ZA", "lm")
        with self.assertRaisesRegex(demo.VoiceTestError, "5,000"):
            client.synthesize("x" * 5001, "zu-ZA")
        connection.request.assert_not_called()

    def test_same_language_skips_translation_not_speech(self):
        client, connection = self.client([{"speech_url": "https://audio.example.test/a.mp3"}])
        self.assertEqual(client.translate("Hello", "en-ZA", "en-ZA"), "Hello")
        connection.request.assert_not_called()
        self.assertEqual(client.synthesize("Hello", "en-ZA"),
                         "https://audio.example.test/a.mp3")

    def test_download_never_sends_token_or_logs_signed_url(self):
        client, connection = self.client([])
        response = MagicMock()
        response.status = 200
        response.read.return_value = b"ID3synthetic-audio"
        connection.getresponse.side_effect = None
        connection.getresponse.return_value = response
        client.download_audio("https://audio.example.test/a.mp3?signature=PRIVATE",
                              self.directory / "reply.mp3")
        self.assertEqual(connection.request.call_args.args,
                         ("GET", "/a.mp3?signature=PRIVATE"))
        self.assertNotIn("Authorization", connection.request.call_args.kwargs.get("headers", {}))
        self.assertNotIn("PRIVATE", self.timing_path.read_text())
        connection.close.assert_called()

    def test_download_rejects_redirects_invalid_urls_and_non_mp3(self):
        client, connection = self.client([])
        for url in ("http://audio.example.test/a.mp3", "file:///private",
                    "https://user:password@audio.example.test/a.mp3"):
            with self.subTest(url=url), self.assertRaises(demo.VoiceTestError):
                client.download_audio(url, self.directory / "reply.mp3")
        connection.getresponse.side_effect = None
        for status, audio in ((302, b""), (200, b""), (200, b"<html>not audio</html>")):
            response = MagicMock()
            response.status = status
            response.read.return_value = audio
            connection.getresponse.return_value = response
            with self.subTest(status=status, audio=audio), self.assertRaises(demo.VoiceTestError):
                client.download_audio("https://audio.example.test/a.mp3",
                                      self.directory / "reply.mp3")

    def test_measurable_timings(self):
        with patch.object(demo.time, "perf_counter", side_effect=[1.0, 1.125]):
            with self.log.measure("synthetic_call"):
                pass
        event = self.events()[0]
        self.assertEqual(event["duration_ms"], 125.0)
        self.assertEqual(event["outcome"], "ok")
        self.assertIn("timestamp_utc", event)

    def test_recorder_stops_ffmpeg_with_q_and_flushes_mp3(self):
        process = MagicMock()
        process.poll.return_value = None
        process.wait.return_value = 0
        with patch.object(demo.subprocess, "Popen", return_value=process) as popen, \
                patch.object(demo, "wait_for_recording"), \
                patch.object(demo, "wait_for_stop"):
            demo.record_mp3("ffmpeg", "Synthetic microphone", self.audio, self.directory)
        args = popen.call_args.args[0]
        self.assertIn("dshow", args)
        self.assertIn("audio=Synthetic microphone", args)
        self.assertIn("libmp3lame", args)
        self.assertIn(str(demo.MAX_RECORD_SECONDS), args)
        process.stdin.write.assert_called_once_with(b"q\n")
        process.stdin.flush.assert_called_once()
        process.wait.assert_called_once()

    def test_device_enumeration_accepts_nonzero_exit_and_filters_audio_devices(self):
        listing = (
            '[dshow] "Synthetic camera" (video)\n'
            '[dshow] "Synthetic microphone" (audio)\n'
            '[dshow]   Alternative name "@device_cm_synthetic"\n'
            '[dshow] "Synthetic line in" (audio)\n'
            '[dshow] "Synthetic microphone" (audio)\n'
        )
        with patch.object(demo.sys, "platform", "win32"), \
                patch.object(demo.subprocess, "run",
                             return_value=MagicMock(returncode=1, stderr=listing)) as run:
            self.assertEqual(demo.list_audio_devices("ffmpeg"),
                             ["Synthetic microphone", "Synthetic line in"])
        self.assertIn("-list_devices", run.call_args.args[0])
        with patch.object(demo.sys, "platform", "win32"), \
                patch.object(demo.subprocess, "run",
                             return_value=MagicMock(returncode=1, stderr="")):
            with self.assertRaisesRegex(demo.VoiceTestError, "no DirectShow audio devices"):
                demo.list_audio_devices("ffmpeg")
        with patch.object(demo.sys, "platform", "linux"), \
                patch.object(demo.subprocess, "run") as run:
            with self.assertRaisesRegex(demo.VoiceTestError, "Windows DirectShow"):
                demo.list_audio_devices("ffmpeg")
        run.assert_not_called()

    def test_startup_failure_and_stop_timeout_release_recording_process(self):
        for startup in (True, False):
            with self.subTest(startup=startup):
                process = MagicMock(returncode=None)
                process.poll.return_value = None
                if startup:
                    ready_error = demo.VoiceTestError("Microphone startup failed")
                else:
                    ready_error = None
                    process.wait.side_effect = [
                        demo.subprocess.TimeoutExpired("ffmpeg", 15), 0,
                    ]
                with patch.object(demo.subprocess, "Popen", return_value=process), \
                        patch.object(demo, "wait_for_recording", side_effect=ready_error):
                    with self.assertRaises(demo.VoiceTestError):
                        started = demo.start_recording(
                            "ffmpeg", "Synthetic microphone", self.audio, self.directory,
                        )
                        demo.stop_recording(started, self.audio)
                process.kill.assert_called_once()
                process.stdin.close.assert_called_once()

    def test_stop_reads_auto_finished_recording_without_writing_to_closed_process(self):
        process = MagicMock(returncode=0)
        process.poll.return_value = 0
        process.wait.return_value = 0
        demo.stop_recording(process, self.audio)
        process.stdin.write.assert_not_called()
        process.kill.assert_not_called()
        process.stdin.close.assert_called_once()

    def test_recorder_announces_start_only_after_audio_is_ready_and_flushes(self):
        process = MagicMock()
        process.poll.return_value = None
        process.wait.return_value = 0
        order = MagicMock()
        with patch.object(demo.subprocess, "Popen", return_value=process), \
                patch.object(demo, "wait_for_recording", side_effect=order.ready), \
                patch.object(demo, "wait_for_stop", side_effect=order.stop), \
                patch.object(demo, "print", side_effect=order.message, create=True):
            demo.record_mp3("ffmpeg", "Synthetic microphone", self.audio, self.directory)
        self.assertEqual(order.mock_calls, [
            call.ready(process, self.directory / "ffmpeg-progress.txt"),
            call.message(
                "Recording has started. Speak now. Press Enter again to stop (maximum 10 minutes).",
                flush=True,
            ),
            call.stop(process),
        ])

    def test_recorder_does_not_announce_start_when_microphone_startup_fails(self):
        process = MagicMock()
        process.poll.return_value = None
        with patch.object(demo.subprocess, "Popen", return_value=process), \
                patch.object(demo, "wait_for_recording",
                             side_effect=demo.VoiceTestError("Microphone startup failed")), \
                patch.object(demo, "wait_for_stop") as stop, \
                patch.object(demo, "print", create=True) as message:
            with self.assertRaisesRegex(demo.VoiceTestError, "Microphone startup failed"):
                demo.record_mp3("ffmpeg", "Synthetic microphone", self.audio, self.directory)
        message.assert_not_called()
        stop.assert_not_called()

    def test_encoder_and_playback_failures_are_not_success(self):
        process = MagicMock()
        process.poll.return_value = None
        process.wait.return_value = 1
        with patch.object(demo.subprocess, "Popen", return_value=process), \
                patch.object(demo, "wait_for_recording"), \
                patch.object(demo, "wait_for_stop"), \
                self.assertRaisesRegex(demo.VoiceTestError, "FFmpeg"):
            demo.record_mp3("ffmpeg", "Synthetic microphone", self.audio, self.directory)
        with patch.object(demo.subprocess, "run", return_value=MagicMock(returncode=1)), \
                self.assertRaisesRegex(demo.VoiceTestError, "playback"):
            demo.play_mp3("ffplay", self.audio, self.directory)

    def test_cli_requires_input_and_reports_missing_credentials(self):
        for args in ([], ["--target", "zu-ZA"], ["--target", "invalid"]):
            with self.subTest(args=args), patch("sys.stderr", new_callable=io.StringIO), \
                    self.assertRaises(SystemExit) as caught:
                demo.main(args)
            self.assertEqual(caught.exception.code, 2)
        with patch.object(demo, "load_dotenv"), patch.dict(demo.os.environ, {}, clear=True), \
                patch("sys.stderr", new_callable=io.StringIO) as errors:
            code = demo.main(["--target", "zu-ZA", "--input-device", "Synthetic microphone"])
        self.assertEqual(code, 1)
        self.assertIn("BOTHLALE_API_TOKEN", errors.getvalue())
        self.assertIn("BOTHLALE_ORG_ID", errors.getvalue())

    def test_cli_selects_saved_bearer_or_explicit_refresh_key_and_new_org(self):
        settings = {
            "BOTHLALE_API_TOKEN": "synthetic-bearer",
            "BOTHLALE_API_KEY": "synthetic-refresh",
            "BOTHLALE_ORG_ID": "synthetic-new-org",
            "BOTHLALE_ORGID": "synthetic-legacy-org",
        }
        for options, credential, mode in (
            ([], "synthetic-bearer", "bearer"),
            (["--auth-mode", "refresh"], "synthetic-refresh", "refresh"),
        ):
            with self.subTest(mode=mode), \
                    patch.dict(demo.os.environ, settings, clear=True), \
                    patch.object(demo, "load_dotenv"), patch.object(demo.sys, "platform", "win32"), \
                    patch.object(demo.shutil, "which", side_effect=lambda name: name), \
                    patch.object(demo, "TimingLog", return_value=self.log), \
                    patch.object(demo, "VoiceClient") as client, \
                    patch.object(demo, "run_voice_test") as run, \
                    patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(demo.main([
                    "--target", "zu-ZA", "--input-device", "Synthetic microphone",
                    "--output-dir", str(self.directory / "saved"), *options,
                ]), 0)
                client.assert_called_once_with(
                    credential, "synthetic-new-org", self.log, 120.0
                )
                self.assertEqual(run.call_args.args[-1], mode)
                client.return_value.close.assert_called_once()

    def test_cli_selects_env_profile_and_generates_speech_only_when_requested(self):
        profile = self.directory / ".env.synthetic"
        profile.write_text(
            "BOTHLALE_API_TOKEN=synthetic-profile-token\n"
            "BOTHLALE_ORG_ID=synthetic-profile-org\n", encoding="utf-8",
        )
        for enabled in (False, True):
            with self.subTest(generate_voice=enabled):
                data = self.directory / ("speech" if enabled else "text")

                def prepare(ffmpeg, input_file, destination, directory):
                    self.assertEqual(input_file, self.audio)
                    destination.write_bytes(b"ID3synthetic-input")

                with patch.dict(demo.os.environ, {}, clear=True), \
                        patch.object(demo.shutil, "which", side_effect=(
                            lambda name: name if name == "ffmpeg" or enabled else None
                        )) as which, \
                        patch.object(demo, "VoiceClient", autospec=True) as factory, \
                        patch.object(demo, "prepare_input_mp3", side_effect=prepare), \
                        patch.object(demo, "play_mp3") as play, \
                        patch("sys.stdout", new_callable=io.StringIO) as output:
                    client = factory.return_value
                    client.log = self.log
                    client.transcribe.return_value = "Hello."
                    client.speech_segments = [demo.SpeechText("Hello.", "en-ZA")]
                    client.detected_languages = ["en-ZA"]
                    client.translate.return_value = "Sawubona."
                    client.synthesize.return_value = "https://audio.example.test/reply.mp3"
                    client.download_audio.side_effect = lambda url, reply: reply.write_bytes(
                        b"ID3synthetic-reply"
                    )
                    self.assertEqual(demo.main([
                        "--target", "zu-ZA", "--input-file", str(self.audio),
                        "--env-file", str(profile), "--output-dir", str(data),
                        *(["--generate-voice"] if enabled else []),
                    ]), 0)
                self.assertEqual(factory.call_args.args[:2],
                                 ("synthetic-profile-token", "synthetic-profile-org"))
                client.transcribe.assert_called_once()
                client.translate.assert_called_once_with("Hello.", "en-ZA", "zu-ZA")
                client.close.assert_called_once()
                self.assertIn("Translation (zu-ZA): Sawubona.", output.getvalue())
                self.assertIn("PASS:", output.getvalue())
                expected_files = {"auto1.mp3", "log1.txt"}
                if enabled:
                    expected_files.add("zu-ZA1.mp3")
                    client.synthesize.assert_called_once_with("Sawubona.", "zu-ZA")
                    client.download_audio.assert_called_once_with(
                        "https://audio.example.test/reply.mp3", data / "zu-ZA1.mp3"
                    )
                    play.assert_called_once()
                else:
                    client.synthesize.assert_not_called()
                    client.download_audio.assert_not_called()
                    play.assert_not_called()
                    self.assertNotIn("ffplay", [call.args[0] for call in which.call_args_list])
                    self.assertNotIn("Generated speech:", output.getvalue())
                    self.assertNotIn("playback completed", output.getvalue())
                self.assertEqual({path.name for path in data.iterdir()}, expected_files)

    def test_saved_runs_use_global_sequence_and_never_overwrite_existing_files(self):
        data = self.directory / "data"
        first = demo.reserve_run_files(data, "en-ZA", "zu-ZA")
        self.assertEqual([path.name for path in first], ["en-ZA1.mp3", "zu-ZA1.mp3", "log1.txt"])
        first[0].write_bytes(b"synthetic-input")
        first[1].write_bytes(b"synthetic-output")
        second = demo.reserve_run_files(data, "af-ZA", "xh-ZA")
        self.assertEqual([path.name for path in second], ["af-ZA2.mp3", "xh-ZA2.mp3", "log2.txt"])
        # A retained recording still consumes its number if someone removes its log.
        (data / "en-ZA8.mp3").write_bytes(b"older-input")
        third = demo.reserve_run_files(data, "en-ZA", "zu-ZA")
        self.assertEqual(third[2].name, "log9.txt")
        self.assertEqual(first[0].read_bytes(), b"synthetic-input")
        self.assertEqual(first[1].read_bytes(), b"synthetic-output")

    def test_same_language_recording_and_response_have_distinct_names(self):
        recording, reply, log = demo.reserve_run_files(
            self.directory / "data", "en-ZA", "en-ZA"
        )
        self.assertEqual(recording.name, "en-ZA1.mp3")
        self.assertEqual(reply.name, "en-ZA1-response.mp3")
        self.assertEqual(log.name, "log1.txt")

    def test_concurrent_runs_reserve_distinct_sequential_numbers(self):
        data = self.directory / "data"
        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(
                lambda _: demo.reserve_run_files(data, "en-ZA", "zu-ZA"), range(12)
            ))
        self.assertEqual({paths[2].name for paths in results},
                         {f"log{number}.txt" for number in range(1, 13)})

    def test_console_tee_captures_the_real_input_prompt_and_preserves_console_output(self):
        with patch("sys.stdin", io.StringIO("\n")), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            with (self.directory / "console.txt").open("w", encoding="utf-8") as log:
                with demo.redirect_stdout(demo.ConsoleTee(output, log)):
                    self.assertEqual(input("press enter to start voice translation.."), "")
                    print("Recording has started. Speak now.")
        self.assertEqual((self.directory / "console.txt").read_text(encoding="utf-8"),
                         output.getvalue())
        self.assertIn("press enter to start voice translation..", output.getvalue())

    def test_console_only_timings_do_not_create_a_file(self):
        before = set(self.directory.iterdir())
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            log = demo.TimingLog(None)
            with log.measure("asr", method="POST", endpoint="/asr") as event:
                event["http_status"] = 200
        self.assertIn("asr:", output.getvalue())
        self.assertEqual(set(self.directory.iterdir()), before)

    def test_cli_saves_only_paired_audio_and_complete_console_log(self):
        self.run_file_scenario(nolog=False)

    def test_cli_nolog_cleans_temporary_files_without_creating_data(self):
        self.run_file_scenario(nolog=True)

    def test_cli_preserves_failure_console_log_and_cleans_work_files(self):
        self.run_file_scenario(nolog=False, failure=demo.VoiceTestError("HTTP 401"))

    def test_cli_nolog_cleans_files_on_failure_and_cancellation(self):
        for failure in (demo.VoiceTestError("HTTP 401"), KeyboardInterrupt()):
            with self.subTest(error=type(failure).__name__):
                self.run_file_scenario(nolog=True, failure=failure)

    def run_file_scenario(self, *, nolog, failure=None):
        data = self.directory / ("nosave" if nolog else "data")
        workspaces = []
        paths = []

        def workflow(client, directory, *args, recording, reply, input_file=None):
            self.assertIsNone(input_file)
            workspaces.append(directory)
            paths.extend((recording, reply))
            self.assertTrue(directory.is_dir())
            recording.write_bytes(b"ID3synthetic-recording")
            reply.write_bytes(b"ID3synthetic-response")
            (directory / "ffmpeg-progress.txt").write_text("progress=end\n")
            (directory / "ffmpeg-recording.log").write_text("Synthetic diagnostic\n")
            print("press enter to start voice translation..", end="")
            print("Recording has started. Speak now.")
            print("Transcription (en-ZA): Synthetic English greeting")
            print("Translation (zu-ZA): Sawubona")
            client.log.write("asr", 125.0, http_status=200, outcome="ok")
            print("Synthetic stderr message", file=demo.sys.stderr)
            if failure is not None:
                raise failure

        with patch.dict(demo.os.environ, {
            "BOTHLALE_API_TOKEN": "synthetic-bearer", "BOTHLALE_ORG_ID": "synthetic-org",
        }, clear=True), patch.object(demo, "load_dotenv"), \
                patch.object(demo.sys, "platform", "win32"), \
                patch.object(demo.shutil, "which", side_effect=lambda name: name), \
                patch.object(demo, "run_voice_test", side_effect=workflow), \
                patch.object(demo, "HTTPSConnection"), \
                patch("sys.stdout", new_callable=io.StringIO) as output, \
                patch("sys.stderr", new_callable=io.StringIO) as errors:
            status = demo.main([
                "--source", "en-ZA", "--target", "zu-ZA", "--input-device", "Synthetic microphone",
                "--output-dir", str(data), "--generate-voice",
                *(["--nolog"] if nolog else []),
            ])
        self.assertEqual(status, 130 if isinstance(failure, KeyboardInterrupt) else (1 if failure else 0))
        self.assertTrue(workspaces)
        self.assertTrue(all(not directory.exists() for directory in workspaces))
        self.assertIn("Synthetic English greeting", output.getvalue())
        if nolog:
            self.assertFalse(data.exists())
            self.assertTrue(all(not path.exists() for path in paths))
        else:
            self.assertEqual(
                {path.name for path in data.iterdir()},
                {"en-ZA1.mp3", "zu-ZA1.mp3", "log1.txt"},
            )
            self.assertEqual((data / "en-ZA1.mp3").read_bytes(), b"ID3synthetic-recording")
            self.assertEqual((data / "zu-ZA1.mp3").read_bytes(), b"ID3synthetic-response")
            console = (data / "log1.txt").read_text(encoding="utf-8")
            for text in ("press enter to start voice translation..",
                         "Recording has started. Speak now.", "Synthetic English greeting",
                         "Sawubona", "asr: 125.0 ms", "Synthetic stderr message"):
                self.assertIn(text, console)
            self.assertIn("Voice test failed" if failure else "PASS:", console)
            self.assertNotIn("synthetic-bearer", console)
            if failure:
                self.assertIn("HTTP 401", errors.getvalue())
                self.assertIn("Synthetic diagnostic", console)

    def test_cli_rejects_legacy_credentials_instead_of_using_them_as_bearer(self):
        for settings in (
            {"BOTHLALE_API_KEY": "old-key", "BOTHLALE_ORGID": "old-org"},
            {"BOTHLALE_API_TOKEN": "new-token", "BOTHLALE_ORGID": "old-org"},
            {"BOTHLALE_API_KEY": "old-key", "BOTHLALE_ORG_ID": "new-org"},
        ):
            with self.subTest(settings=list(settings)), \
                    patch.dict(demo.os.environ, settings, clear=True), \
                    patch.object(demo.sys, "platform", "win32"), \
                    patch.object(demo, "load_dotenv"), \
                    patch.object(demo, "VoiceClient") as client, \
                    patch("sys.stderr", new_callable=io.StringIO) as errors:
                self.assertEqual(demo.main([
                    "--target", "zu-ZA", "--input-device", "Synthetic microphone",
                ]), 1)
                self.assertIn("BOTHLALE_API_TOKEN", errors.getvalue())
                self.assertIn("BOTHLALE_ORG_ID", errors.getvalue())
                client.assert_not_called()

    def test_file_input_skips_prompt_and_microphone_and_submits_prepared_mp3(self):
        source = self.directory / "English greeting.wav"
        source.write_bytes(b"synthetic-original-wave")
        prepared = self.directory / "en-ZA1.mp3"
        reply = self.directory / "zu-ZA1.mp3"
        client, connection = self.client([
            {"text": "Hello"}, {"translation": "Sawubona"},
            {"speech_url": "https://audio.example.test/reply.mp3"},
        ])

        def prepare(ffmpeg, input_file, destination, directory):
            self.assertEqual((ffmpeg, input_file, destination, directory),
                             ("ffmpeg", source, prepared, self.directory))
            connection.connect.assert_not_called()
            destination.write_bytes(b"ID3prepared-input")

        with patch.object(demo, "prepare_input_mp3", side_effect=prepare, create=True), \
                patch.object(demo, "input", create=True) as prompt, \
                patch.object(demo, "record_mp3") as record, \
                patch.object(client, "download_audio") as download, \
                patch.object(demo, "play_mp3") as play:
            demo.run_voice_test(
                client, self.directory, "en-ZA", "zu-ZA", None, "ffmpeg", "ffplay", "lm",
                recording=prepared, reply=reply, input_file=source,
            )
        prompt.assert_not_called()
        record.assert_not_called()
        download.assert_called_once_with("https://audio.example.test/reply.mp3", reply)
        play.assert_called_once_with("ffplay", reply, self.directory)
        self.assertIn(b"ID3prepared-input", connection.request.call_args_list[0].kwargs["body"])
        self.assertEqual(source.read_bytes(), b"synthetic-original-wave")
        operations = [event["operation"] for event in self.events()]
        self.assertIn("input_prepare", operations)
        self.assertIn("response_ready", operations)
        self.assertNotIn("recording", operations)

    def test_prepare_input_normalizes_to_mp3_without_modifying_or_truncating_source(self):
        source = self.directory / "English greeting.wav"
        source.write_bytes(b"synthetic-original-wave")
        destination = self.directory / "en-ZA1.mp3"

        def convert(command, **kwargs):
            self.assertIn("-nostdin", command)
            self.assertEqual(command[command.index("-i") + 1], str(source))
            self.assertEqual(command[command.index("-map") + 1], "0:a:0")
            for option, value in (("-ac", "1"), ("-ar", "16000"),
                                  ("-c:a", "libmp3lame"), ("-b:a", "64k")):
                self.assertEqual(command[command.index(option) + 1], value)
            self.assertEqual(command[-1], str(destination))
            self.assertNotIn("-t", command)
            self.assertIsNotNone(kwargs.get("timeout"))
            destination.write_bytes(b"ID3prepared-input")
            return MagicMock(returncode=0)

        with patch.object(demo.subprocess, "run", side_effect=convert):
            demo.prepare_input_mp3("ffmpeg", source, destination, self.directory)
        self.assertEqual(source.read_bytes(), b"synthetic-original-wave")
        self.assertEqual(destination.read_bytes(), b"ID3prepared-input")

    def test_invalid_conversion_fails_before_network_and_does_not_overwrite_source(self):
        source = self.directory / "bad.wav"
        source.write_bytes(b"not-audio")
        for error in (demo.VoiceTestError("FFmpeg input conversion failed"),
                      demo.subprocess.TimeoutExpired("ffmpeg", 600)):
            with self.subTest(error=type(error).__name__):
                client, connection = self.client([])
                with patch.object(
                    demo, "prepare_input_mp3", side_effect=error, create=True
                ), self.assertRaises((demo.VoiceTestError, demo.subprocess.TimeoutExpired)):
                    demo.run_voice_test(
                        client, self.directory, "en-ZA", "zu-ZA", None,
                        "ffmpeg", "ffplay", "lm", recording=self.audio,
                        reply=self.directory / "reply.mp3", input_file=source,
                    )
                connection.connect.assert_not_called()
                connection.request.assert_not_called()
        self.assertEqual(source.read_bytes(), b"not-audio")

    def test_prepare_input_rejects_failed_empty_oversized_and_timed_out_conversion(self):
        source = self.directory / "input.wav"
        source.write_bytes(b"synthetic-input")
        destination = self.directory / "prepared.mp3"
        for code, size in ((1, 0), (0, 0), (0, demo.MAX_ASR_BYTES + 1)):
            def convert(*args, **kwargs):
                with destination.open("wb") as stream:
                    stream.truncate(size)
                return MagicMock(returncode=code)

            with self.subTest(code=code, size=size), \
                    patch.object(demo.subprocess, "run", side_effect=convert), \
                    self.assertRaises(demo.VoiceTestError):
                demo.prepare_input_mp3("ffmpeg", source, destination, self.directory)
        with patch.object(demo.subprocess, "run", side_effect=demo.subprocess.TimeoutExpired(
            "ffmpeg", 600
        )), self.assertRaisesRegex(demo.VoiceTestError, "timed out"):
            demo.prepare_input_mp3("ffmpeg", source, destination, self.directory)
        with patch.object(demo.subprocess, "run") as convert, \
                self.assertRaises(demo.VoiceTestError):
            demo.prepare_input_mp3("ffmpeg", source, source, self.directory)
        convert.assert_not_called()
        self.assertEqual(source.read_bytes(), b"synthetic-input")

    def test_cli_rejects_conflicting_inputs_and_invalid_local_files(self):
        for options in (
            ["--input-file", str(self.audio), "--input-device", "Synthetic microphone"],
            ["--input-file", str(self.audio), "--list-devices"],
        ):
            with self.subTest(options=options), patch("sys.stderr", new_callable=io.StringIO), \
                    self.assertRaises(SystemExit) as caught:
                demo.main(["--target", "zu-ZA", *options])
            self.assertEqual(caught.exception.code, 2)
        empty = self.directory / "empty.mp3"
        empty.touch()
        for source in (self.directory / "missing.mp3", self.directory, empty):
            with self.subTest(source=source.name), \
                    patch.object(demo, "load_dotenv"), \
                    patch.dict(demo.os.environ, {
                        "BOTHLALE_API_TOKEN": "synthetic-token", "BOTHLALE_ORG_ID": "synthetic-org",
                    }), patch.object(demo, "VoiceClient") as client, \
                    patch("sys.stderr", new_callable=io.StringIO) as errors:
                self.assertEqual(demo.main([
                    "--target", "zu-ZA", "--input-file", str(source),
                    "--output-dir", str(self.directory / "data"),
                ]), 1)
            client.assert_not_called()
            self.assertIn("input", errors.getvalue().lower())
            self.assertFalse((self.directory / "data").exists())

    def test_file_cli_preserves_source_and_saved_nolog_behavior_even_on_failure(self):
        source = self.directory / "existing recording.wav"
        source.write_bytes(b"synthetic-original-wave")
        for nolog, failure in (
            (False, None), (True, None), (True, demo.VoiceTestError("ASR unavailable")),
            (True, KeyboardInterrupt()),
        ):
            with self.subTest(nolog=nolog, failure=type(failure).__name__):
                workspaces = []
                data = self.directory / f"data-{nolog}-{type(failure).__name__}"

                def prepare(ffmpeg, input_file, destination, directory):
                    workspaces.append(directory)
                    self.assertEqual(input_file, source)
                    destination.write_bytes(b"ID3prepared-input")

                def client_factory(*args):
                    client = MagicMock()
                    client.log = args[2]
                    client.transcribe.return_value = "Hello"
                    client.speech_segments = [demo.SpeechText("Hello", "en-ZA")]
                    client.translate.return_value = "Sawubona"
                    client.synthesize.return_value = "https://audio.example.test/reply.mp3"
                    client.download_audio.side_effect = lambda url, reply: reply.write_bytes(
                        b"ID3synthetic-reply"
                    )
                    if failure:
                        client.transcribe.side_effect = failure
                    return client

                with patch.dict(demo.os.environ, {
                    "BOTHLALE_API_TOKEN": "synthetic-token", "BOTHLALE_ORG_ID": "synthetic-org",
                }), patch.object(demo, "load_dotenv"), \
                        patch.object(demo.sys, "platform", "linux"), \
                        patch.object(demo.shutil, "which", side_effect=lambda name: name), \
                        patch.object(demo, "prepare_input_mp3", side_effect=prepare, create=True), \
                        patch.object(demo, "VoiceClient", side_effect=client_factory), \
                        patch.object(demo, "input", create=True) as prompt, \
                        patch.object(demo, "record_mp3") as record, \
                        patch.object(demo, "play_mp3") as play, \
                        patch("sys.stdout", new_callable=io.StringIO), \
                        patch("sys.stderr", new_callable=io.StringIO):
                    status = demo.main([
                        "--source", "en-ZA", "--target", "zu-ZA",
                        "--input-file", str(source), "--output-dir", str(data),
                        "--generate-voice",
                        *(["--nolog"] if nolog else []),
                    ])
                self.assertEqual(status, 130 if isinstance(failure, KeyboardInterrupt)
                                 else (1 if failure else 0))
                prompt.assert_not_called()
                record.assert_not_called()
                self.assertEqual(play.call_count, 0 if failure else 1)
                self.assertTrue(workspaces)
                self.assertTrue(all(not path.exists() for path in workspaces))
                self.assertEqual(source.read_bytes(), b"synthetic-original-wave")
                if nolog:
                    self.assertFalse(data.exists())
                else:
                    self.assertEqual({path.name for path in data.iterdir()},
                                     {"en-ZA1.mp3", "zu-ZA1.mp3", "log1.txt"})
                    self.assertEqual((data / "en-ZA1.mp3").read_bytes(), b"ID3prepared-input")
                    console = (data / "log1.txt").read_text(encoding="utf-8")
                    self.assertIn("Hello", console)
                    self.assertIn("input_prepare:", console)
                    self.assertNotIn("press enter", console)


if __name__ == "__main__":
    unittest.main()
