"""Offline async-ASR contracts: no provider, microphone or private configuration."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch
from urllib.parse import parse_qs, urlsplit

from scripts import test_botlhale_voice as voice
from scripts import test_botlhale_voice_async as demo


class AsyncVoiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "input.mp3"
        self.audio.write_bytes(b"ID3synthetic-input")
        self.log = voice.TimingLog(self.root / "timings.jsonl")
        sleep = patch.object(demo.time, "sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    @staticmethod
    def response(data, status=200):
        response = MagicMock()
        response.status = status
        response.read.return_value = json.dumps(data).encode("utf-8")
        return response

    @staticmethod
    def upload():
        return {
            "url": "https://storage.example.test/upload?signature=PRIVATE_SIGNATURE",
            "fields": {"key": "private-prefix/clip +1.mp3", "policy": "PRIVATE_POLICY"},
        }

    @staticmethod
    def result():
        return {"timestamps": [
            {"start": 2, "end": 4, "speaker": "speaker_1", "transcription": "Good morning."},
            {"start": 0, "end": 2, "speaker": "speaker_0", "transcription": "Hello."},
        ]}

    def client(self, responses, *, diarization=True, storage_status=204, max_wait: float = 30):
        api = MagicMock()
        api.getresponse.side_effect = [self.response(value) for value in responses]
        storage = MagicMock()
        storage.getresponse.return_value = self.response({}, storage_status)
        factory = patch.object(voice, "HTTPSConnection", side_effect=[api, storage])
        factory.start()
        self.addCleanup(factory.stop)
        client = demo.AsyncVoiceClient(
            "synthetic-token", "synthetic-org", self.log, 10,
            diarization=diarization, poll_interval=0.1, max_wait=max_wait,
        )
        self.addCleanup(client.close)
        return client, api, storage

    def events(self):
        return [json.loads(line) for line in (self.root / "timings.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()]

    def test_first_poll_waits_ten_seconds_after_upload_within_deadline(self):
        for budget, expected_delay in ((30, 10), (5, 2)):
            with self.subTest(budget=budget):
                client, api, storage = self.client([
                    self.upload(), {"status": "complete"}, self.result(),
                ], max_wait=budget)
                client.timeout = 2
                now = [0.0]
                polls = []
                def uploaded():
                    now[0] = 3.0
                    return self.response({}, 204)
                def requested(method, path, **kwargs):
                    if path.startswith("/asr/async/status?"):
                        polls.append(now[0])
                def advance(seconds):
                    now[0] += seconds
                storage.getresponse.side_effect = uploaded
                api.request.side_effect = requested
                with patch.object(demo.time, "monotonic", side_effect=lambda: now[0]), \
                        patch.object(demo.time, "sleep", side_effect=advance) as sleep:
                    if budget == 5:
                        with self.assertRaisesRegex(voice.VoiceTestError, "timed out"):
                            client.transcribe(self.audio, "en-ZA")
                    else:
                        self.assertEqual(client.transcribe(self.audio, "en-ZA"), "Hello. Good morning.")
                sleep.assert_called_once_with(expected_delay)
                self.assertEqual(polls, [13.0] if budget == 30 else [])
                self.assertEqual(client.connection.timeout, 2)

    def test_cli_default_deadline_allows_a_job_after_ten_minutes(self):
        with patch.object(voice, "main", return_value=0) as run:
            demo.main([])
        options = run.call_args.kwargs
        args = options["parser"].parse_args([])
        args.timeout = 2
        api, storage = MagicMock(), MagicMock()
        api.getresponse.side_effect = [
            self.response(self.upload()), self.response({"status": "running"}),
            self.response({"status": "complete"}), self.response(self.result()),
        ]
        storage.getresponse.return_value = self.response({}, 204)
        now = [0.0]
        def advance(seconds):
            now[0] = now[0] + seconds if now[0] == 0 else 700.0
        with patch.object(voice, "HTTPSConnection", side_effect=[api, storage]), \
                patch.object(demo.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(demo.time, "sleep", side_effect=advance) as sleep:
            client = options["client_factory"]("synthetic-token", "synthetic-org", self.log, args)
            self.addCleanup(client.close)
            self.assertEqual(client.transcribe(self.audio, "en-ZA"), "Hello. Good morning.")
        self.assertEqual(client._deadline, 900)
        self.assertEqual(now[0], 700)
        self.assertEqual(sleep.call_args_list, [call(10), call(2)])
        self.assertEqual(client.connection.timeout, 2)

    def test_default_diarization_upload_poll_and_speaker_segments_match_contract(self):
        client, api, storage = self.client([
            self.upload(), {"status": "running"}, {"status": "complete"}, self.result(),
        ])
        with patch.object(demo.time, "sleep") as sleep, \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            text = client.transcribe(self.audio, "en-ZA", "lm")
        self.assertEqual(text, "Hello. Good morning.")
        request = api.request.call_args_list[0]
        self.assertEqual(request.args, ("POST", "/asr/async/upload"))
        self.assertEqual(json.loads(request.kwargs["body"]), {
            "org_id": "synthetic-org", "language_code": "en-ZA",
            "sample_rate": 16000, "diarization": True,
        })
        for request in api.request.call_args_list:
            self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer synthetic-token")
        self.assertEqual(len(api.request.call_args_list), 4)
        for request in api.request.call_args_list[1:]:
            self.assertEqual(request.args[0], "GET")
            query = parse_qs(urlsplit(request.args[1]).query)
            self.assertEqual(query, {"org_id": ["synthetic-org"], "filename": ["clip +1.mp3"]})
        self.assertEqual(urlsplit(api.request.call_args_list[-1].args[1]).path, "/asr/async/data")
        upload = storage.request.call_args
        self.assertEqual(upload.args, ("POST", "/upload?signature=PRIVATE_SIGNATURE"))
        self.assertNotIn("Authorization", upload.kwargs["headers"])
        body = upload.kwargs["body"]
        self.assertIn(b'name="key"\r\n\r\nprivate-prefix/clip +1.mp3', body)
        self.assertIn(b'name="policy"\r\n\r\nPRIVATE_POLICY', body)
        self.assertIn(b'name="file"; filename="recording.mp3"', body)
        self.assertIn(b"ID3synthetic-input", body)
        self.assertLess(body.index(b'name="policy"'), body.index(b'name="file"'))
        storage.close.assert_called_once()
        self.assertEqual(sleep.call_args_list, [call(10), call(client.poll_interval)])
        self.assertIn("speaker_0", output.getvalue())
        self.assertIn("speaker_1", output.getvalue())
        self.assertLess(output.getvalue().index("speaker_0"), output.getvalue().index("speaker_1"))
        self.assertEqual(client.segments[0].text, "Hello.")
        operations = [event["operation"] for event in self.events()]
        for name in ("asr_upload_request", "asr_upload", "asr_poll", "asr_result", "asr"):
            self.assertIn(name, operations)
        timing = (self.root / "timings.jsonl").read_text()
        for secret in ("synthetic-token", "synthetic-org", "PRIVATE_SIGNATURE",
                       "PRIVATE_POLICY", "private-prefix", "clip +1.mp3", "Hello."):
            self.assertNotIn(secret, timing)

    def test_disabling_diarization_sends_false_and_accepts_unlabelled_segments(self):
        result = {"timestamps": [
            {"start": 0, "end": 1, "transcription": "Hello."},
        ]}
        client, api, _ = self.client([
            self.upload(), {"status": "completed"}, result,
        ], diarization=False, storage_status=201)
        self.assertEqual(client.transcribe(self.audio, "en-ZA", "lm"), "Hello.")
        self.assertIs(json.loads(api.request.call_args_list[0].kwargs["body"])["diarization"], False)
        self.assertIsNone(client.segments[0].speaker)

    def test_detection_default_omits_hint_and_keeps_timestamp_language_order(self):
        client, api, _ = self.client([
            self.upload(), {"status": "complete"}, {"timestamps": [
                {"start": 2, "end": 3, "speaker": "speaker_1",
                 "language": "en-ZA", "transcription": "Hello."},
                {"start": 0, "end": 1, "speaker": "speaker_0",
                 "language": "af-ZA", "transcription": "Hallo."},
            ]},
        ])
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(client.transcribe(self.audio), "Hallo. Hello.")
        self.assertNotIn("language_code", json.loads(api.request.call_args_list[0].kwargs["body"]))
        self.assertEqual(client.detected_languages, ["af-ZA", "en-ZA"])
        self.assertEqual([part.language for part in client.speech_segments], ["af-ZA", "en-ZA"])
        self.assertEqual([segment.language for segment in client.segments], ["af-ZA", "en-ZA"])
        self.assertIn("Detected speech languages: af-ZA, en-ZA", output.getvalue())

    def test_auto_detection_rejects_missing_segment_languages(self):
        client, _, _ = self.client([self.upload(), {"status": "complete"}, self.result()])
        with self.assertRaisesRegex(voice.VoiceTestError, "language"):
            client.transcribe(self.audio)

    def test_detection_reads_language_code_and_retains_legacy_language_support(self):
        client, api, _ = self.client([
            self.upload(), {"status": "complete"}, {"timestamps": [
                {"start": 2, "end": 3, "speaker": "speaker_1", "language_code": "en-ZA",
                 "language": "af-ZA", "transcription": "Hello."},
                {"start": 0, "end": 1, "speaker": "speaker_0", "language_code": "af-ZA",
                 "transcription": "Hallo."},
                {"start": 4, "end": 5, "speaker": "speaker_0", "language": "zu-ZA",
                 "transcription": "Sawubona."},
            ]},
        ])
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(client.transcribe(self.audio), "Hallo. Hello. Sawubona.")
        self.assertNotIn("language_code", json.loads(api.request.call_args_list[0].kwargs["body"]))
        self.assertEqual(client.detected_languages, ["af-ZA", "en-ZA", "zu-ZA"])
        self.assertEqual([segment.language for segment in client.segments], ["af-ZA", "en-ZA", "zu-ZA"])
        self.assertEqual([(part.text, part.language) for part in client.speech_segments],
                         [("Hallo.", "af-ZA"), ("Hello.", "en-ZA"), ("Sawubona.", "zu-ZA")])
        self.assertIn("Detected speech languages: af-ZA, en-ZA, zu-ZA", output.getvalue())

    def test_invalid_language_code_is_not_hidden_by_legacy_language(self):
        client, _, _ = self.client([
            self.upload(), {"status": "complete"}, {"timestamps": [
                {"start": 0, "end": 1, "speaker": "speaker_0",
                 "language_code": "PRIVATE_UNSUPPORTED_LANGUAGE", "language": "af-ZA",
                 "transcription": "Hallo."},
            ]},
        ])
        with self.assertRaisesRegex(voice.VoiceTestError, "unsupported language metadata") as caught:
            client.transcribe(self.audio)
        self.assertNotIn("PRIVATE", str(caught.exception))
        self.assertNotIn("PRIVATE", (self.root / "timings.jsonl").read_text())

    def test_failed_or_invalid_status_is_explicit_and_never_fetches_results(self):
        for state in ("failed", "error", "cancelled", "canceled", None, "", " \t\n", True, 17, [], {}):
            with self.subTest(state=state):
                client, api, _ = self.client([self.upload(), {"status": state}])
                with self.assertRaises(voice.VoiceTestError):
                    client.transcribe(self.audio, "en-ZA", "lm")
                self.assertEqual(len(api.request.call_args_list), 2)
        self.assertTrue(all(
            event["outcome"] == "failed"
            for event in self.events() if event["operation"] == "asr"
        ))

    def test_unrecognized_nonempty_status_warns_and_polls_until_complete(self):
        """Unknown nonempty states now wait by explicit user-approved policy."""
        client, api, storage = self.client([
            self.upload(), {"status": "accepted"},
            {"status": "PRIVATE_STATUS_DETAIL", "private": "PRIVATE_PROVIDER_BODY"},
            {"status": "complete"}, self.result(),
        ])
        with patch.object(demo.time, "sleep") as sleep, \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(client.transcribe(self.audio, "en-ZA", "lm"), "Hello. Good morning.")
        self.assertEqual(sleep.call_count, 3)
        sleep.assert_called_with(client.poll_interval)
        self.assertEqual(output.getvalue().count("unrecognized job status"), 2)
        self.assertIn("continuing to poll", output.getvalue())
        requests = api.request.call_args_list
        self.assertEqual(len(requests), 5)
        self.assertTrue(all(request.args == requests[1].args for request in requests[1:4]))
        self.assertEqual(urlsplit(requests[-1].args[1]).path, "/asr/async/data")
        storage.request.assert_called_once()
        self.assertEqual(self.events()[-1]["outcome"], "ok")
        self.assertNotIn("PRIVATE", output.getvalue())
        self.assertNotIn("PRIVATE", (self.root / "timings.jsonl").read_text())

    def test_unrecognized_status_does_not_extend_deadline_or_fetch_results(self):
        client, api, storage = self.client([
            self.upload(), {"status": "accepted"}, {"status": "accepted"},
        ], max_wait=10.15)
        now = [0.0]
        def advance(seconds):
            now[0] += seconds
        with patch.object(demo.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(demo.time, "sleep", side_effect=advance) as sleep, \
                patch("sys.stdout", new_callable=io.StringIO):
            with self.assertRaisesRegex(voice.VoiceTestError, "timed out"):
                client.transcribe(self.audio, "en-ZA", "lm")
        self.assertEqual(now[0], client.max_wait)
        self.assertEqual(sleep.call_count, 3)
        self.assertLess(sleep.call_args.args[0], client.poll_interval)
        self.assertEqual(len(api.request.call_args_list), 3)
        storage.request.assert_called_once()
        self.assertEqual(client.connection.timeout, client.timeout)
        self.assertEqual(self.events()[-1]["outcome"], "failed")

    def test_polling_timeout_is_bounded_and_no_extra_status_call_occurs(self):
        client, api, _ = self.client([self.upload(), {"status": "running"}], max_wait=11)
        now = [0.0]
        def advance(seconds):
            now[0] = now[0] + seconds if now[0] == 0 else 12.0
        with patch.object(demo.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(demo.time, "sleep", side_effect=advance):
            with self.assertRaisesRegex(voice.VoiceTestError, "timed out"):
                client.transcribe(self.audio, "en-ZA", "lm")
        self.assertEqual(len(api.request.call_args_list), 2)

    def test_status_404_retries_same_job_without_reuploading_until_complete(self):
        client, api, storage = self.client([])
        api.getresponse.side_effect = [
            self.response(self.upload()),
            self.response({"private": "PRIVATE_PROVIDER_BODY"}, 404),
            self.response({"private": "PRIVATE_PROVIDER_BODY"}, 404),
            self.response({"status": "running"}),
            self.response({"status": "complete"}),
            self.response(self.result()),
        ]
        with patch.object(demo.time, "sleep") as sleep, \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(client.transcribe(self.audio, "en-ZA", "lm"), "Hello. Good morning.")
        self.assertEqual(sleep.call_count, 4)
        sleep.assert_called_with(client.poll_interval)
        requests = api.request.call_args_list
        self.assertEqual(len(requests), 6)
        self.assertEqual(requests[0].args, ("POST", "/asr/async/upload"))
        polls = requests[1:-1]
        self.assertTrue(all(request.args == polls[0].args for request in polls))
        self.assertEqual(urlsplit(polls[0].args[1]).path, "/asr/async/status")
        self.assertEqual(parse_qs(urlsplit(polls[0].args[1]).query), {
            "org_id": ["synthetic-org"], "filename": ["clip +1.mp3"],
        })
        self.assertEqual(urlsplit(requests[-1].args[1]).path, "/asr/async/data")
        storage.request.assert_called_once()
        self.assertIn("404", output.getvalue())
        events = self.events()
        self.assertEqual(
            [event["http_status"] for event in events if event["operation"] == "asr_poll"],
            [404, 404, 200, 200],
        )
        self.assertEqual(events[-1]["outcome"], "ok")
        for secret in ("PRIVATE_PROVIDER_BODY", "synthetic-token", "synthetic-org",
                       "PRIVATE_SIGNATURE", "PRIVATE_POLICY", "private-prefix", "clip +1.mp3"):
            self.assertNotIn(secret, output.getvalue())
            self.assertNotIn(secret, (self.root / "timings.jsonl").read_text())

    def test_repeated_status_404_expires_with_original_deadline(self):
        client, api, storage = self.client([], max_wait=10.2)
        api.getresponse.side_effect = [
            self.response(self.upload()), self.response({}, 404), self.response({}, 404),
        ]
        now = [0.0]
        def advance(seconds):
            now[0] += seconds
        with patch.object(demo.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(demo.time, "sleep", side_effect=advance) as sleep:
            with self.assertRaisesRegex(voice.VoiceTestError, "timed out"):
                client.transcribe(self.audio, "en-ZA", "lm")
        self.assertEqual(now[0], client.max_wait)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(len(api.request.call_args_list), 3)
        storage.request.assert_called_once()
        self.assertEqual(client.connection.timeout, client.timeout)
        self.assertEqual(self.events()[-1]["outcome"], "failed")

    def test_only_status_404_is_retried_not_other_http_errors_or_endpoints(self):
        for endpoint, status in (
            ("upload", 404), ("data", 404),
            ("status", 401), ("status", 403), ("status", 429), ("status", 500),
        ):
            with self.subTest(endpoint=endpoint, status=status):
                client, api, _ = self.client([])
                responses = []
                if endpoint != "upload":
                    responses.append(self.response(self.upload()))
                if endpoint == "data":
                    responses.append(self.response({"status": "complete"}))
                responses.append(self.response({"private": "PRIVATE_PROVIDER_BODY"}, status))
                api.getresponse.side_effect = responses
                with patch.object(demo.time, "sleep") as sleep:
                    with self.assertRaisesRegex(voice.VoiceTestError, f"HTTP {status}") as caught:
                        client.transcribe(self.audio, "en-ZA", "lm")
                self.assertEqual(sleep.call_args_list, [] if endpoint == "upload" else [call(10)])
                self.assertEqual(len(api.request.call_args_list), len(responses))
                self.assertNotIn("PRIVATE", str(caught.exception))

    def test_async_deadline_does_not_shorten_later_translation_and_tts_timeouts(self):
        client, _, _ = self.client([
            self.upload(), {"status": "complete"}, self.result(),
        ], max_wait=1)
        with patch.object(demo.time, "monotonic", return_value=0):
            client.transcribe(self.audio, "en-ZA", "lm")
        self.assertEqual(client.connection.timeout, client.timeout)

    def test_presigned_upload_rejects_bad_fields_urls_and_redirects_without_leaks(self):
        for upload in (
            {}, {"url": "http://storage.example.test/", "fields": {"key": "a.mp3"}},
            {"url": "https://storage.example.test/", "fields": {}},
            {"url": "https://storage.example.test/", "fields": {"key": 123}},
            {"url": "https://storage.example.test/", "fields": {"key": "a.mp3", 'bad"\r\n': "x"}},
            {"url": "https://user:password@storage.example.test/", "fields": {"key": "a.mp3"}},
        ):
            with self.subTest(upload=upload):
                client, _, storage = self.client([upload])
                with self.assertRaises(voice.VoiceTestError):
                    client.transcribe(self.audio, "en-ZA", "lm")
                storage.request.assert_not_called()
        client, _, storage = self.client([self.upload()], storage_status=302)
        with self.assertRaisesRegex(voice.VoiceTestError, "HTTP 302") as caught:
            client.transcribe(self.audio, "en-ZA", "lm")
        self.assertNotIn("PRIVATE", str(caught.exception))
        storage.close.assert_called_once()

    def test_missing_diarization_or_invalid_segments_never_report_success(self):
        cases = [
            {}, {"timestamps": []}, {"timestamps": ["bad"]},
            {"timestamps": [{"start": 0, "end": 1, "transcription": "Hello"}]},
            {"timestamps": [{"start": 2, "end": 1, "speaker": "speaker_0", "transcription": "Hello"}]},
            {"timestamps": [{"start": False, "end": 1, "speaker": "speaker_0", "transcription": "Hello"}]},
            {"timestamps": [{"start": 0, "end": 1, "speaker": "speaker_0", "transcription": ""}]},
        ]
        for result in cases:
            with self.subTest(result=result):
                client, _, _ = self.client([self.upload(), {"status": "complete"}, result])
                with self.assertRaises(voice.VoiceTestError):
                    client.transcribe(self.audio, "en-ZA", "lm")

    def test_api_errors_and_query_transport_details_are_sanitized(self):
        client, api, _ = self.client([self.upload()])
        api.getresponse.side_effect = [self.response({"private": "PRIVATE_BODY"}, 403)]
        with self.assertRaisesRegex(voice.VoiceTestError, "403"):
            client.transcribe(self.audio, "en-ZA", "lm")
        api.request.assert_called_once()
        client, api, _ = self.client([self.upload()])
        api.request.side_effect = OSError("PRIVATE_NETWORK_DETAIL")
        with self.assertRaises(voice.VoiceTestError) as caught:
            client.transcribe(self.audio, "en-ZA", "lm")
        self.assertNotIn("PRIVATE_NETWORK_DETAIL", str(caught.exception))
        self.assertNotIn("PRIVATE", (self.root / "timings.jsonl").read_text())

    def test_async_does_not_silently_accept_sync_decoding_modes(self):
        client, api, storage = self.client([])
        with self.assertRaisesRegex(voice.VoiceTestError, "decoding"):
            client.transcribe(self.audio, "en-ZA", "greedy")
        api.request.assert_not_called()
        storage.request.assert_not_called()

    def test_cli_defaults_to_diarization_and_preserves_input_nolog_workflow(self):
        for options, enabled in (([], True), (["--no-diarization"], False)):
            with self.subTest(enabled=enabled), patch.object(voice, "main", return_value=0) as run:
                self.assertEqual(demo.main([
                    "--target", "zu-ZA", "--input-file", str(self.audio), "--nolog", *options,
                ]), 0)
                kwargs = run.call_args.kwargs
                args = kwargs["parser"].parse_args(["--no-diarization"] if not enabled else [])
                # The shared CLI adds the ordinary audio options before calling the factory.
                args.timeout = 120
                client = kwargs["client_factory"]("synthetic-token", "synthetic-org", self.log, args)
                self.addCleanup(client.close)
                self.assertEqual(client.diarization, enabled)
                self.assertEqual(run.call_args.args[0][-len(options):] if options else [], options)

    def test_long_input_is_split_only_above_ten_minutes_and_parts_are_bounded(self):
        for duration in (599.0, 600.0, 600.01, 1250.0):
            with self.subTest(duration=duration), tempfile.TemporaryDirectory() as work:
                directory = Path(work)
                recording = directory / "prepared.mp3"
                def split(command, **kwargs):
                    self.assertIn("-c", command)
                    self.assertEqual(command[command.index("-c") + 1], "copy")
                    self.assertLess(float(command[command.index("-segment_time") + 1]), 599)
                    for number in range(3 if duration > 1200 else 2):
                        (directory / f"part-{number:06d}.mp3").write_bytes(b"ID3part")
                    return MagicMock(returncode=0)

                with patch.object(demo, "audio_duration", side_effect=(
                    [duration] + ([598.1] * (3 if duration > 1200 else 2)
                                  if duration > 600 else [])
                ), create=True), patch.object(voice, "prepare_input_mp3") as prepare, \
                        patch.object(demo, "subprocess", create=True) as process, \
                        patch.object(voice.shutil, "which", return_value="ffprobe"):
                    process.run.side_effect = split
                    parts = demo.prepare_async_input("ffmpeg", self.audio, recording, directory)
                if duration <= 600:
                    self.assertEqual(parts, [recording])
                    prepare.assert_called_once_with("ffmpeg", self.audio, recording, directory)
                    process.run.assert_not_called()
                else:
                    self.assertEqual(len(parts), 3 if duration > 1200 else 2)
                    self.assertTrue(all(path.parent == directory for path in parts))
                    self.assertEqual(prepare.call_args.kwargs, {"max_bytes": None})
                self.assertEqual(self.audio.read_bytes(), b"ID3synthetic-input")

    def test_oversized_duration_part_or_failed_split_is_not_submitted(self):
        for code, part_duration in ((1, 598), (0, 599.01)):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as work:
                directory = Path(work)
                def split(*args, **kwargs):
                    (directory / "part-000000.mp3").write_bytes(b"ID3part")
                    return MagicMock(returncode=code)
                with patch.object(demo, "audio_duration", side_effect=[601, part_duration],
                                  create=True), \
                        patch.object(voice, "prepare_input_mp3"), \
                        patch.object(voice.shutil, "which", return_value="ffprobe"), \
                        patch.object(demo, "subprocess", create=True) as process:
                    process.run.side_effect = split
                    with self.assertRaises(voice.VoiceTestError):
                        demo.prepare_async_input(
                            "ffmpeg", self.audio, directory / "prepared.mp3", directory
                        )

    def test_audio_probe_rejects_failed_invalid_or_nonpositive_duration(self):
        for code, output in ((1, "600"), (0, "N/A"), (0, "nan"), (0, "0")):
            with self.subTest(output=output), \
                    patch.object(demo, "subprocess", create=True) as process:
                process.run.return_value = MagicMock(returncode=code, stdout=output)
                with self.assertRaises(voice.VoiceTestError):
                    demo.audio_duration("ffprobe", self.audio)

    def test_split_workflow_transcribes_in_order_and_cleans_parts_on_failure(self):
        for failure in (None, voice.VoiceTestError("Part failed"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                workspaces = []
                submitted = []
                def prepare(ffmpeg, input_file, recording, directory):
                    workspaces.append(directory)
                    parts = [directory / f"part-{number}.mp3" for number in range(3)]
                    for part in parts:
                        part.write_bytes(b"ID3part")
                    return parts
                def transcribe(audio, source, decoding):
                    submitted.append(audio.name)
                    if failure and len(submitted) == 2:
                        raise failure
                    client.speech_segments = [voice.SpeechText(f"Text {len(submitted)}.", "en-ZA")]
                    return f"Text {len(submitted)}."
                with patch.object(voice, "load_dotenv"), patch.dict(voice.os.environ, {
                    "BOTHLALE_API_TOKEN": "synthetic-token", "BOTHLALE_ORG_ID": "synthetic-org",
                }, clear=True), patch.object(voice.shutil, "which", return_value="ffmpeg"), \
                        patch.object(demo, "prepare_async_input", side_effect=prepare, create=True), \
                        patch.object(demo, "AsyncVoiceClient") as factory, \
                        patch("sys.stdout", new_callable=io.StringIO), \
                        patch("sys.stderr", new_callable=io.StringIO):
                    client = factory.return_value
                    client.transcribe.side_effect = transcribe
                    client.translate.return_value = "Translated."
                    client.detected_languages = ["en-ZA"]
                    status = demo.main([
                        "--target", "zu-ZA", "--input-file", str(self.audio), "--nolog",
                    ])
                self.assertEqual(status, 130 if isinstance(failure, KeyboardInterrupt)
                                 else 1 if failure else 0)
                self.assertEqual(submitted, ["part-0.mp3", "part-1.mp3"]
                                 if failure else ["part-0.mp3", "part-1.mp3", "part-2.mp3"])
                if failure:
                    client.translate.assert_not_called()
                else:
                    client.translate.assert_called_once_with(
                        "Text 1. Text 2. Text 3.", "en-ZA", "zu-ZA"
                    )
                self.assertTrue(workspaces)
                self.assertTrue(all(not path.exists() for path in workspaces))

    def test_cli_uses_selected_env_file_and_preserves_process_precedence(self):
        profile = self.root / ".env.synthetic"
        profile.write_text(
            "BOTHLALE_API_TOKEN=synthetic-profile-token\n"
            "BOTHLALE_ORG_ID=synthetic-profile-org\n", encoding="utf-8",
        )
        for environment, expected_token in (
            ({}, "synthetic-profile-token"),
            ({"BOTHLALE_API_TOKEN": "synthetic-shell-token"}, "synthetic-shell-token"),
        ):
            with self.subTest(environment=environment), \
                    patch.dict(voice.os.environ, environment, clear=True), \
                    patch.object(voice.shutil, "which", side_effect=lambda name: name), \
                    patch.object(demo, "AsyncVoiceClient") as factory, \
                    patch.object(voice, "run_voice_test"), \
                    patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(demo.main([
                    "--target", "zu-ZA", "--input-file", str(self.audio),
                    "--env-file", str(profile), "--nolog",
                ]), 0)
            self.assertEqual(factory.call_args.args[:2],
                             (expected_token, "synthetic-profile-org"))
            factory.return_value.close.assert_called_once()

    def test_cli_rejects_missing_selected_env_instead_of_using_shell_credentials(self):
        with patch.dict(voice.os.environ, {
            "BOTHLALE_API_TOKEN": "synthetic-shell-token",
            "BOTHLALE_ORG_ID": "synthetic-shell-org",
        }, clear=True), patch.object(demo, "AsyncVoiceClient") as factory, \
                patch.object(voice, "load_dotenv") as load, \
                patch("sys.stderr", new_callable=io.StringIO) as errors:
            self.assertEqual(demo.main([
                "--target", "zu-ZA", "--input-file", str(self.audio),
                "--env-file", str(self.root / ".env.missing"), "--nolog",
            ]), 1)
        load.assert_not_called()
        factory.assert_not_called()
        self.assertIn("selected environment file", errors.getvalue())

    def test_default_cli_translates_without_generating_downloading_or_playing_speech(self):
        for nolog in (False, True):
            with self.subTest(nolog=nolog):
                data = self.root / ("nosave" if nolog else "data")
                workspaces = []

                def prepare(ffmpeg, input_file, destination, directory):
                    workspaces.append(directory)
                    destination.write_bytes(b"ID3synthetic-input")

                with patch.object(demo, "audio_duration", return_value=2), \
                        patch.object(voice, "load_dotenv") as load, \
                        patch.dict(voice.os.environ, {
                            "BOTHLALE_API_TOKEN": "synthetic-token",
                            "BOTHLALE_ORG_ID": "synthetic-org",
                        }, clear=True), \
                        patch.object(voice.shutil, "which", side_effect=(
                            lambda name: name if name in ("ffmpeg", "ffprobe") else None
                        )) as which, \
                        patch.object(demo, "AsyncVoiceClient", autospec=True) as factory, \
                        patch.object(voice, "prepare_input_mp3", side_effect=prepare), \
                        patch.object(voice, "play_mp3") as play, \
                        patch("sys.stdout", new_callable=io.StringIO) as output:
                    client = factory.return_value
                    client.log = self.log
                    client.transcribe.return_value = "Hello."
                    client.speech_segments = [voice.SpeechText("Hello.", "en-ZA")]
                    client.detected_languages = ["en-ZA"]
                    client.translate.return_value = "Sawubona."
                    self.assertEqual(demo.main([
                        "--target", "zu-ZA", "--input-file", str(self.audio),
                        "--output-dir", str(data), *(["--nolog"] if nolog else []),
                    ]), 0)
                load.assert_called_once_with(voice.ROOT / ".env", override=False)
                self.assertNotIn("ffplay", [call.args[0] for call in which.call_args_list])
                client.transcribe.assert_called_once()
                client.translate.assert_called_once_with("Hello.", "en-ZA", "zu-ZA")
                client.synthesize.assert_not_called()
                client.download_audio.assert_not_called()
                client.close.assert_called_once()
                play.assert_not_called()
                self.assertIn("Translation (zu-ZA): Sawubona.", output.getvalue())
                self.assertIn("PASS:", output.getvalue())
                for misleading in ("Generated speech:", "playback completed", "assess accuracy"):
                    self.assertNotIn(misleading, output.getvalue())
                self.assertTrue(workspaces)
                self.assertTrue(all(not path.exists() for path in workspaces))
                if nolog:
                    self.assertFalse(data.exists())
                else:
                    self.assertEqual({path.name for path in data.iterdir()},
                                     {"auto1.mp3", "log1.txt"})

    def test_requested_voice_readout_still_requires_ffplay(self):
        with patch.object(voice, "load_dotenv"), patch.dict(voice.os.environ, {
            "BOTHLALE_API_TOKEN": "synthetic-token", "BOTHLALE_ORG_ID": "synthetic-org",
        }, clear=True), patch.object(voice.shutil, "which", side_effect=(
            lambda name: "ffmpeg" if name == "ffmpeg" else None
        )), patch.object(demo, "AsyncVoiceClient") as factory, \
                patch("sys.stderr", new_callable=io.StringIO) as errors:
            self.assertEqual(demo.main([
                "--target", "zu-ZA", "--input-file", str(self.audio),
                "--generate-voice", "--nolog",
            ]), 1)
        factory.assert_not_called()
        self.assertIn("FFplay is missing", errors.getvalue())

    def test_complete_async_cli_preserves_saved_files_and_nolog_cleanup(self):
        for nolog in (False, True):
            with self.subTest(nolog=nolog):
                api = MagicMock()
                api.getresponse.side_effect = [
                    self.response(self.upload()), self.response({"status": "complete"}),
                    self.response(self.result()), self.response({"translation": "Sawubona."}),
                    self.response({"speech_url": "https://storage.example.test/reply.mp3"}),
                ]
                storage = MagicMock()
                storage.getresponse.return_value = self.response({}, 204)
                download = MagicMock()
                download.getresponse.return_value.status = 200
                download.getresponse.return_value.read.return_value = b"ID3synthetic-reply"
                data = self.root / ("nosave" if nolog else "data")
                workspaces = []

                def prepare(ffmpeg, input_file, destination, directory):
                    self.assertEqual(input_file, self.audio)
                    workspaces.append(directory)
                    destination.write_bytes(b"ID3synthetic-input")

                with patch.object(demo, "audio_duration", return_value=2), \
                        patch.object(voice, "load_dotenv"), patch.dict(voice.os.environ, {
                    "BOTHLALE_API_TOKEN": "synthetic-token", "BOTHLALE_ORG_ID": "synthetic-org",
                }), patch.object(voice.shutil, "which", side_effect=lambda name: name), \
                        patch.object(voice, "HTTPSConnection", side_effect=[api, storage, download]), \
                        patch.object(voice, "prepare_input_mp3", side_effect=prepare), \
                        patch.object(voice, "record_mp3") as record, \
                        patch.object(voice, "play_mp3") as play, \
                        patch("sys.stdout", new_callable=io.StringIO):
                    self.assertEqual(demo.main([
                        "--source", "en-ZA", "--target", "zu-ZA",
                        "--input-file", str(self.audio), "--output-dir", str(data),
                        "--generate-voice",
                        *(["--nolog"] if nolog else []),
                    ]), 0)
                record.assert_not_called()
                play.assert_called_once()
                self.assertTrue(all(not path.exists() for path in workspaces))
                self.assertEqual(self.audio.read_bytes(), b"ID3synthetic-input")
                self.assertNotIn("/asr", [request.args[1] for request in api.request.call_args_list])
                if nolog:
                    self.assertFalse(data.exists())
                else:
                    self.assertEqual({path.name for path in data.iterdir()},
                                     {"en-ZA1.mp3", "zu-ZA1.mp3", "log1.txt"})
                    console = (data / "log1.txt").read_text()
                    self.assertIn("speaker_0", console)
                    self.assertIn("speaker_1", console)
                    self.assertIn("PASS:", console)
                    self.assertNotIn("PRIVATE", console)


if __name__ == "__main__":
    unittest.main()
