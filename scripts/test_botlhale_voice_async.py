"""Botlhale async-ASR test with default diarization and opt-in voice readout."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlencode, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import test_botlhale_voice as voice

DEFAULT_ASR_TIMEOUT = 900.0


def audio_duration(ffprobe: str, audio: Path) -> float:
    """Reject unknown durations rather than risk uploading an overlong part."""
    try:
        result = subprocess.run([
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(audio),
        ], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise voice.VoiceTestError("FFprobe duration check timed out.") from None
    if result.returncode != 0:
        raise voice.VoiceTestError("FFprobe could not read the audio duration.")
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        raise voice.VoiceTestError("FFprobe returned an invalid audio duration.") from None
    if not math.isfinite(duration) or duration <= 0:
        raise voice.VoiceTestError("FFprobe returned an invalid audio duration.")
    return duration


def prepare_async_input(
    ffmpeg: str, input_file: Path, recording: Path, directory: Path,
) -> list[Path]:
    """Retain the complete prepared recording, but submit bounded temporary parts."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise voice.VoiceTestError("FFprobe is missing. Install an FFmpeg build that includes ffprobe.")
    if audio_duration(ffprobe, input_file) <= 600:
        voice.prepare_input_mp3(ffmpeg, input_file, recording, directory)
        return [recording]
    # The full recording is not an upload: enforce size limits on individual parts.
    voice.prepare_input_mp3(ffmpeg, input_file, recording, directory, max_bytes=None)
    with (directory / "ffmpeg-split.log").open("wb") as errors:
        try:
            result = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(recording), "-map", "0:a:0", "-c", "copy", "-f", "segment",
                # Leave room for MP3 frame alignment and duration metadata padding.
                "-segment_time", "598", "-reset_timestamps", "1",
                str(directory / "part-%06d.mp3"),
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                timeout=voice.MAX_RECORD_SECONDS)
        except subprocess.TimeoutExpired:
            raise voice.VoiceTestError("FFmpeg splitting timed out; see console diagnostics.") from None
    parts = sorted(directory.glob("part-*.mp3"))
    if result.returncode != 0 or len(parts) < 2:
        raise voice.VoiceTestError("FFmpeg splitting failed; see console diagnostics.")
    for part in parts:
        if not 0 < part.stat().st_size <= voice.MAX_ASR_BYTES or audio_duration(ffprobe, part) > 599:
            raise voice.VoiceTestError("An audio part exceeds 9:59 or the 25 MB upload limit.")
    print(f"Split long input into {len(parts)} temporary parts, each at most 9:59.")
    return parts


@dataclass(frozen=True)
class SpeakerSegment:
    start: float
    end: float
    speaker: str | None
    text: str
    language: str | None = None


class AsyncVoiceClient(voice.VoiceClient):
    """Use presigned upload plus bounded polling, never the synchronous ASR route."""

    def __init__(
        self, credential: str, org_id: str, log: voice.TimingLog, timeout: float,
        *, diarization: bool = True, poll_interval: float = 2, max_wait: float = DEFAULT_ASR_TIMEOUT,
    ):
        if any(not math.isfinite(value) or value <= 0 for value in (poll_interval, max_wait)):
            raise voice.VoiceTestError("Async polling interval and timeout must be positive finite numbers.")
        super().__init__(credential, org_id, log, timeout)
        self.diarization = diarization
        self.poll_interval = poll_interval
        self.max_wait = max_wait
        self.segments: list[SpeakerSegment] = []
        self._deadline = 0.0

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise voice.VoiceTestError("Async ASR timed out; the uploaded job may still be running.")
        return remaining

    def _api_json(
        self, operation: str, method: str, endpoint: str,
        *, payload: dict[str, object] | None = None, query: dict[str, str] | None = None,
    ) -> dict[str, object]:
        with self.log.measure(operation, method=method, endpoint=endpoint) as event:
            self.connection.timeout = min(self.timeout, self._remaining())
            path = endpoint + ("?" + urlencode(query) if query else "")
            try:
                result = self._request_json(
                    method, path, event=event,
                    body=json.dumps(payload).encode("utf-8") if payload is not None else None,
                )
                self._remaining()
                return result
            finally:
                self.connection.timeout = self.timeout

    def _upload_audio(self, result: dict[str, object], audio: Path) -> str:
        with self.log.measure("asr_upload", method="POST") as event:
            url, raw_fields = result.get("url"), result.get("fields")
            if not isinstance(url, str) or not isinstance(raw_fields, dict):
                raise voice.VoiceTestError("Async ASR returned no valid upload URL or fields.")
            try:
                parsed = urlsplit(url)
                port = parsed.port
            except ValueError:
                raise voice.VoiceTestError("Async ASR returned an invalid upload URL.") from None
            if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                    or parsed.password or parsed.fragment):
                raise voice.VoiceTestError("Async ASR upload requires an HTTPS URL without credentials.")
            fields: dict[str, str] = {}
            for name, value in raw_fields.items():
                if not isinstance(name, str) or not isinstance(value, str) or name == "file":
                    raise voice.VoiceTestError("Async ASR returned invalid upload fields.")
                fields[name] = value
            key = fields.get("key", "")
            filename = key.replace("${filename}", "recording.mp3").rsplit("/", 1)[-1]
            if not filename.strip():
                raise voice.VoiceTestError("Async ASR upload fields contain no object key.")
            body, content_type = voice.multipart_audio(fields, audio, "file")
            connection = voice.HTTPSConnection(
                parsed.hostname, port=port, timeout=min(self.timeout, self._remaining())
            )
            try:
                path = parsed.path or "/"
                if parsed.query:
                    path += "?" + parsed.query
                # Storage is a separate origin: never forward the Botlhale bearer token.
                connection.request("POST", path, body=body, headers={"Content-Type": content_type})
                response = connection.getresponse()
                event["http_status"] = response.status
                if response.status not in (200, 201, 204):
                    raise voice.VoiceTestError(f"Async ASR storage upload: HTTP {response.status}.")
                response.read(voice.MAX_JSON_BYTES + 1)
                self._remaining()
            except (OSError, HTTPException) as exc:
                raise voice.VoiceTestError(
                    f"Async ASR storage upload failed ({type(exc).__name__})."
                ) from None
            finally:
                connection.close()
            return filename

    def _read_segments(self, result: dict[str, object]) -> list[SpeakerSegment]:
        timestamps = result.get("timestamps")
        if not isinstance(timestamps, list) or not timestamps:
            raise voice.VoiceTestError("Async ASR returned no timestamped transcription.")
        segments = []
        for item in timestamps:
            if not isinstance(item, dict):
                raise voice.VoiceTestError("Async ASR returned an invalid transcript segment.")
            start, end = item.get("start"), item.get("end")
            text, speaker = item.get("transcription"), item.get("speaker")
            if (isinstance(start, bool) or isinstance(end, bool)
                    or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                    or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start <= end):
                raise voice.VoiceTestError("Async ASR returned invalid segment timestamps.")
            if not isinstance(text, str) or not text.strip():
                raise voice.VoiceTestError("Async ASR returned an empty transcript segment.")
            if self.diarization and (not isinstance(speaker, str) or not speaker.strip()):
                raise voice.VoiceTestError("Diarization was requested but speaker labels are missing.")
            segments.append(SpeakerSegment(
                float(start), float(end),
                speaker.strip() if isinstance(speaker, str) and speaker.strip() else None,
                text.strip(),
                voice.response_language(item.get("language_code", item.get("language"))),
            ))
        return sorted(segments, key=lambda segment: segment.start)

    def transcribe(
        self, audio: Path, source: str | None = None, decoding: str = "lm",
    ) -> str:
        self.detected_languages, self.speech_segments = [], []
        if decoding != "lm":
            raise voice.VoiceTestError("Async ASR has no decoding option; omit --decoding.")
        if source is not None and source not in voice.ASR_LANGUAGES:
            raise voice.VoiceTestError("Unsupported ASR language.")
        if not 0 < audio.stat().st_size <= voice.MAX_ASR_BYTES:
            raise voice.VoiceTestError("ASR recording must be nonempty and at most 25 MB.")
        self.segments = []
        self._deadline = time.monotonic() + self.max_wait
        with self.log.measure("asr", diarization=self.diarization):
            print(f"Async ASR: diarization {'enabled' if self.diarization else 'disabled'}.")
            payload: dict[str, object] = {
                "org_id": self.org_id,
                "sample_rate": 16000, "diarization": self.diarization,
            }
            if source is not None:
                payload["language_code"] = source
            upload = self._api_json("asr_upload_request", "POST", "/asr/async/upload", payload=payload)
            filename = self._upload_audio(upload, audio)
            query = {"org_id": self.org_id, "filename": filename}
            initial_delay = min(10.0, self._remaining())
            print(f"Async ASR: waiting {initial_delay:g} seconds before the first status check...")
            time.sleep(initial_delay)
            while True:
                try:
                    result = self._api_json("asr_poll", "GET", "/asr/async/status", query=query)
                except voice.VoiceTestError as exc:
                    if exc.provider_status != 404:
                        raise
                    # Storage can accept the upload before the ASR job is queued.
                    print("Async ASR: job not queued yet (HTTP 404); retrying status check...")
                    time.sleep(min(self.poll_interval, self._remaining()))
                    continue
                state = result.get("status")
                if not isinstance(state, str) or not state.strip():
                    raise voice.VoiceTestError("Async ASR returned no valid job status.")
                normalized = state.strip().casefold().replace("_", "").replace("-", "").replace(" ", "")
                if normalized in ("failed", "error", "cancelled", "canceled"):
                    raise voice.VoiceTestError("Async ASR job failed or was cancelled.")
                if normalized in ("complete", "completed", "succeeded"):
                    break
                if normalized not in ("running", "queued", "pending", "inprogress", "processing"):
                    # The provider's per-file status schema has no exhaustive enum.
                    print("Warning: Async ASR returned an unrecognized job status; continuing to poll...")
                else:
                    print("Async ASR: waiting for transcription...")
                time.sleep(min(self.poll_interval, self._remaining()))
            with self.log.measure("asr_result"):
                result = self._api_json("asr_result_request", "GET", "/asr/async/data", query=query)
                self.segments = self._read_segments(result)
                text = " ".join(segment.text for segment in self.segments)
                self._read_language_metadata({"timestamps": [
                    {"language": segment.language, "transcription": segment.text}
                    for segment in self.segments
                ]}, text, source)
            print("Speaker segments (timestamps as returned by the provider):"
                  if self.diarization else "Transcript segments:")
            for segment in self.segments:
                label = f"{segment.speaker}: " if self.diarization else ""
                language = f", language={segment.language}" if segment.language else ""
                print(f"[start={segment.start:g}, end={segment.end:g}{language}] {label}{segment.text}")
            return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Requires Botlhale Async ASR service access. --decoding is synchronous-only; omit it. "
        "Diarization labels speakers; --generate-voice reads text in the target or original languages."
    ))
    parser.add_argument("--no-diarization", action="store_true", help="Disable speaker diarization.")
    parser.add_argument("--poll-interval", type=voice.positive_timeout, default=2.0,
                        help="Seconds between later status checks (default: 2); the first waits 10 seconds after upload.")
    parser.add_argument("--asr-timeout", type=voice.positive_timeout, default=DEFAULT_ASR_TIMEOUT,
                        help="Per-part upload/wait/poll/result deadline in seconds (default: %(default)g).")

    def client_factory(
        credential: str, org_id: str, log: voice.TimingLog, args: argparse.Namespace,
    ) -> AsyncVoiceClient:
        return AsyncVoiceClient(
            credential, org_id, log, args.timeout, diarization=not args.no_diarization,
            poll_interval=args.poll_interval, max_wait=args.asr_timeout,
        )

    return voice.main(argv, parser=parser, client_factory=client_factory,
                      input_preparer=prepare_async_input)


if __name__ == "__main__":
    raise SystemExit(main())
