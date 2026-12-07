"""Botlhale sync-ASR and translation test with opt-in voice readout."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Generator, TextIO
from urllib.parse import urlsplit
from uuid import uuid4

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.botlhale_common import TranslationError as VoiceTestError

API_HOST = "api.botlhale.ai"
ASR_LANGUAGES = (
    "af-ZA", "en-ZA", "nr-ZA", "nso-ZA", "ss-ZA",
    "st-ZA", "tn-ZA", "xh-ZA", "zu-ZA",
)
TARGET_LANGUAGES = ASR_LANGUAGES + ("ts-ZA", "ve-ZA")
MAX_ASR_BYTES = 25_000_000
MAX_RECORD_SECONDS = 600
MAX_DOWNLOAD_BYTES = 50_000_000
MAX_JSON_BYTES = 2_000_000


@dataclass(frozen=True)
class SpeechText:
    """Keep text paired with its language through translation and voice generation."""

    text: str
    language: str


def response_language(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in TARGET_LANGUAGES:
        raise VoiceTestError("ASR returned unsupported language metadata.")
    return value


def multipart_audio(fields: dict[str, str], audio: Path, file_field: str) -> tuple[bytes, str]:
    """Keep the audio part last, as required by presigned storage POST forms."""
    boundary = uuid4().hex
    parts = []
    for name, value in fields.items():
        if not name or any(character in name for character in '\r\n"'):
            raise VoiceTestError("Invalid multipart field name.")
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
            f"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    parts.extend((
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
        'filename="recording.mp3"\r\nContent-Type: audio/mpeg\r\n\r\n'.encode("ascii"),
        audio.read_bytes(),
        f"\r\n--{boundary}--\r\n".encode("ascii"),
    ))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def reserve_run_files(
    root: Path, source: str | None, target: str | None,
) -> tuple[Path, Path, Path]:
    """Reserve a shared sequence via exclusive log creation, including concurrent runs."""
    root.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in root.iterdir():
        match = re.fullmatch(
            r"(?:[a-z]{2,3}-[A-Z]{2}|auto)(\d+)(?:-response)?\.mp3|log(\d+)\.txt", path.name
        )
        if match:
            numbers.append(int(match.group(1) or match.group(2)))
    number = max(numbers, default=0) + 1
    while True:
        recording = root / f"{source or 'auto'}{number}.mp3"
        suffix = "-response" if target is None or source == target else ""
        reply = root / f"{target or source or 'auto'}{number}{suffix}.mp3"
        console = root / f"log{number}.txt"
        if recording.exists() or reply.exists():
            number += 1
            continue
        try:
            console.touch(exist_ok=False)
        except FileExistsError:
            number += 1
            continue
        return recording, reply, console


class ConsoleTee:
    """Keep interactive output visible while capturing stdout and stderr in one log."""

    def __init__(self, console: TextIO, log: TextIO):
        self.console = console
        self.log = log

    def write(self, text: str) -> int:
        self.log.write(text)
        self.log.flush()
        return self.console.write(text)

    def flush(self) -> None:
        self.log.flush()
        self.console.flush()

    def isatty(self) -> bool:
        return self.console.isatty()


class TimingLog:
    """Print timings and optionally append structured events to a diagnostic file."""

    def __init__(self, path: Path | None):
        self.path = path
        if path is not None:
            path.touch(exist_ok=False)

    def write(self, operation: str, duration_ms: float, **metadata: object) -> None:
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "operation": operation,
            "duration_ms": round(duration_ms, 3),
            **metadata,
        }
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
        print(f"{operation}: {duration_ms:.1f} ms ({metadata.get('outcome', 'ok')})")

    @contextmanager
    def measure(
        self, operation: str, **metadata: object,
    ) -> Generator[dict[str, object], None, None]:
        started = time.perf_counter()
        event = {"outcome": "ok", **metadata}
        try:
            yield event
        except BaseException as exc:
            # Instrument cancellation as well as errors, then preserve the failure.
            event.update(outcome="failed", error_type=type(exc).__name__)
            raise
        finally:
            self.write(operation, (time.perf_counter() - started) * 1000, **event)


class VoiceClient:
    """Timed TLS requests; no automatic retries, stale idle sockets or redirects."""

    def __init__(self, credential: str, org_id: str, log: TimingLog, timeout: float):
        if not credential.strip() or not org_id.strip():
            raise VoiceTestError("A provider credential and BOTHLALE_ORG_ID are required.")
        self.token = credential.strip()
        self.org_id = org_id.strip()
        self.log = log
        self.timeout = timeout
        self.connection = HTTPSConnection(API_HOST, timeout=timeout)
        self.detected_languages: list[str] = []
        self.speech_segments: list[SpeechText] = []

    def close(self) -> None:
        self.connection.close()

    def connect(self) -> None:
        # There is no ASR session/health endpoint: open TLS before waiting for speech.
        with self.log.measure("asr_connect", host=API_HOST):
            try:
                self.connection.connect()
            except (OSError, HTTPException) as exc:
                raise VoiceTestError(f"Botlhale connection failed ({type(exc).__name__}).") from None
            finally:
                self.connection.close()
        print("Botlhale TLS preflight passed; ASR authorization is checked on submission.")

    def _post(
        self, operation: str, path: str, body: bytes, content_type: str,
        field: str, *, authenticated: bool = True,
    ) -> str:
        with self.log.measure(operation, method="POST", endpoint=path) as event:
            result = self._request_json(
                "POST", path, body=body, content_type=content_type,
                authenticated=authenticated, event=event,
            )
            value = result.get(field)
            if not isinstance(value, str) or not value.strip():
                raise VoiceTestError(f"Botlhale {path}: missing or empty {field}.")
            return value.strip()

    def _request_json(
        self, method: str, path: str, *, event: dict[str, object],
        body: bytes | None = None, content_type: str = "application/json",
        authenticated: bool = True,
    ) -> dict[str, object]:
        # Async status URLs contain private query values; only expose the endpoint.
        endpoint = path.partition("?")[0]
        headers = {"Content-Type": content_type}
        if authenticated:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            self.connection.request(method, path, body=body, headers=headers)
            response = self.connection.getresponse()
            event["http_status"] = response.status
            if response.status != 200:
                raise VoiceTestError(
                    f"Botlhale {endpoint}: HTTP {response.status}.",
                    provider_status=response.status,
                )
            raw = response.read(MAX_JSON_BYTES + 1)
        except (OSError, HTTPException) as exc:
            raise VoiceTestError(
                f"Botlhale {endpoint}: transport failure ({type(exc).__name__})."
            ) from None
        finally:
            # A recording can outlast the server's idle-connection timeout.
            self.connection.close()
        if len(raw) > MAX_JSON_BYTES:
            raise VoiceTestError(f"Botlhale {endpoint}: JSON response too large.")
        try:
            result = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise VoiceTestError(f"Botlhale {endpoint}: invalid JSON response.") from None
        if not isinstance(result, dict):
            raise VoiceTestError(f"Botlhale {endpoint}: expected a JSON object.")
        return result

    def _json(
        self, operation: str, path: str, payload: dict[str, str], field: str,
        *, authenticated: bool = True,
    ) -> str:
        return self._post(
            operation, path, json.dumps(payload).encode("utf-8"),
            "application/json", field, authenticated=authenticated,
        )

    def authenticate(self, mode: str) -> None:
        if mode == "refresh":
            self.token = self._json(
                "auth", "/auth/generate", {"refresh_token": self.token}, "token",
                authenticated=False,
            )
        elif mode != "bearer":
            raise VoiceTestError("Authentication mode must be bearer or refresh.")

    def _read_language_metadata(
        self, result: dict[str, object], text: str, source: str | None,
    ) -> None:
        primary = response_language(result.get("language_code"))
        raw_segments = result.get("segments", result.get("timestamps", []))
        if not isinstance(raw_segments, list):
            raise VoiceTestError("ASR returned invalid language segments.")
        languages = [primary] if primary else []
        parts: list[tuple[str | None, object]] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                raise VoiceTestError("ASR returned invalid language segments.")
            language = response_language(item.get("language_code", item.get("language")))
            if language and language not in languages:
                languages.append(language)
            parts.append((language, item.get("text", item.get("transcription"))))
        if source is not None:
            speech = [SpeechText(text, source)]
        elif parts:
            speech = []
            for language, value in parts:
                # A top-level dominant language cannot label an unlabelled mixed-language segment.
                if language is None or not isinstance(value, str) or not value.strip():
                    raise VoiceTestError("ASR returned incomplete segment language metadata; use --source.")
                speech.append(SpeechText(value.strip(), language))
            if " ".join(text.split()) != " ".join(" ".join(part.text for part in speech).split()):
                raise VoiceTestError("ASR language segments do not cover the transcript; use --source.")
        elif primary:
            speech = [SpeechText(text, primary)]
        else:
            raise VoiceTestError("ASR returned no detected language metadata; use --source.")
        self.detected_languages = languages
        self.speech_segments = speech
        print("Detected speech languages: " + (", ".join(languages) if languages
              else "not reported by provider (using explicit source override)") + ".")

    def transcribe(
        self, audio: Path, source: str | None = None, decoding: str = "lm",
    ) -> str:
        self.detected_languages, self.speech_segments = [], []
        if (source is not None and source not in ASR_LANGUAGES) or decoding not in ("lm", "beam", "greedy"):
            raise VoiceTestError("Unsupported ASR language or decoding mode.")
        if not 0 < audio.stat().st_size <= MAX_ASR_BYTES:
            raise VoiceTestError("ASR recording must be nonempty and at most 25 MB.")
        fields = {"org_id": self.org_id, "decoding": decoding}
        if source is not None:
            fields["language_code"] = source
        body, content_type = multipart_audio(fields, audio, "speech_file")
        with self.log.measure("asr", method="POST", endpoint="/asr") as event:
            result = self._request_json("POST", "/asr", event=event, body=body, content_type=content_type)
            text = result.get("text")
            if not isinstance(text, str) or not text.strip():
                raise VoiceTestError("Botlhale /asr: missing or empty text.")
            self._read_language_metadata(result, text.strip(), source)
            return text.strip()

    def translate(self, text: str, source: str, target: str) -> str:
        if source == target:
            print("Translation skipped: source and target languages are identical.")
            return text
        return self._json("translation", "/translate/v2", {
            "org_id": self.org_id, "text": text,
            "language_code": source, "target_code": target,
        }, "translation")

    def synthesize(self, text: str, target: str) -> str:
        if not text.strip() or len(text) > 5000:
            raise VoiceTestError("TTS requires nonempty text of at most 5,000 characters.")
        return self._json("tts", "/tts", {
            "org_id": self.org_id, "text": text, "language_code": target,
        }, "speech_url")

    def download_audio(self, url: str, destination: Path) -> None:
        with self.log.measure("audio_download", method="GET") as event:
            try:
                parsed = urlsplit(url)
                port = parsed.port
            except ValueError:
                raise VoiceTestError("TTS returned an invalid audio URL.") from None
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise VoiceTestError("TTS audio must use an absolute HTTPS URL without credentials.")
            # Signed storage URLs must not receive the Botlhale bearer credential.
            connection = HTTPSConnection(parsed.hostname, port=port, timeout=self.timeout)
            try:
                path = parsed.path or "/"
                if parsed.query:
                    path += "?" + parsed.query
                connection.request("GET", path)
                response = connection.getresponse()
                event["http_status"] = response.status
                if response.status != 200:
                    raise VoiceTestError(f"TTS audio download: HTTP {response.status}; redirects are not followed.")
                audio = response.read(MAX_DOWNLOAD_BYTES + 1)
            except (OSError, HTTPException) as exc:
                raise VoiceTestError(f"TTS audio download failed ({type(exc).__name__}).") from None
            finally:
                connection.close()
            if len(audio) > MAX_DOWNLOAD_BYTES:
                raise VoiceTestError("TTS audio download exceeds 50 MB.")
            if not (audio.startswith(b"ID3") or (
                len(audio) >= 2 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0
            )):
                raise VoiceTestError("TTS audio download is empty or not an MP3.")
            destination.write_bytes(audio)
            event["audio_bytes"] = len(audio)


def wait_for_recording(process: subprocess.Popen[bytes], progress: Path) -> None:
    deadline = time.perf_counter() + 15
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise VoiceTestError("FFmpeg could not open the microphone; see console diagnostics.")
        if progress.exists() and re.search(
            r"out_time_us=[1-9]\d*", progress.read_text(encoding="utf-8")
        ):
            return
        time.sleep(0.05)
    raise VoiceTestError("FFmpeg microphone startup timed out; see console diagnostics.")


def wait_for_stop(process: subprocess.Popen[bytes]) -> None:
    import msvcrt

    while process.poll() is None:
        if msvcrt.kbhit():
            key = msvcrt.getwch()
            if key == "\r":
                return
            if key == "\x03":
                raise KeyboardInterrupt
        time.sleep(0.05)
    print("Recording stopped by FFmpeg; checking its exit status.")


def list_audio_devices(ffmpeg: str) -> list[str]:
    if sys.platform != "win32":
        raise VoiceTestError("Microphone recording requires Windows DirectShow.")
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
    )
    # Enumeration intentionally exits nonzero because "dummy" is not an input.
    devices = list(dict.fromkeys(re.findall(r'"([^"]+)" \(audio\)', result.stderr)))
    if not devices:
        raise VoiceTestError("FFmpeg found no DirectShow audio devices. Check microphone permissions.")
    return devices


def close_recording(process: subprocess.Popen[bytes]) -> None:
    try:
        if process.returncode is None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
    finally:
        if process.stdin is not None:
            process.stdin.close()


def start_recording(
    ffmpeg: str, device: str, destination: Path, directory: Path,
) -> subprocess.Popen[bytes]:
    progress = directory / "ffmpeg-progress.txt"
    with (directory / "ffmpeg-recording.log").open("wb") as errors:
        process = subprocess.Popen([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-stats_period", "0.1", "-progress", str(progress),
            "-f", "dshow", "-i", f"audio={device}",
            "-t", str(MAX_RECORD_SECONDS), "-ac", "1", "-ar", "16000",
            "-c:a", "libmp3lame", "-b:a", "64k", str(destination),
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
    ready = False
    try:
        wait_for_recording(process, progress)
        ready = True
        return process
    finally:
        if not ready:
            close_recording(process)


def stop_recording(process: subprocess.Popen[bytes], destination: Path) -> float:
    stopped = time.perf_counter()
    try:
        if process.poll() is None:
            if process.stdin is None:
                raise VoiceTestError("FFmpeg recording control pipe is unavailable.")
            process.stdin.write(b"q\n")
            process.stdin.flush()
        try:
            code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            raise VoiceTestError("FFmpeg did not finalize the MP3 in time.") from None
        if code != 0 or not destination.exists() or destination.stat().st_size == 0:
            raise VoiceTestError("FFmpeg recording failed; see console diagnostics.")
        return stopped
    finally:
        close_recording(process)


def record_mp3(ffmpeg: str, device: str, destination: Path, directory: Path) -> float:
    process = start_recording(ffmpeg, device, destination, directory)
    try:
        print(
            "Recording has started. Speak now. Press Enter again to stop (maximum 10 minutes).",
            flush=True,
        )
        wait_for_stop(process)
        return stop_recording(process, destination)
    finally:
        close_recording(process)


def prepare_input_mp3(
    ffmpeg: str, input_file: Path, destination: Path, directory: Path,
    *, max_bytes: int | None = MAX_ASR_BYTES,
) -> None:
    """Normalize a separate local recording without overwriting or truncating its source."""
    if input_file.resolve() == destination.resolve():
        raise VoiceTestError("The input file and prepared MP3 must have different paths.")
    if not input_file.is_file() or input_file.stat().st_size == 0:
        raise VoiceTestError("The input file must be an existing, nonempty local audio file.")
    with (directory / "ffmpeg-input.log").open("wb") as errors:
        try:
            result = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(input_file), "-map", "0:a:0", "-vn",
                "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k",
                str(destination),
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                timeout=MAX_RECORD_SECONDS)
        except subprocess.TimeoutExpired:
            raise VoiceTestError("FFmpeg input conversion timed out; see console diagnostics.") from None
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        raise VoiceTestError("FFmpeg input conversion failed; see console diagnostics.")
    if max_bytes is not None and destination.stat().st_size > max_bytes:
        raise VoiceTestError("Prepared input MP3 exceeds the ASR limit of 25 MB.")


def play_mp3(ffplay: str, audio: Path, directory: Path) -> None:
    with (directory / "ffplay.log").open("wb") as errors:
        try:
            result = subprocess.run([
                ffplay, "-hide_banner", "-loglevel", "error", "-nodisp",
                "-autoexit", str(audio),
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                timeout=MAX_RECORD_SECONDS * 2)
        except subprocess.TimeoutExpired:
            raise VoiceTestError("Speech playback timed out; see console diagnostics.") from None
    if result.returncode != 0:
        raise VoiceTestError("Speech playback failed; see console diagnostics.")


def translate_segments(
    client: VoiceClient, segments: list[SpeechText], target: str | None,
) -> list[SpeechText]:
    """Merge adjacent same-language text, never guess one source for mixed speech."""
    if not segments:
        raise VoiceTestError("ASR produced no language-labelled speech.")
    grouped: list[SpeechText] = []
    for segment in segments:
        if grouped and grouped[-1].language == segment.language:
            grouped[-1] = SpeechText(grouped[-1].text + " " + segment.text, segment.language)
        else:
            grouped.append(segment)
    if target is None:
        print("Translation skipped: no target selected; preserving original languages.")
        return grouped
    if target not in TARGET_LANGUAGES:
        raise VoiceTestError("Unsupported target language.")
    text = " ".join(client.translate(segment.text, segment.language, target) for segment in grouped)
    return [SpeechText(text, target)]


def generate_speech(
    client: VoiceClient, segments: list[SpeechText], reply: Path, directory: Path, ffmpeg: str,
) -> None:
    """Render native-language runs separately, retaining only the final joined MP3."""
    if not segments or any(not part.text.strip() or len(part.text) > 5000 for part in segments):
        raise VoiceTestError("TTS requires nonempty text of at most 5,000 characters per language run.")
    for index, segment in enumerate(segments):
        destination = reply if len(segments) == 1 else directory / f"speech-{index:06d}.mp3"
        client.download_audio(client.synthesize(segment.text, segment.language), destination)
    if len(segments) == 1:
        return
    playlist = directory / "tts-concat.txt"
    playlist.write_text("".join(
        f"file 'speech-{index:06d}.mp3'\n" for index in range(len(segments))
    ), encoding="ascii")
    with client.log.measure("audio_merge"):
        with (directory / "ffmpeg-tts.log").open("wb") as errors:
            try:
                result = subprocess.run([
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-f", "concat", "-i", str(playlist), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "libmp3lame", "-b:a", "64k", str(reply),
                ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                    timeout=MAX_RECORD_SECONDS * 2)
            except subprocess.TimeoutExpired:
                raise VoiceTestError("FFmpeg voice joining timed out.") from None
        if result.returncode != 0 or not reply.is_file() or reply.stat().st_size == 0:
            raise VoiceTestError("FFmpeg could not join the generated speech.")


def run_voice_test(
    client: VoiceClient, directory: Path, source: str | None, target: str | None,
    device: str | None, ffmpeg: str, ffplay: str | None, decoding: str, auth_mode: str = "bearer",
    *, recording: Path, reply: Path, input_file: Path | None = None,
    input_preparer: Callable[[str, Path, Path, Path], list[Path]] | None = None,
) -> None:
    """Transcribe and translate; a non-None player opts into synthesis and playback."""
    recordings = [recording]
    stopped = time.perf_counter()
    if input_file is not None:
        print(f"Input recording: {input_file}")
        with client.log.measure("input_prepare", source=source):
            if input_preparer is None:
                prepare_input_mp3(ffmpeg, input_file, recording, directory)
            else:
                recordings = input_preparer(ffmpeg, input_file, recording, directory)
                if not recordings:
                    raise VoiceTestError("Input preparation produced no audio parts.")
    client.connect()
    client.authenticate(auth_mode)
    if input_file is None:
        if not device:
            raise VoiceTestError("An input device or input file is required.")
        input("press enter to start voice translation..")
        with client.log.measure("recording", source=source):
            stopped = record_mp3(ffmpeg, device, recording, directory)
    transcripts = []
    speech: list[SpeechText] = []
    languages: list[str] = []
    for number, audio in enumerate(recordings, 1):
        if len(recordings) > 1:
            print(f"Transcribing part {number}/{len(recordings)} (part-local timestamps and speaker IDs).")
        transcripts.append(client.transcribe(audio, source, decoding))
        speech.extend(client.speech_segments)
        for language in client.detected_languages:
            if language not in languages:
                languages.append(language)
    text = " ".join(transcripts)
    print(f"Transcription ({', '.join(languages) or source or 'auto-detect'}): {text}")
    output = translate_segments(client, speech, target)
    translated = " ".join(part.text for part in output)
    print(f"Translation ({target}): {translated}" if target
          else f"Original-language text: {translated}")
    if ffplay is not None:
        generate_speech(client, output, reply, directory, ffmpeg)
    # File mode starts at preparation; microphone mode starts at the stop key.
    client.log.write("response_ready", (time.perf_counter() - stopped) * 1000, outcome="ok")
    if ffplay is not None:
        with client.log.measure("playback"):
            play_mp3(ffplay, reply, directory)


def positive_timeout(value: str) -> float:
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite positive number")
    return timeout


def main(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None,
    client_factory: Callable[[str, str, TimingLog, argparse.Namespace], VoiceClient] | None = None,
    input_preparer: Callable[[str, Path, Path, Path], list[Path]] | None = None,
) -> int:
    if parser is None:
        parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGET_LANGUAGES,
                        help="Optional output language; omit to preserve each speech language.")
    parser.add_argument("--source", choices=ASR_LANGUAGES,
                        help="Optional ASR language override; omit for automatic language detection.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input-device", help="Exact Windows DirectShow microphone name.")
    inputs.add_argument("--input-file", type=Path, help="Local recording to transcribe instead of a microphone.")
    inputs.add_argument("--list-devices", action="store_true")
    parser.add_argument(
        "--auth-mode", choices=("bearer", "refresh"), default="bearer",
        help="Use BOTHLALE_API_TOKEN, or explicitly exchange BOTHLALE_API_KEY in refresh mode.",
    )
    parser.add_argument("--decoding", choices=("lm", "beam", "greedy"), default="lm",
                        help="Synchronous ASR only; omit for async provider-managed decoding.")
    parser.add_argument("--timeout", type=positive_timeout, default=120.0,
                        help="Per-network-operation timeout in seconds (default: 120).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data",
                        help="Saved audio and console-log folder (default: repository data).")
    parser.add_argument("--nolog", action="store_true",
                        help="Use temporary files only; retain no audio or logs from this run.")
    parser.add_argument("--env-file", type=Path,
                        help="Environment file to load (default: repository .env); shell values take precedence.")
    parser.add_argument("--generate-voice", action="store_true",
                        help="Generate, download and play translated speech (default: off).")
    args = parser.parse_args(argv)
    if not args.list_devices and not (args.input_device or args.input_file):
        parser.error("--input-device or --input-file is required unless --list-devices is used")
    with ExitStack() as stack:
        client = None
        directory = None
        try:
            if sys.platform != "win32" and args.input_file is None:
                raise VoiceTestError("This microphone test requires Windows DirectShow.")
            if args.input_file is not None:
                args.input_file = args.input_file.resolve()
                if not args.input_file.is_file() or args.input_file.stat().st_size == 0:
                    raise VoiceTestError("The input file must be an existing, nonempty local audio file.")
            env_file = ROOT / ".env" if args.env_file is None else args.env_file.resolve()
            if args.env_file is not None and not env_file.is_file():
                raise VoiceTestError("The selected environment file must already exist.")
            load_dotenv(env_file, override=False)
            credential_name = "BOTHLALE_API_TOKEN" if args.auth_mode == "bearer" else "BOTHLALE_API_KEY"
            credential = os.getenv(credential_name, "")
            org = os.getenv("BOTHLALE_ORG_ID", "")
            if not args.list_devices and (not credential.strip() or not org.strip()):
                raise VoiceTestError(
                    f"Set {credential_name} and BOTHLALE_ORG_ID in the selected environment file "
                    "(default: repository .env) or the environment."
                )
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise VoiceTestError("FFmpeg is missing. Install FFmpeg and add its bin directory to PATH.")
            if args.list_devices:
                print("\n".join(list_audio_devices(ffmpeg)))
                return 0
            ffplay = shutil.which("ffplay") if args.generate_voice else None
            if args.generate_voice and not ffplay:
                raise VoiceTestError("FFplay is missing. Install an FFmpeg build that includes ffplay.")
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="botlhale-voice-")))
            if args.nolog:
                recording, reply = directory / "recording.mp3", directory / "reply.mp3"
            else:
                recording, reply, console_path = reserve_run_files(
                    args.output_dir.resolve(), args.source, args.target
                )
                console = stack.enter_context(console_path.open("a", encoding="utf-8"))
                stack.enter_context(redirect_stdout(ConsoleTee(sys.stdout, console)))
                stack.enter_context(redirect_stderr(ConsoleTee(sys.stderr, console)))
                print(f"Recording: {recording}")
                if args.generate_voice:
                    print(f"Generated speech: {reply}")
                print(f"Console log: {console_path}")
            log = TimingLog(None)
            print("Temporary files only; nothing will be retained." if args.nolog
                  else "Audio and console output will be retained in the data folder.")
            print("The recording and text will be sent to Botlhale. Use non-sensitive test speech.")
            client = (VoiceClient(credential, org, log, args.timeout) if client_factory is None
                      else client_factory(credential, org, log, args))
            run_voice_test(
                client, directory, args.source, args.target, args.input_device,
                ffmpeg, ffplay, args.decoding, args.auth_mode, recording=recording, reply=reply,
                input_file=args.input_file,
                **({"input_preparer": input_preparer} if input_preparer is not None else {}),
            )
            if args.generate_voice:
                print("PASS: voice round trip and playback completed; assess accuracy and naturalness by ear.")
            elif args.target is not None:
                print("PASS: transcription and translation completed (no voice readout).")
            else:
                print("PASS: transcription completed in the original languages (no voice readout).")
            return 0
        except KeyboardInterrupt:
            print("\nVoice test cancelled.", file=sys.stderr)
            return 130
        except (VoiceTestError, OSError, EOFError, subprocess.SubprocessError) as exc:
            message = str(exc) if isinstance(exc, VoiceTestError) else type(exc).__name__
            print(f"Voice test failed: {message}", file=sys.stderr)
            if directory is not None:
                for name in ("ffmpeg-recording.log", "ffmpeg-input.log", "ffmpeg-split.log",
                             "ffmpeg-tts.log", "ffplay.log"):
                    diagnostic = directory / name
                    if diagnostic.is_file():
                        print(diagnostic.read_text(encoding="utf-8", errors="replace")[:4000],
                              file=sys.stderr)
            return 1
        finally:
            if client is not None:
                client.close()


if __name__ == "__main__":
    raise SystemExit(main())
