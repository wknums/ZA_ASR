"""Private local Streamlit demo reusing the Botlhale voice utilities."""

import base64
import math
import os
import shutil
import subprocess
import sys
import time
import weakref
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import test_botlhale_voice as voice
from scripts import test_botlhale_voice_async as async_voice

LANGUAGES = {
    "af-ZA": "Afrikaans", "en-ZA": "English", "nr-ZA": "isiNdebele",
    "nso-ZA": "Sepedi", "ss-ZA": "siSwati", "st-ZA": "Sesotho",
    "tn-ZA": "Setswana", "xh-ZA": "isiXhosa", "zu-ZA": "isiZulu",
    "ts-ZA": "itsonga (Tsonga)", "ve-ZA": "Tshivenda",
}
AUDIO_TYPES = ("wav", "mp3", "m4a", "flac", "ogg", "aac", "mp4", "wma", "webm")


@dataclass(frozen=True)
class Settings:
    mode: str = "Sync"
    env_file: Path = ROOT / ".env"
    source: str | None = None
    target: str | None = None
    auth_mode: str = "bearer"
    timeout: float = 120.0
    decoding: str = "lm"
    diarization: bool = True
    poll_interval: float = 2.0
    asr_timeout: float = async_voice.DEFAULT_ASR_TIMEOUT
    generate_voice: bool = False


@dataclass
class Result:
    transcript: str
    translation: str
    settings: Settings
    segments: list[dict[str, object]] = field(default_factory=list)
    timings: list[dict[str, object]] = field(default_factory=list)
    audio: bytes | None = None
    detected_languages: list[str] = field(default_factory=list)


class Recording:
    def __init__(self, ffmpeg: str, device: str) -> None:
        with ExitStack() as stack:
            workspace = TemporaryDirectory(prefix="botlhale-streamlit-recording-")
            stack.callback(workspace.cleanup)
            directory = Path(workspace.name)
            self.audio_path = directory / "recording.mp3"
            self.process = voice.start_recording(ffmpeg, device, self.audio_path, directory)
            stack.callback(voice.close_recording, self.process)
            self._cleanup = weakref.finalize(self, self._release, self.process, workspace)
            stack.pop_all()

    @staticmethod
    def _release(process: subprocess.Popen[bytes], workspace: TemporaryDirectory) -> None:
        try:
            voice.close_recording(process)
        finally:
            workspace.cleanup()

    def stop(self) -> bytes:
        try:
            voice.stop_recording(self.process, self.audio_path)
            return self.audio_path.read_bytes()
        finally:
            self.close()

    def close(self) -> None:
        self._cleanup()


class DemoTimingLog(voice.TimingLog):
    """Keep only safe timing metadata in this run, without global stdout capture."""

    def __init__(self) -> None:
        super().__init__(None)
        self.events: list[dict[str, object]] = []

    def write(self, operation: str, duration_ms: float, **metadata: object) -> None:
        self.events.append({
            "operation": operation, "duration_ms": round(duration_ms, 3),
            **{name: metadata[name] for name in ("outcome", "http_status") if name in metadata},
        })


def credentials(env_file: Path, auth_mode: str) -> tuple[str, str]:
    """Do not load dotenv into global state: Streamlit reruns may select another profile."""
    path = env_file if env_file.is_absolute() else ROOT / env_file
    if not path.is_file():
        raise voice.VoiceTestError("The selected environment file must exist.")
    if auth_mode not in ("bearer", "refresh"):
        raise voice.VoiceTestError("Choose bearer or refresh authentication.")
    settings = dotenv_values(path, interpolate=False)
    name = "BOTHLALE_API_TOKEN" if auth_mode == "bearer" else "BOTHLALE_API_KEY"
    credential = os.environ.get(name, settings.get(name) or "").strip()
    org = os.environ.get("BOTHLALE_ORG_ID", settings.get("BOTHLALE_ORG_ID") or "").strip()
    if not credential or not org:
        raise voice.VoiceTestError(f"Set {name} and BOTHLALE_ORG_ID in the selected file or environment.")
    return credential, org


def run_audio(
    audio: bytes, suffix: str, settings: Settings,
    progress: Callable[[str], None] | None = None,
) -> Result:
    """Use the utilities' clients/preparation, but return speech for browser playback."""
    if not audio or suffix.lower().lstrip(".") not in AUDIO_TYPES:
        raise voice.VoiceTestError("Choose a nonempty supported audio file.")
    if (settings.mode not in ("Sync", "Async")
            or (settings.source is not None and settings.source not in voice.ASR_LANGUAGES)
            or (settings.target is not None and settings.target not in voice.TARGET_LANGUAGES)):
        raise voice.VoiceTestError("Choose a supported mode and input/output language.")
    if any(not math.isfinite(value) or value <= 0 for value in (
        settings.timeout, settings.poll_interval, settings.asr_timeout,
    )):
        raise voice.VoiceTestError("Timeouts and polling intervals must be positive finite numbers.")
    credential, org = credentials(settings.env_file, settings.auth_mode)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise voice.VoiceTestError("FFmpeg is missing from PATH.")
    log = DemoTimingLog()
    async_client = (async_voice.AsyncVoiceClient(
        credential, org, log, settings.timeout, diarization=settings.diarization,
        poll_interval=settings.poll_interval, max_wait=settings.asr_timeout,
    ) if settings.mode == "Async" else None)
    client = (async_client if async_client is not None
              else voice.VoiceClient(credential, org, log, settings.timeout))
    started = time.perf_counter()
    try:
        with TemporaryDirectory(prefix="botlhale-streamlit-") as name:
            directory = Path(name)
            original, recording = directory / ("upload" + suffix.lower()), directory / "recording.mp3"
            original.write_bytes(audio)
            if progress:
                progress("Preparing audio...")
            with log.measure("input_prepare"):
                if settings.mode == "Async":
                    parts = async_voice.prepare_async_input(ffmpeg, original, recording, directory)
                else:
                    voice.prepare_input_mp3(ffmpeg, original, recording, directory)
                    parts = [recording]
            if not parts:
                raise voice.VoiceTestError("Input preparation produced no audio parts.")
            client.connect()
            client.authenticate(settings.auth_mode)
            transcripts = []
            speech_parts: list[voice.SpeechText] = []
            languages: list[str] = []
            segments: list[dict[str, object]] = []
            for index, part in enumerate(parts, 1):
                if progress:
                    progress(f"Transcribing part {index}/{len(parts)}...")
                transcripts.append(client.transcribe(
                    part, settings.source, "lm" if settings.mode == "Async" else settings.decoding,
                ))
                speech_parts.extend(client.speech_segments)
                for language in client.detected_languages:
                    if language not in languages:
                        languages.append(language)
                if async_client is not None:
                    segments.extend({"part": index, **asdict(segment)} for segment in async_client.segments)
            transcript = " ".join(transcripts)
            if progress:
                progress("Translating..." if settings.target else "Keeping original languages...")
            output = voice.translate_segments(client, speech_parts, settings.target)
            translation = " ".join(part.text for part in output)
            speech = None
            if settings.generate_voice:
                if progress:
                    progress("Generating voice...")
                reply = directory / "reply.mp3"
                voice.generate_speech(client, output, reply, directory, ffmpeg)
                speech = reply.read_bytes()
            log.write("total", (time.perf_counter() - started) * 1000, outcome="ok")
            return Result(transcript, translation, settings, segments, log.events,
                          speech, detected_languages=languages)
    finally:
        client.close()


def run_text_speech(text: str, language: str, settings: Settings) -> bytes:
    if not text.strip() or len(text) > 5000:
        raise voice.VoiceTestError("TTS requires nonempty text of at most 5,000 characters.")
    if language not in voice.TARGET_LANGUAGES:
        raise voice.VoiceTestError("Choose a supported speech language.")
    if not math.isfinite(settings.timeout) or settings.timeout <= 0:
        raise voice.VoiceTestError("Network timeout must be a positive finite number.")
    credential, org = credentials(settings.env_file, settings.auth_mode)
    client = voice.VoiceClient(credential, org, DemoTimingLog(), settings.timeout)
    try:
        with TemporaryDirectory(prefix="botlhale-streamlit-tts-") as name:
            reply = Path(name) / "voice.mp3"
            client.connect()
            client.authenticate(settings.auth_mode)
            client.download_audio(client.synthesize(text, language), reply)
            return reply.read_bytes()
    finally:
        client.close()


def speech_save_as_html(audio: bytes) -> str:
    template = Path(__file__).with_name("save_speech.html").read_text(encoding="utf-8")
    return template.replace("__AUDIO_BASE64__", base64.b64encode(audio).decode("ascii"))


def text_to_speech_controls(settings: Settings) -> None:
    import streamlit as st

    with st.expander("Text to speech"):
        st.caption("Enter text in the selected language. This generates speech directly, "
                   "without transcription or translation, and does not require FFmpeg.")
        with st.form("text_speech_input"):
            text = st.text_area("Text to speak", height=160, max_chars=5000)
            language = st.selectbox(
                "Speech language", list(voice.TARGET_LANGUAGES),
                index=voice.TARGET_LANGUAGES.index("en-ZA"),
                format_func=lambda code: f"{LANGUAGES[code]} ({code})",
            )
            submitted = st.form_submit_button("Generate speech", type="primary")
        if submitted:
            st.session_state.pop("text_speech_result", None)
            with st.status("Generating speech...", expanded=True) as status:
                try:
                    audio = run_text_speech(text, language, settings)
                except (voice.VoiceTestError, OSError, UnicodeError, subprocess.SubprocessError) as exc:
                    status.update(label="Speech generation failed", state="error")
                    st.error(str(exc) if isinstance(exc, voice.VoiceTestError)
                             else f"Local speech/configuration operation failed ({type(exc).__name__}).")
                else:
                    st.session_state["text_speech_result"] = (language, audio)
                    status.update(label="Speech generation complete", state="complete")
        if "text_speech_result" in st.session_state:
            if st.button("Clear generated speech"):
                st.session_state.pop("text_speech_result", None)
            else:
                result_language, audio = st.session_state["text_speech_result"]
                st.caption(f"Generated speech: {LANGUAGES[result_language]} ({result_language}).")
                st.audio(audio, format="audio/mpeg")
                save_html = speech_save_as_html(audio)
                if hasattr(st, "iframe"):
                    st.iframe(save_html, height=130, tab_index=0)
                else:
                    import streamlit.components.v1 as components

                    components.html(save_html, height=130, tab_index=0)
                st.caption("Save As opens a folder and filename picker in Chrome or Edge "
                           "on localhost or HTTPS; it does not download automatically.")
                st.caption("Generated speech remains in this session until cleared. "
                           "Downloaded files remain on your device.")


def microphone_controls() -> None:
    import streamlit as st

    st.caption("Records from this Windows server's audio input, not the browser's microphone.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        st.error("FFmpeg is missing from PATH.")
        return
    recording = st.session_state.get("voice_recording")
    refresh = st.button("Refresh audio inputs", disabled=recording is not None)
    if "voice_devices" not in st.session_state or refresh:
        st.session_state["voice_devices"] = []
        st.session_state.pop("voice_device_error", None)
        try:
            st.session_state["voice_devices"] = voice.list_audio_devices(ffmpeg)
        except (voice.VoiceTestError, OSError, UnicodeError, subprocess.SubprocessError) as exc:
            st.session_state["voice_device_error"] = (
                str(exc) if isinstance(exc, voice.VoiceTestError)
                else f"Audio-input discovery failed ({type(exc).__name__})."
            )
    if "voice_device_error" in st.session_state:
        st.error(st.session_state["voice_device_error"])
        return
    device = st.selectbox("Microphone / audio input", st.session_state["voice_devices"],
                          disabled=recording is not None)
    finished = recording is not None and recording.process.poll() is not None
    active = recording is not None and not finished
    st.markdown("""
        <style>
        .st-key-voice_record_control button { width: 180px; max-width: 100%; }
        .st-key-voice_record_control button[kind="primary"] {
            background-color: #d32f2f;
            border-color: #d32f2f;
            color: #fff;
        }
        </style>
    """, unsafe_allow_html=True)
    with st.container(key="voice_record_control"):
        toggle = st.button(
            "Stop recording" if active else "Start recording", key="voice_record_toggle",
            type="primary" if active else "secondary",
            disabled=finished or (recording is None and device is None),
        )
    if toggle or finished:
        st.session_state.pop("voice_recording_error", None)
        try:
            if recording is None:
                if device is None:
                    raise voice.VoiceTestError("Choose an audio input before recording.")
                st.session_state.pop("voice_recorded_audio", None)
                with st.spinner("Opening audio input..."):
                    st.session_state["voice_recording"] = Recording(ffmpeg, device)
            else:
                st.session_state.pop("voice_recording", None)
                st.session_state["voice_recorded_audio"] = recording.stop()
        except (voice.VoiceTestError, OSError, UnicodeError, subprocess.SubprocessError) as exc:
            st.session_state["voice_recording_error"] = (
                str(exc) if isinstance(exc, voice.VoiceTestError)
                else f"Local recording failed ({type(exc).__name__})."
            )
        st.rerun()
    if "voice_recording_error" in st.session_state:
        st.error(st.session_state["voice_recording_error"])
    if recording is not None:
        st.info("Recording has started. Speak now, then select Stop recording. "
                "Recording stops automatically after 10 minutes.")
    elif "voice_recorded_audio" in st.session_state:
        st.audio(st.session_state["voice_recorded_audio"], format="audio/mpeg")
        if st.button("Discard recording"):
            st.session_state.pop("voice_recorded_audio", None)
            st.rerun()


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Botlhale.ai api voice demo", page_icon=":microphone:", layout="wide")
    st.title("Botlhale.ai api voice demo")
    st.caption("Local demo using the existing synchronous and asynchronous voice utilities.")
    with st.sidebar:
        st.header("Configuration")
        mode = st.radio("ASR mode", ["Sync", "Async"])
        env_file = st.text_input("Environment file", value=str(ROOT / ".env"),
                                 help="Repository-relative or absolute path. Existing shell values take precedence.")
        auth_mode = st.selectbox("Authentication", ["bearer", "refresh"])
        timeout = st.number_input("Network timeout (seconds)", min_value=1.0, value=120.0)
        generate = st.checkbox("Generate voice", value=False,
                               help="Generate an MP3 and play it in this browser. Does not require FFplay.")
        decoding, diarization, poll, deadline = "lm", True, 2.0, async_voice.DEFAULT_ASR_TIMEOUT
        if mode == "Sync":
            decoding = st.selectbox("ASR decoding", ["lm", "beam", "greedy"])
        else:
            diarization = st.checkbox("Speaker diarization", value=True)
            poll = st.number_input("Polling interval (seconds)", min_value=0.1, value=2.0)
            deadline = st.number_input("ASR timeout per part (seconds)", min_value=1.0,
                                       value=async_voice.DEFAULT_ASR_TIMEOUT)
            st.info("Note: Files over 10 minutes are split into temporary parts of at most 9:59. "
                    "Speaker IDs and timestamps are local to each part. ")
        st.caption("Audio input requires FFmpeg; async file mode also requires FFprobe. "
                   "No audio or result files are retained on disk.")

    st.warning("Audio and text are sent to Botlhale. Use non-sensitive demo recordings. "
               "This app is local-only; do not expose it on a public interface.")
    input_mode = st.radio("Audio input", ["Upload file", "Record microphone"], horizontal=True,
                          disabled="voice_recording" in st.session_state)
    if input_mode == "Record microphone":
        st.fragment(run_every=0.5 if "voice_recording" in st.session_state else None)(
            microphone_controls
        )()
    with st.form("voice_input"):
        upload = (st.file_uploader("Input audio file", type=list(AUDIO_TYPES))
                  if input_mode == "Upload file" else None)
        if upload is None and st.session_state.get("voice_recorded_audio"):
            st.caption("No file is selected; Transcribe audio will use your recorded clip.")
        left, right = st.columns(2)
        label = lambda code: f"{LANGUAGES[code]} ({code})"
        source = left.selectbox("Input language", [None, *voice.ASR_LANGUAGES],
                                format_func=lambda code: "Auto-detect" if code is None else label(code))
        target = right.selectbox("Output language", [None, *voice.TARGET_LANGUAGES],
                                 format_func=lambda code: "Keep original languages" if code is None else label(code))
        st.caption("Input defaults to automatic language detection. With no output language, "
                   "text and optional voice retain each segment's original language.")
        submitted = st.form_submit_button("Transcribe audio", type="primary",
                                         disabled="voice_recording" in st.session_state)
    if submitted:
        st.session_state.pop("voice_result", None)
        audio = upload.getvalue() if upload is not None else st.session_state.get("voice_recorded_audio")
        suffix = Path(upload.name).suffix if upload is not None else ".mp3"
        if not audio:
            st.error("Select an input audio file first." if input_mode == "Upload file"
                     else "Record audio and select Stop recording first.")
        else:
            settings = Settings(
                mode, Path(env_file), source, target, auth_mode, timeout, decoding,
                diarization, poll, deadline, generate,
            )
            with st.status("Running voice test...", expanded=True) as status:
                message = st.empty()
                try:
                    result = run_audio(audio, suffix, settings, progress=message.write)
                except (voice.VoiceTestError, OSError, UnicodeError, subprocess.SubprocessError) as exc:
                    status.update(label="Voice test failed", state="error")
                    st.error(str(exc) if isinstance(exc, voice.VoiceTestError)
                             else f"Local audio/configuration operation failed ({type(exc).__name__}).")
                else:
                    st.session_state["voice_result"] = result
                    status.update(label=("Transcription and translation complete"
                                         if settings.target else "Transcription complete"),
                                  state="complete")
    if st.button("Clear results"):
        st.session_state.pop("voice_result", None)
    if "voice_result" in st.session_state:
        result = st.session_state["voice_result"]
        st.caption(f"Last completed run: {result.settings.mode}, "
                   f"{result.settings.source or 'auto-detect'} -> "
                   f"{result.settings.target or 'original languages'}.")
        st.caption("Detected speech languages: " + (
            ", ".join(f"{LANGUAGES[code]} ({code})" for code in result.detected_languages)
            or "not reported by provider (using explicit source override)"
        ))
        left, right = st.columns(2)
        left.subheader("Transcription")
        left.code(result.transcript, language=None, wrap_lines=True)
        left.download_button(
            "Download transcription", data=result.transcript.encode("utf-8"),
            file_name="transcription.txt", mime="text/plain; charset=utf-8",
            on_click="ignore",
        )
        right.subheader("Translation" if result.settings.target else "Original-language text")
        right.code(result.translation, language=None, wrap_lines=True)
        right.download_button(
            "Download translation" if result.settings.target else "Download original-language text",
            data=result.translation.encode("utf-8"),
            file_name="translation.txt" if result.settings.target else "original-language.txt",
            mime="text/plain; charset=utf-8", on_click="ignore",
        )
        st.caption("Use the copy icon at the top-right of each text box to copy its contents "
                   "to the clipboard. Downloads save the respective text as a UTF-8 .txt file.")
        if result.audio is not None:
            st.audio(result.audio, format="audio/mpeg")
        if result.segments:
            with st.expander("Transcript segments (part-local timestamps and speaker IDs)"):
                st.dataframe(result.segments, hide_index=True)
        with st.expander("Timings"):
            st.dataframe(result.timings, hide_index=True)
        st.caption("Results remain in this browser session until cleared. "
                   "The underlying utilities may print transcripts to the local server console.")
    text_to_speech_controls(Settings(env_file=Path(env_file), auth_mode=auth_mode, timeout=timeout))


if __name__ == "__main__":
    main()
