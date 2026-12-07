# ZA_ASR

This repo provides a few standalone speech recognition, optional translation, and optional speech
generation demonstration utilities using  Botlhale.ai APIs Bothlale.ai is a Microsoft Partner with speech and language technology solutions developed in South Africa for the African market. 
This repository contains two voice CLIs, token-refresh CLI,
their small shared helper, a local Streamlit UI, and focused offline tests.


## Requirements and installation

- Python 3.11 or newer and Git. The tested runtime is Python 3.11.
- FFmpeg on `PATH`. Async file processing also requires FFprobe.
- FFplay only for CLI `--generate-voice` playback.
- Botlhale.ai credentials and access to the selected ASR/translation/TTS services.
- Windows for DirectShow microphone recording; file input works without DirectShow.

### 1. Install system tools (Windows)

In PowerShell on Windows 10/11, install any missing tools with
[WinGet](https://learn.microsoft.com/windows/package-manager/winget/).
If `winget` is unavailable, install or update **App Installer** from the Microsoft
Store first.

```powershell
winget install --id Python.Python.3.11 --exact --source winget
winget install --id Git.Git --exact --source winget
winget install --id Gyan.FFmpeg --exact --source winget
```

Python 3.11 matches the tested runtime. Git for Windows includes Git Bash, which
is also needed for the Windows offline tests. The FFmpeg package includes
`ffmpeg`, `ffprobe`, and `ffplay`; no separate FFprobe or FFplay install is needed.

Close and reopen PowerShell (or restart VS Code if using its terminal) so the
updated `PATH` is loaded, then verify:

```powershell
py -3.11 --version
git --version
ffmpeg -version
ffprobe -version
ffplay -version
```

For manual installation, use [Python for Windows](https://www.python.org/downloads/windows/),
[Git for Windows](https://gitforwindows.org/), and
[FFmpeg Windows builds](https://www.gyan.dev/ffmpeg/builds/). Enable the Python
launcher and Python/Git `PATH` options in their installers. Extract FFmpeg and add
its `bin` directory to your user `PATH`, then reopen the terminal and run the
checks above.

### 2. Clone the repository

In PowerShell, from the folder where you want to keep the project:

```powershell
git clone https://github.com/wknums/ZA_ASR.git
Set-Location .\ZA_ASR
```

Run the remaining setup and usage commands from this repository root.

### 3. Create the Python environment

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements.lock.txt
Copy-Item .env_example .env
```

If using another Python 3.11+ installation, replace `py -3.11` with its executable
(for example, `python`). The commands use the virtual environment directly, so
activation and PowerShell execution-policy changes are not required. Optional
Streamlit and test dependencies are installed in the sections below.

### 4. Configure service access

Obtain credentials and access to the required services from Botlhale.ai; these
are not installed by `pip` or WinGet.

Edit the ignored `.env` locally. No credentials or deployment configuration are
included. The only supported environment variables are:

| Variable | Required for |
| --- | --- |
| `BOTHLALE_ORG_ID` | ASR, translation, and TTS |
| `BOTHLALE_API_TOKEN` | Default `bearer` authentication |
| `BOTHLALE_API_KEY` | `--auth-mode refresh` or the token-refresh utility |

The provider's historical `BOTHLALE_` spelling is intentional. Use a bearer token
or a refresh key for the chosen mode; both are not required. The refresh utility
requires only the key and writes the resulting bearer token into the same file.
CLI and UI process-environment values take precedence over file values; token
refresh deliberately reads the selected file instead.

## Command-line utilities

Transcribe an existing recording, retaining its original language(s):

```powershell
.\.venv\Scripts\python.exe scripts\test_botlhale_voice.py --input-file C:\audio\sample.wav
```

Translate into isiZulu, optionally generating and playing speech:

```powershell
.\.venv\Scripts\python.exe scripts\test_botlhale_voice.py  --input-file C:\audio\sample.wav --target zu-ZA --generate-voice
```

Async ASR enables speaker diarization by default:

```powershell
.\.venv\Scripts\python.exe scripts\test_botlhale_voice_async.py --input-file C:\audio\sample.wav --asr-timeout 900
```

Async files over ten minutes are split into temporary parts of at most 9:59.
Parts run sequentially; timestamps and speaker labels are local to each part.
The first status check waits ten seconds after upload, within the per-part
deadline; later checks default to two-second intervals. Queueing 404s and unknown
nonempty statuses are retried until the deadline. Use `--no-diarization` to disable
speaker labels. Non-default `--decoding` values are synchronous-only.

List Windows microphones, then pass the exact listed name:

```powershell
.\.venv\Scripts\python.exe scripts\test_botlhale_voice.py --list-devices
.\.venv\Scripts\python.exe scripts\test_botlhale_voice.py --input-device "Microphone name"
```

Microphone recording stops on Enter or after ten minutes. Input language is
auto-detected unless `--source` is supplied. Missing language metadata fails
explicitly rather than guessing; select a source override when necessary.
ASR supports `af-ZA`, `en-ZA`, `nr-ZA`, `nso-ZA`, `ss-ZA`, `st-ZA`, `tn-ZA`,
`xh-ZA`, and `zu-ZA`; translation/TTS targets also include `ts-ZA` and `ve-ZA`.
TTS accepts at most 5,000 characters per output-language run, or for the whole
translation when a target is selected. Prepared ASR uploads are limited to 25 MB.

All CLIs accept `--env-file`; voice CLIs also accept `--auth-mode refresh`.
Audio and console logs normally go into the ignored `data` directory. Use
`--nolog` to retain no audio or logs, or `--output-dir` to choose another folder
(keep private output outside version control). Run any CLI with `--help` for
the complete options.

### Refresh an access token

```powershell
.\.venv\Scripts\python.exe scripts\botlhale_token_refresh.py --env-file .env
```

This utility was extracted from `refresh_botlhale_token.py` and uses the requested
`botlhale_token_refresh.py` name here. It keeps the reusable key and replaces only
`BOTHLALE_API_TOKEN`. The selected file must already exist, be Git-ignored, and
be untracked. Git must be available; failed privacy checks prevent network calls.
The token is never printed. Restart consumers or reload their environment after
refreshing; existing shell token values otherwise continue to take precedence.

## Local UI

Install optional UI dependencies into the root environment and start on loopback:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\.local\botlhale-voice-demo\requirements.txt -c requirements.lock.txt
.\.venv\Scripts\python.exe -m streamlit run .\.local\botlhale-voice-demo\app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. Choose Sync/Async and either upload audio or select
**Record microphone**, choose a Windows audio input from the dropdown, and use
the single **Start recording** / **Stop recording** toggle. It turns red only
once recording is active. Recording uses the server machine's
DirectShow inputs (the same as the CLI), stops automatically after 10 minutes,
and can be previewed before transcription. Optionally select input/output
languages and voice generation. Relative environment-file paths are
repository-relative. Streamlit defaults to 200 MB per uploaded file. The UI
retains results in session memory, not a shared disk history, and uses temporary
working audio. See the [UI README](.local/botlhale-voice-demo/README.md).

The **Text to speech** panel also generates speech directly from up to 5,000
characters of typed or pasted text in a selected language. Preview the audio and
select **Save speech MP3 as...** to choose a folder and filename in Chrome or Edge
on localhost or HTTPS. No automatic download occurs. This option uses the sidebar's
credentials and network timeout without requiring audio input, ASR, or FFmpeg.

Audio and text are sent to Botlhale and its upload/download storage endpoints.
Use non-sensitive recordings only. Logs can contain transcripts and local paths.
Do not expose the UI on a public interface. Real `.env` files, virtual environments,
audio files, and generated output must remain ignored and untracked.

## Offline tests and dependency audit

The lock file resolves the full development/UI graph, including auditing and
packaging tools; the CLI-only install above remains minimal.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -q
.\.venv\Scripts\python.exe -m unittest discover `
  -s .\.local\botlhale-voice-demo -p "test_*.py" -q
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip_audit
```

Tests use synthetic data and mocked provider responses; they require no live
credentials, microphone, or billable provider calls. Git Bash is required on
Windows for the retained Bash-launcher tests. Before changing dependencies or
publishing, audit all resolved runtime/development packages against current
advisories and block on medium-or-higher findings or incomplete audit results.
Keep detailed audit reports under the ignored `.audit` directory.

Verified on 2026-11-26 with Python 3.11: 93 offline tests passed, Streamlit
health/homepage checks returned HTTP 200 on loopback, and `pip check` passed.
`pip_audit --strict` covered all 58 installed runtime/UI/development packages
with no skipped packages or known vulnerabilities. Exact audited versions are
in `requirements.lock.txt`. Live provider requests were not performed.

## License

This project is open source under the [MIT License](LICENSE).
