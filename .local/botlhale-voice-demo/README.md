# Botlhale voice demo

Local-only Streamlit UI for the standalone synchronous and asynchronous utilities.
See the [repository README](../../readme.md) for setup, credentials, examples,
tests, and dependency auditing. Unlike the original private directory, the source
files here are part of this repository; virtual environments remain ignored.

With the repository's root virtual environment installed:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\.local\botlhale-voice-demo\app.py `
  --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Run this command from the repository root. The retained `run.ps1` and `run.sh`
launchers instead use a dedicated `.venv` alongside `app.py`. To use them, create
that environment and install this directory's `requirements.txt` into it, with
the root `requirements.lock.txt` as constraints.

The sidebar selects sync/async ASR, an existing environment file, authentication,
timeouts, and optional speech generation. Upload audio, optionally override the
input language or choose a translation language, and select **Transcribe audio**.
No output-language selection preserves each segment's original language.
Generated speech plays in the browser; FFplay is not required.

Each result text box has a copy-to-clipboard icon in its top-right corner.
Use **Download transcription** or **Download translation** to save that result
as a separate UTF-8 `.txt` file. With no output language selected, the second
download is labeled **Download original-language text**. Copying or downloading
does not rerun transcription or translation. Downloaded files and clipboard
contents remain on your device after clearing the app's results.

Working audio is temporary. Results remain in server memory for the browser
session until cleared. Forced termination can prevent temporary-file cleanup.
The utilities may print transcripts to the server console. Closing the browser
does not cancel an in-flight provider job. Never expose this demo publicly.
