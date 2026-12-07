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
timeouts, and optional speech generation. Choose **Upload file** or
**Record microphone**. For recording, select a **Microphone / audio input** from
the dropdown (use **Refresh audio inputs** after connecting a device), then
select **Start recording**. The same button becomes a red **Stop recording**
button in the same position only after microphone startup succeeds. Select it
again to stop; it then returns to **Start recording**. This uses the same Windows
DirectShow audio inputs as the CLI on the machine running Streamlit, not the
browser's microphone. Windows and FFmpeg with DirectShow support are required;
uploading files remains available on other platforms.

Preview the recording in the browser, optionally override the input language or
choose a translation language, and select **Transcribe audio**. Recording does
not send audio to the provider until transcription is submitted. Both input
options work with Sync and Async ASR. **Discard recording** removes the recorded
audio from session memory; starting another recording replaces it.
When no file is selected, **Transcribe audio** uses the latest completed recording,
even if **Upload file** is selected. A selected uploaded file takes precedence.
No output-language selection preserves each segment's original language.
Generated speech plays in the browser; FFplay is not required.

For speech from typed or pasted text, expand **Text to speech**, enter up to
5,000 characters in **Text to speak**, choose the matching **Speech language**,
and select **Generate speech**. Preview the audio and use **Save speech MP3 as...**
to choose a folder and filename in the native Save As dialog (`voice.mp3` is only
the suggested name). This uses the sidebar's environment file,
authentication, and network timeout, but does not require an audio input,
transcription, translation, the **Generate voice** checkbox, or FFmpeg.
Text is sent to Botlhale only when **Generate speech** is submitted.
**Clear generated speech** removes this audio from session memory without
affecting transcription results. Saving does not regenerate speech.
The native Save As picker requires Chrome or Edge on localhost or HTTPS.
Unsupported browsers display an explanation instead of downloading automatically.
Cancelling the picker does not save a file.

Each result text box has a copy-to-clipboard icon in its top-right corner.
Use **Download transcription** or **Download translation** to save that result
as a separate UTF-8 `.txt` file. With no output language selected, the second
download is labeled **Download original-language text**. Copying or downloading
does not rerun transcription or translation. Downloaded files and clipboard
contents remain on your device after clearing the app's results.

Recording stops automatically after 10 minutes; audio is finalized and temporary
files are removed when stopped. Closing the browser while recording can leave
capture running until that limit or until Streamlit releases the session.
Session release also closes the recorder and removes its temporary files.
Completed recordings and results remain in server memory for the browser
session until discarded or cleared. Forced termination can prevent temporary-file cleanup.
The utilities may print transcripts to the server console. Closing the browser
does not cancel an in-flight provider job. Never expose this demo publicly.
