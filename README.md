# Transcription Pipeline

A simple service that accepts an audio file, transcribes it to text using
`faster-whisper`, and returns the result with per-segment timestamps.

## Quick start

```bash
pip install -r requirements.txt
# requires ffmpeg installed on the system (apt install ffmpeg / brew install ffmpeg)

# Run the API
uvicorn app.main:app --reload

# Or use the CLI directly on a local file
python cli.py path/to/audio.mp3
```

## API

**POST /transcribe** — multipart file upload. Returns immediately with a `job_id`:
```json
{ "job_id": "...", "status": "pending" }
```

**GET /transcriptions/{job_id}** — poll for status/result:
```json
{
  "job_id": "...",
  "status": "completed",
  "language": "en",
  "duration": 12.5,
  "segments": [
    { "start": 0.0, "end": 4.2, "text": "Hello, this is a test." }
  ]
}
```

**GET /health** — basic liveness check.

## Design decisions

**Why faster-whisper.** It's a CTranslate2 reimplementation of Whisper —
same accuracy, significantly faster and lower memory than the original
OpenAI implementation, and it returns segment-level timestamps natively.
This fit the brief (use any open-source STT library, focus on engineering
not training a model).

**Why async job + polling instead of a blocking endpoint.** Transcription
of longer files can take well beyond a typical HTTP timeout. The upload
endpoint returns a `job_id` immediately and a background task does the
actual work, so the client polls (or could instead provide a webhook URL)
rather than holding a connection open. In this exercise `BackgroundTasks`
stands in for what would be a real queue (Redis/RabbitMQ/SQS) and a pool
of separate worker processes in production — the job interface is the same
either way, so swapping the implementation later doesn't change the API
contract.

**Handling different audio formats.** Any upload that isn't already WAV is
normalized to 16kHz mono WAV via `ffmpeg` before being handed to the model
— this is the format Whisper-family models expect, and doing the
conversion as a single up-front step means the transcription code itself
never needs to branch on input format. Unsupported extensions are rejected
immediately at upload time with a 400, rather than failing deep inside the
pipeline.

**Handling long audio files.** faster-whisper's VAD (voice activity
detection) filtering is enabled, which skips silence and internally breaks
the audio into manageable spans — this also reduces hallucination on long
recordings. Combined with running the job in the background rather than
inline, this means long files don't block the API or require the entire
file to be processed in one synchronous call.

**Retries.** Each job retries up to 3 times with the failure reason logged
on each attempt before being marked `failed`. This distinguishes transient
failures (e.g. a momentary resource issue) from a genuinely bad/corrupt
file, which would fail consistently across retries and should surface to
the user rather than retry forever.

**Storage.** Audio is written to disk under `data/{job_id}/` (in
production this would be object storage like S3, referenced by key from a
database row rather than duplicated). Job status and results currently
live in an in-memory dict for simplicity — in production this would be a
Postgres table with columns for status, language, duration, and a
relation to a `segments` table, so jobs/results survive a restart and can
be queried.

**Concurrency.** Because the upload handler just saves the file and
enqueues a job, multiple uploads can land at once without blocking each
other — the queue (or BackgroundTasks here) absorbs the burst, and the
number of worker processes/threads consuming the queue is what's actually
tuned for throughput, independent of how many requests arrive
simultaneously.

## Tests

```bash
pytest
```

Tests mock `transcribe_audio` so they run quickly without needing a real
model download or `ffmpeg` present, while still exercising the API
contract (upload validation, job lifecycle, error handling, 404s).

## What's mocked / out of scope per the brief

- No real persistent database or object storage — local disk + in-memory
  dict stand in for them, with the seam (`storage.py`) kept narrow so
  swapping in S3/Postgres later doesn't touch the rest of the app.
- No auth/rate limiting — would add an API key check before `/transcribe`
  in a real deployment.
- Model size defaults to `base` for speed; configurable via
  `WHISPER_MODEL_SIZE` env var.
