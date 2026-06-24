import os
import uuid
import shutil
import logging
from enum import Enum
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel

from app.transcriber import transcribe_audio, SUPPORTED_FORMATS
from app.storage import save_upload, get_audio_path, job_dir

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("transcription-service")

app = FastAPI(title="Transcription Pipeline", version="1.0.0")

JOBS = {}


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscriptResult(BaseModel):
    job_id: str
    status: JobStatus
    language: Optional[str] = None
    duration: Optional[float] = None
    segments: Optional[list[TranscriptSegment]] = None
    error: Optional[str] = None


def _run_transcription_job(job_id: str, audio_path: str):
    JOBS[job_id]["status"] = JobStatus.PROCESSING
    max_attempts = 3
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = transcribe_audio(audio_path)
            JOBS[job_id].update(
                status=JobStatus.COMPLETED,
                language=result["language"],
                duration=result["duration"],
                segments=result["segments"],
            )
            logger.info(f"Job {job_id} completed on attempt {attempt}")
            return
        except Exception as exc:
            last_error = str(exc)
            logger.warning(f"Job {job_id} attempt {attempt} failed: {last_error}")

    # All retries exhausted
    JOBS[job_id].update(status=JobStatus.FAILED, error=last_error)
    logger.error(f"Job {job_id} failed after {max_attempts} attempts: {last_error}")


@app.post("/transcribe", response_model=JobResponse, status_code=202)
async def create_transcription(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported: {SUPPORTED_FORMATS}",
        )

    job_id = str(uuid.uuid4())
    audio_path = save_upload(job_id, file, ext)

    JOBS[job_id] = {"status": JobStatus.PENDING}
    background_tasks.add_task(_run_transcription_job, job_id, audio_path)

    return JobResponse(job_id=job_id, status=JobStatus.PENDING)


@app.get("/transcriptions/{job_id}", response_model=TranscriptResult)
async def get_transcription(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return TranscriptResult(job_id=job_id, **job)


@app.get("/health")
async def health():
    return {"status": "ok"}
