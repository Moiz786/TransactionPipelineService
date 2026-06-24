import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def job_dir(job_id: str) -> Path:
    d = DATA_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_upload(job_id: str, file, ext: str) -> str:
    dest = job_dir(job_id) / f"original{ext}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    return str(dest)


def get_audio_path(job_id: str) -> Path:
    matches = list(job_dir(job_id).glob("original.*"))
    if not matches:
        raise FileNotFoundError(f"No audio found for job {job_id}")
    return matches[0]
