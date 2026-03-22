from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import JOBS_DIR
from app.schemas import JobStatus


def _job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def save_job(job: JobStatus) -> None:
    _job_path(job.job_id).write_text(job.model_dump_json(indent=2), encoding="utf-8")


def read_job(job_id: str) -> JobStatus:
    path = _job_path(job_id)
    if not path.exists():
        raise FileNotFoundError(job_id)
    return JobStatus.model_validate_json(path.read_text(encoding="utf-8"))


def list_jobs() -> list[JobStatus]:
    jobs: list[JobStatus] = []
    for file in sorted(JOBS_DIR.glob("*.json"), reverse=True):
        jobs.append(JobStatus.model_validate_json(file.read_text(encoding="utf-8")))
    return jobs


def update_job(job_id: str, **changes: Any) -> JobStatus:
    job = read_job(job_id)
    updated = job.model_copy(update={"updated_at": datetime.utcnow(), **changes})
    save_job(updated)
    return updated
