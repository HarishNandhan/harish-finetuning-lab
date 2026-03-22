from __future__ import annotations

from pathlib import Path
from shutil import copyfileobj

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import ARTIFACTS_DIR, UPLOADS_DIR
from app.schemas import (
    ChatRequest,
    DatasetProfileRequest,
    PipelineConfig,
    PipelineResult,
    TrainingRequest,
)
from app.services.dataset import build_prepared_dataset, profile_dataset
from app.services.hardware import detect_hardware
from app.services.inference import generate_chat_response
from app.services.model_registry import MODEL_REGISTRY
from app.services.storage import list_jobs, read_job
from app.services.training import start_training_job

app = FastAPI(title="Harish's Finetuning Lab API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/models")
def get_models():
    return MODEL_REGISTRY


@app.get("/api/hardware")
def get_hardware():
    return detect_hardware()


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    suffix = Path(file.filename or "dataset.jsonl").suffix
    if suffix.lower() not in {".json", ".jsonl"}:
        raise HTTPException(status_code=400, detail="Only .json or .jsonl datasets are supported")

    destination = UPLOADS_DIR / (file.filename or "dataset.jsonl")
    with destination.open("wb") as output:
        copyfileobj(file.file, output)

    profile = profile_dataset(str(destination))
    return {"saved_path": str(destination), "profile": profile}


@app.post("/api/datasets/profile")
def dataset_profile(request: DatasetProfileRequest):
    try:
        return profile_dataset(request.dataset_path, request.input_field, request.output_field)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/pipeline/prepare", response_model=PipelineResult)
def pipeline_prepare(config: PipelineConfig):
    try:
        return build_prepared_dataset(config)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/training/start")
def training_start(request: TrainingRequest):
    try:
        return start_training_job(request)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/training/jobs")
def training_jobs():
    return list_jobs()


@app.get("/api/training/jobs/{job_id}")
def training_job(job_id: str):
    try:
        return read_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@app.get("/api/artifacts")
def list_artifacts():
    artifacts = []
    for path in sorted(ARTIFACTS_DIR.glob("*"), reverse=True):
        if path.is_dir():
            artifacts.append({"name": path.name, "path": str(path)})
    return artifacts


@app.post("/api/inference/chat")
def inference_chat(request: ChatRequest):
    try:
        return generate_chat_response(
            job_id=request.job_id,
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
