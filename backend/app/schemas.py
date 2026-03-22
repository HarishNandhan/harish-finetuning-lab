from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


Technique = Literal["lora", "qlora"]


class ModelOption(BaseModel):
    label: str
    provider: str
    hf_model_id: str
    default_techniques: list[Technique]


class HardwareInfo(BaseModel):
    preferred_device: Literal["cuda", "cpu"]
    cuda_available: bool
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    torch_version: str | None = None


class DatasetProfileRequest(BaseModel):
    dataset_path: str
    input_field: str | None = None
    output_field: str | None = None


class DatasetProfileResponse(BaseModel):
    dataset_path: str
    records: int
    detected_input_field: str
    detected_output_field: str
    avg_chars_input: float
    avg_chars_output: float
    preview_examples: list[dict[str, str]]


class PipelineConfig(BaseModel):
    dataset_path: str
    output_dataset_name: str = Field(default="prepared_dataset")
    input_field: str | None = None
    output_field: str | None = None
    instruction_prefix: str = "### Instruction"
    response_prefix: str = "### Response"


class PipelineResult(BaseModel):
    prepared_path: str
    records: int


class TrainingParams(BaseModel):
    lr: float = 2e-4
    epochs: int = 1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_seq_length: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    batch_size: int = 1
    grad_accum_steps: int = 8
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])


class TrainingRequest(BaseModel):
    model_id: str
    technique: Technique
    pipeline: PipelineConfig
    params: TrainingParams
    use_fp16: bool = True
    save_adapter_only: bool = True


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: datetime
    updated_at: datetime
    message: str
    payload: dict[str, Any]
    artifact_path: str | None = None
    metrics: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    job_id: str
    prompt: str
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9


class ChatResponse(BaseModel):
    job_id: str
    prompt: str
    response: str
    model_id: str
    device: Literal["cuda", "cpu"]
