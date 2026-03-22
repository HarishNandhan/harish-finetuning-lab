from __future__ import annotations

import os
import traceback
from datetime import datetime
from pathlib import Path
from threading import Thread
from uuid import uuid4

from app.config import ARTIFACTS_DIR
from app.schemas import JobStatus, TrainingRequest
from app.services.dataset import build_prepared_dataset
from app.services.hardware import detect_hardware
from app.services.model_registry import get_model_by_id
from app.services.storage import save_job, update_job


def _run_training(job_id: str, payload: dict) -> None:
    try:
        request = TrainingRequest.model_validate(payload)
        hardware = detect_hardware()
        model = get_model_by_id(request.model_id)

        update_job(job_id, status="running", message="Preparing dataset")
        pipeline_result = build_prepared_dataset(request.pipeline)

        artifact_path = ARTIFACTS_DIR / f"{job_id}_{model.label.replace(' ', '_')}"
        artifact_path.mkdir(parents=True, exist_ok=True)

        update_job(
            job_id,
            message=f"Training started on {hardware.preferred_device.upper()} ({hardware.gpu_name or 'CPU'})",
        )

        _train_adapter(request, pipeline_result.prepared_path, artifact_path, hardware.preferred_device)

        update_job(
            job_id,
            status="completed",
            message="Training completed",
            artifact_path=str(artifact_path),
            metrics={"records": pipeline_result.records},
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            message=f"Training failed: {exc}",
            metrics={"traceback": traceback.format_exc()},
        )


def _train_adapter(request: TrainingRequest, prepared_path: str, artifact_path: Path, preferred_device: str) -> None:
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    use_4bit = request.technique == "qlora" and preferred_device == "cuda"
    hf_token = os.getenv("HF_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(request.model_id, use_fast=True, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {}
    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="float16",
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    elif preferred_device == "cuda":
        model_kwargs["torch_dtype"] = "float16"

    try:
        model = AutoModelForCausalLM.from_pretrained(request.model_id, token=hf_token, **model_kwargs)
    except Exception as exc:
        error_text = str(exc)
        if "gated repo" in error_text.lower() or "401" in error_text:
            raise RuntimeError(
                "Gated Hugging Face model access denied. Set HF_TOKEN in the backend environment and "
                "ensure this token has been granted access to the selected model."
            ) from exc
        raise

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=request.params.lora_r,
        lora_alpha=request.params.lora_alpha,
        lora_dropout=request.params.lora_dropout,
        target_modules=request.params.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    dataset = load_dataset("json", data_files=prepared_path, split="train")

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=request.params.max_seq_length,
            padding="max_length",
        )

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir=str(artifact_path),
        learning_rate=request.params.lr,
        num_train_epochs=request.params.epochs,
        per_device_train_batch_size=request.params.batch_size,
        gradient_accumulation_steps=request.params.grad_accum_steps,
        warmup_ratio=request.params.warmup_ratio,
        weight_decay=request.params.weight_decay,
        logging_steps=10,
        save_strategy="epoch",
        fp16=request.use_fp16 and preferred_device == "cuda",
        bf16=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=collator,
    )
    trainer.train()

    if request.save_adapter_only:
        model.save_pretrained(str(artifact_path / "adapter"))
    else:
        trainer.save_model(str(artifact_path / "full_model"))

    tokenizer.save_pretrained(str(artifact_path))


def start_training_job(request: TrainingRequest) -> JobStatus:
    now = datetime.utcnow()
    job = JobStatus(
        job_id=str(uuid4()),
        status="queued",
        created_at=now,
        updated_at=now,
        message="Queued",
        payload=request.model_dump(),
    )
    save_job(job)

    worker = Thread(target=_run_training, args=(job.job_id, request.model_dump()), daemon=True)
    worker.start()

    return job
