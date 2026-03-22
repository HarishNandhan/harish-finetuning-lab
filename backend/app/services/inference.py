from __future__ import annotations

import os
from pathlib import Path

from app.schemas import ChatResponse
from app.services.hardware import detect_hardware
from app.services.storage import read_job

# Cache loaded (model, tokenizer, device) tuples to keep chat responsive across requests.
_MODEL_CACHE: dict[str, tuple] = {}


def _resolve_model_stack(job_id: str):
    import torch

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    job = read_job(job_id)
    if job.status != "completed":
        raise ValueError(f"Job {job_id} is not completed")
    if not job.artifact_path:
        raise ValueError(f"Job {job_id} has no artifact path")

    artifact_path = Path(job.artifact_path)
    if not artifact_path.exists():
        raise ValueError(f"Artifact path does not exist: {artifact_path}")

    model_id = job.payload.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Could not determine model_id from job payload")

    hardware = detect_hardware()
    device = hardware.preferred_device
    cache_key = f"{job_id}:{artifact_path}:{device}"
    if cache_key in _MODEL_CACHE:
        model, tokenizer, cached_model_id, cached_device = _MODEL_CACHE[cache_key]
        return model, tokenizer, cached_model_id, cached_device

    hf_token = os.getenv("HF_TOKEN")

    tokenizer_source = str(artifact_path) if (artifact_path / "tokenizer_config.json").exists() else model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    adapter_dir = artifact_path / "adapter"
    full_model_dir = artifact_path / "full_model"

    if adapter_dir.exists():
        model_kwargs = {}
        if device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16

        base_model = AutoModelForCausalLM.from_pretrained(model_id, token=hf_token, **model_kwargs)
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
    elif full_model_dir.exists():
        model_kwargs = {}
        if device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(str(full_model_dir), token=hf_token, **model_kwargs)
    else:
        raise ValueError(f"No adapter or full model found in artifact: {artifact_path}")

    if device == "cuda":
        model = model.to("cuda")

    model.eval()
    _MODEL_CACHE[cache_key] = (model, tokenizer, model_id, device)
    return model, tokenizer, model_id, device


def generate_chat_response(
    job_id: str,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> ChatResponse:
    import torch

    if not prompt.strip():
        raise ValueError("Prompt is empty")

    model, tokenizer, model_id, device = _resolve_model_stack(job_id)
    formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"

    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:\n" in decoded:
        answer = decoded.split("### Response:\n", 1)[1].strip()
    elif decoded.startswith(formatted_prompt):
        answer = decoded[len(formatted_prompt) :].strip()
    else:
        answer = decoded.strip()

    return ChatResponse(
        job_id=job_id,
        prompt=prompt,
        response=answer,
        model_id=model_id,
        device=device,
    )
