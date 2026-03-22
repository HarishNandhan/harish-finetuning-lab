# Harish's Finetuning Lab: System Guide

## 1. What This System Is

This is a full-stack local fine-tuning lab for instruction-style LLM adaptation using LoRA and QLoRA.

Main capabilities:
- Upload dataset (.json or .jsonl)
- Auto-detect input/output columns
- Build instruction-formatted training text
- Train adapter with LoRA/QLoRA
- Save artifacts and training job metadata
- Run inference/chat on trained artifacts

Core stack:
- Backend: FastAPI + Transformers + PEFT + Datasets + Torch
- Frontend: Next.js + TypeScript
- Storage: Local filesystem (artifacts, jobs, uploads)

---

## 2. High-Level Architecture

Backend service responsibilities:
- API routing
- Hardware detection (CPU/CUDA)
- Dataset profiling and preparation
- Training orchestration in background thread
- Artifact and job persistence
- Inference from saved adapter/full model

Frontend responsibilities:
- Show hardware status
- Upload and prepare dataset
- Configure and start training
- Monitor jobs/artifacts
- Chat with trained model

---

## 3. Data Flow End-to-End

1. Dataset ingestion
- User uploads dataset through API.
- File is stored under backend uploads directory.

2. Dataset profiling
- The system inspects records and detects likely input/output fields from candidates:
  - input candidates: prompt, instruction, input, question, query, text
  - output candidates: response, output, answer, completion, target, label

3. Prepared dataset generation
- Each record is transformed into this template:

### Instruction:
<user_input>

### Response:
<target_output>

- Saved as JSONL with schema:
  - {"text": "...formatted string..."}

4. Training job creation
- API creates a job id and stores status as queued.
- Background thread starts actual training.

5. Model loading
- Base model is loaded from Hugging Face.
- If QLoRA + CUDA: load in 4-bit (NF4) with bitsandbytes.
- If LoRA on CUDA: use fp16 model dtype.
- If CPU fallback: normal loading path, no 4-bit quantization.

6. Adapter attachment
- LoRA config is applied to target modules (q_proj, k_proj, v_proj, o_proj by default).
- Only adapter parameters are trainable.

7. Tokenization and trainer loop
- Prepared "text" field is tokenized with truncation and max length.
- Hugging Face Trainer runs causal language modeling training.
- Checkpoints are saved by epoch.

8. Artifact save
- If save_adapter_only = true:
  - adapter/ is saved (recommended)
- Otherwise:
  - full_model/ is saved
- Tokenizer files are also saved in artifact directory.

9. Job finalization
- Status becomes completed or failed.
- On failure, traceback is stored in job metrics.

10. Inference/chat
- Inference API loads completed job artifact.
- If adapter exists:
  - load base model + apply PEFT adapter
- Prompt is formatted in instruction template and generated output is returned.

---

## 4. Fine-Tuning Approach (LoRA and QLoRA)

### LoRA
Instead of updating full weight matrix W, LoRA learns a low-rank update:

W' = W + (alpha / r) * B * A

Where:
- W is frozen base model weight
- A and B are trainable low-rank matrices
- r is LoRA rank
- alpha is LoRA scaling

Benefits:
- Much fewer trainable parameters
- Faster and cheaper than full fine-tuning
- Good quality retention

### QLoRA
QLoRA extends LoRA by quantizing base model weights to 4-bit (NF4) while keeping LoRA adapters trainable.

Benefits:
- Large memory savings
- Enables bigger models on smaller GPUs
- Usually near-LoRA quality for many instruction tasks

---

## 5. Training Math and Important Formulas

1. Objective (causal LM):
Minimize next-token negative log likelihood over sequence tokens:

L = -(1/N) * sum log p(y_t | y_<t, x)

2. Effective batch size:
effective_batch = per_device_batch_size * gradient_accumulation_steps * num_gpus

3. LoRA trainable parameter scale (rough intuition):
For a linear layer of shape d_out x d_in, LoRA adds about:
r * (d_in + d_out)
instead of d_out * d_in full parameters.

This is the core reason LoRA is memory efficient.

---

## 6. Hardware Policy and GPU Behavior

Hardware detection checks:
- torch import availability
- CUDA availability
- torch build type (+cpu or CUDA build)

Behavior:
- Preferred device = cuda when available
- QLoRA 4-bit path only on CUDA
- CPU fallback works but is slower

---

## 7. API Surface (Operational)

Key endpoints:
- GET /health
- GET /api/models
- GET /api/hardware
- POST /api/datasets/upload
- POST /api/datasets/profile
- POST /api/pipeline/prepare
- POST /api/training/start
- GET /api/training/jobs
- GET /api/training/jobs/{job_id}
- GET /api/artifacts
- POST /api/inference/chat

---

## 8. Artifact Structure and Job Lifecycle

Artifact folder naming:
- <job_id>_<model_label>

Typical contents:
- adapter/
- checkpoint-xxxx/
- tokenizer files

Job statuses:
- queued
- running
- completed
- failed

Failure diagnostics:
- traceback is persisted in job metrics for debugging.

---

## 9. Practical Tuning Guidance for RTX 3060

Recommended starter config:
- technique: qlora
- max_seq_length: 512 initially
- batch_size: 1 or 2
- grad_accum_steps: 4 to 16
- use_fp16: true on CUDA

If OOM happens:
- reduce max_seq_length
- reduce batch_size
- lower LoRA rank r
- increase grad_accum_steps

---

## 10. Known Characteristics of This Dataset/Flow

- The dataset is instruction-response style support/business assistant content.
- Templates are repetitive and concise, so model tends to produce structured support answers.
- No explicit validation split or eval metric in current trainer path.
- Great for internal assistant behavior cloning; less ideal for broad open-domain reasoning.

---

## 11. What a New Engineer Should Read First

Start here in order:
1. backend/app/main.py
2. backend/app/services/dataset.py
3. backend/app/services/training.py
4. backend/app/services/hardware.py
5. backend/app/services/inference.py
6. frontend/app/page.tsx
7. frontend/lib/api.ts
8. backend/app/schemas.py

This order matches request-to-train-to-infer flow.