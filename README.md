# Harish's Finetuning Lab

Local full-stack LoRA and QLoRA fine-tuning lab with a web UI, job tracking, artifact storage, and chat inference.

## What This Project Does

- Upload and profile JSON or JSONL instruction datasets
- Prepare training data into instruction/response format
- Fine-tune selected Hugging Face models with LoRA or QLoRA
- Save artifacts locally (adapters, checkpoints, tokenizer)
- Run chat inference on completed fine-tuned jobs

### Dashboard Overview

![Dashboard](assets/dashboard.png)

## Tech Stack

- Backend: FastAPI, Transformers, PEFT, Datasets, PyTorch
- Frontend: Next.js, TypeScript, Tailwind CSS
- Storage: local filesystem under backend directories

## Models

- Llama 2 7B Chat
- Mistral 7B Instruct
- Falcon 7B Instruct
- Qwen 2.5 7B Instruct
- TinyLlama 1.1B Chat

## Repository Layout

- backend/app/main.py: API routes
- backend/app/services/dataset.py: dataset load/profile/prepare pipeline
- backend/app/services/training.py: training orchestration and trainer loop
- backend/app/services/inference.py: adapter loading and chat generation
- backend/app/services/hardware.py: CUDA/CPU detection
- frontend/app/page.tsx: UI dashboard
- frontend/lib/api.ts: frontend API client

## Quick Start (For Someone Cloning This Repo)

### 1) Clone

```powershell
git clone <your-repo-url>
cd euronfinetuninglab
```

### 2) Create and Activate Virtual Environment (Project Root)

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
```

### 3) Install Backend Dependencies

```powershell
cd backend
pip install -r requirements.txt
```

### 4) Install Frontend Dependencies

Open a second terminal from project root and run:

```powershell
& ".\.venv\Scripts\Activate.ps1"
cd frontend
npm install
```

### 5) Optional: Configure Hugging Face Token

Required for gated models (for example, some Llama models).

Create backend/.env and add:

```env
HF_TOKEN=your_huggingface_token_here
```

### 6) Verify GPU

In backend terminal:

```powershell
python -c "import torch; print('GPU Available:', torch.cuda.is_available()); print('GPU Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'); print('CUDA Version:', torch.version.cuda)"
```

If GPU Available is False, install a CUDA build of PyTorch compatible with your driver.

### 7) Run Backend

In backend terminal:

```powershell
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend URLs:

- API: http://127.0.0.1:8000
- Swagger docs: http://127.0.0.1:8000/docs

### 8) Run Frontend

In frontend terminal:

```powershell
cd frontend
npm run dev
```

Frontend URL:

- App: http://localhost:3000

## How Fine-Tuning Is Implemented

### End-to-End Flow

1. User uploads dataset from UI
2. Backend saves file under backend/uploads
3. Dataset profile detects input/output fields
4. Pipeline builds prepared JSONL with one text field per record
5. Training job is created and executed in a background thread
6. Base model is loaded and wrapped with LoRA adapter
7. Trainer tokenizes, trains, checkpoints, and saves artifacts
8. Job status is updated as queued/running/completed/failed
9. Inference endpoint loads completed adapter and generates responses

### Data Formatting

Each training sample is written as:

```text
### Instruction:
<input text>

### Response:
<output text>
```

### LoRA / QLoRA Behavior

- LoRA: fine-tunes low-rank adapter layers on top of frozen base model
- QLoRA: uses 4-bit quantization for base model + LoRA adapters (CUDA only)

### Hardware Policy

- If CUDA is available, backend prefers GPU
- If CUDA is unavailable, backend falls back to CPU
- QLoRA 4-bit path is enabled only when CUDA is available

## How to Train a Model from UI

1. Open frontend app
2. Upload dataset (.json or .jsonl)
3. Click Prepare Data Pipeline
4. Choose model and technique (LoRA or QLoRA)
5. Set training params (lr, epochs, max seq len, batch, grad accumulation)
6. Click Start Fine-Tuning Job
7. Monitor Training Jobs section for completion and artifacts

![Training Interface](assets/training.png)

## How to Chat with Fine-Tuned Model

1. Wait for a training job with status completed
2. Open Chat With Fine-Tuned Model section
3. Select completed job id
4. Enter prompt and click Run Chat Inference

The first request can be slower due to model loading; later requests are faster because models are cached in memory.

![Chat Inference](assets/chat.png)

## API Endpoints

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

## Recommended Starter Settings (RTX 3060)

- technique: qlora
- max_seq_length: 512
- batch_size: 1 or 2
- grad_accum_steps: 4 to 16
- use_fp16: true

If out-of-memory occurs:

- lower max_seq_length
- lower batch_size
- lower lora_r
- increase grad_accum_steps

## Troubleshooting

### GPU not detected

- Confirm nvidia-smi works
- Confirm torch.cuda.is_available() is True
- Ensure PyTorch CUDA wheel is installed in the active venv

### Training failed

- Open backend/jobs/<job_id>.json and inspect metrics.traceback
- Verify dataset fields are correctly detected
- Verify enough disk space for artifacts/checkpoints
- Verify HF_TOKEN if model is gated

### Frontend cannot talk to backend

- Ensure backend is running on port 8000
- Ensure frontend is running on port 3000
- Check browser network tab for failing endpoint

## Notes

- Generated artifacts, uploads, and jobs are local and ignored by git
- This project is designed for local experimentation and iterative finetuning
