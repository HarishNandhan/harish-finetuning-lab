"use client";

import { ChangeEvent, useEffect, useMemo, useState } from "react";
import { Cpu, Database, FolderArchive, Gauge, Rocket } from "lucide-react";
import { api } from "@/lib/api";
import { HardwareInfo, JobStatus, ModelOption, Technique } from "@/lib/types";

export default function HomePage() {
  const [models, setModels] = useState<ModelOption[]>([]);
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [jobs, setJobs] = useState<JobStatus[]>([]);
  const [artifacts, setArtifacts] = useState<Array<{ name: string; path: string }>>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("Ready");
  const [chatJobId, setChatJobId] = useState("");
  const [chatPrompt, setChatPrompt] = useState("Summarize what this model was trained to do.");
  const [chatOutput, setChatOutput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);

  const [datasetPath, setDatasetPath] = useState("");
  const [preparedDatasetPath, setPreparedDatasetPath] = useState("");
  const [modelId, setModelId] = useState("meta-llama/Llama-2-7b-chat-hf");
  const [technique, setTechnique] = useState<Technique>("qlora");

  const [lr, setLr] = useState(2e-4);
  const [epochs, setEpochs] = useState(1);
  const [seqLen, setSeqLen] = useState(1024);
  const [batchSize, setBatchSize] = useState(1);
  const [gradAcc, setGradAcc] = useState(8);

  async function refresh() {
    const [modelList, hw, jobList, artifactList] = await Promise.all([
      api.getModels(),
      api.getHardware(),
      api.getJobs(),
      api.getArtifacts(),
    ]);
    setModels(modelList);
    setHardware(hw);
    setJobs(jobList);
    setArtifacts(artifactList);
  }

  useEffect(() => {
    refresh().catch((err) => setMessage(String(err)));
    const timer = setInterval(() => {
      refresh().catch(() => undefined);
    }, 6000);
    return () => clearInterval(timer);
  }, []);

  const selectedModel = useMemo(
    () => models.find((model: ModelOption) => model.hf_model_id === modelId),
    [models, modelId],
  );

  useEffect(() => {
    if (selectedModel && !selectedModel.default_techniques.includes(technique)) {
      setTechnique(selectedModel.default_techniques[0]);
    }
  }, [selectedModel, technique]);

  const completedJobs = useMemo(() => jobs.filter((job) => job.status === "completed"), [jobs]);

  useEffect(() => {
    if (!chatJobId && completedJobs.length > 0) {
      setChatJobId(completedJobs[0].job_id);
    }
  }, [completedJobs, chatJobId]);

  async function onUploadData(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;

    try {
      setBusy(true);
      setMessage("Uploading dataset...");
      const result = await api.uploadDataset(file);
      setDatasetPath(result.saved_path);
      setPreparedDatasetPath("");
      setMessage(`Uploaded ${file.name} with ${result.profile.records} rows`);
    } catch (err) {
      setMessage(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function onPreparePipeline() {
    if (!datasetPath) {
      setMessage("Upload dataset or set dataset path first");
      return;
    }

    try {
      setBusy(true);
      setMessage("Preparing dataset pipeline...");
      const prepared = await api.preparePipeline({
        dataset_path: datasetPath,
        output_dataset_name: "prepared_dataset",
        instruction_prefix: "### Instruction",
        response_prefix: "### Response",
      });
      setPreparedDatasetPath(prepared.prepared_path);
      setMessage(`Pipeline ready with ${prepared.records} records`);
    } catch (err) {
      setMessage(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function onStartTraining() {
    if (!datasetPath || !modelId) {
      setMessage("Dataset path and model are required");
      return;
    }

    try {
      setBusy(true);
      setMessage("Launching training job...");
      await api.startTraining({
        model_id: modelId,
        technique,
        pipeline: {
          dataset_path: datasetPath,
          output_dataset_name: "prepared_dataset",
          instruction_prefix: "### Instruction",
          response_prefix: "### Response",
        },
        params: {
          lr,
          epochs,
          max_seq_length: seqLen,
          batch_size: batchSize,
          grad_accum_steps: gradAcc,
          warmup_ratio: 0.03,
          weight_decay: 0.01,
          lora_r: 16,
          lora_alpha: 32,
          lora_dropout: 0.05,
          target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        use_fp16: true,
        save_adapter_only: true,
      });
      setMessage("Job queued");
      await refresh();
    } catch (err) {
      setMessage(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function onRunChat() {
    if (!chatJobId) {
      setMessage("Select a completed job for chat inference");
      return;
    }
    if (!chatPrompt.trim()) {
      setMessage("Enter a prompt for the model");
      return;
    }

    try {
      setChatBusy(true);
      setMessage("Generating response...");
      const result = await api.chat({
        job_id: chatJobId,
        prompt: chatPrompt,
        max_new_tokens: 256,
        temperature: 0.7,
        top_p: 0.9,
      });
      setChatOutput(result.response);
      setMessage(`Inference done on ${result.device.toUpperCase()}`);
    } catch (err) {
      setMessage(String(err));
    } finally {
      setChatBusy(false);
    }
  }

  return (
    <main className="mx-auto flex max-w-7xl flex-col gap-5 p-4 pb-10 md:p-8">
      <section className="card animate-rise p-5 md:p-7">
        <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight md:text-5xl">Harish's Finetuning Lab</h1>
            <p className="mt-1 text-slate-600">
              LoRA and QLoRA training studio for Llama, Mistral, Falcon, and Qwen with GPU-first execution.
            </p>
          </div>
          <div className="rounded-xl bg-slate-900 px-3 py-2 text-sm text-cyan-200">
            Status: <span className="font-semibold text-white">{message}</span>
          </div>
        </div>
      </section>

      <section className="grid gap-5 lg:grid-cols-3">
        <div className="card animate-rise p-5 [animation-delay:120ms]">
          <div className="mb-3 flex items-center gap-2 text-lg font-semibold">
            <Cpu size={18} /> Hardware
          </div>
          {hardware ? (
            <div className="space-y-2 text-sm">
              <p>
                Preferred: <strong>{hardware.preferred_device.toUpperCase()}</strong>
              </p>
              <p>CUDA: {hardware.cuda_available ? "Available" : "Not available"}</p>
              <p>GPU: {hardware.gpu_name ?? "CPU only mode"}</p>
              <p>Memory: {hardware.gpu_memory_gb ?? 0} GB</p>
            </div>
          ) : (
            <p className="text-sm">Detecting...</p>
          )}
        </div>

        <div className="card animate-rise p-5 [animation-delay:220ms]">
          <div className="mb-3 flex items-center gap-2 text-lg font-semibold">
            <Database size={18} /> Dataset and Pipeline
          </div>
          <label className="label">Upload dataset (.json/.jsonl)</label>
          <input className="input" type="file" accept=".json,.jsonl" onChange={onUploadData} disabled={busy} />
          <label className="label mt-3">Dataset path</label>
          <input
            className="input"
            value={datasetPath}
            onChange={(e: ChangeEvent<HTMLInputElement>) => setDatasetPath(e.target.value)}
          />
          {preparedDatasetPath ? (
            <p className="mt-2 text-xs text-slate-600">Prepared file: {preparedDatasetPath}</p>
          ) : null}
          <button className="btn-accent mt-3" onClick={onPreparePipeline} disabled={busy}>
            Prepare Data Pipeline
          </button>
        </div>

        <div className="card animate-rise p-5 [animation-delay:320ms]">
          <div className="mb-3 flex items-center gap-2 text-lg font-semibold">
            <Gauge size={18} /> Training Controls
          </div>
          <label className="label">Model</label>
          <select className="input" value={modelId} onChange={(e: ChangeEvent<HTMLSelectElement>) => setModelId(e.target.value)}>
            {models.map((model) => (
              <option key={model.hf_model_id} value={model.hf_model_id}>
                {model.label} ({model.hf_model_id})
              </option>
            ))}
          </select>

          <label className="label mt-3">Technique</label>
          <select
            className="input"
            value={technique}
            onChange={(e: ChangeEvent<HTMLSelectElement>) => setTechnique(e.target.value as Technique)}
          >
            {(selectedModel?.default_techniques ?? ["lora", "qlora"]).map((t) => (
              <option key={t} value={t}>
                {t.toUpperCase()}
              </option>
            ))}
          </select>

          <div className="mt-3 grid grid-cols-2 gap-2">
            <div>
              <label className="label">Learning Rate</label>
              <input
                className="input"
                type="number"
                step="0.00001"
                value={lr}
                onChange={(e: ChangeEvent<HTMLInputElement>) => setLr(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="label">Epochs</label>
              <input
                className="input"
                type="number"
                value={epochs}
                onChange={(e: ChangeEvent<HTMLInputElement>) => setEpochs(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="label">Max Seq Len</label>
              <input
                className="input"
                type="number"
                value={seqLen}
                onChange={(e: ChangeEvent<HTMLInputElement>) => setSeqLen(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="label">Batch Size</label>
              <input
                className="input"
                type="number"
                value={batchSize}
                onChange={(e: ChangeEvent<HTMLInputElement>) => setBatchSize(Number(e.target.value))}
              />
            </div>
          </div>

          <label className="label mt-3">Gradient Accumulation</label>
          <input
            className="input"
            type="number"
            value={gradAcc}
            onChange={(e: ChangeEvent<HTMLInputElement>) => setGradAcc(Number(e.target.value))}
          />

          <button className="btn-primary mt-4 w-full" onClick={onStartTraining} disabled={busy}>
            <span className="inline-flex items-center gap-2">
              <Rocket size={16} /> Start Fine-Tuning Job
            </span>
          </button>
        </div>
      </section>

      <section className="grid gap-5 lg:grid-cols-2">
        <div className="card p-5">
          <h2 className="mb-3 text-xl font-semibold">Training Jobs</h2>
          <div className="space-y-3 font-[var(--font-mono)] text-xs">
            {jobs.length === 0 && <p>No jobs yet.</p>}
            {jobs.map((job) => (
              <div key={job.job_id} className="rounded-xl border border-slate-200 p-3">
                <p className="font-semibold">{job.job_id}</p>
                <p>Status: {job.status}</p>
                <p>{job.message}</p>
                {job.artifact_path ? <p>Artifact: {job.artifact_path}</p> : null}
              </div>
            ))}
          </div>
        </div>

        <div className="card p-5">
          <h2 className="mb-3 flex items-center gap-2 text-xl font-semibold">
            <FolderArchive size={18} /> Saved Artifacts
          </h2>
          <div className="space-y-2 font-[var(--font-mono)] text-xs">
            {artifacts.length === 0 && <p>No artifacts yet.</p>}
            {artifacts.map((artifact) => (
              <div key={artifact.path} className="rounded-xl border border-slate-200 p-3">
                <p className="font-semibold">{artifact.name}</p>
                <p>{artifact.path}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="card p-5">
        <h2 className="mb-3 text-xl font-semibold">Chat With Fine-Tuned Model</h2>
        <div className="grid gap-4 md:grid-cols-2">
          <div>
            <label className="label">Completed Job</label>
            <select
              className="input"
              value={chatJobId}
              onChange={(e: ChangeEvent<HTMLSelectElement>) => setChatJobId(e.target.value)}
            >
              <option value="">Select a completed job</option>
              {completedJobs.map((job) => (
                <option key={job.job_id} value={job.job_id}>
                  {job.job_id}
                </option>
              ))}
            </select>
            <label className="label mt-3">Prompt</label>
            <textarea
              className="input min-h-36"
              value={chatPrompt}
              onChange={(e: ChangeEvent<HTMLTextAreaElement>) => setChatPrompt(e.target.value)}
            />
            <button className="btn-primary mt-3" onClick={onRunChat} disabled={chatBusy || busy}>
              Run Chat Inference
            </button>
          </div>
          <div>
            <label className="label">Model Response</label>
            <div className="min-h-64 rounded-xl border border-slate-200 bg-white/50 p-3 text-sm leading-relaxed text-slate-700 whitespace-pre-wrap">
              {chatOutput || "Response will appear here."}
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
