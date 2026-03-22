export type Technique = "lora" | "qlora";

export interface ModelOption {
  label: string;
  provider: string;
  hf_model_id: string;
  default_techniques: Technique[];
}

export interface HardwareInfo {
  preferred_device: "cuda" | "cpu";
  cuda_available: boolean;
  gpu_name?: string | null;
  gpu_memory_gb?: number | null;
  torch_version?: string | null;
}

export interface JobStatus {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  message: string;
  artifact_path?: string | null;
  metrics?: Record<string, unknown> | null;
}

export interface ChatResponse {
  job_id: string;
  prompt: string;
  response: string;
  model_id: string;
  device: "cuda" | "cpu";
}
