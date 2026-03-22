import { ChatResponse, HardwareInfo, JobStatus, ModelOption } from "@/lib/types";

const BASE_URL = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

async function callApi<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Request failed");
  }

  return (await response.json()) as T;
}

export const api = {
  getModels: () => callApi<ModelOption[]>("/api/models"),
  getHardware: () => callApi<HardwareInfo>("/api/hardware"),
  getJobs: () => callApi<JobStatus[]>("/api/training/jobs"),
  getArtifacts: () => callApi<Array<{ name: string; path: string }>>("/api/artifacts"),
  uploadDataset: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    const response = await fetch(`${BASE_URL}/api/datasets/upload`, {
      method: "POST",
      body: form,
    });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    return response.json();
  },
  preparePipeline: (payload: Record<string, unknown>) =>
    callApi<{ prepared_path: string; records: number }>("/api/pipeline/prepare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  startTraining: (payload: Record<string, unknown>) =>
    callApi<JobStatus>("/api/training/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  chat: (payload: Record<string, unknown>) =>
    callApi<ChatResponse>("/api/inference/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
