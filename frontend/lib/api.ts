// Typed client for the PlantCare FastAPI backend. Types mirror
// backend/app/schemas/prediction.py.

import type { Lang } from "@/lib/i18n";

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export interface ClassScore {
  class_name: string;
  plant: string;
  condition: string;
  is_healthy: boolean;
  confidence: number;
}

export interface Source {
  title: string;
  url: string;
}

export interface DiseaseInfo {
  description: string;
  symptoms: string[];
  prevention: string[];
  sources: Source[];
}

export interface PredictionResponse {
  success: true;
  prediction: ClassScore;
  alternatives: ClassScore[];
  warning: string | null;
  inference_time_ms: number;
  model_id: string;
  disease_info: DiseaseInfo | null;
}

export interface ClassLabel {
  class_name: string;
  plant: string;
  condition: string;
  is_healthy: boolean;
}

export interface ModelInfo {
  model_ready: boolean;
  architecture: string | null;
  model_id: string | null;
  num_classes: number | null;
  image_size: number | null;
  class_names: string[];
  classes: ClassLabel[];
  supported_formats: string[];
  max_upload_mb: number;
  low_confidence_threshold: number;
}

export class ApiError extends Error {
  /** HTTP status, or 0 when the server could not be reached. */
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new ApiError(
      `Cannot reach the PlantCare API at ${API_BASE_URL}. Check that the backend is running.`,
      0,
    );
  }

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON error body (e.g. a proxy error page): keep the generic message.
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

export function fetchModelInfo(lang: Lang = "en", signal?: AbortSignal): Promise<ModelInfo> {
  return request<ModelInfo>(`/model-info?lang=${lang}`, { signal });
}

export function predictImage(file: File, lang: Lang = "en", signal?: AbortSignal): Promise<PredictionResponse> {
  const body = new FormData();
  body.append("file", file);
  return request<PredictionResponse>(`/predict?lang=${lang}`, { method: "POST", body, signal });
}
