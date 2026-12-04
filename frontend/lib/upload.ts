// Client-side checks give instant feedback; the backend re-validates every upload.

import type { UploadProblem } from "@/lib/i18n";

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const DEFAULT_MAX_UPLOAD_MB = 10;

export function validateImageFile(file: File, maxMb: number = DEFAULT_MAX_UPLOAD_MB): UploadProblem | null {
  if (!ACCEPTED_TYPES.includes(file.type)) return "type";
  if (file.size === 0) return "empty";
  if (file.size > maxMb * 1024 * 1024) return "size";
  return null;
}

export function formatPercent(value: number): string {
  return value > 0 && value < 0.005 ? "<1%" : `${Math.round(value * 100)}%`;
}
