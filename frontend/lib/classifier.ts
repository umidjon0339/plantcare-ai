// Runs the exported ONNX model in the browser with ONNX Runtime Web (WebAssembly).
// The photo never leaves the device.

import type { Lang } from "@/lib/i18n";
import { softmax, toModelInput, topK, type RgbImage } from "@/lib/preprocess";

export const MODEL_BASE = "/model";
export const TOP_K = 3;
/** Same limit as the API: refuse decompression bombs. */
export const MAX_IMAGE_PIXELS = 40_000_000;
/** Bigger photos are first scaled down by the browser to save memory on phones. */
const MAX_EXACT_PIXELS = 12_000_000;

interface ClassText {
  plant: string;
  condition: string;
  description: string;
  symptoms: string[];
  prevention: string[];
}

export interface ClassEntry {
  is_healthy: boolean;
  sources: { title: string; url: string }[];
  en: ClassText;
  uz: ClassText;
}

export interface ModelManifest {
  model_id: string;
  architecture: string;
  file: string;
  precision: string;
  image_size: number;
  mean: number[];
  std: number[];
  low_confidence_threshold: number;
  class_names: string[];
  classes: Record<string, ClassEntry | Record<string, never>>;
}

export interface ScoredClass {
  class_name: string;
  confidence: number;
}

export interface Prediction {
  top: ScoredClass;
  alternatives: ScoredClass[];
  uncertain: boolean;
  inferenceMs: number;
}

export class ImageDecodeError extends Error {
  constructor(readonly reason: "decode" | "pixels") {
    super(reason === "decode" ? "The file could not be read as an image." : "The image has too many pixels.");
    this.name = "ImageDecodeError";
  }
}

export interface Label {
  plant: string;
  condition: string;
  is_healthy: boolean;
  info: (ClassText & { sources: ClassEntry["sources"] }) | null;
}

/** Readable label in the chosen language; unknown labels are parsed from the class name. */
export function labelFor(manifest: ModelManifest, className: string, lang: Lang): Label {
  const entry = manifest.classes[className];
  if (entry && "en" in entry) {
    const text = entry[lang] ?? entry.en;
    return { plant: text.plant, condition: text.condition, is_healthy: entry.is_healthy, info: { ...text, sources: entry.sources } };
  }
  const [plant, ...rest] = className.split("_").filter(Boolean);
  const condition = rest.join(" ") || className;
  return { plant: plant ?? className, condition, is_healthy: /healthy/i.test(condition), info: null };
}

type Ort = typeof import("onnxruntime-web/wasm");
type Session = import("onnxruntime-web/wasm").InferenceSession;

async function fetchWithProgress(url: string, onProgress: (fraction: number) => void): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`Could not download ${url} (${response.status}).`);
  const total = Number(response.headers.get("Content-Length")) || 0;
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total) onProgress(Math.min(received / total, 1));
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes.buffer;
}

async function decode(file: Blob): Promise<RgbImage> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file, {
      imageOrientation: "from-image", // Apply EXIF rotation, like the API's exif_transpose.
      colorSpaceConversion: "none",
      premultiplyAlpha: "none",
    });
  } catch {
    throw new ImageDecodeError("decode");
  }
  try {
    const pixels = bitmap.width * bitmap.height;
    if (pixels === 0) throw new ImageDecodeError("decode");
    if (pixels > MAX_IMAGE_PIXELS) throw new ImageDecodeError("pixels");
    const scale = pixels > MAX_EXACT_PIXELS ? Math.sqrt(MAX_EXACT_PIXELS / pixels) : 1;
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Canvas 2D is not available.");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bitmap, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const rgb = new Uint8Array(width * height * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i];
      rgb[j + 1] = rgba[i + 1];
      rgb[j + 2] = rgba[i + 2];
    }
    return { width, height, data: rgb };
  } finally {
    bitmap.close();
  }
}

export class Classifier {
  constructor(
    readonly manifest: ModelManifest,
    private readonly ort: Ort,
    private readonly session: Session,
  ) {}

  async predict(file: Blob): Promise<Prediction> {
    const { image_size: size, mean, std, class_names: names } = this.manifest;
    const start = performance.now();
    const image = await decode(file);
    const input = new this.ort.Tensor("float32", toModelInput(image, size, mean, std), [1, 3, size, size]);
    const output = await this.session.run({ image: input });
    const probabilities = softmax(output.logits.data as Float32Array);
    const ranked = topK(probabilities, Math.min(TOP_K, names.length)).map((s) => ({
      class_name: names[s.index],
      confidence: s.probability,
    }));
    return {
      top: ranked[0],
      alternatives: ranked.slice(1),
      uncertain: ranked[0].confidence < this.manifest.low_confidence_threshold,
      inferenceMs: performance.now() - start,
    };
  }
}

let loading: Promise<Classifier> | null = null;

/** Downloads the manifest and model once (the browser caches the files), then reuses the session. */
export function loadClassifier(onProgress: (fraction: number) => void = () => {}): Promise<Classifier> {
  loading ??= (async () => {
    const manifestResponse = await fetch(`${MODEL_BASE}/model.json`, { cache: "no-cache" });
    if (!manifestResponse.ok) throw new Error(`Model manifest missing (${manifestResponse.status}).`);
    const manifest = (await manifestResponse.json()) as ModelManifest;
    const [ort, modelBytes] = await Promise.all([
      import("onnxruntime-web/wasm"),
      fetchWithProgress(`${MODEL_BASE}/${manifest.file}`, onProgress),
    ]);
    ort.env.wasm.wasmPaths = { wasm: "/ort/ort-wasm-simd-threaded.wasm" };
    ort.env.wasm.numThreads = 1; // Threads need cross-origin isolation; one thread is fast enough.
    const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
    return new Classifier(manifest, ort, session);
  })();
  loading.catch(() => {
    loading = null; // Allow a retry after a network error.
  });
  return loading;
}
