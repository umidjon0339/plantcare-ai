// Image preprocessing that reproduces the model's evaluation transform
// (torchvision Resize(size) -> CenterCrop(size) -> ToTensor -> Normalize),
// including PIL's bilinear resampling arithmetic, so the browser sees the
// same pixels the model was validated on. Pure functions: no DOM access.

export interface RgbImage {
  width: number;
  height: number;
  /** Interleaved RGB bytes, length width * height * 3. */
  data: Uint8Array;
}

const PRECISION_BITS = 32 - 8 - 2; // As in Pillow's Resample.c.
const ONE = 2 ** PRECISION_BITS;

function bilinear(x: number): number {
  const a = Math.abs(x);
  return a < 1 ? 1 - a : 0;
}

/** Pillow's precompute_coeffs + normalize_coeffs_8bpc for one axis. */
function coefficients(inSize: number, outSize: number) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = 1 * filterScale; // Bilinear filter support is 1.
  const bounds: number[] = [];
  const kernels: number[][] = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const weights: number[] = [];
    let total = 0;
    for (let x = 0; x < xmax; x++) {
      const w = bilinear((x + xmin - center + 0.5) / filterScale);
      weights.push(w);
      total += w;
    }
    kernels.push(
      weights.map((w) => {
        const k = total !== 0 ? w / total : 0;
        return Math.trunc(k < 0 ? -0.5 + k * ONE : 0.5 + k * ONE);
      }),
    );
    bounds.push(xmin);
  }
  return { bounds, kernels };
}

function clip8(value: number): number {
  if (value <= 0) return 0;
  const v = Math.floor(value / ONE);
  return v > 255 ? 255 : v;
}

function resizeHorizontal(image: RgbImage, outWidth: number): RgbImage {
  const { bounds, kernels } = coefficients(image.width, outWidth);
  const out = new Uint8Array(outWidth * image.height * 3);
  for (let y = 0; y < image.height; y++) {
    const row = y * image.width * 3;
    for (let x = 0; x < outWidth; x++) {
      const k = kernels[x];
      const start = row + bounds[x] * 3;
      let r = ONE / 2,
        g = ONE / 2,
        b = ONE / 2;
      for (let i = 0; i < k.length; i++) {
        const p = start + i * 3;
        r += image.data[p] * k[i];
        g += image.data[p + 1] * k[i];
        b += image.data[p + 2] * k[i];
      }
      const o = (y * outWidth + x) * 3;
      out[o] = clip8(r);
      out[o + 1] = clip8(g);
      out[o + 2] = clip8(b);
    }
  }
  return { width: outWidth, height: image.height, data: out };
}

function resizeVertical(image: RgbImage, outHeight: number): RgbImage {
  const { bounds, kernels } = coefficients(image.height, outHeight);
  const out = new Uint8Array(image.width * outHeight * 3);
  const stride = image.width * 3;
  for (let y = 0; y < outHeight; y++) {
    const k = kernels[y];
    for (let x = 0; x < image.width; x++) {
      let r = ONE / 2,
        g = ONE / 2,
        b = ONE / 2;
      for (let i = 0; i < k.length; i++) {
        const p = (bounds[y] + i) * stride + x * 3;
        r += image.data[p] * k[i];
        g += image.data[p + 1] * k[i];
        b += image.data[p + 2] * k[i];
      }
      const o = (y * image.width + x) * 3;
      out[o] = clip8(r);
      out[o + 1] = clip8(g);
      out[o + 2] = clip8(b);
    }
  }
  return { width: image.width, height: outHeight, data: out };
}

/**
 * Resize like PIL `Image.resize(size, Image.BILINEAR)`. Each pass rounds to 8 bits, so the
 * pass order matters: like Pillow, run the vertical pass first only when the height shrinks
 * by more than twice as much as the width.
 */
export function resizeBilinear(src: RgbImage, outWidth: number, outHeight: number): RgbImage {
  const dy = src.height - outHeight;
  const horizontalFirst = !(dy > 0 && dy > (src.width - outWidth) * 2);
  let image = src;
  if (horizontalFirst) {
    if (outWidth !== image.width) image = resizeHorizontal(image, outWidth);
    if (outHeight !== image.height) image = resizeVertical(image, outHeight);
  } else {
    if (outHeight !== image.height) image = resizeVertical(image, outHeight);
    if (outWidth !== image.width) image = resizeHorizontal(image, outWidth);
  }
  return image;
}

/** Python's round(): halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Output size of torchvision `Resize(size)`: shorter side -> size, aspect ratio kept. */
export function resizedSize(width: number, height: number, size: number): [number, number] {
  if (width <= height) return [size, Math.trunc((size * height) / width)];
  return [Math.trunc((size * width) / height), size];
}

/** Full eval transform -> NCHW float32 tensor data of shape (1, 3, size, size). */
export function toModelInput(src: RgbImage, size: number, mean: number[], std: number[]): Float32Array {
  const [w, h] = resizedSize(src.width, src.height, size);
  const resized = w === src.width && h === src.height ? src : resizeBilinear(src, w, h);
  // torchvision CenterCrop offsets.
  const top = roundHalfEven((resized.height - size) / 2);
  const left = roundHalfEven((resized.width - size) / 2);
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = ((y + top) * resized.width + (x + left)) * 3;
      const o = y * size + x;
      for (let c = 0; c < 3; c++) {
        out[c * plane + o] = (resized.data[p + c] / 255 - mean[c]) / std[c];
      }
    }
  }
  return out;
}

export function softmax(logits: ArrayLike<number>): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  const exps = Array.from(logits, (v) => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

export function topK(probabilities: number[], k: number): { index: number; probability: number }[] {
  return probabilities
    .map((probability, index) => ({ index, probability }))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, k);
}
