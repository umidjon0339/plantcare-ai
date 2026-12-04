// Copies ONNX Runtime's WebAssembly binary into public/ort so the site serves it
// itself (no CDN). Runs before `dev` and `build`.
import { copyFileSync, mkdirSync } from "node:fs";

const dist = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
const target = new URL("../public/ort/", import.meta.url);
mkdirSync(target, { recursive: true });
copyFileSync(new URL("ort-wasm-simd-threaded.wasm", dist), new URL("ort-wasm-simd-threaded.wasm", target));
console.log("Copied ort-wasm-simd-threaded.wasm to public/ort/");
