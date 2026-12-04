import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Analyzer } from "@/components/Analyzer";
import { LanguageProvider, setLang } from "@/components/LanguageProvider";
import { ImageDecodeError, type ModelManifest, type Prediction } from "@/lib/classifier";

// The real ONNX model cannot run in jsdom; the loader is replaced by a fake classifier.
// These fixtures are test data, not model output.
const MANIFEST: ModelManifest = {
  model_id: "mobilenet-test",
  architecture: "mobilenet_v3_large",
  file: "test.onnx",
  precision: "fp32",
  image_size: 160,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
  low_confidence_threshold: 0.6,
  class_names: ["Tomato_Early_blight", "Tomato_healthy"],
  classes: {
    Tomato_Early_blight: {
      is_healthy: false,
      sources: [{ title: "Extension fact sheet", url: "https://example.org/early-blight" }],
      en: { plant: "Tomato", condition: "Early blight", description: "A fungal disease.", symptoms: ["Target-like spots"], prevention: ["Rotate crops"] },
      uz: { plant: "Pomidor", condition: "Alternarioz (erta kuyish)", description: "Zamburugʻ kasalligi.", symptoms: ["Nishonsimon dogʻlar"], prevention: ["Almashlab eking"] },
    },
    Tomato_healthy: {
      is_healthy: true,
      sources: [],
      en: { plant: "Tomato", condition: "Healthy", description: "", symptoms: [], prevention: [] },
      uz: { plant: "Pomidor", condition: "Sogʻlom", description: "", symptoms: [], prevention: [] },
    },
  },
};

const UNCERTAIN: Prediction = {
  top: { class_name: "Tomato_Early_blight", confidence: 0.42 },
  alternatives: [{ class_name: "Tomato_healthy", confidence: 0.3 }],
  uncertain: true,
  inferenceMs: 40,
};

const loader = vi.hoisted(() => ({ load: vi.fn() }));
vi.mock("@/lib/classifier", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/classifier")>()),
  loadClassifier: loader.load,
}));

function readyModel(predict: () => Promise<Prediction>) {
  loader.load.mockImplementation(async (onProgress?: (f: number) => void) => {
    onProgress?.(0.5);
    return { manifest: MANIFEST, predict: vi.fn(predict) };
  });
}

function renderApp() {
  return render(
    <LanguageProvider>
      <Analyzer />
    </LanguageProvider>,
  );
}

const leaf = () => new File(["fake-bytes"], "leaf.jpg", { type: "image/jpeg" });
const chooseFile = (file: File) => fireEvent.change(screen.getByTestId("file-input"), { target: { files: [file] } });
const checkButton = () => screen.getByRole("button", { name: /check leaf|tekshirish/i }) as HTMLButtonElement;

beforeEach(() => {
  window.localStorage.setItem("plantcare-lang", "en");
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:preview", revokeObjectURL: () => {} }));
});

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
  loader.load.mockReset();
});

describe("Analyzer (in-browser model)", () => {
  it("analyses a photo and shows verdict, warning, advice, alternatives and details", async () => {
    readyModel(async () => UNCERTAIN);
    renderApp();
    await screen.findByText("Model ready");
    expect(checkButton().disabled).toBe(true); // Nothing selected yet.

    chooseFile(leaf());
    expect(await screen.findByAltText("Selected photo: leaf.jpg")).toBeTruthy();
    fireEvent.click(checkButton());

    expect((await screen.findByTestId("predicted-condition")).textContent).toBe("Early blight");
    expect(screen.getByText("42%")).toBeTruthy();
    expect(screen.getByText(/Uncertain result/)).toBeTruthy();
    expect(screen.getByText("Rotate crops")).toBeTruthy();
    expect(screen.getByText(/Tomato · Healthy/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /details/i }));
    expect(await screen.findByText("Target-like spots")).toBeTruthy();
    expect(screen.getByRole("link", { name: /Extension fact sheet/ })).toBeTruthy();
  });

  it("shows the result in Uzbek by default and switches language instantly", async () => {
    window.localStorage.clear();
    readyModel(async () => UNCERTAIN);
    renderApp();
    expect(await screen.findByText("Model tayyor")).toBeTruthy();
    chooseFile(leaf());
    await screen.findByAltText(/leaf.jpg/);
    fireEvent.click(checkButton());
    expect((await screen.findByTestId("predicted-condition")).textContent).toBe("Alternarioz (erta kuyish)");
    expect(screen.getByText("Almashlab eking")).toBeTruthy();

    act(() => setLang("en"));
    expect(screen.getByTestId("predicted-condition").textContent).toBe("Early blight");
  });

  it("rejects unsupported files before analysing", async () => {
    readyModel(async () => UNCERTAIN);
    renderApp();
    await screen.findByText("Model ready");
    chooseFile(new File(["x"], "notes.txt", { type: "text/plain" }));
    expect((await screen.findByRole("alert")).textContent).toMatch(/not supported/);
    expect(screen.queryByAltText(/Selected photo/)).toBeNull();
  });

  it("explains unreadable images in plain language", async () => {
    readyModel(async () => {
      throw new ImageDecodeError("decode");
    });
    renderApp();
    await screen.findByText("Model ready");
    chooseFile(leaf());
    await screen.findByAltText(/leaf.jpg/);
    fireEvent.click(checkButton());
    expect(await screen.findByText("The file is not an image or is damaged.")).toBeTruthy();
  });

  it("keeps checking disabled while the model downloads", async () => {
    loader.load.mockImplementation((onProgress?: (f: number) => void) => {
      onProgress?.(0.25);
      return new Promise(() => {}); // Never finishes.
    });
    renderApp();
    expect(await screen.findByText(/Loading model… 25%/)).toBeTruthy();
    chooseFile(leaf());
    await waitFor(() => expect(checkButton().disabled).toBe(true));
  });

  it("reports a failed download and retries", async () => {
    loader.load.mockRejectedValueOnce(new Error("offline"));
    renderApp();
    expect(await screen.findByText("Model failed to load")).toBeTruthy();
    expect(screen.getByText(/could not be downloaded/)).toBeTruthy();

    readyModel(async () => UNCERTAIN);
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Model ready")).toBeTruthy();
  });

  it("opens the help dialog with the model's own class list", async () => {
    readyModel(async () => UNCERTAIN);
    renderApp();
    await screen.findByText("Model ready");
    fireEvent.click(screen.getByRole("button", { name: /how it works/i }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toMatch(/Tomato · 2 conditions/);
    expect(dialog.textContent).toMatch(/never uploaded/);
  });
});
