import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Analyzer } from "@/components/Analyzer";
import { LanguageProvider, setLang } from "@/components/LanguageProvider";
import type { ModelInfo, PredictionResponse } from "@/lib/api";

// Test fixtures for the mocked API, not real model output.
const READY_MODEL: ModelInfo = {
  model_ready: true,
  architecture: "mobilenet_v3_large",
  model_id: "mobilenet-test",
  num_classes: 2,
  image_size: 160,
  class_names: ["Tomato_Early_blight", "Tomato_healthy"],
  classes: [
    { class_name: "Tomato_Early_blight", plant: "Tomato", condition: "Early blight", is_healthy: false },
    { class_name: "Tomato_healthy", plant: "Tomato", condition: "Healthy", is_healthy: true },
  ],
  supported_formats: ["JPEG", "PNG", "WebP"],
  max_upload_mb: 10,
  low_confidence_threshold: 0.6,
};

const PREDICTION: PredictionResponse = {
  success: true,
  prediction: { class_name: "Tomato_Early_blight", plant: "Tomato", condition: "Early blight", is_healthy: false, confidence: 0.42 },
  alternatives: [{ class_name: "Tomato_healthy", plant: "Tomato", condition: "Healthy", is_healthy: true, confidence: 0.3 }],
  warning: "Low confidence (42%).",
  inference_time_ms: 12.3,
  model_id: "mobilenet-test",
  disease_info: { description: "A fungal disease.", symptoms: ["Target-like spots"], prevention: ["Rotate crops"], sources: [] },
};

const PREDICTION_UZ: PredictionResponse = {
  ...PREDICTION,
  prediction: { ...PREDICTION.prediction, plant: "Pomidor", condition: "Alternarioz (erta kuyish)" },
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function mockApi(modelInfo: ModelInfo, predict: (url: string) => Response) {
  const fetchMock = vi.fn(async (url: string) => (url.includes("/model-info") ? json(modelInfo) : predict(url)));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function renderApp() {
  return render(
    <LanguageProvider>
      <Analyzer />
    </LanguageProvider>,
  );
}

function chooseFile(file: File) {
  fireEvent.change(screen.getByTestId("file-input"), { target: { files: [file] } });
}

const leaf = () => new File(["fake-bytes"], "leaf.jpg", { type: "image/jpeg" });
const checkButton = () => screen.getByRole("button", { name: /check leaf|tekshirish/i }) as HTMLButtonElement;

beforeEach(() => {
  window.localStorage.setItem("plantcare-lang", "en");
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:preview", revokeObjectURL: () => {} }));
});

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
});

describe("Analyzer", () => {
  it("uploads an image and shows the verdict, warning, advice and alternatives", async () => {
    mockApi(READY_MODEL, () => json(PREDICTION));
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
  });

  it("uses Uzbek by default and asks the API for Uzbek text", async () => {
    window.localStorage.clear();
    const fetchMock = mockApi(READY_MODEL, () => json(PREDICTION_UZ));
    renderApp();
    expect(await screen.findByText("Model tayyor")).toBeTruthy();
    chooseFile(leaf());
    fireEvent.click(checkButton());
    expect((await screen.findByTestId("predicted-condition")).textContent).toBe("Alternarioz (erta kuyish)");
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/predict?lang=uz"))).toBe(true);
  });

  it("re-fetches the shown result when the language changes", async () => {
    mockApi(READY_MODEL, (url) => json(url.endsWith("lang=uz") ? PREDICTION_UZ : PREDICTION));
    renderApp();
    await screen.findByText("Model ready");
    chooseFile(leaf());
    fireEvent.click(checkButton());
    await screen.findByText("Early blight");

    act(() => setLang("uz"));
    expect(await screen.findByText("Alternarioz (erta kuyish)")).toBeTruthy();
  });

  it("rejects unsupported files before uploading", async () => {
    mockApi(READY_MODEL, () => json(PREDICTION));
    renderApp();
    await screen.findByText("Model ready");
    chooseFile(new File(["x"], "notes.txt", { type: "text/plain" }));
    expect((await screen.findByRole("alert")).textContent).toMatch(/not supported/);
    expect(screen.queryByAltText(/Selected photo/)).toBeNull();
  });

  it("shows API errors in plain language", async () => {
    mockApi(READY_MODEL, () => json({ success: false, detail: "The image file is corrupted or truncated." }, 422));
    renderApp();
    await screen.findByText("Model ready");
    chooseFile(leaf());
    fireEvent.click(checkButton());
    expect(await screen.findByText("The file is not an image or is damaged.")).toBeTruthy();
  });

  it("disables checking when no model is loaded", async () => {
    mockApi({ ...READY_MODEL, model_ready: false, architecture: null, class_names: [], classes: [] }, () => json(PREDICTION));
    renderApp();
    expect(await screen.findByText("No model loaded")).toBeTruthy();
    chooseFile(leaf());
    await waitFor(() => expect(checkButton().disabled).toBe(true));
  });

  it("reports an unreachable backend", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    renderApp();
    expect(await screen.findByText("Server unreachable")).toBeTruthy();
    expect(screen.getByText(/Cannot reach the server/)).toBeTruthy();
  });

  it("opens the help dialog with the model's own class list", async () => {
    mockApi(READY_MODEL, () => json(PREDICTION));
    renderApp();
    await screen.findByText("Model ready");
    fireEvent.click(screen.getByRole("button", { name: /how it works/i }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toMatch(/Tomato · 2 conditions/);
    expect(dialog.textContent).toMatch(/Early blight/);
  });
});
