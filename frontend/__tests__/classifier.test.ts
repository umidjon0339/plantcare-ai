import { describe, expect, it } from "vitest";

import { labelFor, type ModelManifest } from "@/lib/classifier";
import { validateImageFile, formatPercent } from "@/lib/upload";

import manifest from "../public/model/model.json";

const real = manifest as unknown as ModelManifest;

describe("exported model manifest", () => {
  it("describes every class in English and Uzbek", () => {
    expect(real.class_names.length).toBe(15);
    for (const name of real.class_names) {
      const en = labelFor(real, name, "en");
      const uz = labelFor(real, name, "uz");
      expect(en.info).not.toBeNull();
      expect(uz.condition).not.toBe("");
      expect(uz.info!.prevention.length).toBe(en.info!.prevention.length);
    }
    expect(real.file).toMatch(/\.onnx$/);
  });

  it("falls back to a readable label for unknown classes", () => {
    expect(labelFor(real, "Corn___Common_rust", "uz")).toMatchObject({ plant: "Corn", condition: "Common rust", info: null });
  });
});

describe("upload helpers", () => {
  it("validates files", () => {
    expect(validateImageFile(new File(["x"], "a.png", { type: "image/png" }))).toBeNull();
    expect(validateImageFile(new File(["x"], "a.gif", { type: "image/gif" }))).toBe("type");
    expect(validateImageFile(new File([], "a.jpg", { type: "image/jpeg" }))).toBe("empty");
    expect(validateImageFile(new File([new Uint8Array(2 * 1024 * 1024)], "b.jpg", { type: "image/jpeg" }), 1)).toBe("size");
  });

  it("formats percentages without a misleading 0%", () => {
    expect(formatPercent(0.976)).toBe("98%");
    expect(formatPercent(0.001)).toBe("<1%");
    expect(formatPercent(0)).toBe("0%");
  });
});
