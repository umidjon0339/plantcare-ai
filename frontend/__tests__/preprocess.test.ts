import { describe, expect, it } from "vitest";

import { resizeBilinear, resizedSize, roundHalfEven, softmax, toModelInput, topK } from "@/lib/preprocess";

import fixture from "./fixtures/pil_fixture.json";

describe("browser preprocessing matches PIL/torchvision", () => {
  it.each(fixture.resize)("resizes $width×$height -> $out_width×$out_height exactly like PIL", (c) => {
    const out = resizeBilinear({ width: c.width, height: c.height, data: Uint8Array.from(c.data) }, c.out_width, c.out_height);
    expect(Array.from(out.data)).toEqual(c.expected);
  });

  it.each(fixture.transform)("matches the eval transform for a $width×$height image", (c) => {
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    const out = toModelInput({ width: c.width, height: c.height, data: Uint8Array.from(c.data) }, c.size, mean, std);
    expect(out.length).toBe(c.expected.length);
    const maxDiff = Math.max(...Array.from(out, (v, i) => Math.abs(v - c.expected[i])));
    expect(maxDiff).toBeLessThan(1e-5);
  });

  it("computes torchvision resize sizes and Python rounding", () => {
    expect(resizedSize(256, 256, 160)).toEqual([160, 160]);
    expect(resizedSize(4000, 3000, 160)).toEqual([213, 160]);
    expect(resizedSize(3000, 4000, 160)).toEqual([160, 213]);
    expect([0.5, 1.5, 2.5, 2.4, 2.6].map(roundHalfEven)).toEqual([0, 2, 2, 2, 3]);
  });

  it("ranks softmax probabilities", () => {
    const p = softmax([1, 3, 2]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect(topK(p, 2).map((s) => s.index)).toEqual([1, 2]);
  });
});
