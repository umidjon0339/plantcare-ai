import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, API_BASE_URL, fetchModelInfo, predictImage } from "@/lib/api";
import { formatPercent, validateImageFile } from "@/lib/upload";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

afterEach(() => vi.unstubAllGlobals());

describe("API client", () => {
  it("posts the image as multipart form data", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ success: true }));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["x"], "leaf.jpg", { type: "image/jpeg" });

    await predictImage(file);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_BASE_URL}/predict?lang=en`);
    expect(init.method).toBe("POST");
    expect((init.body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("surfaces the backend's error detail and status", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ success: false, detail: "Image is too large." }, 413)));
    const error = await predictImage(new File(["x"], "a.jpg", { type: "image/jpeg" })).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(413);
    expect(error.message).toBe("Image is too large.");
  });

  it("falls back to a generic message for non-JSON errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html>Bad gateway</html>", { status: 502 })));
    await expect(fetchModelInfo()).rejects.toThrow("Request failed with status 502.");
  });

  it("explains when the backend is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const error = await fetchModelInfo().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(0);
    expect(error.message).toContain("Cannot reach the PlantCare API");
  });
});

describe("validateImageFile", () => {
  it("sends the requested language", async () => {
    const fetchMock = vi.fn<(url: string) => Promise<Response>>(async () => jsonResponse({ success: true }));
    vi.stubGlobal("fetch", fetchMock);
    await predictImage(new File(["x"], "leaf.jpg", { type: "image/jpeg" }), "uz");
    await fetchModelInfo("uz");
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([`${API_BASE_URL}/predict?lang=uz`, `${API_BASE_URL}/model-info?lang=uz`]);
  });

  it("accepts supported images", () => {
    expect(validateImageFile(new File(["x"], "a.png", { type: "image/png" }))).toBeNull();
  });

  it("rejects unsupported types", () => {
    expect(validateImageFile(new File(["x"], "a.gif", { type: "image/gif" }))).toBe("type");
  });

  it("rejects empty and oversized files", () => {
    expect(validateImageFile(new File([], "a.jpg", { type: "image/jpeg" }))).toBe("empty");
    const big = new File([new Uint8Array(2 * 1024 * 1024)], "big.jpg", { type: "image/jpeg" });
    expect(validateImageFile(big, 1)).toBe("size");
  });
});

describe("formatPercent", () => {
  it("rounds and never shows a misleading 0%", () => {
    expect(formatPercent(0.976)).toBe("98%");
    expect(formatPercent(0.001)).toBe("<1%");
    expect(formatPercent(0)).toBe("0%");
  });
});
