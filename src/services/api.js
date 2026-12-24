import { validateMediaFile } from "../utils/analysisHelpers.js";

const envBaseUrl =
  typeof import.meta !== "undefined" &&
  import.meta.env &&
  typeof import.meta.env.VITE_API_BASE_URL === "string"
    ? import.meta.env.VITE_API_BASE_URL.trim()
    : "";

export const API_BASE_URL = (envBaseUrl || "http://localhost:8000").replace(
  /\/+$/,
  ""
);

async function parseErrorDetail(response) {
  try {
    const contentType = response.headers?.get?.("content-type") || "";
    if (contentType.includes("application/json")) {
      const body = await response.json();
      if (typeof body?.detail === "string" && body.detail.trim()) {
        return body.detail;
      }
      if (Array.isArray(body?.detail) && body.detail.length > 0) {
        return body.detail
          .map((item) => item?.msg || JSON.stringify(item))
          .join("; ");
      }
    } else {
      const text = await response.text();
      if (text && text.trim()) {
        return text.trim();
      }
    }
  } catch {
    // Fall back to generic status message below.
  }
  return `Request failed with status ${response.status}.`;
}

async function postMediaForm(endpoint, formData, fetchImpl = fetch) {
  let response;
  try {
    response = await fetchImpl(`${API_BASE_URL}${endpoint}`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    const reason = err?.message ? ` (${err.message})` : "";
    throw new Error(
      `Unable to reach the TruthLens backend at ${API_BASE_URL}${reason}. Make sure the FastAPI server is running.`,
      { cause: err }
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }

  return response.json();
}

export async function analyzeImage(file, options = {}, fetchImpl = fetch) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("target_width", String(options.targetWidth ?? 224));
  formData.append("target_height", String(options.targetHeight ?? 224));
  formData.append("normalization", options.normalization ?? "imagenet");
  formData.append("resize_mode", options.resizeMode ?? "letterbox");
  formData.append(
    "extract_noise_residuals",
    String(options.extractNoiseResiduals ?? true)
  );
  formData.append(
    "align_to_original_resolution",
    String(options.alignToOriginalResolution ?? true)
  );

  return postMediaForm("/api/v1/interpretability/image", formData, fetchImpl);
}

export async function analyzeVideo(file, options = {}, fetchImpl = fetch) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("interval_seconds", String(options.intervalSeconds ?? 1.0));
  formData.append("max_frames", String(options.maxFrames ?? 16));
  formData.append(
    "align_to_original_resolution",
    String(options.alignToOriginalResolution ?? true)
  );

  return postMediaForm("/api/v1/interpretability/video", formData, fetchImpl);
}

export async function analyzeMedia(file, options = {}, fetchImpl = fetch) {
  const validation = validateMediaFile(file);
  if (!validation.valid) {
    throw new Error(validation.error);
  }

  if (validation.mediaType === "video") {
    return analyzeVideo(file, options, fetchImpl);
  }

  return analyzeImage(file, options, fetchImpl);
}

export async function checkBackendHealth(fetchImpl = fetch) {
  const response = await fetchImpl(`${API_BASE_URL}/health`);
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}.`);
  }
  return response.json();
}
