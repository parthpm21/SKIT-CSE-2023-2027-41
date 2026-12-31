import test from "node:test";
import assert from "node:assert/strict";

import {
  detectMediaType,
  validateMediaFile,
  formatTimestamp,
  formatStatusLabel,
  formatTrustScoreSummary,
  sortFramesChronologically,
} from "../src/utils/analysisHelpers.js";
import { analyzeMedia, checkBackendHealth } from "../src/services/api.js";

test("detectMediaType identifies supported image and video formats", () => {
  assert.equal(detectMediaType({ name: "photo.jpg", type: "image/jpeg" }), "image");
  assert.equal(detectMediaType({ name: "frame.PNG", type: "" }), "image");
  assert.equal(detectMediaType({ name: "clip.mp4", type: "video/mp4" }), "video");
  assert.equal(detectMediaType({ name: "movie.mkv", type: "" }), "video");
  assert.equal(detectMediaType({ name: "doc.pdf", type: "application/pdf" }), null);
});

test("validateMediaFile rejects missing, empty, and unsupported files", () => {
  assert.equal(validateMediaFile(null).valid, false);
  assert.equal(
    validateMediaFile({ name: "empty.png", type: "image/png", size: 0 }).valid,
    false
  );
  assert.equal(
    validateMediaFile({ name: "bad.exe", type: "application/octet-stream", size: 120 }).valid,
    false
  );
  assert.deepEqual(
    validateMediaFile({ name: "ok.webp", type: "image/webp", size: 1024 }),
    { valid: true, mediaType: "image", error: null }
  );
});

test("formatTrustScoreSummary handles null/inconclusive honestly", () => {
  const summary = formatTrustScoreSummary({
    trust_score: null,
    verdict: "inconclusive",
    status: "insufficient_evidence",
    explanation: "No detection model loaded.",
  });
  assert.equal(summary.hasNumericScore, false);
  assert.equal(summary.displayScore, "Unavailable");
  assert.equal(summary.displayVerdict, "Inconclusive");
  assert.equal(summary.statusLabel, "Insufficient Evidence");
  assert.equal(summary.explanation, "No detection model loaded.");
});

test("formatTrustScoreSummary handles missing payload gracefully", () => {
  const summary = formatTrustScoreSummary(null);
  assert.equal(summary.hasNumericScore, false);
  assert.equal(summary.displayScore, "Unavailable");
  assert.equal(summary.displayVerdict, "Inconclusive");
});

test("formatTimestamp and formatStatusLabel produce readable labels", () => {
  assert.equal(formatTimestamp(0), "00:00.0");
  assert.equal(formatTimestamp(65.24), "01:05.2");
  assert.equal(formatTimestamp(-1), "N/A");
  assert.equal(formatTimestamp(null), "N/A");
  assert.equal(formatStatusLabel("insufficient_evidence"), "Insufficient Evidence");
  assert.equal(formatStatusLabel("scoring_deferred"), "Scoring Deferred");
});

test("sortFramesChronologically orders frames by timestamp then frame_number", () => {
  const input = [
    { frame_number: 30, timestamp_seconds: 1.0 },
    { frame_number: 0, timestamp_seconds: 0.0 },
    { frame_number: 15, timestamp_seconds: 0.5 },
    { frame_number: null, timestamp_seconds: null },
  ];
  const sorted = sortFramesChronologically(input);
  assert.deepEqual(
    sorted.map((f) => f.frame_number),
    [0, 15, 30, null]
  );
  // Original array must not be mutated
  assert.equal(input[0].frame_number, 30);
});

test("analyzeMedia dispatches image and video to the right backend endpoints", async () => {
  const calls = [];
  const mockFetch = async (url, init) => {
    calls.push({ url, method: init?.method, body: init?.body });
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ success: true, trust_score: { trust_score: null, verdict: "inconclusive" } }),
    };
  };

  const imageFile = new Blob(["abc"], { type: "image/png" });
  Object.defineProperty(imageFile, "name", { value: "sample.png" });
  await analyzeMedia(imageFile, {}, mockFetch);

  const videoFile = new Blob(["xyz"], { type: "video/mp4" });
  Object.defineProperty(videoFile, "name", { value: "sample.mp4" });
  await analyzeMedia(videoFile, {}, mockFetch);

  assert.equal(calls.length, 2);
  assert.ok(calls[0].url.endsWith("/api/v1/interpretability/image"));
  assert.ok(calls[1].url.endsWith("/api/v1/interpretability/video"));
  assert.equal(calls[0].method, "POST");
  assert.equal(calls[1].method, "POST");
});

test("analyzeMedia surfaces backend error detail cleanly", async () => {
  const mockFetch = async () => ({
    ok: false,
    status: 415,
    headers: { get: () => "application/json" },
    json: async () => ({ detail: "Unsupported image format '.txt'." }),
  });

  const file = new Blob(["abc"], { type: "image/png" });
  Object.defineProperty(file, "name", { value: "sample.png" });

  await assert.rejects(
    () => analyzeMedia(file, {}, mockFetch),
    /Unsupported image format/
  );
});

test("checkBackendHealth calls /health endpoint", async () => {
  let calledUrl = "";
  const mockFetch = async (url) => {
    calledUrl = url;
    return {
      ok: true,
      status: 200,
      json: async () => ({ status: "healthy" }),
    };
  };

  const res = await checkBackendHealth(mockFetch);
  assert.ok(calledUrl.endsWith("/health"));
  assert.equal(res.status, "healthy");
});

test("formatTrustScoreSummary handles scoring_deferred, failed, and error honestly", () => {
  const deferred = formatTrustScoreSummary({
    trust_score: null,
    verdict: "inconclusive",
    status: "scoring_deferred",
    explanation: "Formula deferred.",
  });
  assert.equal(deferred.hasNumericScore, false);
  assert.equal(deferred.displayScore, "Unavailable");
  assert.equal(deferred.displayVerdict, "Inconclusive");
  assert.equal(deferred.statusLabel, "Scoring Deferred");

  const failed = formatTrustScoreSummary({
    trust_score: null,
    verdict: "inconclusive",
    status: "failed",
    explanation: "All frames failed.",
  });
  assert.equal(failed.hasNumericScore, false);
  assert.equal(failed.statusLabel, "Failed");

  const errored = formatTrustScoreSummary({
    trust_score: Number.NaN,
    verdict: "inconclusive",
    status: "error",
    explanation: "Pipeline error.",
  });
  assert.equal(errored.hasNumericScore, false);
  assert.equal(errored.displayScore, "Unavailable");
  assert.equal(errored.statusLabel, "Error");
});

test("validateMediaFile accepts uppercase supported extensions and rejects unknown ones", () => {
  assert.deepEqual(
    validateMediaFile({ name: "VIDEO.MP4", type: "", size: 2048 }),
    { valid: true, mediaType: "video", error: null }
  );
  assert.deepEqual(
    validateMediaFile({ name: "PHOTO.JPG", type: "", size: 512 }),
    { valid: true, mediaType: "image", error: null }
  );
  assert.equal(
    validateMediaFile({ name: "ARCHIVE.ZIP", type: "application/zip", size: 512 }).valid,
    false
  );
});

test("analyzeMedia surfaces network failure cleanly without fabricating results", async () => {
  const failingFetch = async () => {
    throw new TypeError("Failed to fetch");
  };
  const file = new Blob(["abc"], { type: "image/png" });
  Object.defineProperty(file, "name", { value: "sample.png" });

  await assert.rejects(
    () => analyzeMedia(file, {}, failingFetch),
    /Unable to reach the TruthLens backend/
  );
});
