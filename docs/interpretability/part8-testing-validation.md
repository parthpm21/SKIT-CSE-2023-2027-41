# User Story 3 – Part 8: Testing, Validation, and Documentation

## 1. Overview

This document summarizes the testing, validation, fixes, and known limitations for **User Story 3 (Parts 1–7)** of TruthLens on the `pranjal-feature` branch.

> **Important Note:** No trained deepfake/AI detection model or approved numeric Trust Score formula is currently loaded in TruthLens. All live tests verify the actual preprocessing, interpretability, Trust Score gating, API, and frontend integration behavior truthfully without fabricating scores, verdicts, or placeholder heatmaps.

---

## 2. Image Detection Testing

Tested via `tests/test_image_interpretability.py`, `tests/test_image_preprocessor.py`, `tests/test_validator.py`, and `tests/test_part7_backend_integration.py`.

**What was validated:**
- Input format handling across PIL Image, raw bytes, NumPy array, `ProcessedImage`, and disk file path.
- `POST /api/v1/interpretability/image` end-to-end processing returning JSON-serializable responses with original/target sizes, scale factor, letterbox padding offsets, EXIF metadata, noise residual status, interpretability flags, and Trust Score payload.
- Truthful no-model behavior: `gradcam_available: false`, `attention_available: false`, `gradcam_heatmap_data_url: null`, `attention_heatmap_data_url: null`, and clear `"unavailable"` status messages.
- EXIF metadata with an editing signature (`Adobe Photoshop`) is surfaced (`exif_present: true`, `has_editing_signature: true`) with an informational warning without triggering a fake manipulation verdict.
- Error handling:
  - Empty file upload -> HTTP `400`.
  - Unsupported format (e.g., `.pdf`) -> HTTP `415`.
  - Corrupted image bytes -> HTTP `400`.
  - Invalid `target_width`/`target_height` (< 32), `normalization`, or `resize_mode` -> HTTP `422`.
  - Invalid/non-finite tensors (`NaN`/`Inf`, wrong channels) safely isolated with `status="skipped"`.
- Backward compatibility of existing `/health`, `/api/v1/ingest/image`, and `/api/v1/manifest/summary` routes.

---

## 3. Video Detection Testing

Tested via `tests/test_video_frame_extractor.py`, `tests/test_video_frame_analyzer.py`, `tests/test_video_frame_integration.py`, `tests/test_video_interpretability.py`, `tests/test_video_preprocessor.py`, and `tests/test_part7_backend_integration.py`.

**What was validated:**
- Frame extraction (`VideoFrameExtractor`, Part 3) preserves frame numbers, timestamps, FPS, duration, resolution, and strict chronological ordering.
- Per-frame analysis (`VideoFrameAnalyzer`, Part 4) and end-to-end video integration (`VideoInterpretabilityIntegration`, Part 5) reuse Parts 1–2 cleanly without duplicating analysis.
- `POST /api/v1/interpretability/video` returns ordered `frames[]`, stream metadata, aggregate interpretability status, and Trust Score payload.
- Partial frame failure isolation: when one frame fails (`status="error"`), remaining valid frames still complete, failed frames have `null` heatmaps, and `failed_count` / `analysis_coverage` are reported accurately.
- Error handling:
  - Empty video upload -> HTTP `400`.
  - Unsupported format (e.g., `.txt`) -> HTTP `415`.
  - Corrupted video bytes -> HTTP `400`.
  - Invalid `interval_seconds` (`0`, `-1`, `nan`, `inf`) or `max_frames` (`0`, `129`) -> HTTP `422`.
  - Missing files, zero-byte files, invalid FPS, and decode failures raise/return structured errors cleanly.

---

## 4. Heatmap Validation

Tested via `tests/test_gradcam.py`, `tests/test_attention_rollout.py`, `tests/test_image_interpretability.py`, `tests/test_video_frame_integration.py`, `tests/test_video_interpretability.py`, and `tests/test_part7_backend_integration.py`.

**What was validated:**
- **Grad-CAM:**
  - `GradCAMEngine` reports `is_available() == False` and raises a clear `RuntimeError` when no PyTorch model is attached.
  - Verified with both mock engines and a real PyTorch CNN (`test_gradcam_integration_with_real_pytorch_cnn`) producing normalized `[0.0, 1.0]` 2D heatmaps.
  - Per-frame error isolation verified after fixing PyTorch/NumPy tensor handling in two mock tests (`test_video_frame_integration.py`).
- **Attention Rollout:**
  - Mathematical exactness verified step-by-step (head averaging, residual `A + I`, row normalization summing to `1.0`, layer multiplication).
  - Supports 2D `(N, N)`, 3D `(H, N, N)`, 4D `(1, H, N, N)`, NumPy arrays, and PyTorch tensors.
  - `rollout_to_heatmap` produces finite, normalized `[0.0, 1.0]` 2D heatmaps for square and non-square patch grids.
  - Invalid inputs (empty, `None`, non-square, mismatched sequence lengths, `NaN`/`Inf`, invalid dimensions) are rejected with clear errors.
- **Spatial Alignment & PNG Encoding:**
  - `unpad_and_resize_heatmap` removes letterbox padding and resizes heatmaps back to original image dimensions `(H, W) == (orig_h, orig_w)`. Verified via `POST /api/v1/interpretability/image` with `align_to_original_resolution=true` (300×200 image -> `[200, 300]` heatmap and PNG).
  - `_encode_heatmap_data_url` validated to produce decodable `data:image/png;base64,...` PNGs matching input `(H, W)`, handle constant/out-of-range inputs safely via clipping, and return `None` for `None`, empty, 1D, 3D, `NaN`, or `Inf` arrays.
  - Video endpoint validated to encode genuine per-frame Grad-CAM and Attention Rollout heatmaps into decodable PNG data URLs matching frame dimensions while leaving failed frames `null`.

---

## 5. Trust Score Validation

Tested via `tests/test_trust_score.py`, `tests/test_part7_backend_integration.py`, and `tests/frontend_integration.test.mjs`.

**What was validated:**
- Without a trained detection model / approved scoring formula:
  - `trust_score` is always `null` (never random or fabricated).
  - `verdict` is always `"inconclusive"`.
  - `score_range` is `[0, 100]`.
  - `scoring_formula_active` is `false`.
  - `method_availability.used_for_scoring` is `false`.
- Status states behave accurately across image and video:
  - `insufficient_evidence`: valid analysis completed with no model predictions.
  - `scoring_deferred`: informational prediction metadata present, scoring still deferred.
  - `error` / `failed`: image error, empty video, or all frames failed.
- Having Grad-CAM/Attention Rollout heatmaps or EXIF editing signatures does **not** fabricate a numeric score or authenticity verdict.
- Non-finite values (`NaN`, `Inf`) in informational prediction metadata serialize cleanly to `null` (strict JSON compliance).
- Partial video failures record `analyzed_count`, `failed_count`, `missing_count`, `analysis_coverage`, and neutral warnings.
- Frontend `formatTrustScoreSummary` displays `"Unavailable"` and `"Inconclusive"` honestly for `null`, missing, `NaN`, `scoring_deferred`, `failed`, and `error` payloads.

---

## 6. Test Results

### Backend & Integration (`pytest -q`)
- **Result:** **194 passed, 0 failed, 6 warnings** (2.46s)
- Breakdown by file:
  - `test_attention_rollout.py`: 21 passed
  - `test_dataset_manifest.py`: 5 passed
  - `test_gateway_api.py`: 9 passed
  - `test_gradcam.py`: 4 passed
  - `test_image_interpretability.py`: 23 passed
  - `test_image_preprocessor.py`: 16 passed
  - `test_part7_backend_integration.py`: 17 passed (includes 6 new Part 8 tests)
  - `test_trust_score.py`: 11 passed
  - `test_validator.py`: 6 passed
  - `test_video_frame_analyzer.py`: 16 passed
  - `test_video_frame_extractor.py`: 24 passed
  - `test_video_frame_integration.py`: 18 passed (2 fixed in Part 8)
  - `test_video_interpretability.py`: 17 passed
  - `test_video_preprocessor.py`: 7 passed

### Frontend Integration & Build
- `node --test tests/frontend_integration.test.mjs`: **12 passed, 0 failed** (157.5ms; includes 3 new Part 8 tests)
- `npx eslint` on User Story 3 frontend & test files (`api.js`, `analysisHelpers.js`, `Analyze.jsx`, `Results.jsx`, `HeatmapViewer.jsx`, `FrameTimeline.jsx`, `AnalysisProgress.jsx`, `frontend_integration.test.mjs`): **0 errors, 0 warnings**
- `npm run build` (`vite build`): **Passed** (1873 modules, built in 1.12s)
- Full `npm run lint`: **1 pre-existing error** in unrelated teammate file `src/components/home/CTA.jsx` (`'ShieldCheck' is defined but never used`). Left untouched to respect teammate work.

### Errors Fixed in Part 8
1. **`tests/test_video_frame_integration.py`** (`test_mock_gradcam_engine_association` and `test_mock_gradcam_error_isolation_across_frames`):
   - **Cause:** When PyTorch is installed, `video_integration.py` passes a `torch.Tensor` to `gradcam_engine.generate_heatmap(...)`. Both mock helpers called `np.mean(input_tensor)` directly, causing `TypeError: mean() got an unexpected keyword argument 'axis'`.
   - **Fix:** Updated both mock helpers to convert `torch.Tensor` inputs via `.detach().cpu().numpy()` before calling `np.mean(...)`, matching both NumPy-only and PyTorch environments.

---

## 7. Known Issues and Limitations

1. **No Trained Detection Model Loaded:** Grad-CAM and Attention Rollout return `unavailable` on live uploads, and Trust Score remains `null` / `"inconclusive"` until a trained model and approved scoring specification are integrated.
2. **Video Heatmap Display in Frontend UI:** `HeatmapViewer.jsx` currently overlays heatmaps only for still images. For video results, `Results.jsx` renders the `<video>` player and `FrameTimeline.jsx` reports per-frame availability flags rather than overlaying per-frame heatmaps on the video player.
3. **Pre-existing Unrelated Lint Error:** `src/components/home/CTA.jsx` line 2 has an unused import (`ShieldCheck`). Not modified because it is outside User Story 3.
4. **Minor Deprecation Warnings (Non-failing):**
   - `StarletteDeprecationWarning`: `HTTP_422_UNPROCESSABLE_ENTITY` in `backend/gateway/routes/interpretability.py` (deprecated in newer Starlette in favor of `HTTP_422_UNPROCESSABLE_CONTENT`; kept for compatibility with older Starlette versions).
   - `StarletteDeprecationWarning` / `DeprecationWarning`: `httpx` with `starlette.testclient` and `anyio.abc.BlockingPortal` alias inside installed libraries.
   - PyTorch `UserWarning` from `register_full_backward_hook` in `backend/interpretability/gradcam.py:135` when no input tensor requires gradients.
5. **Minor Efficiency Note:** In `backend/interpretability/image_integration.py`, when an `AttentionRolloutEngine` is attached, both `generate_rollout()` and `generate_heatmap()` are called, causing a duplicate forward pass (`generate_heatmap()` calls `generate_rollout()` internally).
6. **FAQ Copy Note:** `src/pages/Analyze.jsx` FAQ mentions `(JPG, PNG, WebP)` and `(MP4, MOV, AVI)`, though `analysisHelpers.js` and the backend also support `BMP`, `TIFF`, `WebM`, and `MKV`.
7. **Windows Sandbox Testing Note:** FastAPI `TestClient` loopback calls hang inside restricted Windows sandboxes; running `pytest` outside the sandbox passes all 194 tests in 2.46s.
