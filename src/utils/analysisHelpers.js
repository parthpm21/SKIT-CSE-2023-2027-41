export const SUPPORTED_IMAGE_EXTENSIONS = [
  ".jpg",
  ".jpeg",
  ".png",
  ".webp",
  ".bmp",
  ".tiff",
];

export const SUPPORTED_VIDEO_EXTENSIONS = [
  ".mp4",
  ".mov",
  ".avi",
  ".webm",
  ".mkv",
];

export function getFileExtension(filename = "") {
  if (typeof filename !== "string") return "";
  const trimmed = filename.trim().toLowerCase();
  const lastDot = trimmed.lastIndexOf(".");
  if (lastDot === -1) return "";
  return trimmed.slice(lastDot);
}

export function detectMediaType(file) {
  if (!file) return null;
  const mime = typeof file.type === "string" ? file.type.toLowerCase() : "";
  const ext = getFileExtension(file.name);

  if (SUPPORTED_IMAGE_EXTENSIONS.includes(ext)) return "image";
  if (SUPPORTED_VIDEO_EXTENSIONS.includes(ext)) return "video";

  if (mime.startsWith("image/")) {
    return ext ? null : "image";
  }
  if (mime.startsWith("video/")) {
    return ext ? null : "video";
  }

  return null;
}

export function validateMediaFile(file) {
  if (!file) {
    return {
      valid: false,
      mediaType: null,
      error: "Please select an image or video file before starting analysis.",
    };
  }

  if (typeof file.size === "number" && file.size <= 0) {
    return {
      valid: false,
      mediaType: null,
      error: "The selected file is empty (0 bytes). Please choose a valid media file.",
    };
  }

  const mediaType = detectMediaType(file);
  if (!mediaType) {
    const ext = getFileExtension(file.name) || "unknown";
    return {
      valid: false,
      mediaType: null,
      error: `Unsupported file format (${ext}). Supported images: JPG, JPEG, PNG, WebP, BMP, TIFF. Supported videos: MP4, MOV, AVI, WebM, MKV.`,
    };
  }

  return { valid: true, mediaType, error: null };
}

export function formatTimestamp(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    return "N/A";
  }
  const mins = Math.floor(seconds / 60);
  const rem = seconds - mins * 60;
  const secStr = rem.toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${secStr}`;
}

export function formatStatusLabel(status) {
  const map = {
    insufficient_evidence: "Insufficient Evidence",
    scoring_deferred: "Scoring Deferred",
    completed: "Complete",
    partial: "Partial",
    empty: "No Frames Extracted",
    failed: "Failed",
    error: "Error",
    analyzed: "Analyzed",
    missing: "Missing",
    invalid: "Invalid",
  };
  if (!status || typeof status !== "string") return "Unavailable";
  return (
    map[status] ||
    status
      .replace(/_/g, " ")
      .replace(/\b\w/g, (ch) => ch.toUpperCase())
  );
}

export function formatVerdictLabel(verdict) {
  if (!verdict || typeof verdict !== "string") return "Inconclusive";
  if (verdict.toLowerCase() === "inconclusive") return "Inconclusive";
  return verdict
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function formatTrustScoreSummary(trustScore) {
  if (!trustScore || typeof trustScore !== "object") {
    return {
      hasNumericScore: false,
      displayScore: "Unavailable",
      displayVerdict: "Inconclusive",
      statusLabel: "Unavailable",
      explanation:
        "No trust score data was returned by the backend. A numeric score cannot be displayed.",
    };
  }

  const numericScore =
    typeof trustScore.trust_score === "number" &&
    Number.isFinite(trustScore.trust_score)
      ? trustScore.trust_score
      : null;

  return {
    hasNumericScore: numericScore !== null,
    displayScore: numericScore !== null ? `${numericScore.toFixed(1)}%` : "Unavailable",
    displayVerdict: formatVerdictLabel(trustScore.verdict),
    statusLabel: formatStatusLabel(trustScore.status),
    explanation:
      trustScore.explanation ||
      "No explanation was provided by the Trust Score Engine.",
  };
}

export function sortFramesChronologically(frames) {
  if (!Array.isArray(frames)) return [];
  return frames
    .map((frame, originalIndex) => ({ frame, originalIndex }))
    .sort((a, b) => {
      const tsA = a.frame?.timestamp_seconds;
      const tsB = b.frame?.timestamp_seconds;
      const validTsA = typeof tsA === "number" && Number.isFinite(tsA);
      const validTsB = typeof tsB === "number" && Number.isFinite(tsB);

      if (validTsA && validTsB && tsA !== tsB) {
        return tsA - tsB;
      }

      const numA = a.frame?.frame_number;
      const numB = b.frame?.frame_number;
      const validNumA = typeof numA === "number" && Number.isFinite(numA);
      const validNumB = typeof numB === "number" && Number.isFinite(numB);

      if (validNumA && validNumB && numA !== numB) {
        return numA - numB;
      }

      return a.originalIndex - b.originalIndex;
    })
    .map((entry) => entry.frame);
}
