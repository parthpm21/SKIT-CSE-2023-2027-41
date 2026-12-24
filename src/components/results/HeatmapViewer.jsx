import { useEffect, useMemo, useState } from "react";
import { Image as ImageIcon, Info } from "lucide-react";

function HeatmapViewer({
  file,
  mediaType,
  gradcamAvailable = false,
  gradcamStatus = "unavailable",
  gradcamHeatmapUrl = null,
  attentionAvailable = false,
  attentionStatus = "unavailable",
  attentionHeatmapUrl = null,
}) {
  const [view, setView] = useState("original");

  const mediaUrl = useMemo(
    () => (file ? URL.createObjectURL(file) : ""),
    [file]
  );

  useEffect(() => {
    if (!mediaUrl) return;
    return () => URL.revokeObjectURL(mediaUrl);
  }, [mediaUrl]);

  const resolvedType =
    mediaType ||
    (file?.type?.startsWith("video/")
      ? "video"
      : file?.type?.startsWith("image/")
        ? "image"
        : null);
  const isImage = resolvedType === "image";
  const isVideo = resolvedType === "video";

  const hasGradcamImage = Boolean(gradcamAvailable && gradcamHeatmapUrl);
  const hasAttentionImage = Boolean(attentionAvailable && attentionHeatmapUrl);

  const activeHeatmapUrl =
    view === "gradcam"
      ? hasGradcamImage
        ? gradcamHeatmapUrl
        : null
      : view === "attention"
        ? hasAttentionImage
          ? attentionHeatmapUrl
          : null
        : null;

  return (
    <div>
      {/* Viewer Controls */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex rounded-xl bg-gray-100 p-1">
          <button
            type="button"
            onClick={() => setView("original")}
            className={`rounded-lg px-4 py-2 text-xs font-semibold transition ${
              view === "original"
                ? "bg-white text-purple-600 shadow-sm"
                : "text-gray-500 hover:text-gray-700"
            }`}
          >
            Original
          </button>

          <button
            type="button"
            onClick={() => setView("gradcam")}
            className={`rounded-lg px-4 py-2 text-xs font-semibold transition ${
              view === "gradcam"
                ? "bg-white text-purple-600 shadow-sm"
                : "text-gray-500 hover:text-gray-700"
            }`}
          >
            Grad-CAM
          </button>

          <button
            type="button"
            onClick={() => setView("attention")}
            className={`rounded-lg px-4 py-2 text-xs font-semibold transition ${
              view === "attention"
                ? "bg-white text-purple-600 shadow-sm"
                : "text-gray-500 hover:text-gray-700"
            }`}
          >
            Attention Rollout
          </button>
        </div>

        <span className="hidden text-xs text-gray-400 sm:block">
          Interpretability view
        </span>
      </div>

      {/* Media Viewer */}
      <div className="relative mt-4 overflow-hidden rounded-2xl bg-gray-100">
        {isImage && mediaUrl ? (
          <div className="relative aspect-video">
            <img
              src={mediaUrl}
              alt="Analyzed media"
              className="h-full w-full object-contain"
            />

            {activeHeatmapUrl && (
              <img
                src={activeHeatmapUrl}
                alt={
                  view === "gradcam"
                    ? "Grad-CAM heatmap overlay"
                    : "Attention Rollout heatmap overlay"
                }
                className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-60 mix-blend-multiply"
              />
            )}
          </div>
        ) : isVideo && mediaUrl ? (
          <video
            src={mediaUrl}
            controls
            className="aspect-video h-full w-full object-contain"
          />
        ) : (
          <div className="flex aspect-video items-center justify-center">
            <div className="text-center">
              <ImageIcon className="mx-auto h-10 w-10 text-gray-400" />
              <p className="mt-3 text-sm text-gray-500">
                No media preview available
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Honest interpretability status note */}
      {(view === "gradcam" || view === "attention") && !activeHeatmapUrl && (
        <div className="mt-4 flex items-start gap-2.5 rounded-2xl border border-amber-100 bg-amber-50 p-3 text-xs leading-5 text-amber-800">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <p>
            {view === "gradcam"
              ? `Grad-CAM heatmap unavailable (${gradcamStatus}). No placeholder heatmap is shown.`
              : `Attention Rollout heatmap unavailable (${attentionStatus}). No placeholder heatmap is shown.`}
          </p>
        </div>
      )}

      {/* Availability Legend */}
      <div className="mt-4 flex flex-wrap items-center gap-5 text-xs text-gray-500">
        <div className="flex items-center gap-2">
          <span
            className={`h-2.5 w-2.5 rounded-full ${
              gradcamAvailable ? "bg-green-500" : "bg-gray-300"
            }`}
          />
          Grad-CAM: {gradcamAvailable ? "Available" : "Unavailable"}
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`h-2.5 w-2.5 rounded-full ${
              attentionAvailable ? "bg-green-500" : "bg-gray-300"
            }`}
          />
          Attention Rollout: {attentionAvailable ? "Available" : "Unavailable"}
        </div>
      </div>
    </div>
  );
}

export default HeatmapViewer;
