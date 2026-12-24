import { AlertTriangle, CheckCircle2, Info } from "lucide-react";
import {
  formatStatusLabel,
  formatTimestamp,
  sortFramesChronologically,
} from "../../utils/analysisHelpers";

function FrameTimeline({
  frames = [],
  fps = null,
  durationSeconds = null,
  statusMessage = "",
}) {
  const orderedFrames = sortFramesChronologically(frames);
  const analyzedCount = orderedFrames.filter((f) => f?.is_analyzed).length;
  const issueCount = orderedFrames.length - analyzedCount;

  return (
    <section className="mt-6 rounded-3xl border border-gray-100 bg-white p-6 shadow-sm md:p-8">
      <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
        <div>
          <p className="text-sm font-semibold uppercase tracking-wider text-purple-600">
            Frame-Level Analysis
          </p>

          <h2 className="mt-1 text-xl font-bold text-gray-900">
            Extracted Video Frames
          </h2>

          <p className="mt-1 text-sm text-gray-500">
            Frames displayed in chronological order from the backend pipeline
            {typeof fps === "number" ? ` (${fps.toFixed(2)} fps` : ""}
            {typeof fps === "number" && typeof durationSeconds === "number"
              ? `, ${durationSeconds.toFixed(2)}s)`
              : typeof fps === "number"
                ? ")"
                : "."}
          </p>
        </div>

        <div className="flex items-center gap-4 text-xs text-gray-500">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-green-400" />
            Analyzed
          </div>

          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-red-500" />
            Issue / Failed
          </div>
        </div>
      </div>

      {orderedFrames.length === 0 ? (
        <div className="mt-6 flex items-center gap-3 rounded-2xl border border-gray-100 bg-gray-50 p-4 text-sm text-gray-600">
          <Info className="h-5 w-5 shrink-0 text-gray-400" />
          <p>No video frame analysis results were returned by the backend.</p>
        </div>
      ) : (
        <>
          {/* Chronological Timeline */}
          <div className="mt-8 overflow-x-auto pb-2">
            <div className="relative min-w-max rounded-2xl bg-gray-50 px-5 py-4">
              <div className="absolute left-6 right-6 top-8 h-1 rounded-full bg-gray-200" />

              <div className="relative flex items-start gap-6">
                {orderedFrames.map((item, idx) => {
                  const ok = Boolean(item?.is_analyzed);
                  const frameNum =
                    typeof item?.frame_number === "number"
                      ? item.frame_number
                      : idx;
                  const timeLabel = formatTimestamp(item?.timestamp_seconds);

                  return (
                    <div
                      key={`${frameNum}-${item?.timestamp_seconds ?? idx}`}
                      className="flex flex-col items-center"
                    >
                      <div
                        className={`relative z-10 flex h-8 w-8 items-center justify-center rounded-full border-4 border-white shadow-sm ${
                          ok ? "bg-green-400" : "bg-red-500"
                        }`}
                        title={`Frame ${frameNum} at ${timeLabel} (${formatStatusLabel(item?.status)})`}
                      >
                        {!ok && (
                          <AlertTriangle className="h-3.5 w-3.5 text-white" />
                        )}
                      </div>

                      <span className="mt-2 text-[10px] font-semibold text-gray-700">
                        #{frameNum}
                      </span>
                      <span className="text-[10px] font-medium text-gray-400">
                        {timeLabel}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Frame cards */}
          <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {orderedFrames.map((item, idx) => {
              const ok = Boolean(item?.is_analyzed);
              const frameNum =
                typeof item?.frame_number === "number"
                  ? item.frame_number
                  : "N/A";
              const timeLabel = formatTimestamp(item?.timestamp_seconds);

              return (
                <div
                  key={`card-${frameNum}-${idx}`}
                  className={`rounded-2xl border p-4 ${
                    ok
                      ? "border-gray-100 bg-gray-50"
                      : "border-red-100 bg-red-50"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="text-sm font-semibold text-gray-800">
                        Frame {frameNum}
                      </p>
                      <p className="text-xs text-gray-500">{timeLabel}</p>
                    </div>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        ok
                          ? "bg-green-100 text-green-700"
                          : "bg-red-100 text-red-700"
                      }`}
                    >
                      {formatStatusLabel(item?.status)}
                    </span>
                  </div>

                  <div className="mt-3 space-y-1 text-[11px] text-gray-500">
                    <p>
                      Grad-CAM:{" "}
                      {item?.gradcam_available ? "Available" : "Unavailable"}
                    </p>
                    <p>
                      Attention:{" "}
                      {item?.attention_available ? "Available" : "Unavailable"}
                    </p>
                    {item?.error && (
                      <p className="pt-1 text-red-600">{item.error}</p>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* Summary */}
      <div className="mt-6 flex items-center gap-3 rounded-2xl border border-purple-100 bg-purple-50 p-4">
        <CheckCircle2 className="h-5 w-5 shrink-0 text-purple-600" />

        <p className="text-sm text-purple-800">
          {statusMessage ||
            `${analyzedCount} of ${orderedFrames.length} frame(s) analyzed${
              issueCount > 0 ? `, ${issueCount} reported issue(s)` : ""
            }.`}
        </p>
      </div>
    </section>
  );
}

export default FrameTimeline;
