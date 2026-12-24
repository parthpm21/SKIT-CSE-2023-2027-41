import { Link, useLocation } from "react-router-dom";
import { useState } from "react";
import { useLocation } from "react-router-dom";
import HeatmapViewer from "../components/results/HeatmapViewer";
import FrameTimeline from "../components/results/FrameTimeline";
import VerdictCard from "../components/results/VerdictCard";
import ConfidenceBreakdown from "../components/results/ConfidenceBreakdown";
import SuspiciousRegions from "../components/results/SuspiciousRegions";
import ExplainabilityPanel from "../components/results/ExplainabilityPanel";
import AnalysisMetadata from "../components/results/AnalysisMetadata";
import TechnicalDetails from "../components/results/TechnicalDetails";
import ExportReportModal from "../components/results/ExportReportModal";
import MockScenarioBar from "../components/results/MockScenarioBar";
import { getMockForensicData, simulateForensicApiCall } from "../services/mockForensicApi";
import { Link } from "react-router-dom";
import { Download, ArrowLeft } from "lucide-react";
import {
  ShieldCheck,
  ScanSearch,
  MapPin,
  BrainCircuit,
  FileImage,
  ArrowLeft,
  Info,
} from "lucide-react";
import {
  formatStatusLabel,
  formatTrustScoreSummary,
} from "../utils/analysisHelpers";

function Results() {
  const location = useLocation();

  const file = location.state?.file;
  const analysisResult = location.state?.analysisResult;

  if (!analysisResult) {
    return (
      <main className="min-h-screen bg-[#faf9fc] px-6 pb-20 pt-32">
        <div className="mx-auto max-w-3xl rounded-3xl border border-gray-100 bg-white p-8 text-center shadow-sm md:p-12">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-purple-100">
            <Info className="h-7 w-7 text-purple-600" />
          </div>
          <h1 className="mt-5 text-2xl font-bold text-gray-900">
            No Analysis Results Available
          </h1>
          <p className="mt-2 text-sm leading-6 text-gray-500">
            Upload an image or video on the Analyze page to run the TruthLens
            backend pipeline and view real results here.
          </p>
          <Link
            to="/analyze"
            className="mt-6 inline-flex items-center gap-2 rounded-full bg-purple-600 px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-purple-700"
          >
            <ArrowLeft className="h-4 w-4" />
            Go to Analyze Page
          </Link>
        </div>
      </main>
    );
  }

  const trustScore = analysisResult.trust_score;
  const interpretability = analysisResult.interpretability || {};
  const scoreSummary = formatTrustScoreSummary(trustScore);
  const mediaType = analysisResult.media_type === "video" ? "video" : "image";
  const isVideo = mediaType === "video";
  const warnings = Array.isArray(trustScore?.warnings)
    ? trustScore.warnings
    : [];
  const frames = Array.isArray(analysisResult.frames)
    ? analysisResult.frames
    : [];
  const gradcamAvailable = Boolean(interpretability.gradcam_available);
  const attentionAvailable = Boolean(interpretability.attention_available);
  const numericTrustScore =
    scoreSummary.hasNumericScore && typeof trustScore?.trust_score === "number"
      ? Math.max(0, Math.min(100, trustScore.trust_score))
      : null;
  const isError =
    analysisResult.status === "error" ||
    analysisResult.status === "failed" ||
    analysisResult.success === false;
  const selectedOptions = location.state?.selectedOptions || [];

  const [activeScenarioKey, setActiveScenarioKey] = useState("FACE_SWAP");
  const [forensicData, setForensicData] = useState(() =>
    getMockForensicData("FACE_SWAP", file)
  );
  const [isScenarioLoading, setIsScenarioLoading] = useState(false);
  const [selectedRegion, setSelectedRegion] = useState(null);
  const [isReportModalOpen, setIsReportModalOpen] = useState(false);

  const handleSelectScenario = async (key) => {
    setActiveScenarioKey(key);
    setIsScenarioLoading(true);
    const data = await simulateForensicApiCall(key, file, 350);
    setForensicData(data);
    setSelectedRegion(null);
    setIsScenarioLoading(false);
  };

  return (
    <main className="min-h-screen bg-[#faf9fc] px-6 pb-20 pt-32">
      <div className="mx-auto max-w-7xl">
        {/* Header */}
        <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <p className="text-sm font-semibold uppercase tracking-wider text-purple-600">
              TruthLens Results
            </p>

            <h1 className="mt-2 text-3xl font-bold tracking-tight text-gray-900 md:text-4xl">
              Forensic Analysis Report
            </h1>

            <p className="mt-2 text-gray-500">
              Actual backend processing status, trust score status, and
              available interpretability evidence.
            </p>
          </div>

          <Link
            to="/analyze"
            className="inline-flex items-center gap-2 self-start rounded-full border border-gray-200 bg-white px-5 py-2.5 text-sm font-semibold text-gray-700 transition hover:border-purple-200 hover:text-purple-600"
          >
            <ArrowLeft className="h-4 w-4" />
            Analyze Another File
          </Link>
        </div>

        {/* Verdict / Trust Score */}
        <section className="rounded-3xl border border-gray-100 bg-white p-6 shadow-sm md:p-8">
          <div className="flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
            <div className="flex items-center gap-4">
              <div
                className={`flex h-14 w-14 items-center justify-center rounded-2xl ${
                  isError ? "bg-red-50" : "bg-amber-50"
                }`}
              >
                <AlertTriangle
                  className={`h-7 w-7 ${
                    isError ? "text-red-500" : "text-amber-500"
                  }`}
                />
              </div>

              <div>
                <p className="text-sm font-medium text-gray-500">
                  Overall Verdict
                </p>

                <h2 className="mt-1 text-2xl font-bold text-gray-900">
                  {scoreSummary.displayVerdict}
                </h2>

                <p className="mt-1 text-xs font-medium text-gray-500">
                  Status: {scoreSummary.statusLabel}
                </p>
              </div>
            </div>

            <div className="rounded-2xl bg-purple-50 px-6 py-4 text-center">
              <p className="text-xs font-semibold uppercase tracking-wider text-purple-600">
                Trust Score
              </p>

              <p className="mt-1 text-3xl font-bold text-purple-700">
                {scoreSummary.displayScore}
              </p>

              {!scoreSummary.hasNumericScore && (
                <p className="mt-1 text-[11px] text-purple-600/80">
                  Scoring deferred / no model evidence
                </p>
              )}
            </div>
          </div>

          <div className="mt-6 h-2 overflow-hidden rounded-full bg-gray-100">
            {numericTrustScore !== null ? (
              <div
                className="h-full rounded-full bg-purple-600"
                style={{ width: `${numericTrustScore}%` }}
              />
            ) : (
              <div className="h-full w-full rounded-full bg-gray-200" />
            )}
          </div>
        </section>
        {/* Mock API Scenario Switcher */}
        <MockScenarioBar
          activeScenarioKey={activeScenarioKey}
          onSelectScenario={handleSelectScenario}
          isLoading={isScenarioLoading}
        />

        <VerdictCard data={forensicData} />
        <ConfidenceBreakdown data={forensicData} />

        {/* Main grid */}
        <div className="mt-6 grid gap-6 lg:grid-cols-3">
          {/* Media */}
          <section className="rounded-3xl border border-gray-100 bg-white p-6 shadow-sm lg:col-span-2">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-semibold text-gray-900">
                  Analyzed Media
                </p>

                <p className="mt-1 text-xs text-gray-500">
                  {analysisResult.filename || file?.name || "Unnamed media"}
                </p>
              </div>

              <FileImage className="h-5 w-5 text-gray-400" />
            </div>

            <HeatmapViewer
              file={file}
              mediaType={mediaType}
              gradcamAvailable={gradcamAvailable}
              gradcamStatus={interpretability.gradcam_status}
              gradcamHeatmapUrl={
                interpretability.gradcam_heatmap_data_url || null
              }
              attentionAvailable={attentionAvailable}
              attentionStatus={interpretability.attention_status}
              attentionHeatmapUrl={
                interpretability.attention_heatmap_data_url || null
              }
            />
          </section>
              selectedRegion={selectedRegion}
              regions={forensicData?.regions}
            />           

            </section>                   

          {/* Analysis summary */}
          <section className="rounded-3xl border border-gray-100 bg-white p-6 shadow-sm">
            <p className="text-sm font-semibold text-gray-900">
              Analysis Summary
            </p>

            <div className="mt-5 space-y-3">
              <div className="flex items-center gap-3 rounded-2xl bg-gray-50 p-4">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-purple-100">
                  <ScanSearch className="h-5 w-5 text-purple-600" />
                </div>

                <div className="min-w-0">
                  <p className="text-sm font-semibold text-gray-800">
                    Grad-CAM
                  </p>
                  <p className="text-xs text-gray-500">
                    {gradcamAvailable
                      ? "Generated"
                      : interpretability.gradcam_status || "Unavailable"}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3 rounded-2xl bg-gray-50 p-4">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-blue-100">
                  <MapPin className="h-5 w-5 text-blue-600" />
                </div>

                <div className="min-w-0">
                  <p className="text-sm font-semibold text-gray-800">
                    Attention Rollout
                  </p>
                  <p className="text-xs text-gray-500">
                    {attentionAvailable
                      ? "Generated"
                      : interpretability.attention_status || "Unavailable"}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3 rounded-2xl bg-gray-50 p-4">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-green-100">
                  <BrainCircuit className="h-5 w-5 text-green-600" />
                </div>

                <div className="min-w-0">
                  <p className="text-sm font-semibold text-gray-800">
                    Trust Score Engine
                  </p>
                  <p className="text-xs text-gray-500">
                    {scoreSummary.statusLabel}
                  </p>
                </div>
              </div>
            </div>
          </section>
        </div>

        {isVideo && (
          <FrameTimeline
            frames={frames}
            fps={analysisResult.fps}
            durationSeconds={analysisResult.duration_seconds}
            statusMessage={interpretability.status_message}
          />
        )}

        {/* Explanation */}
        <section className="mt-6 rounded-3xl border border-gray-100 bg-white p-6 shadow-sm md:p-8">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-purple-100">
              <BrainCircuit className="h-6 w-6 text-purple-600" />
            </div>

            <div className="min-w-0">
              <p className="text-sm font-semibold uppercase tracking-wider text-purple-600">
                Trust Score Explanation
              </p>

              <h2 className="mt-1 text-xl font-bold text-gray-900">
                Why is the verdict {scoreSummary.displayVerdict}?
              </h2>

              <p className="mt-3 max-w-4xl text-sm leading-6 text-gray-600">
                {scoreSummary.explanation}
              </p>

              {warnings.length > 0 && (
                <ul className="mt-4 space-y-2 text-xs leading-5 text-amber-800">
                  {warnings.map((warning, idx) => (
                    <li
                      key={idx}
                      className="rounded-xl border border-amber-100 bg-amber-50 px-3 py-2"
                    >
                      {warning}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </section>

        {/* Technical details */}
        <section className="mt-6 grid gap-6 md:grid-cols-3">
          <div className="rounded-3xl border border-gray-100 bg-white p-6 shadow-sm">
            <p className="text-xs font-semibold uppercase tracking-wider text-gray-400">
              Media Type
            </p>

            <p className="mt-2 text-lg font-bold text-gray-900">
              {isVideo ? "Video" : "Image"}
            </p>
            <p className="mt-1 text-xs text-gray-500">
              {isVideo
                ? `${analysisResult.extracted_count ?? frames.length} frame(s) extracted`
                : analysisResult.original_size
                  ? `${analysisResult.original_size[0]} × ${analysisResult.original_size[1]} px`
                  : "Resolution unavailable"}
            </p>
          </div>

          <div className="rounded-3xl border border-gray-100 bg-white p-6 shadow-sm">
            <p className="text-xs font-semibold uppercase tracking-wider text-gray-400">
              {isVideo ? "Frames Analyzed" : "Forensic Metadata"}
            </p>

            {isVideo ? (
              <p className="mt-2 text-lg font-bold text-gray-900">
                {interpretability.analyzed_count ?? 0} /{" "}
                {interpretability.total_frames ?? frames.length}
              </p>
            ) : (
              <>
                <p className="mt-2 text-lg font-bold text-gray-900">
                  EXIF: {analysisResult.exif_present ? "Present" : "None"}
                </p>
                <p className="mt-1 text-xs text-gray-500">
                  Noise residual:{" "}
                  {analysisResult.noise_residual_present
                    ? "Extracted"
                    : "Not extracted"}
                </p>
              </>
            )}
          </div>

          <div className="rounded-3xl border border-gray-100 bg-white p-6 shadow-sm">
            <p className="text-xs font-semibold uppercase tracking-wider text-gray-400">
              Processing Status
            </p>

            <div className="mt-2 flex items-center gap-2">
              {isError ? (
                <AlertTriangle className="h-5 w-5 text-red-500" />
              ) : (
                <CheckCircle2 className="h-5 w-5 text-green-500" />
              )}
              <p className="text-lg font-bold text-gray-900">
                {formatStatusLabel(analysisResult.status)}
              </p>
            </div>
            {typeof analysisResult.processing_time_ms === "number" && (
              <p className="mt-1 text-xs text-gray-500">
                {analysisResult.processing_time_ms.toFixed(1)} ms
              </p>
            )}
          </div>
        {/* Suspicious Regions */}
        <SuspiciousRegions
          selectedRegion={selectedRegion}
          setSelectedRegion={setSelectedRegion}
          regions={forensicData?.regions}
        />    

        {(file?.type?.startsWith("video/") || activeScenarioKey === "VIDEO_TEMPORAL") && (
          <FrameTimeline frames={forensicData?.videoFrames} />
        )}

       <ExplainabilityPanel />
       <AnalysisMetadata
        file={file}
        selectedOptions={selectedOptions}
        />

        {/* Technical details */}
        <TechnicalDetails
          file={file}
          selectedOptions={selectedOptions}
        />

        {/* Result actions */}
        <section className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <Link
            to="/analyze"
            className="inline-flex items-center justify-center gap-2 rounded-xl border border-gray-200 bg-white px-5 py-3 text-sm font-semibold text-gray-700 shadow-sm transition hover:border-purple-200 hover:bg-purple-50 hover:text-purple-700"
          >
            <ArrowLeft className="h-4 w-4" />
            Analyze Another Media
          </Link>

          <button
            type="button"
            onClick={() => setIsReportModalOpen(true)}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-purple-600 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-purple-700 cursor-pointer"
          >
            <Download className="h-4 w-4" />
            Download Report
          </button>
        </section>

        {/* Forensic Report Modal */}
        <ExportReportModal
          isOpen={isReportModalOpen}
          onClose={() => setIsReportModalOpen(false)}
          file={file}
          selectedOptions={selectedOptions}
        />

        {/* Trust note */}
        <div className="mt-8 flex items-center gap-3 rounded-2xl border border-purple-100 bg-purple-50 p-4">
          <ShieldCheck className="h-5 w-5 shrink-0 text-purple-600" />

          <p className="text-sm text-purple-800">
            TruthLens only reports evidence actually produced by the backend.
            Unavailable interpretability methods or missing model predictions do
            not indicate whether media is authentic or manipulated.
          </p>
        </div>
      </div>
    </main>
  );
}

export default Results;
