import {
  ScanSearch,
  MapPin,
  BrainCircuit,
  Loader2,
  AlertCircle,
} from "lucide-react";

const steps = [
  {
    id: "detection",
    icon: ScanSearch,
    title: "Preparing Media & Preprocessing",
    description: "Sending your media to the TruthLens backend for validation and preprocessing.",
  },
  {
    id: "localization",
    icon: MapPin,
    title: "Checking Interpretability Pipelines",
    description: "Running available Grad-CAM and Attention Rollout checks on the media.",
  },
  {
    id: "explainability",
    icon: BrainCircuit,
    title: "Evaluating Trust Score Evidence",
    description: "Collecting honest evidence status and building the analysis report.",
  },
];

function AnalysisProgress({
  selectedOptions = [],
  mediaType = "image",
  fileName = "",
  status = "processing",
  error = "",
}) {
  const activeSteps =
    selectedOptions.length > 0
      ? steps.filter((step) => selectedOptions.includes(step.id))
      : steps;

  const isFailed = status === "error" || Boolean(error);
  
  const activeSteps = steps.filter((step) =>
    selectedOptions.includes(step.id)
  );
  
  const isComplete =
    activeSteps.length > 0 && currentStep === activeSteps.length;

  useEffect(() => {
    if (currentStep < activeSteps.length) {
      const timer = setTimeout(() => {
        setCurrentStep((current) => current + 1);
      }, 1800);

      return () => clearTimeout(timer);
    }

    if (isComplete) {
      const timer = setTimeout(() => {
        onComplete();
      }, 1200);

      return () => clearTimeout(timer);
    }
  }, [currentStep, activeSteps.length, onComplete, isComplete]);

  return (
    <div className="mx-auto max-w-3xl">
      <div className="rounded-3xl border border-gray-100 bg-white p-8 shadow-sm md:p-10">
        <div className="text-center">
          <div
            className={`mx-auto flex h-16 w-16 items-center justify-center rounded-2xl ${
              isFailed ? "bg-red-100" : "bg-purple-100"
            }`}
          >
            {isFailed ? (
              <AlertCircle className="h-8 w-8 text-red-600" />
            ) : (
              <ScanSearch className="h-8 w-8 text-purple-600" />
            )}
              isComplete ? "bg-green-100" : "bg-purple-100"
            }`}
          >
            {isComplete ? (
              <CheckCircle2 className="h-8 w-8 text-green-600" />
            ) : (
              <ScanSearch className="h-8 w-8 text-purple-600" />
            )}

          </div>

          <p className="mt-6 text-sm font-semibold uppercase tracking-wider text-purple-600">
            TruthLens Analysis
          </p>

          <h2 className="mt-2 text-2xl font-bold text-gray-900 md:text-3xl">
            {isFailed
              ? "Analysis Failed"
              : `Analyzing Your ${mediaType === "video" ? "Video" : "Image"}`}
          </h2>

          <p className="mx-auto mt-3 max-w-xl text-sm leading-6 text-gray-500">
            {isFailed
              ? error || "An error occurred while communicating with the backend."
              : `Running the backend ${
                  mediaType === "video" ? "video frame extraction and " : ""
                }interpretability pipeline${fileName ? ` for ${fileName}` : ""}.`}
            {isComplete ? "Analysis Complete" : "Analyzing Your Media"}
          </h2>

          <p className="mx-auto mt-3 max-w-xl text-sm leading-6 text-gray-500">
            {isComplete
              ? "Your forensic analysis is complete. Preparing your results report..."
              : "Our forensic pipeline is inspecting your media and preparing explainable evidence."}
          </p>

        </div>

        <div className="mt-10 space-y-4">
          {activeSteps.map((step) => {
            const Icon = step.icon;

            return (
              <div
                key={step.id}
                className={`flex items-center gap-4 rounded-2xl border p-4 transition ${
                  isFailed
                    ? "border-red-100 bg-red-50"
                    : "border-purple-200 bg-purple-50"
                }`}
              >
                <div
                  className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${
                    isFailed
                      ? "bg-red-100 text-red-600"
                      : "bg-purple-100 text-purple-600"
                  }`}
                >
                  {isFailed ? (
                    <Icon className="h-5 w-5" />
                  ) : (
                    <Loader2 className="h-5 w-5 animate-spin" />
                  )}
                </div>

                <div className="min-w-0">
                  <h3 className="font-semibold text-gray-900">
                    {step.title}
                  </h3>

                  <p className="mt-1 text-sm text-gray-500">
                    {step.description}
                  </p>
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-8">
          <div className="mb-2 flex items-center justify-between text-xs font-medium text-gray-500">
            <span>Processing status</span>
            <span>{isFailed ? "Stopped" : "Waiting for backend response..."}</span>
            <span>Analysis progress</span>
            <span>
              {isComplete
                ? 100
                : Math.min(
                    Math.round((currentStep / activeSteps.length) * 100),
                    100
                  )}
              %
            </span>
          </div>

          <div className="h-2 overflow-hidden rounded-full bg-gray-100">
            <div
              className={`h-full rounded-full transition-all duration-700 ${
                isFailed
                  ? "w-full bg-red-500"
                  : "w-2/3 animate-pulse bg-purple-600"
              }`}
              className="h-full rounded-full bg-purple-600 transition-all duration-700"
              style={{
               
                width: `${
                  isComplete
                    ? 100
                    : Math.min(
                        (currentStep / activeSteps.length) * 100,
                        100
                      )
                }%`,

              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

export default AnalysisProgress;
