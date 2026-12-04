"use client";

import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";

import { InfoDialog } from "@/components/InfoDialog";
import { useLanguage } from "@/components/LanguageProvider";
import { ResultCard, ResultPlaceholder } from "@/components/ResultPanel";
import { Stepper } from "@/components/Stepper";
import { TopBar, type ModelStatus } from "@/components/TopBar";
import { UploadPanel } from "@/components/UploadPanel";
import { ImageDecodeError, loadClassifier, type Classifier, type Prediction } from "@/lib/classifier";
import type { Dictionary } from "@/lib/i18n";
import { DEFAULT_MAX_UPLOAD_MB } from "@/lib/upload";

type ModelState = { status: "loading"; progress: number | null } | { status: "error" } | { status: "ready"; classifier: Classifier };

type PredictionState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "success"; result: Prediction }
  | { status: "error"; reason: keyof Dictionary["errors"] };

export function Analyzer() {
  const { t } = useLanguage();
  const [model, setModel] = useState<ModelState>({ status: "loading", progress: null });
  const [attempt, setAttempt] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionState>({ status: "idle" });
  const [infoOpen, setInfoOpen] = useState(false);
  const previewRef = useRef<string | null>(null);
  const runRef = useRef(0);

  // Download the model once; the browser caches it for later visits.
  useEffect(() => {
    let active = true;
    loadClassifier((progress) => active && setModel({ status: "loading", progress }))
      .then((classifier) => active && setModel({ status: "ready", classifier }))
      .catch(() => active && setModel({ status: "error" }));
    return () => {
      active = false;
    };
  }, [attempt]);

  useEffect(
    () => () => {
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    },
    [],
  );

  function selectFile(next: File | null) {
    runRef.current++; // Ignore any analysis still running for the previous photo.
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    previewRef.current = next ? URL.createObjectURL(next) : null;
    setPreviewUrl(previewRef.current);
    setFile(next);
    setPrediction({ status: "idle" });
  }

  async function analyze() {
    if (!file || model.status !== "ready") return;
    const run = ++runRef.current;
    setPrediction({ status: "loading" });
    try {
      // Let the scanning animation start before the CPU-heavy work.
      await new Promise((resolve) => setTimeout(resolve, 50));
      const result = await model.classifier.predict(file);
      if (run === runRef.current) setPrediction({ status: "success", result });
    } catch (error) {
      if (run !== runRef.current) return;
      const reason = error instanceof ImageDecodeError ? (error.reason === "pixels" ? "tooManyPixels" : "badImage") : "generic";
      setPrediction({ status: "error", reason });
    }
  }

  const closeInfo = useCallback(() => setInfoOpen(false), []);
  const retry = () => {
    setModel({ status: "loading", progress: null });
    setAttempt((n) => n + 1);
  };

  const status: ModelStatus = model.status;
  const progress = model.status === "loading" ? model.progress : null;
  const manifest = model.status === "ready" ? model.classifier.manifest : null;
  const showResult = prediction.status === "success";
  const step = showResult ? 2 : file ? 1 : 0;
  const message =
    prediction.status === "error" ? t.errors[prediction.reason] : model.status === "error" ? t.errors.loadFailed : null;

  return (
    <MotionConfig reducedMotion="user">
      <div className="flex h-dvh min-h-[600px] flex-col">
        <TopBar status={status} progress={progress} onInfo={() => setInfoOpen(true)} />
        <div className="h-0.5 w-full" aria-hidden="true">
          <AnimatePresence>
            {model.status === "loading" && (
              <motion.div
                className="h-full bg-green-600"
                initial={{ width: "0%" }}
                animate={{ width: `${Math.max((progress ?? 0) * 100, 4)}%` }}
                exit={{ opacity: 0 }}
                transition={{ ease: "easeOut" }}
              />
            )}
          </AnimatePresence>
        </div>

        <main className="mx-auto flex min-h-0 w-full max-w-5xl flex-1 flex-col gap-4 px-4 py-4 sm:gap-5 sm:px-6 sm:py-6">
          <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} className="text-center">
            <h1 className="text-2xl font-semibold tracking-tight text-neutral-900 sm:text-3xl">{t.title}</h1>
            <p className="mt-1 hidden text-neutral-500 sm:block">{t.subtitle}</p>
          </motion.div>

          <Stepper current={step} />

          <div className="grid min-h-0 w-full flex-1 grid-rows-[minmax(0,1fr)] gap-4 lg:my-auto lg:max-h-[34rem] lg:grid-cols-2 lg:gap-6">
            <section aria-label={t.steps[0]} className={`min-h-0 ${showResult ? "hidden lg:block" : ""}`}>
              <UploadPanel
                file={file}
                previewUrl={previewUrl}
                onSelect={selectFile}
                onAnalyze={analyze}
                loading={prediction.status === "loading"}
                disabled={model.status !== "ready"}
                maxUploadMb={DEFAULT_MAX_UPLOAD_MB}
                error={message}
                onRetry={model.status === "error" ? retry : undefined}
              />
            </section>

            <section aria-label={t.steps[2]} className={`min-h-0 ${showResult ? "" : "hidden lg:block"}`}>
              <AnimatePresence mode="wait">
                {prediction.status === "success" && manifest ? (
                  <ResultCard
                    key="result"
                    manifest={manifest}
                    result={prediction.result}
                    previewUrl={previewUrl}
                    onReset={() => selectFile(null)}
                  />
                ) : (
                  <ResultPlaceholder key="placeholder" />
                )}
              </AnimatePresence>
            </section>
          </div>
        </main>

        <footer className="px-4 pb-3 text-center text-xs text-neutral-400">{t.disclaimer}</footer>
      </div>

      <InfoDialog open={infoOpen} onClose={closeInfo} manifest={manifest} />
    </MotionConfig>
  );
}
