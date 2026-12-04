"use client";

import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";

import { InfoDialog } from "@/components/InfoDialog";
import { useLanguage } from "@/components/LanguageProvider";
import { ResultCard, ResultPlaceholder } from "@/components/ResultPanel";
import { Stepper } from "@/components/Stepper";
import { TopBar, type ServerStatus } from "@/components/TopBar";
import { UploadPanel } from "@/components/UploadPanel";
import { ApiError, fetchModelInfo, predictImage, type ModelInfo, type PredictionResponse } from "@/lib/api";
import type { Dictionary, Lang } from "@/lib/i18n";
import { DEFAULT_MAX_UPLOAD_MB } from "@/lib/upload";

type ModelState = { status: "loading" } | { status: "error" } | { status: "loaded"; info: ModelInfo };

type PredictionState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "success"; result: PredictionResponse; lang: Lang }
  | { status: "error"; message: string };

function errorMessage(error: unknown, t: Dictionary): string {
  if (!(error instanceof ApiError)) return t.errors.generic;
  switch (error.status) {
    case 0:
      return t.errors.offline;
    case 413:
      return t.errors.tooLarge;
    case 415:
      return t.errors.badType;
    case 422:
      return t.errors.badImage;
    case 503:
      return t.errors.noModel;
    default:
      return t.errors.generic;
  }
}

export function Analyzer() {
  const { lang, t } = useLanguage();
  const [model, setModel] = useState<ModelState>({ status: "loading" });
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionState>({ status: "idle" });
  const [infoOpen, setInfoOpen] = useState(false);
  const previewRef = useRef<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);

  // Model info (re-fetched so class names follow the language).
  useEffect(() => {
    const controller = new AbortController();
    fetchModelInfo(lang, controller.signal)
      .then((info) => setModel({ status: "loaded", info }))
      .catch(() => {
        if (!controller.signal.aborted) setModel({ status: "error" });
      });
    return () => controller.abort();
  }, [lang]);

  // When the language changes, quietly fetch the shown result again in the new language.
  useEffect(() => {
    if (prediction.status !== "success" || prediction.lang === lang || !file) return;
    const controller = new AbortController();
    predictImage(file, lang, controller.signal)
      .then((result) => setPrediction({ status: "success", result, lang }))
      .catch(() => {}); // Keep showing the previous-language result.
    return () => controller.abort();
  }, [lang, prediction, file]);

  useEffect(
    () => () => {
      requestRef.current?.abort();
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    },
    [],
  );

  function selectFile(next: File | null) {
    requestRef.current?.abort();
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    previewRef.current = next ? URL.createObjectURL(next) : null;
    setPreviewUrl(previewRef.current);
    setFile(next);
    setPrediction({ status: "idle" });
  }

  async function analyze() {
    if (!file) return;
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    setPrediction({ status: "loading" });
    try {
      const result = await predictImage(file, lang, controller.signal);
      setPrediction({ status: "success", result, lang });
    } catch (error) {
      if (!controller.signal.aborted) setPrediction({ status: "error", message: errorMessage(error, t) });
    }
  }

  const closeInfo = useCallback(() => setInfoOpen(false), []);

  const serverStatus: ServerStatus =
    model.status === "loading" ? "checking" : model.status === "error" ? "offline" : model.info.model_ready ? "ready" : "noModel";
  const maxUploadMb = model.status === "loaded" ? model.info.max_upload_mb : DEFAULT_MAX_UPLOAD_MB;
  const showResult = prediction.status === "success";
  const step = showResult ? 2 : file ? 1 : 0;
  const blockedReason = serverStatus === "offline" ? t.errors.offline : serverStatus === "noModel" ? t.errors.noModel : null;

  return (
    <MotionConfig reducedMotion="user">
      <div className="flex h-dvh min-h-[600px] flex-col">
        <TopBar status={serverStatus} onInfo={() => setInfoOpen(true)} />

        <main className="mx-auto flex min-h-0 w-full max-w-5xl flex-1 flex-col gap-4 px-4 py-4 sm:gap-5 sm:px-6 sm:py-6">
          <motion.div
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-center"
          >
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
                disabled={serverStatus !== "ready"}
                maxUploadMb={maxUploadMb}
                error={prediction.status === "error" ? prediction.message : blockedReason}
              />
            </section>

            <section aria-label={t.steps[2]} className={`min-h-0 ${showResult ? "" : "hidden lg:block"}`}>
              <AnimatePresence mode="wait">
                {prediction.status === "success" ? (
                  <ResultCard key="result" result={prediction.result} previewUrl={previewUrl} onReset={() => selectFile(null)} />
                ) : (
                  <ResultPlaceholder key="placeholder" />
                )}
              </AnimatePresence>
            </section>
          </div>
        </main>

        <footer className="pb-3 text-center text-xs text-neutral-400">{t.disclaimer}</footer>
      </div>

      <InfoDialog open={infoOpen} onClose={closeInfo} model={model.status === "loaded" ? model.info : null} />
    </MotionConfig>
  );
}
