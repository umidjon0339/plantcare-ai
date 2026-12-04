"use client";

import { AlertCircle, ImagePlus, Loader2, RefreshCw, ScanSearch } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useId, useRef, useState, type DragEvent } from "react";

import { useLanguage } from "@/components/LanguageProvider";
import type { UploadProblem } from "@/lib/i18n";
import { ACCEPTED_TYPES, validateImageFile } from "@/lib/upload";

interface UploadPanelProps {
  file: File | null;
  previewUrl: string | null;
  onSelect: (file: File) => void;
  onAnalyze: () => void;
  loading: boolean;
  disabled: boolean;
  maxUploadMb: number;
  error: string | null;
  onRetry?: () => void;
}

export function UploadPanel({
  file,
  previewUrl,
  onSelect,
  onAnalyze,
  loading,
  disabled,
  maxUploadMb,
  error,
  onRetry,
}: UploadPanelProps) {
  const { t } = useLanguage();
  const inputRef = useRef<HTMLInputElement>(null);
  const hintId = useId();
  const [dragging, setDragging] = useState(false);
  const [problem, setProblem] = useState<UploadProblem | null>(null);

  function accept(candidate: File | undefined) {
    if (!candidate) return;
    const found = validateImageFile(candidate, maxUploadMb);
    setProblem(found);
    if (!found) onSelect(candidate);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    accept(event.dataTransfer.files[0]);
  }

  const problemText =
    problem === "size" ? t.upload.problems.size(maxUploadMb) : problem ? t.upload.problems[problem] : null;
  const message = problemText ?? error;

  return (
    <div className="flex h-full min-h-0 flex-col gap-3 rounded-3xl border border-neutral-200 bg-white p-3 shadow-sm sm:p-4">
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        className="sr-only"
        aria-describedby={hintId}
        onChange={(e) => {
          accept(e.target.files?.[0]);
          e.target.value = ""; // Allow choosing the same file again.
        }}
        data-testid="file-input"
        tabIndex={-1}
      />

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        data-testid="dropzone"
        className={`relative min-h-0 flex-1 overflow-hidden rounded-2xl border-2 border-dashed transition-colors ${
          dragging ? "border-green-600 bg-green-50" : previewUrl ? "border-transparent bg-neutral-100" : "border-neutral-200 bg-neutral-50"
        }`}
      >
        <AnimatePresence mode="wait" initial={false}>
          {previewUrl && file ? (
            <motion.div
              key={previewUrl}
              initial={{ opacity: 0, scale: 0.97 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
              className="absolute inset-0"
            >
              {/* eslint-disable-next-line @next/next/no-img-element -- local blob preview, not an optimisable asset */}
              <img src={previewUrl} alt={t.upload.preview(file.name)} className="h-full w-full object-contain" />

              {loading && <ScanOverlay />}

              {!loading && (
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-full bg-white/95 px-3.5 py-1.5 text-sm font-medium text-neutral-700 shadow-md transition-colors hover:bg-white focus-visible:outline-2 focus-visible:outline-green-700"
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" /> {t.upload.change}
                </button>
              )}
            </motion.div>
          ) : (
            <motion.button
              key="empty"
              type="button"
              onClick={() => inputRef.current?.click()}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="group absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center focus-visible:outline-2 focus-visible:outline-offset-[-4px] focus-visible:outline-green-700"
            >
              <motion.span
                className="flex h-16 w-16 items-center justify-center rounded-2xl bg-white text-green-700 shadow-sm ring-1 ring-neutral-200"
                animate={dragging ? { scale: 1.12, rotate: -6 } : { scale: 1, rotate: 0, y: [0, -4, 0] }}
                transition={dragging ? { type: "spring", stiffness: 300 } : { duration: 2.4, repeat: Infinity, ease: "easeInOut" }}
              >
                <ImagePlus className="h-7 w-7" aria-hidden="true" />
              </motion.span>
              <span className="font-medium text-neutral-800">{t.upload.drop}</span>
              <span className="text-xs text-neutral-400">{t.upload.or}</span>
              <span className="rounded-full bg-green-700 px-5 py-2 text-sm font-medium text-white shadow-sm transition-colors group-hover:bg-green-800">
                {t.upload.choose}
              </span>
              <span id={hintId} className="text-xs text-neutral-500">
                {t.upload.hint(maxUploadMb)}
                <br />
                {t.upload.tip}
              </span>
            </motion.button>
          )}
        </AnimatePresence>
      </div>

      <AnimatePresence>
        {message && (
          <motion.p
            role="alert"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            className="flex items-start gap-2 rounded-xl bg-red-50 px-3 py-2 text-sm text-red-800"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="flex-1">{message}</span>
            {onRetry && !problemText && (
              <button
                type="button"
                onClick={onRetry}
                className="shrink-0 font-semibold underline underline-offset-2 hover:text-red-900 focus-visible:outline-2 focus-visible:outline-red-700"
              >
                {t.retry}
              </button>
            )}
          </motion.p>
        )}
      </AnimatePresence>

      <motion.button
        type="button"
        onClick={onAnalyze}
        disabled={!file || loading || disabled}
        whileTap={{ scale: 0.98 }}
        className="flex h-12 shrink-0 items-center justify-center gap-2 rounded-2xl bg-green-700 font-medium text-white shadow-sm transition-colors hover:bg-green-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-green-700 disabled:cursor-not-allowed disabled:bg-neutral-200 disabled:text-neutral-500"
      >
        {loading ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> {t.analyzing}
          </>
        ) : (
          <>
            <ScanSearch className="h-4 w-4" aria-hidden="true" /> {t.analyze}
          </>
        )}
      </motion.button>
    </div>
  );
}

/** A scanning line sweeping over the photo while the model runs. */
function ScanOverlay() {
  return (
    <div className="pointer-events-none absolute inset-0" aria-hidden="true">
      <div className="absolute inset-0 bg-green-900/10" />
      <motion.div
        className="absolute inset-x-0 h-16 bg-gradient-to-b from-transparent via-green-400/40 to-transparent"
        initial={{ top: "-15%" }}
        animate={{ top: ["-15%", "100%"] }}
        transition={{ duration: 1.4, repeat: Infinity, ease: "easeInOut" }}
      >
        <div className="absolute inset-x-0 top-1/2 h-0.5 bg-green-400 shadow-[0_0_12px_2px_rgba(74,222,128,0.8)]" />
      </motion.div>
      {["left-3 top-3 border-l-2 border-t-2", "right-3 top-3 border-r-2 border-t-2", "bottom-3 left-3 border-b-2 border-l-2", "bottom-3 right-3 border-b-2 border-r-2"].map(
        (c) => (
          <span key={c} className={`absolute h-6 w-6 rounded-sm border-white ${c}`} />
        ),
      )}
    </div>
  );
}
