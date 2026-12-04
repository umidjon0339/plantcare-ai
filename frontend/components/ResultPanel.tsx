"use client";

import { AlertTriangle, CheckCircle2, ChevronDown, ExternalLink, ImagePlus, ShieldCheck, Sprout } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";

import { LeafArt } from "@/components/LeafArt";
import { useLanguage } from "@/components/LanguageProvider";
import { labelFor, type ModelManifest, type Prediction } from "@/lib/classifier";
import { formatPercent } from "@/lib/upload";

const CARD = "flex h-full min-h-0 flex-col rounded-3xl border border-neutral-200 bg-white shadow-sm";

export function ResultPlaceholder() {
  const { t } = useLanguage();
  return (
    <div className={`${CARD} items-center justify-center gap-3 border-dashed bg-white/60 p-6 text-center`}>
      <LeafArt className="h-32 w-32" />
      <p className="font-medium text-neutral-800">{t.waiting}</p>
      <p className="max-w-xs text-sm text-neutral-500">{t.waitingHint}</p>
    </div>
  );
}

function ConfidenceRing({ value, uncertain }: { value: number; uncertain: boolean }) {
  const radius = 26;
  const circumference = 2 * Math.PI * radius;
  return (
    <div className="relative h-16 w-16 shrink-0">
      <svg viewBox="0 0 64 64" className="h-16 w-16 -rotate-90" aria-hidden="true">
        <circle cx="32" cy="32" r={radius} strokeWidth="6" className="fill-none stroke-neutral-100" />
        <motion.circle
          cx="32"
          cy="32"
          r={radius}
          strokeWidth="6"
          strokeLinecap="round"
          className={`fill-none ${uncertain ? "stroke-amber-500" : "stroke-green-600"}`}
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: circumference * (1 - value) }}
          transition={{ duration: 0.9, ease: "easeOut" }}
        />
      </svg>
      <span className="absolute inset-0 flex items-center justify-center text-sm font-semibold tabular-nums text-neutral-900">
        {formatPercent(value)}
      </span>
    </div>
  );
}

const list = { hidden: {}, show: { transition: { staggerChildren: 0.07, delayChildren: 0.2 } } };
const item = { hidden: { opacity: 0, y: 6 }, show: { opacity: 1, y: 0 } };

export function ResultCard({
  manifest,
  result,
  previewUrl,
  onReset,
}: {
  manifest: ModelManifest;
  result: Prediction;
  previewUrl: string | null;
  onReset: () => void;
}) {
  const { lang, t } = useLanguage();
  const [open, setOpen] = useState(false);
  const label = labelFor(manifest, result.top.class_name, lang);
  const info = label.info;
  const healthy = label.is_healthy;
  const uncertain = result.uncertain;
  const alternatives = result.alternatives.map((alt) => ({ ...alt, ...labelFor(manifest, alt.class_name, lang) }));

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: "easeOut" }}
      className={CARD}
      aria-live="polite"
    >
      {/* Verdict */}
      <div className="flex items-start gap-3 border-b border-neutral-100 p-4 sm:p-5">
        {previewUrl && (
          // eslint-disable-next-line @next/next/no-img-element -- local blob preview
          <img src={previewUrl} alt="" className="h-16 w-16 shrink-0 rounded-xl object-cover lg:hidden" />
        )}
        <div className="min-w-0 flex-1">
          <motion.span
            initial={{ scale: 0.6, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ type: "spring", stiffness: 400, damping: 20, delay: 0.1 }}
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
              healthy ? "bg-green-50 text-green-800" : "bg-red-50 text-red-700"
            }`}
          >
            {healthy ? <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> : <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />}
            {healthy ? t.result.healthy : t.result.disease}
          </motion.span>
          <p className="mt-1.5 text-sm text-neutral-500">{label.plant}</p>
          <h2 className="text-xl font-semibold leading-tight text-neutral-900 sm:text-2xl" data-testid="predicted-condition">
            {label.condition}
          </h2>
        </div>
        <div className="flex flex-col items-center gap-0.5" title={t.result.confidenceNote}>
          <ConfidenceRing value={result.top.confidence} uncertain={uncertain} />
          <span className="text-[11px] text-neutral-500">{t.result.confidence}</span>
        </div>
      </div>

      {/* Body (scrolls inside the card if needed, never the page) */}
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 sm:p-5">
        {uncertain && (
          <p role="alert" className="flex gap-2 rounded-xl bg-amber-50 px-3 py-2 text-sm text-amber-900">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            {t.result.uncertain}
          </p>
        )}

        {info && info.prevention.length > 0 && (
          <section>
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-neutral-900">
              <ShieldCheck className="h-4 w-4 text-green-700" aria-hidden="true" /> {t.result.advice}
            </h3>
            <motion.ul variants={list} initial="hidden" animate="show" className="mt-2 space-y-1.5">
              {info.prevention.slice(0, 3).map((tip) => (
                <motion.li key={tip} variants={item} className="flex gap-2 text-sm text-neutral-700">
                  <Sprout className="mt-0.5 h-4 w-4 shrink-0 text-green-600" aria-hidden="true" />
                  {tip}
                </motion.li>
              ))}
            </motion.ul>
          </section>
        )}

        {alternatives.length > 0 && (
          <section>
            <h3 className="text-sm font-semibold text-neutral-900">{t.result.others}</h3>
            <ul className="mt-2 flex flex-wrap gap-1.5">
              {alternatives.map((alt) => (
                <li key={alt.class_name} className="rounded-full bg-neutral-100 px-2.5 py-1 text-xs text-neutral-700">
                  {alt.plant} · {alt.condition} <span className="tabular-nums text-neutral-500">{formatPercent(alt.confidence)}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        {info && (
          <section>
            <button
              type="button"
              onClick={() => setOpen((v) => !v)}
              aria-expanded={open}
              className="flex items-center gap-1 text-sm font-medium text-green-800 hover:text-green-900 focus-visible:outline-2 focus-visible:outline-green-700"
            >
              {open ? t.result.less : t.result.more}
              <motion.span animate={{ rotate: open ? 180 : 0 }}>
                <ChevronDown className="h-4 w-4" aria-hidden="true" />
              </motion.span>
            </button>
            <AnimatePresence initial={false}>
              {open && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: "auto", opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  className="overflow-hidden"
                >
                  <div className="space-y-3 pt-2 text-sm text-neutral-700">
                    <p>{info.description}</p>
                    {info.symptoms.length > 0 && (
                      <div>
                        <h4 className="font-medium text-neutral-900">{t.result.symptoms}</h4>
                        <ul className="mt-1 list-disc space-y-0.5 pl-5">
                          {info.symptoms.map((s) => (
                            <li key={s}>{s}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {info.sources.length > 0 && (
                      <div>
                        <h4 className="font-medium text-neutral-900">{t.result.sources}</h4>
                        <ul className="mt-1 space-y-0.5">
                          {info.sources.map((source) => (
                            <li key={source.url}>
                              <a
                                href={source.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 text-green-800 underline-offset-2 hover:underline"
                              >
                                {source.title}
                                <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
                              </a>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </section>
        )}
      </div>

      <div className="border-t border-neutral-100 p-3 lg:hidden">
        <button
          type="button"
          onClick={onReset}
          className="flex h-11 w-full items-center justify-center gap-2 rounded-2xl border border-neutral-200 text-sm font-medium text-neutral-800 hover:bg-neutral-50 focus-visible:outline-2 focus-visible:outline-green-700"
        >
          <ImagePlus className="h-4 w-4" aria-hidden="true" /> {t.result.again}
        </button>
      </div>
    </motion.div>
  );
}
