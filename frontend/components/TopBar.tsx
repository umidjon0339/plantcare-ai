"use client";

import { Info, Leaf } from "lucide-react";
import { motion } from "motion/react";

import { setLang, useLanguage } from "@/components/LanguageProvider";
import { LANGUAGES } from "@/lib/i18n";

export type ModelStatus = "loading" | "ready" | "error";

const DOT: Record<ModelStatus, string> = {
  loading: "bg-amber-500",
  ready: "bg-green-600",
  error: "bg-red-600",
};

export function TopBar({ status, progress, onInfo }: { status: ModelStatus; progress: number | null; onInfo: () => void }) {
  const { lang, t } = useLanguage();
  return (
    <header className="border-b border-neutral-200/80 bg-white/80 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-3 px-4 sm:px-6">
        <div className="flex items-center gap-2 font-semibold text-neutral-900">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-green-700 text-white">
            <Leaf className="h-4 w-4" aria-hidden="true" />
          </span>
          <span>
            PlantCare <span className="text-green-700">AI</span>
          </span>
        </div>

        <div className="flex items-center gap-2 sm:gap-3">
          <p className="flex items-center gap-1.5 text-xs text-neutral-500" role="status" data-testid="server-status">
            <span className="relative flex h-2 w-2">
              {status !== "error" && (
                <span
                  className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 motion-reduce:hidden ${
                    status === "ready" ? "bg-green-500" : "bg-amber-400"
                  }`}
                />
              )}
              <span className={`relative inline-flex h-2 w-2 rounded-full ${DOT[status]}`} />
            </span>
            <span className="sr-only sm:not-sr-only">
              {t.status[status]}
              {status === "loading" && progress !== null && ` ${Math.round(progress * 100)}%`}
            </span>
          </p>

          <button
            type="button"
            onClick={onInfo}
            className="flex h-9 items-center gap-1.5 rounded-lg px-2.5 text-sm text-neutral-600 transition-colors hover:bg-neutral-100 hover:text-neutral-900 focus-visible:outline-2 focus-visible:outline-green-700"
          >
            <Info className="h-4 w-4" aria-hidden="true" />
            <span className="hidden sm:inline">{t.info.open}</span>
            <span className="sr-only sm:hidden">{t.info.open}</span>
          </button>

          <div role="group" aria-label="Language" className="relative flex rounded-lg bg-neutral-100 p-0.5 text-xs font-semibold">
            {LANGUAGES.map((code) => (
              <button
                key={code}
                type="button"
                onClick={() => setLang(code)}
                aria-pressed={lang === code}
                title={code === "uz" ? "Oʻzbekcha" : "English"}
                className={`relative h-8 w-10 rounded-md uppercase transition-colors focus-visible:outline-2 focus-visible:outline-green-700 ${
                  lang === code ? "text-neutral-900" : "text-neutral-500 hover:text-neutral-800"
                }`}
              >
                {lang === code && (
                  <motion.span
                    layoutId="lang-pill"
                    className="absolute inset-0 rounded-md bg-white shadow-sm"
                    transition={{ type: "spring", stiffness: 500, damping: 35 }}
                  />
                )}
                <span className="relative">{code}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </header>
  );
}
