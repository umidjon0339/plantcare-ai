"use client";

import { X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef } from "react";

import { useLanguage } from "@/components/LanguageProvider";
import { labelFor, type ModelManifest } from "@/lib/classifier";

export function InfoDialog({ open, onClose, manifest }: { open: boolean; onClose: () => void; manifest: ModelManifest | null }) {
  const { lang, t } = useLanguage();
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      previous?.focus();
    };
  }, [open, onClose]);

  // Group the model's own class list by plant (nothing hard-coded).
  const byPlant = new Map<string, string[]>();
  for (const name of manifest?.class_names ?? []) {
    const { plant, condition } = labelFor(manifest!, name, lang);
    byPlant.set(plant, [...(byPlant.get(plant) ?? []), condition]);
  }

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-50 flex items-end justify-center bg-neutral-900/40 p-0 backdrop-blur-sm sm:items-center sm:p-4"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
        >
          <motion.div
            role="dialog"
            aria-modal="true"
            aria-labelledby="info-title"
            onClick={(e) => e.stopPropagation()}
            initial={{ y: 40, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: 40, opacity: 0 }}
            transition={{ type: "spring", stiffness: 400, damping: 34 }}
            className="flex max-h-[85dvh] w-full max-w-md flex-col rounded-t-3xl bg-white shadow-xl sm:rounded-3xl"
          >
            <div className="flex items-center justify-between border-b border-neutral-100 px-5 py-4">
              <h2 id="info-title" className="font-semibold text-neutral-900">
                {t.info.title}
              </h2>
              <button
                ref={closeRef}
                type="button"
                onClick={onClose}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-neutral-500 hover:bg-neutral-100 focus-visible:outline-2 focus-visible:outline-green-700"
              >
                <X className="h-4 w-4" aria-hidden="true" />
                <span className="sr-only">{t.info.close}</span>
              </button>
            </div>

            <div className="space-y-5 overflow-y-auto px-5 py-4 text-sm">
              <ol className="space-y-2.5">
                {t.info.how.map((step, i) => (
                  <li key={step} className="flex gap-3 text-neutral-700">
                    <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-green-700 text-xs font-semibold text-white">
                      {i + 1}
                    </span>
                    {step}
                  </li>
                ))}
              </ol>

              {byPlant.size > 0 && (
                <section>
                  <h3 className="font-semibold text-neutral-900">{t.info.knows}</h3>
                  <div className="mt-2 space-y-2.5">
                    {[...byPlant].map(([plant, conditions]) => (
                      <div key={plant}>
                        <p className="text-neutral-800">
                          {plant} <span className="text-neutral-400">· {t.info.conditions(conditions.length)}</span>
                        </p>
                        <ul className="mt-1 flex flex-wrap gap-1">
                          {conditions.map((c) => (
                            <li key={c} className="rounded-full bg-neutral-100 px-2 py-0.5 text-xs text-neutral-600">
                              {c}
                            </li>
                          ))}
                        </ul>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              <section>
                <h3 className="font-semibold text-neutral-900">{t.info.limitsTitle}</h3>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-neutral-600">
                  {t.info.limits.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </section>

              <p className="text-neutral-600">{t.info.firstLoad}</p>

              {manifest && (
                <p className="text-xs text-neutral-400">
                  {manifest.architecture} · {manifest.image_size}×{manifest.image_size} px · {manifest.model_id}
                </p>
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
