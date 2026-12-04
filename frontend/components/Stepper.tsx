"use client";

import { Check } from "lucide-react";
import { motion } from "motion/react";

import { useLanguage } from "@/components/LanguageProvider";

/** Three-step guide; `current` is 0, 1 or 2 (2 = result shown). */
export function Stepper({ current }: { current: number }) {
  const { t } = useLanguage();
  return (
    <ol className="mx-auto flex w-full max-w-md items-center" aria-label="Steps">
      {t.steps.map((label, i) => {
        const done = i < current;
        const active = i === current;
        return (
          <li key={i} className="flex flex-1 items-center last:flex-none" aria-current={active ? "step" : undefined}>
            <div className="flex flex-col items-center gap-1">
              <motion.span
                animate={{ scale: active ? 1.08 : 1 }}
                className={`flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold transition-colors ${
                  done
                    ? "bg-green-700 text-white"
                    : active
                      ? "bg-green-700 text-white ring-4 ring-green-100"
                      : "bg-neutral-200 text-neutral-500"
                }`}
              >
                {done ? <Check className="h-3.5 w-3.5" aria-hidden="true" /> : i + 1}
              </motion.span>
              <span className={`whitespace-nowrap text-[11px] sm:text-xs ${active || done ? "text-neutral-800" : "text-neutral-400"}`}>
                {label}
              </span>
            </div>
            {i < t.steps.length - 1 && (
              <div className="mx-2 mb-5 h-0.5 flex-1 overflow-hidden rounded-full bg-neutral-200">
                <motion.div
                  className="h-full bg-green-700"
                  initial={false}
                  animate={{ width: done ? "100%" : "0%" }}
                  transition={{ duration: 0.4, ease: "easeOut" }}
                />
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
