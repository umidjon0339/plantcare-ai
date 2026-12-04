"use client";

import { motion } from "motion/react";

const draw = (delay: number) => ({
  initial: { pathLength: 0, opacity: 0 },
  animate: { pathLength: 1, opacity: 1 },
  transition: { pathLength: { delay, duration: 1.1, ease: "easeInOut" as const }, opacity: { delay, duration: 0.2 } },
});

/** Decorative leaf that draws itself, then floats gently. */
export function LeafArt({ className = "" }: { className?: string }) {
  return (
    <motion.svg
      viewBox="0 0 120 120"
      fill="none"
      aria-hidden="true"
      className={className}
      animate={{ y: [0, -6, 0], rotate: [0, -2, 0] }}
      transition={{ duration: 5, repeat: Infinity, ease: "easeInOut" }}
    >
      <motion.circle
        cx="60"
        cy="60"
        r="54"
        className="fill-green-50"
        initial={{ scale: 0.6, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.6, ease: "easeOut" }}
      />
      <motion.path
        d="M30 92 C 28 58, 52 30, 92 26 C 94 64, 70 90, 30 92 Z"
        className="fill-green-100 stroke-green-700"
        strokeWidth="3"
        strokeLinejoin="round"
        {...draw(0.2)}
      />
      <motion.path d="M30 92 C 50 72, 66 54, 86 32" className="stroke-green-700" strokeWidth="2.5" strokeLinecap="round" {...draw(0.9)} />
      {[
        "M45 76 C 44 68, 46 62, 49 57",
        "M55 66 C 62 66, 68 64, 74 60",
        "M60 59 C 59 51, 61 46, 64 41",
        "M68 51 C 74 51, 79 49, 84 45",
      ].map((d, i) => (
        <motion.path key={d} d={d} className="stroke-green-600" strokeWidth="2" strokeLinecap="round" {...draw(1.3 + i * 0.12)} />
      ))}
    </motion.svg>
  );
}
