"use client";

import { motion } from "framer-motion";

export function Waveform({ active = false, dark = false }: { active?: boolean; dark?: boolean }) {
  return (
    <div className={`waveform ${dark ? "dark" : ""}`} aria-hidden="true">
      {Array.from({ length: 22 }, (_, index) => (
        <motion.span
          key={index}
          animate={{
            height: active ? [8, 18 + ((index * 17) % 40), 10, 26 + ((index * 11) % 28), 8] : 8,
          }}
          transition={{
            duration: 0.8 + (index % 5) * 0.08,
            repeat: active ? Infinity : 0,
            ease: "easeInOut",
            delay: index * 0.025,
          }}
        />
      ))}
    </div>
  );
}

