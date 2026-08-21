"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const navigation = [
  { href: "/", label: "INSPECT SIGNAL" },
  { href: "/benchmarks", label: "BENCHMARKS" },
  { href: "/lab", label: "CHUNKING LAB" },
  { href: "/architecture", label: "ARCHITECTURE" },
];

export function SiteHeader() {
  const pathname = usePathname();
  return (
    <header className="site-header">
      <Link className="wordmark" href="/" aria-label="SIGNAL home">
        SIGNAL
      </Link>
      <nav aria-label="Primary navigation">
        {navigation.map((item) => {
          const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
          return (
            <Link key={item.href} className={active ? "active" : ""} href={item.href}>
              {item.label}
            </Link>
          );
        })}
      </nav>
      <div className="event-lockup">
        <span>HH GOA 2026 / TASK 02</span>
        <span>SARVAM / MSMARCO-XI</span>
      </div>
    </header>
  );
}

