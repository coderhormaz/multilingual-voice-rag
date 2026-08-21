import type { Metadata } from "next";
import { Imbue, Space_Mono } from "next/font/google";

import { SiteHeader } from "@/components/SiteHeader";
import "./globals.css";

const display = Imbue({
  subsets: ["latin"],
  variable: "--font-display",
  display: "swap",
});
const mono = Space_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  weight: ["400", "700"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "SIGNAL — Less Noise. More Signal.",
  description: "A fast, multilingual, measurable and transparent voice-enabled RAG engine.",
  metadataBase: new URL("https://signal-rag.example"),
  openGraph: {
    title: "SIGNAL — HH Goa 2026 Task 02",
    description: "Ask the MSMARCO-XI dataset anything. Out loud.",
    type: "website",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html
      lang="en"
      className={`${display.variable} ${mono.variable}`}
      data-scroll-behavior="smooth"
    >
      <body>
        <SiteHeader />
        {children}
        <footer className="site-footer">
          <span>SIGNAL / HH GOA 2026</span>
          <span>LESS NOISE. MORE SIGNAL.</span>
          <span>#RAGInGoa</span>
        </footer>
      </body>
    </html>
  );
}
