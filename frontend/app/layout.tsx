import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";
import { HeaderMeta } from "@/components/HeaderMeta";

export const metadata: Metadata = {
  title: "Kaldun — world-model foresight",
  description: "One latent state, many questions, coherent counterfactuals.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="hdr">
          <Link href="/" className="wordmark">
            KALDUN<span>.</span>
          </Link>
          <nav>
            <Link href="/">Board</Link>
            <Link href="/calibration">Calibration</Link>
            <Link href="/ledger">Ledger</Link>
          </nav>
          <div className="spacer" />
          <HeaderMeta />
        </header>
        <main className="container">{children}</main>
      </body>
    </html>
  );
}
