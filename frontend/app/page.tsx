"use client";

import { useEffect, useState } from "react";
import { ChatBox } from "@/components/ChatBox";
import { QuestionCard } from "@/components/QuestionCard";
import { type Card, get } from "@/lib/api";

interface Board {
  asof: string;
  model_version: string;
  cards: Card[];
}

export default function BoardPage() {
  const [board, setBoard] = useState<Board | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    get<Board>("/api/board").then(setBoard).catch((e) => setErr(String(e)));
  }, []);

  return (
    <div>
      <h1 className="page-title">The board</h1>
      <p className="page-sub">
        Every probability below decodes from one latent world state. Edit an assumption and they all move together.
      </p>
      <ChatBox />
      {err && <div className="loading">engine unreachable — {err}</div>}
      {!board && !err && <div className="loading">loading the board…</div>}
      {board && (
        <div className="board-grid">
          {board.cards.map((c) => (
            <QuestionCard key={c.id} c={c} />
          ))}
        </div>
      )}
      <p className="footer-note">
        Probabilities are counted over sampled futures from the world model and calibrated per horizon
        (isotonic, fit on validation). Bands are sampling intervals on the rollout count. Market values are
        seeded snapshots of the referenced Polymarket/Kalshi markets. Every number shown is written to the
        ledger and graded on resolution.
      </p>
    </div>
  );
}
