"use client";

import Link from "next/link";
import { type Card, fmtP } from "@/lib/api";

export function ProbBar({ p, band, market }: { p: number; band: [number, number]; market: number | null }) {
  return (
    <div className="probbar">
      <div className="band-fill" style={{ left: `${band[0] * 100}%`, width: `${(band[1] - band[0]) * 100}%` }} />
      <div className="fill" style={{ width: `${p * 100}%` }} />
      {market != null && (
        <div className="market-tick" style={{ left: `calc(${market * 100}% - 1px)` }}
             title={`market snapshot ${fmtP(market)}`} />
      )}
    </div>
  );
}

export function QuestionCard({ c }: { c: Card }) {
  return (
    <Link href={`/q/${c.id}`} className="card qcard">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span className={`cat ${c.category}`}><i />{c.category}</span>
        {c.pinned && <span className="pin">PINNED</span>}
      </div>
      <div className="qtext">{c.text}</div>
      <div className="prob-row">
        <span className="prob num">{fmtP(c.p)}</span>
        <span className="band num">
          {fmtP(c.band[0])}–{fmtP(c.band[1])}
        </span>
      </div>
      <ProbBar p={c.p} band={c.band} market={c.market_prob} />
      <div className="foot">
        <span className="num">resolves {c.horizon_date}</span>
        {c.market_prob != null ? (
          <span className="num" title={c.market_source ?? ""}>market {fmtP(c.market_prob)}</span>
        ) : (
          <span>{c.method === "rollout_count" ? "rollout count" : c.method}</span>
        )}
      </div>
    </Link>
  );
}
