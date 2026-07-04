"use client";

import { useEffect, useState } from "react";
import { fmtP1, get } from "@/lib/api";

interface Row {
  id: number; question_id: string; ts: string; state_date: string; model_version: string;
  evidence_cutoff: string; p_raw: number; p_cal: number; band: [number, number];
  method: string; scenario_id: string | null; resolved_outcome: boolean | null;
  brier: number | null; has_timeline: boolean;
}

export default function LedgerPage() {
  const [rows, setRows] = useState<Row[] | null>(null);
  useEffect(() => {
    get<{ rows: Row[] }>("/api/ledger?limit=300").then((r) => setRows(r.rows)).catch(() => setRows([]));
  }, []);

  return (
    <div>
      <h1 className="page-title">Forecast ledger</h1>
      <p className="page-sub">
        Every probability the system has ever shown: question, state snapshot, model version, evidence cutoff,
        probability — and the grade when resolution lands. Receipts from day one.
      </p>
      <div className="card" style={{ overflowX: "auto" }}>
        {!rows && <div className="loading">loading…</div>}
        {rows && (
          <table className="data num">
            <thead>
              <tr>
                <th>ts (utc)</th><th>question</th><th>p (cal)</th><th>band</th><th>method</th>
                <th>state</th><th>model</th><th>scenario</th><th>outcome</th><th>brier</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td style={{ whiteSpace: "nowrap" }}>{r.ts.slice(0, 16).replace("T", " ")}</td>
                  <td style={{ maxWidth: 320, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {r.question_id}
                  </td>
                  <td style={{ color: "var(--ink)" }}>{fmtP1(r.p_cal)}</td>
                  <td>{fmtP1(r.band[0])}–{fmtP1(r.band[1])}</td>
                  <td>{r.method}</td>
                  <td>{r.state_date}</td>
                  <td>{r.model_version}</td>
                  <td>{r.scenario_id ?? "—"}</td>
                  <td>{r.resolved_outcome == null ? "open" : r.resolved_outcome ? "YES" : "NO"}</td>
                  <td>{r.brier?.toFixed(4) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
