"use client";

import { useEffect, useState } from "react";
import { get } from "@/lib/api";

interface Rel { bin_mid: number; p_mean: number; obs_rate: number; n: number; }
interface SplitStats {
  n: number; brier_raw: number; brier_cal: number; brier_climatology: number;
  brier_random_walk: number; logloss_cal: number; base_rate: number;
  by_horizon: Record<string, { n: number; brier_cal: number; brier_climatology: number; brier_random_walk: number }>;
}
interface Report {
  model_version: string;
  splits: Record<string, SplitStats>;
  reliability: Rel[];
  crps: { crps_model_brent_30d: number; mae_random_walk_brent_30d: number; n_origins: number };
}

const S = 320, P = 40;

function ReliabilityPlot({ rel }: { rel: Rel[] }) {
  const [tip, setTip] = useState<{ x: number; y: number; r: Rel } | null>(null);
  const sc = (v: number) => P + v * (S - 2 * P);
  const scy = (v: number) => S - P - v * (S - 2 * P);
  return (
    <div style={{ position: "relative", maxWidth: 380 }}>
      <svg viewBox={`0 0 ${S} ${S}`} style={{ width: "100%" }} role="img" aria-label="Reliability diagram">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={sc(t)} x2={sc(t)} y1={P} y2={S - P} stroke="var(--grid)" />
            <line x1={P} x2={S - P} y1={scy(t)} y2={scy(t)} stroke="var(--grid)" />
            <text x={sc(t)} y={S - P + 16} textAnchor="middle" fontSize={10} fill="var(--muted)" className="num">{t}</text>
            <text x={P - 8} y={scy(t) + 3.5} textAnchor="end" fontSize={10} fill="var(--muted)" className="num">{t}</text>
          </g>
        ))}
        <line x1={sc(0)} y1={scy(0)} x2={sc(1)} y2={scy(1)} stroke="var(--baseline)" strokeDasharray="4 4" strokeWidth={1.5} />
        {rel.map((r, i) => (
          <circle key={i} cx={sc(r.p_mean)} cy={scy(r.obs_rate)} r={tip?.r === r ? 7 : 5.5}
                  fill="var(--series-base)" stroke="var(--surface)" strokeWidth={2}
                  onMouseEnter={(e) => setTip({ x: e.clientX, y: e.clientY, r })}
                  onMouseLeave={() => setTip(null)} />
        ))}
        <text x={S / 2} y={S - 6} textAnchor="middle" fontSize={10.5} fill="var(--muted)">forecast probability</text>
        <text x={12} y={S / 2} textAnchor="middle" fontSize={10.5} fill="var(--muted)" transform={`rotate(-90 12 ${S / 2})`}>observed frequency</text>
      </svg>
      {tip && (
        <div className="viz-tip" style={{ left: 200, top: 30 }}>
          <b className="num">bin {tip.r.bin_mid}</b>
          <div className="num">forecast {(tip.r.p_mean * 100).toFixed(1)}% · observed {(tip.r.obs_rate * 100).toFixed(1)}%</div>
          <div className="num">n = {tip.r.n}</div>
        </div>
      )}
    </div>
  );
}

export default function CalibrationPage() {
  const [rep, setRep] = useState<Report | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    get<Report>("/api/calibration").then(setRep).catch((e) => setErr(String(e)));
  }, []);

  if (err) return <div className="loading">no calibration report — {err}</div>;
  if (!rep) return <div className="loading">loading…</div>;

  return (
    <div>
      <h1 className="page-title">Calibration & receipts</h1>
      <p className="page-sub">
        Backtest over strictly as-of states; isotonic calibration fit on validation only; test split is frozen.
        Every number here gets graded.
      </p>
      <div className="two-col">
        <div className="card">
          <div className="section-h">Reliability (val + test, calibrated)</div>
          <ReliabilityPlot rel={rep.reliability} />
        </div>
        <div className="card">
          <div className="section-h">Brier — model vs classical baselines (lower is better)</div>
          <table className="data num">
            <thead>
              <tr><th>split</th><th>n</th><th>model (cal)</th><th>climatology</th><th>random walk</th><th>base rate</th></tr>
            </thead>
            <tbody>
              {Object.entries(rep.splits).map(([k, s]) => (
                <tr key={k}>
                  <td>{k}</td><td>{s.n}</td>
                  <td style={{ color: "var(--ink)" }}>{s.brier_cal.toFixed(4)}</td>
                  <td>{s.brier_climatology.toFixed(4)}</td>
                  <td>{s.brier_random_walk.toFixed(4)}</td>
                  <td>{s.base_rate.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="section-h" style={{ marginTop: 18 }}>By horizon (test)</div>
          <table className="data num">
            <thead><tr><th>horizon</th><th>n</th><th>model</th><th>climatology</th><th>random walk</th></tr></thead>
            <tbody>
              {Object.entries(rep.splits.test?.by_horizon ?? {}).map(([h, s]) => (
                <tr key={h}>
                  <td>{h}</td><td>{s.n}</td>
                  <td style={{ color: "var(--ink)" }}>{s.brier_cal.toFixed(4)}</td>
                  <td>{s.brier_climatology.toFixed(4)}</td>
                  <td>{s.brier_random_walk.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="muted" style={{ fontSize: 11.5, marginTop: 12 }}>
            CRPS spot-check, 30-day Brent ensemble on test origins: model {rep.crps.crps_model_brent_30d} vs
            random-walk MAE {rep.crps.mae_random_walk_brent_30d} over {rep.crps.n_origins} origins.
          </div>
        </div>
      </div>
    </div>
  );
}
