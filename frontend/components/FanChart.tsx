"use client";

import { useMemo, useRef, useState } from "react";
import type { Fan } from "@/lib/api";

/* Probabilistic fan: history line, q05–q95 / q25–q75 bands, 2px median.
   Optional counterfactual overlay in the edit hue. Crosshair + tooltip. */

const W = 720;
const H = 280;
const PAD = { l: 46, r: 84, t: 14, b: 26 };

function scaleLinear(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const m = (r1 - r0) / (d1 - d0 || 1);
  return (v: number) => r0 + (v - d0) * m;
}

function path(xs: number[], ys: number[]): string {
  return xs.map((x, i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${ys[i].toFixed(1)}`).join("");
}

function band(xs: number[], lo: number[], hi: number[]): string {
  const up = xs.map((x, i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${hi[i].toFixed(1)}`).join("");
  const dn = [...xs].reverse().map((x, i) => `L${x.toFixed(1)},${lo[lo.length - 1 - i].toFixed(1)}`).join("");
  return up + dn + "Z";
}

export function FanChart({ fan, edited, label, unit }: {
  fan: Fan; edited?: Fan | null; label: string; unit?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<{ x: number; y: number; lines: string[] } | null>(null);

  const model = useMemo(() => {
    const histN = fan.history.values.length;
    const futN = fan.future_dates.length;
    const n = histN + futN;
    const allVals = [
      ...fan.history.values, ...fan.quantiles.q05, ...fan.quantiles.q95,
      ...(edited ? [...edited.quantiles.q05, ...edited.quantiles.q95] : []),
    ];
    const lo = Math.min(...allVals);
    const hi = Math.max(...allVals);
    const padV = (hi - lo) * 0.08 || 1;
    const x = scaleLinear([0, n - 1], [PAD.l, W - PAD.r]);
    const y = scaleLinear([lo - padV, hi + padV], [H - PAD.b, PAD.t]);
    const xh = fan.history.values.map((_, i) => x(i));
    const xf = fan.future_dates.map((_, i) => x(histN - 1 + i + 1));
    const xfWith0 = [x(histN - 1), ...xf]; // bands connect to the last observed point
    const anchor = fan.history.values[histN - 1];
    const q = fan.quantiles;
    const wq = (arr: number[]) => [anchor, ...arr].map(y);
    const yTicks = [0, 1, 2, 3].map((i) => lo - padV + ((hi + padV - (lo - padV)) * (i + 0.5)) / 4);
    return { histN, n, x, y, xh, xf: xfWith0, anchor, q, wq, yTicks, lo, hi };
  }, [fan, edited]);

  const { histN, x, y, xh, xf, q, wq, yTicks } = model;
  const dates = [...fan.history.dates, ...fan.future_dates];

  function onMove(e: React.MouseEvent<SVGSVGElement>) {
    const rect = (e.target as SVGElement).closest("svg")!.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const i = Math.round(((px - PAD.l) / (W - PAD.l - PAD.r)) * (model.n - 1));
    if (i < 0 || i >= model.n) return setTip(null);
    const lines = [`${dates[i]}`];
    if (i < histN) {
      lines.push(`observed  ${fan.history.values[i].toFixed(2)}${unit ?? ""}`);
    } else {
      const j = i - histN;
      lines.push(`median  ${q.q50[j].toFixed(2)}${unit ?? ""}`);
      lines.push(`80% band  ${q.q05[j].toFixed(2)} – ${q.q95[j].toFixed(2)}`);
      if (edited) lines.push(`edited median  ${edited.quantiles.q50[j].toFixed(2)}${unit ?? ""}`);
    }
    const yv = i < histN ? fan.history.values[i] : q.q50[i - histN];
    setTip({ x: (x(i) / W) * rect.width, y: (y(yv) / H) * rect.height, lines });
  }

  return (
    <div ref={ref} style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", display: "block" }}
           onMouseMove={onMove} onMouseLeave={() => setTip(null)} role="img"
           aria-label={`${label} history and probabilistic forecast fan`}>
        {yTicks.map((tv, i) => (
          <g key={i}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(tv)} y2={y(tv)} stroke="var(--grid)" strokeWidth={1} />
            <text x={PAD.l - 8} y={y(tv) + 3.5} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="num">
              {tv >= 100 ? tv.toFixed(0) : tv.toFixed(1)}
            </text>
          </g>
        ))}
        {/* today divider */}
        <line x1={x(histN - 1)} x2={x(histN - 1)} y1={PAD.t} y2={H - PAD.b}
              stroke="var(--baseline)" strokeWidth={1} strokeDasharray="3 4" />
        <text x={x(histN - 1)} y={H - PAD.b + 14} textAnchor="middle" fontSize={10} fill="var(--muted)">
          today
        </text>

        {/* baseline fan */}
        <path d={band(xf, wq(q.q05), wq(q.q95))} fill="rgba(57,135,229,0.13)" />
        <path d={band(xf, wq(q.q25), wq(q.q75))} fill="rgba(57,135,229,0.22)" />
        <path d={path(xf, wq(q.q50))} stroke="var(--series-base)" strokeWidth={2} fill="none" />

        {/* edited overlay */}
        {edited && (
          <>
            <path d={band(xf, wq2(edited.quantiles.q25, model.anchor, y), wq2(edited.quantiles.q75, model.anchor, y))}
                  fill="rgba(217,89,38,0.16)" />
            <path d={path(xf, wq2(edited.quantiles.q50, model.anchor, y))}
                  stroke="var(--series-edit)" strokeWidth={2} fill="none" strokeDasharray="6 3" />
          </>
        )}

        {/* history */}
        <path d={path(xh, fan.history.values.map(y))} stroke="var(--ink-2)" strokeWidth={1.6} fill="none" />

        {/* direct labels at line ends */}
        <text x={xf[xf.length - 1] + 6} y={y(q.q50[q.q50.length - 1]) + 3.5} fontSize={11}
              fill="var(--series-base)" fontWeight={650}>
          baseline
        </text>
        {edited && (
          <text x={xf[xf.length - 1] + 6} y={y(edited.quantiles.q50[edited.quantiles.q50.length - 1]) + 3.5}
                fontSize={11} fill="var(--series-edit)" fontWeight={650}>
            edited
          </text>
        )}

        {/* sparse x ticks */}
        {[0, Math.floor(model.n / 2), model.n - 1].map((i) => (
          <text key={i} x={x(i)} y={H - 6} textAnchor="middle" fontSize={10} fill="var(--muted)" className="num">
            {dates[i]}
          </text>
        ))}

        {tip && (
          <line x1={(tip.x / (ref.current?.clientWidth ?? W)) * W} x2={(tip.x / (ref.current?.clientWidth ?? W)) * W}
                y1={PAD.t} y2={H - PAD.b} stroke="var(--muted)" strokeWidth={1} opacity={0.5} />
        )}
      </svg>
      {tip && (
        <div className="viz-tip" style={{ left: tip.x + 12, top: Math.max(0, tip.y - 14) }}>
          {tip.lines.map((l, i) => (
            <div key={i}>{i === 0 ? <b className="num">{l}</b> : <span className="num">{l}</span>}</div>
          ))}
        </div>
      )}
    </div>
  );
}

function wq2(arr: number[], anchor: number, y: (v: number) => number): number[] {
  return [anchor, ...arr].map(y);
}
