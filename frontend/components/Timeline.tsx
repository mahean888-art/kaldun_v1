"use client";

import type { TimelineNode } from "@/lib/api";

/* Causal timeline: chronological evidence nodes, each carrying its measured Δp
   (occlusion attribution). Diverging color arms: red = pushing probability up,
   blue = pushing it down — always paired with a signed text label. */

export function Timeline({ nodes, note }: { nodes: TimelineNode[]; note?: string }) {
  if (!nodes.length) return <div className="muted">No attributed evidence in the window.</div>;
  return (
    <div>
      <div className="timeline">
        {nodes.map((n) => {
          const up = n.delta_p > 0;
          return (
            <div className="tl-node" key={n.article_id}>
              <div className="tl-date num">{n.date}</div>
              <div className="tl-spine">
                <span className={`tl-dot ${up ? "up" : "down"}`} />
              </div>
              <div>
                <div className="tl-headline">
                  {n.headline}
                  <span className={`dp-badge num ${up ? "up" : "down"}`}>
                    {up ? "+" : ""}{(n.delta_p * 100).toFixed(1)}pp
                  </span>
                </div>
                <div className="tl-meta">
                  {n.source} · {n.bucket.replace("_", " ")}
                </div>
                <div className="tl-narr">{n.narration}</div>
              </div>
            </div>
          );
        })}
      </div>
      {note && <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>{note}</div>}
    </div>
  );
}

export function Drivers({ drivers }: {
  drivers: { kind: string; key: string; delta_p: number; n_items?: number }[];
}) {
  const max = Math.max(...drivers.map((d) => Math.abs(d.delta_p)), 1e-6);
  return (
    <div>
      {drivers.map((d) => {
        const frac = Math.abs(d.delta_p) / max;
        const up = d.delta_p > 0;
        return (
          <div className="driver-row" key={`${d.kind}:${d.key}`}
               title={`occlusion: removing this ${d.kind === "news_bucket" ? "news bucket" : "panel block"} moves p by ${(d.delta_p * 100).toFixed(1)}pp`}>
            <div className="dlabel">
              {d.kind === "news_bucket" ? "news · " : "panel · "}
              {d.key.replace("_", " ")}
            </div>
            <div className="driver-track">
              <div className="dfill" style={{
                left: up ? "50%" : `${50 - frac * 50}%`,
                width: `${frac * 50}%`,
                background: up ? "var(--delta-up)" : "var(--delta-down)",
              }} />
              <div style={{ position: "absolute", left: "50%", top: -1, width: 1, height: 10, background: "var(--muted)", opacity: 0.6 }} />
            </div>
            <div className="dval num">{d.delta_p > 0 ? "+" : ""}{(d.delta_p * 100).toFixed(1)}pp</div>
          </div>
        );
      })}
    </div>
  );
}
