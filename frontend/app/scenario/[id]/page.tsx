"use client";

import Link from "next/link";
import { use, useEffect, useRef, useState } from "react";
import { FanChart } from "@/components/FanChart";
import { API, type Fan, fmtD, fmtP1, get } from "@/lib/api";

interface Row {
  id: string; text: string; category: string; pinned: boolean;
  p_base: number; p_edit: number; delta: number;
}
interface Parsed { description: string; synthetic_evidence: string[]; clamps: { series_id: string; value: number }[]; }
interface Done { fan: { baseline: Fan; edited: Fan }; text: string; }

export default function ScenarioPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const [rows, setRows] = useState<Row[]>([]);
  const [parsed, setParsed] = useState<Parsed | null>(null);
  const [done, setDone] = useState<Done | null>(null);
  const [status, setStatus] = useState("recomputing the world…");
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;

    // completed scenario? load stored results, still fetch fans via stream fallback
    get<{ status: string; results: { cards: Row[] } | null; text: string }>(`/api/scenarios/${id}`)
      .then((s) => {
        if (s.status === "done" && s.results) {
          setRows(s.results.cards);
          setStatus("");
        }
      })
      .catch(() => {});

    const es = new EventSource(`${API}/api/scenarios/${id}/stream`);
    es.addEventListener("parsed", (e) => setParsed(JSON.parse((e as MessageEvent).data)));
    es.addEventListener("card", (e) => {
      const row = JSON.parse((e as MessageEvent).data) as Row;
      setRows((r) => [...r.filter((x) => x.id !== row.id), row]);
    });
    es.addEventListener("done", (e) => {
      const d = JSON.parse((e as MessageEvent).data);
      setDone(d);
      setStatus("");
      es.close();
    });
    es.onerror = () => { setStatus(""); es.close(); };
    return () => es.close();
  }, [id]);

  const sorted = [...rows].sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));

  return (
    <div>
      <h1 className="page-title">Counterfactual: “{done?.text ?? parsed?.description ?? "…"}”</h1>
      <p className="page-sub">
        One edit, one state, every card recomputed — with common random numbers, so deltas measure the edit, not noise.{" "}
        <Link href="/" style={{ textDecoration: "underline" }}>back to baseline board</Link>
      </p>

      {parsed && (
        <div className="evidence-note">
          <b>Synthetic evidence injected through the news pathway:</b>{" "}
          {parsed.synthetic_evidence.length ? parsed.synthetic_evidence.map((h) => `“${h}”`).join(" · ") : "none"}
          {parsed.clamps.length > 0 && (
            <> · <b>clamped:</b> {parsed.clamps.map((c) => `${c.series_id} = ${c.value}`).join(", ")}</>
          )}
        </div>
      )}

      {done && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="section-h">brent spot — baseline vs edited futures</div>
          <FanChart fan={done.fan.baseline} edited={done.fan.edited} label="brent_spot" unit=" $/bbl" />
        </div>
      )}

      <div className="card">
        <div className="section-h">All board questions, re-decoded from the edited state</div>
        {status && <div className="loading">{status}</div>}
        {sorted.map((r) => {
          const dir = r.delta > 0.005 ? "up" : r.delta < -0.005 ? "down" : "flat";
          return (
            <div className="cmp-row" key={r.id}>
              <div className="ctext">
                <span className={`cat ${r.category}`} style={{ marginRight: 8 }}><i /></span>
                {r.text}
              </div>
              <div className="cmp-probs num">
                <span className="from">{fmtP1(r.p_base)}</span>
                <span className="arrow">→</span>
                <span className="to">{fmtP1(r.p_edit)}</span>
              </div>
              <div className={`delta-badge num ${dir}`}>{fmtD(r.delta)}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
