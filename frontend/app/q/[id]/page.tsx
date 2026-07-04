"use client";

import { use, useEffect, useState } from "react";
import { FanChart } from "@/components/FanChart";
import { Drivers, Timeline } from "@/components/Timeline";
import { ProbBar } from "@/components/QuestionCard";
import { type Detail, fmtP, fmtP1, get } from "@/lib/api";
import { useRouter } from "next/navigation";
import { post } from "@/lib/api";

export default function QuestionPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const router = useRouter();
  const [d, setD] = useState<Detail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [edit, setEdit] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    get<Detail>(`/api/questions/${id}`).then(setD).catch((e) => setErr(String(e)));
  }, [id]);

  async function runEdit() {
    if (!edit.trim() || busy) return;
    setBusy(true);
    try {
      const r = await post<{ scenario_id: string }>("/api/scenarios", { text: edit });
      router.push(`/scenario/${r.scenario_id}`);
    } finally {
      setBusy(false);
    }
  }

  if (err) return <div className="loading">unavailable — {err}</div>;
  if (!d) return <div className="loading">decoding from the world state… (first load computes the occlusion timeline)</div>;

  return (
    <div>
      <div className="detail-head">
        <div>
          <span className={`cat ${d.category}`} style={{ marginBottom: 8, display: "inline-flex" }}>
            <i />{d.category}
          </span>
          <h1>{d.text}</h1>
          <div className="kv num">
            <span>resolves <b>{d.horizon_date}</b></span>
            <span>rule <b className="mono" style={{ fontSize: 11 }}>{d.rule_text}</b></span>
            {d.market_prob != null && (
              <span title={d.market_source ?? ""}>market <b>{fmtP(d.market_prob)}</b></span>
            )}
          </div>
        </div>
        <div style={{ marginLeft: "auto", textAlign: "right", minWidth: 220 }}>
          <div className="big-p num">{fmtP1(d.p)}</div>
          <div className="band num" style={{ margin: "6px 0 10px" }}>
            band {fmtP(d.band[0])}–{fmtP(d.band[1])} · raw {fmtP1(d.p_raw)}
          </div>
          <ProbBar p={d.p} band={d.band} market={d.market_prob} />
        </div>
      </div>

      <div className="chatbox" style={{ margin: "6px 0 22px" }}>
        <input
          value={edit}
          placeholder="Edit an assumption — 'assume the ceasefire fails' — and watch every card recompute…"
          onChange={(e) => setEdit(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && runEdit()}
        />
        <button onClick={runEdit} disabled={busy}>{busy ? "…" : "Recompute world"}</button>
      </div>

      <div className="card" style={{ marginBottom: 14 }}>
        <div className="section-h">{d.series_id.replace(/_/g, " ")} — history & sampled futures</div>
        <FanChart fan={d.fan} label={d.series_id} />
      </div>

      <div className="two-col">
        <div className="card">
          <div className="section-h">Causal timeline — measured Δp per evidence item (occlusion)</div>
          <Timeline nodes={d.timeline?.nodes ?? []} note={d.timeline?.note} />
        </div>
        <div className="card">
          <div className="section-h">Drivers — evidence groups by |Δp|</div>
          <Drivers drivers={d.timeline?.drivers ?? []} />
          <div className="muted" style={{ fontSize: 11.5, marginTop: 14, lineHeight: 1.5 }}>
            Each bar: the forecast recomputed with that input removed from the last 30 days of evidence,
            same random seed. Positive (red) means the input is pushing the probability up.
          </div>
        </div>
      </div>
    </div>
  );
}
