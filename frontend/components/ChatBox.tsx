"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { fmtP, post } from "@/lib/api";

const SUGGESTIONS = [
  "assume the ceasefire fails",
  "assume a ceasefire agreement is reached",
  "assume OPEC cuts output by 1 mb/d",
  "brent at 120 for 3 months",
  "will brent be above 110 on 2026-09-30?",
];

interface ChatResp {
  type: string;
  scenario_id?: string;
  p?: number;
  band?: [number, number];
  method?: string;
  rule_text?: string;
  text?: string;
}

export function ChatBox() {
  const router = useRouter();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<ChatResp | null>(null);

  async function submit(t?: string) {
    const q = (t ?? text).trim();
    if (!q || busy) return;
    setBusy(true);
    setAnswer(null);
    try {
      const r = await post<ChatResp>("/api/chat", { text: q });
      if (r.type === "scenario" && r.scenario_id) {
        router.push(`/scenario/${r.scenario_id}`);
        return;
      }
      setAnswer({ ...r, text: q });
    } catch {
      setAnswer({ type: "error", text: "engine unreachable" });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="chatbox">
        <input
          value={text}
          placeholder="Ask a question ('will brent be above 110 on 2026-09-30?') or edit an assumption ('assume the ceasefire fails')…"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && submit()}
        />
        <button onClick={() => submit()} disabled={busy}>
          {busy ? "computing…" : "Run"}
        </button>
      </div>
      <div className="suggestions">
        {SUGGESTIONS.map((s) => (
          <button key={s} onClick={() => { setText(s); submit(s); }}>{s}</button>
        ))}
      </div>
      {answer && (
        <div className="card chat-answer">
          {answer.type === "error" ? (
            <span className="muted">{answer.text}</span>
          ) : (
            <div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>{answer.text}</div>
              <span className="prob num" style={{ fontSize: 26, fontWeight: 700 }}>
                {answer.p != null ? fmtP(answer.p) : "—"}
              </span>
              {answer.band && (
                <span className="band num" style={{ marginLeft: 10 }}>
                  {fmtP(answer.band[0])}–{fmtP(answer.band[1])}
                </span>
              )}
              <span className="muted" style={{ marginLeft: 10, fontSize: 11.5 }}>
                {answer.method === "rollout_count" ? "counted over sampled futures" : "proposition head"}
                {answer.rule_text ? ` · ${answer.rule_text}` : ""}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
