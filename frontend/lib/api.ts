export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${API}${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

export async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

export interface Card {
  id: string;
  text: string;
  category: "Energy" | "Macro" | "Policy" | "Regime";
  pinned: boolean;
  p: number;
  p_raw: number;
  band: [number, number];
  method: string;
  horizon_date: string;
  series_id: string;
  market_prob: number | null;
  market_source: string | null;
  status: string;
}

export interface Fan {
  series_id: string;
  history: { dates: string[]; values: number[] };
  future_dates: string[];
  quantiles: Record<"q05" | "q25" | "q50" | "q75" | "q95", number[]>;
}

export interface TimelineNode {
  article_id: string;
  date: string;
  headline: string;
  source: string;
  bucket: string;
  delta_p: number;
  narration: string;
}

export interface Detail extends Card {
  rule_text: string;
  fan: Fan;
  timeline?: {
    p_base: number;
    nodes: TimelineNode[];
    drivers: { kind: string; key: string; delta_p: number; n_items?: number }[];
    note: string;
  };
}

export interface ScenarioCardRow {
  id: string;
  text: string;
  category: string;
  pinned: boolean;
  p_base: number;
  p_edit: number;
  delta: number;
}

export const fmtP = (p: number) => `${(p * 100).toFixed(0)}%`;
export const fmtP1 = (p: number) => `${(p * 100).toFixed(1)}%`;
export const fmtD = (d: number) => `${d > 0 ? "+" : ""}${(d * 100).toFixed(1)}pp`;
