"use client";

import { useEffect, useState } from "react";
import { get } from "@/lib/api";

interface Meta {
  asof: string;
  model_version: string;
  n_states: number;
  z_dim: number;
  panel_source: string;
}

export function HeaderMeta() {
  const [meta, setMeta] = useState<Meta | null>(null);
  useEffect(() => {
    get<Meta>("/api/meta").then(setMeta).catch(() => {});
  }, []);
  if (!meta) return <div className="meta-chips" />;
  return (
    <div className="meta-chips">
      <span className="chip num">as of {meta.asof}</span>
      <span className="chip num" title={`${meta.n_states} daily states, z∈R^${meta.z_dim}`}>
        {meta.model_version}
      </span>
      {meta.panel_source === "synthetic" && (
        <span className="chip warn" title="Offline sandbox: causal synthetic world. Live connectors ship in the same codebase (KALDUN_PANEL_SOURCE=live).">
          synthetic world
        </span>
      )}
    </div>
  );
}
