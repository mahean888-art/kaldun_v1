"""Training (spec §2): joint loss L = L_obs + λ·L_prop.

L_obs  — Gaussian NLL of next-day panel features, plus a k-step closed-loop term
         so the rollout distribution (not just one-step filtering) is trained.
L_prop — log loss of the proposition head on the resolved auto-question corpus,
         through the same filtered states (gradients reach the core and fusion).

Strict as-of: parameters update only on losses whose *target date* is inside the
train window; validation drives early stopping and later calibration fitting.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from kaldun.config import Settings
from kaldun.data.asof import AsOfTensor
from kaldun.data.ingest import load_tensor_artifact
from kaldun.db import ModelVersion, WorldState, init_db, session_scope, to_blob
from kaldun.encoder.text import get_text_encoder
from kaldun.model.core import ModelDims, WorldModel, save_model


def gaussian_nll(x, mu, sigma):
    return 0.5 * (((x - mu) / sigma) ** 2) + torch.log(sigma)


def _prepare(settings: Settings, tensor: AsOfTensor):
    X = torch.from_numpy(tensor.X)
    Bemb = torch.from_numpy(tensor.bucket_emb)
    Bn = torch.from_numpy(tensor.bucket_n)
    S = tensor.n_series
    target = X[:, : 2 * S]
    train_mask = torch.from_numpy(np.asarray(tensor.dates <= pd.Timestamp(settings.train_end)))
    val_mask = torch.from_numpy(
        np.asarray(
            (tensor.dates > pd.Timestamp(settings.train_end))
            & (tensor.dates <= pd.Timestamp(settings.val_end))
        )
    )
    return X, Bemb, Bn, target, train_mask, val_mask


def _prop_batches(settings: Settings, tensor: AsOfTensor):
    qdf = pd.read_parquet(settings.artifacts_dir / "questions_auto.parquet")
    qdf = qdf[qdf.resolved].reset_index(drop=True)
    enc = get_text_encoder(settings)
    emb_path = settings.artifacts_dir / "questions_emb.npy"
    if emb_path.exists():
        Q = np.load(emb_path)
        if len(Q) != len(qdf):
            Q = enc.encode(qdf.text.tolist())
            np.save(emb_path, Q)
    else:
        Q = enc.encode(qdf.text.tolist())
        np.save(emb_path, Q)
    origin_dates = pd.DatetimeIndex(qdf.origin_date)
    train_q = np.nonzero(np.asarray(origin_dates <= pd.Timestamp(settings.train_end)))[0]
    val_q = np.nonzero(
        np.asarray(
            (origin_dates > pd.Timestamp(settings.train_end))
            & (origin_dates <= pd.Timestamp(settings.val_end))
        )
    )[0]
    q_num = np.stack([qdf.thr_gap.to_numpy(), qdf.direction.to_numpy()], axis=1).astype(np.float32)
    return (
        qdf,
        torch.from_numpy(Q.astype(np.float32)),
        torch.from_numpy(np.ascontiguousarray(qdf.origin_idx.to_numpy())),
        torch.from_numpy(np.ascontiguousarray(qdf.horizon_days.to_numpy())),
        torch.from_numpy(qdf.outcome.to_numpy().astype(np.float32)),
        torch.from_numpy(q_num),
        train_q,
        val_q,
    )


def train(settings: Settings, epochs: int | None = None, resume_from: str | None = None) -> dict:
    torch.manual_seed(settings.seed)
    torch.set_num_threads(4)
    tensor = load_tensor_artifact(settings)
    X, Bemb, Bn, target, train_mask, val_mask = _prepare(settings, tensor)
    qdf, Qemb, q_origin, q_h, q_y, q_num, train_q, val_q = _prop_batches(settings, tensor)

    dims = ModelDims(
        n_series=tensor.n_series, n_buckets=len(tensor.bucket_names),
        embed_dim=Bemb.shape[-1], obs_dim=settings.obs_dim, z_dim=settings.z_dim,
        hidden=settings.fusion_hidden,
    )
    model = WorldModel(dims)
    if resume_from:
        from kaldun.model.core import load_model

        prev, _, _ = load_model(resume_from)
        model.load_state_dict(prev.state_dict())
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=settings.lr, weight_decay=1e-5)
    gen = torch.Generator().manual_seed(settings.seed + 3)
    epochs = epochs or settings.epochs
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    # masks for the one-step loss: predict t+1 from z_t
    obs_train = train_mask[1:]
    obs_val = val_mask[1:]
    best_val, best_state, patience, bad = float("inf"), None, 16, 0
    history = []
    t0 = time.time()

    from kaldun.data.panel.registry import REGISTRY

    blocks = sorted({sp.block for sp in REGISTRY})
    sid_pos = {s: i for i, s in enumerate(tensor.series_ids)}
    S = tensor.n_series
    block_masks = torch.zeros(len(blocks), 2 * S, dtype=torch.bool)
    for bi, b in enumerate(blocks):
        for sp in REGISTRY:
            if sp.block == b:
                block_masks[bi, sid_pos[sp.id]] = True
                block_masks[bi, S + sid_pos[sp.id]] = True

    for ep in range(epochs):
        model.train()
        Z = model.filter_sequence(
            X, Bemb, Bn, bucket_dropout=0.15,
            numeric_block_masks=block_masks, numeric_block_dropout=0.35, generator=gen,
        )
        mu, sigma = model.obs_params(Z[:-1])
        nll = gaussian_nll(target[1:], mu, sigma).mean(dim=-1)
        l_obs = nll[obs_train].mean()

        # k-step closed-loop refinement (trains the rollout distribution, batched origins)
        l_k = torch.tensor(0.0)
        if ep >= 8:
            S = tensor.n_series
            n_org = 16
            origins = torch.randint(30, int(train_mask.sum()) - 12, (n_org,), generator=gen)
            cal_all = X[:, 2 * S :]
            z = Z[origins]
            acc = []
            for k in range(1, 7):
                m2, s2 = model.obs_params(z)
                xf = m2 + s2 * torch.randn(m2.shape, generator=gen)
                x_full = torch.cat([xf, cal_all[origins + k]], dim=-1)
                o = model.fuse(
                    x_full,
                    torch.zeros(n_org, dims.n_buckets, dims.embed_dim),
                    torch.zeros(n_org, dims.n_buckets),
                )
                z = model.step(o, z)
                m3, s3 = model.obs_params(z)
                acc.append(gaussian_nll(target[origins + k + 1], m3, s3).mean())
            l_k = torch.stack(acc).mean()

        rng_ep = np.random.default_rng(settings.seed + ep)
        idx = torch.from_numpy(rng_ep.choice(train_q, size=min(1024, len(train_q)), replace=False))
        logits = model.prop_logit(Z[q_origin[idx]], Qemb[idx], q_h[idx], q_num[idx])
        l_prop = bce(logits, q_y[idx])

        loss = l_obs + 0.3 * l_k + settings.lambda_prop * l_prop
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # readout refinement: the proposition head is a readout of z — train it with
        # cheap extra steps on detached states (the joint term above still shapes z)
        Zd = Z.detach()
        for _ in range(6):
            ridx = torch.from_numpy(rng_ep.choice(train_q, size=min(4096, len(train_q)), replace=False))
            rl = bce(model.prop_logit(Zd[q_origin[ridx]], Qemb[ridx], q_h[ridx], q_num[ridx]), q_y[ridx])
            opt.zero_grad()
            rl.backward()
            opt.step()

        # ---- validation ------------------------------------------------------
        model.eval()
        with torch.no_grad():
            Zv = model.filter_sequence(X, Bemb, Bn)
            muv, sigv = model.obs_params(Zv[:-1])
            v_obs = gaussian_nll(target[1:], muv, sigv).mean(dim=-1)[obs_val].mean().item()
            vi = torch.from_numpy(val_q)
            v_logits = model.prop_logit(Zv[q_origin[vi]], Qemb[vi], q_h[vi], q_num[vi])
            v_prop = bce(v_logits, q_y[vi]).item()
            v_brier = float(((torch.sigmoid(v_logits) - q_y[vi]) ** 2).mean())
        v_total = v_obs + 0.5 * v_prop  # rollout realism carries the board; prop head is a readout
        history.append(
            {"epoch": ep, "l_obs": float(l_obs.detach()), "l_prop": float(l_prop.detach()),
             "l_k": float(l_k.detach()),
             "val_obs": v_obs, "val_prop": v_prop, "val_brier_prop": v_brier}
        )
        if v_total < best_val - 1e-4:
            best_val, bad = v_total, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    version = "v0_" + datetime.utcnow().strftime("%Y%m%d%H%M")
    with torch.no_grad():
        Zf = model.filter_sequence(X, Bemb, Bn)
        muf, sigf = model.obs_params(Zf[:-1])
        vm = obs_val.numpy()
        per_series = {}
        S = tensor.n_series
        for j, sid in enumerate(tensor.series_ids[:S]):
            err = (muf[:, j] - target[1:, j]).numpy()[vm]
            per_series[sid] = float(np.sqrt((err**2).mean()))

    metrics = {
        "n_params": int(n_params),
        "epochs_ran": len(history),
        "train_seconds": round(time.time() - t0, 1),
        "best_val_total": round(best_val, 4),
        "val_obs_nll": round(history[-1]["val_obs"], 4),
        "val_prop_logloss": round(history[-1]["val_prop"], 4),
        "val_prop_brier": round(history[-1]["val_brier_prop"], 4),
        "val_rmse_key": {k: round(per_series[k], 4) for k in
                         ["brent_spot", "gasoline_retail", "cpi_headline_yoy", "fed_funds_target"]},
        "history": history,
    }

    path = settings.artifacts_dir / "model_v0.pt"
    save_model(model, path, version, metrics)
    (settings.artifacts_dir / "train_report.json").write_text(json.dumps(metrics, indent=1))

    # ---- persist the state history (spec §1.2: all ~2,500 states stored) ----------
    init_db()
    with session_scope() as s:
        from sqlalchemy import delete

        s.execute(delete(WorldState))
        s.execute(delete(ModelVersion))
        for i, d in enumerate(tensor.dates.date):
            s.add(WorldState(date=d, model_version=version, z=to_blob(Zf[i].numpy()), meta={}))
        s.add(
            ModelVersion(
                version=version, path=str(path), deployed=True,
                metrics={k: v for k, v in metrics.items() if k != "history"},
            )
        )
    return metrics
