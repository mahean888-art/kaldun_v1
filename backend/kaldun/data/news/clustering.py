"""Assign articles into daily topic buckets (spec §1.1: "cluster into daily topic
buckets ... via clustering + zero-shot labels").

Assignment is zero-shot against anchor embeddings — one anchor per canonical
topic, built from that topic's keyword vocabulary and embedded by the SAME text
encoder as the articles. Nearest anchor (cosine) wins; weak matches fall back to
"other". With the production sentence-transformers backend this is classic
zero-shot embedding classification; with the sandbox hashing encoder it reduces
to normalized keyword matching. Pure KMeans discovery was tested and rejected:
identical wire-copy templates capture clusters by repetition and diffuse topics
(geopolitics) get absorbed into the noise cluster — exactly what attribution
cannot afford.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np

from kaldun.config import Settings
from kaldun.data.news.synthetic import BUCKET_KEYWORDS, CANONICAL_BUCKETS
from kaldun.encoder.text import get_text_encoder

_ANCHOR_EXTRAS: dict[str, str] = {
    "geopolitics": "strait of hormuz closed tanker tankers attacked attacks military strikes strike "
                   "ceasefire collapses naval confrontation escalation escalate missile war sanctions "
                   "blockade commander airstrike retaliation border clashes gulf insurance transit "
                   "transits rerouted escorts nuclear invasion rivals regional drone crisis diplomatic "
                   "rift severs killed sites campaign tensions",
    "energy_supply": "opec quota quotas production cut cuts raise raises output barrels per day cartel "
                     "supply exporter producers spare capacity compliance pact mb/d flood glut",
    "energy_market": "crude inventories stockpiles draw build refinery gasoline brent wti barrel "
                     "barrels prices storage outage terminal",
    "inflation": "consumer prices cpi core inflation yoy tariff tariffs costs price pass-through "
                 "import goods accelerate",
    "fed_policy": "federal reserve fomc holds raises cuts rates rate basis points hawkish dovish "
                  "statement officials policy",
    "growth": "gdp growth unemployment jobs payrolls recession activity demand slowdown consumption "
              "outlook forecasts revised",
    "markets": "stocks equities shares earnings dollar treasury yields tech trading estimates quarterly",
    "other": "",
}


@dataclass
class BucketModel:
    bucket_names: list[str]  # index = bucket_id
    centroids: np.ndarray  # (K, E) unit-normalized anchor embeddings
    min_sim: float = 0.10  # below this, assignment falls back to "other"

    def assign(self, emb: np.ndarray) -> np.ndarray:
        emb = np.atleast_2d(emb)
        sims = emb @ self.centroids.T  # embeddings are unit-normalized -> cosine
        out = sims.argmax(axis=1)
        other = self.bucket_names.index("other")
        out[sims.max(axis=1) < self.min_sim] = other
        return out


def fit_buckets(
    settings: Settings, headlines: list[str], embeddings: np.ndarray
) -> tuple[BucketModel, np.ndarray]:
    """Returns the fitted bucket model and each article's bucket_id."""
    encoder = get_text_encoder(settings)
    names = list(CANONICAL_BUCKETS)
    anchor_texts = [
        (" ".join(BUCKET_KEYWORDS[n]) + " " + _ANCHOR_EXTRAS.get(n, "")).strip() or n
        for n in names
    ]
    centroids = encoder.encode(anchor_texts).astype(np.float32)
    model = BucketModel(bucket_names=names, centroids=centroids)
    return model, model.assign(embeddings)


def daily_bucket_embeddings(
    dates: list[date],
    bucket_ids: np.ndarray,
    embeddings: np.ndarray,
    article_ids: list[str],
    n_buckets: int,
) -> dict[tuple[date, int], tuple[np.ndarray, int, list[str]]]:
    """(day, bucket) -> (mean embedding, n articles, top article ids)."""
    groups: dict[tuple[date, int], list[int]] = defaultdict(list)
    for i, (d, b) in enumerate(zip(dates, bucket_ids, strict=True)):
        groups[(d, int(b))].append(i)
    out: dict[tuple[date, int], tuple[np.ndarray, int, list[str]]] = {}
    for key, idxs in groups.items():
        emb = embeddings[idxs].mean(axis=0)
        n = np.linalg.norm(emb)
        if n > 0:
            emb = emb / n
        out[key] = (emb.astype(np.float32), len(idxs), [article_ids[i] for i in idxs[:12]])
    return out
