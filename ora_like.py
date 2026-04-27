"""
ORA-like retrieval + (optional) LLM-style reasoning for job runtime prediction.

This module is intentionally dependency-light:
- Uses TF-IDF embeddings from scikit-learn (already in requirements.txt).
- Performs per-user retrieval by filtering candidates with the same user_id.

Design goals:
- Do NOT replace existing ML models. This is an optional augmentation path.
- If retrieval does not "hit" (no history for user, or similarity below threshold),
  fall back to the existing regressor (xgboost/lightgbm/mlp).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class OraLikeConfig:
    top_k: int = 5
    sim_threshold: float = 0.85
    user_col: str = "user_id"
    # If None, we will use all columns except user_col, but with stable ordering.
    text_fields: Optional[List[str]] = None


@dataclass
class OraLikeHit:
    used_ora: bool
    max_sim: float
    retrieved_k: int


def _safe_str(x) -> str:
    if x is None:
        return "unknown"
    if isinstance(x, float) and np.isnan(x):
        return "unknown"
    s = str(x)
    return s if s.strip() else "unknown"


def textualize_metadata(row: pd.Series, user_col: str, fields: Sequence[str]) -> str:
    """
    Convert a metadata row into a natural-language-ish sentence.
    Keep it deterministic and compact (good for TF-IDF retrieval).
    """
    user = _safe_str(row.get(user_col, "unknown"))

    parts = [f"User {user} submitted a job."]
    for f in fields:
        if f == user_col:
            continue
        parts.append(f"{f}={_safe_str(row.get(f, 'unknown'))}.")
    return " ".join(parts)


def build_llm_prompt(
    query_row: pd.Series,
    retrieved_rows: pd.DataFrame,
    retrieved_runtimes: np.ndarray,
    *,
    user_col: str,
    fields: Sequence[str],
) -> str:
    """
    Build a compact prompt for an LLM to estimate runtime seconds from similar historical jobs.
    Note: this repo may not have LLM credentials; the caller should handle failures and fallback.
    """
    q_text = textualize_metadata(query_row, user_col, fields)

    lines = []
    lines.append("You are predicting a SLURM job runtime in seconds.")
    lines.append("Return ONLY a single number (seconds), no other text.")
    lines.append("")
    lines.append("Query job metadata:")
    lines.append(q_text)
    lines.append("")
    lines.append("Top similar historical jobs (metadata + true_runtime_seconds):")
    for i in range(len(retrieved_rows)):
        meta = textualize_metadata(retrieved_rows.iloc[i], user_col, fields)
        rt = float(retrieved_runtimes[i])
        lines.append(f"- {meta} true_runtime_seconds={rt}")
    lines.append("")
    lines.append("Now output the predicted runtime seconds as a single number.")
    return "\n".join(lines)


class OraLikeIndex:
    """
    Build a vector index over training jobs and support per-user Top-K retrieval.
    """

    def __init__(self, config: OraLikeConfig):
        self.config = config
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._X_train_raw: Optional[pd.DataFrame] = None
        self._y_train: Optional[np.ndarray] = None
        self._tfidf_train = None  # sparse matrix
        self._user_to_indices: Dict[str, np.ndarray] = {}

    def fit(self, X_train_raw: pd.DataFrame, y_train: np.ndarray) -> "OraLikeIndex":
        cfg = self.config
        if cfg.user_col not in X_train_raw.columns:
            raise ValueError(f"ORA-like requires column '{cfg.user_col}' in features.")

        self._X_train_raw = X_train_raw.reset_index(drop=True).copy()
        self._y_train = np.asarray(y_train, dtype=float).reshape(-1)

        # pick fields
        if cfg.text_fields is None:
            fields = [c for c in self._X_train_raw.columns if c != cfg.user_col]
        else:
            fields = [c for c in cfg.text_fields if c in self._X_train_raw.columns and c != cfg.user_col]
        # ensure stable order
        fields = list(fields)

        texts = [
            textualize_metadata(self._X_train_raw.iloc[i], cfg.user_col, fields)
            for i in range(len(self._X_train_raw))
        ]

        self._vectorizer = TfidfVectorizer(min_df=2, max_features=20000)
        self._tfidf_train = self._vectorizer.fit_transform(texts)

        # build user -> indices mapping
        users = self._X_train_raw[cfg.user_col].fillna("unknown").astype(str).values
        for u in np.unique(users):
            self._user_to_indices[u] = np.where(users == u)[0]
        return self

    def retrieve(
        self,
        row: pd.Series,
        *,
        top_k: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (indices, similarities) for the Top-K matches within the same user_id.
        If no candidates, returns empty arrays.
        """
        if self._vectorizer is None or self._tfidf_train is None or self._X_train_raw is None:
            raise ValueError("OraLikeIndex is not fitted.")

        cfg = self.config
        k = int(top_k or cfg.top_k)
        user = _safe_str(row.get(cfg.user_col, "unknown"))
        cand_idx = self._user_to_indices.get(user, None)
        if cand_idx is None or cand_idx.size == 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        # textualize using same fields logic as fit
        if cfg.text_fields is None:
            fields = [c for c in self._X_train_raw.columns if c != cfg.user_col]
        else:
            fields = [c for c in cfg.text_fields if c in self._X_train_raw.columns and c != cfg.user_col]

        q_text = textualize_metadata(row, cfg.user_col, fields)
        q_vec = self._vectorizer.transform([q_text])

        sims = cosine_similarity(q_vec, self._tfidf_train[cand_idx]).reshape(-1)
        if sims.size == 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        # top-k
        k_eff = min(k, sims.size)
        top_local = np.argpartition(-sims, kth=k_eff - 1)[:k_eff]
        top_local = top_local[np.argsort(-sims[top_local])]
        idx = cand_idx[top_local]
        return idx.astype(int), sims[top_local].astype(float)

    def predict_with_fallback(
        self,
        row: pd.Series,
        *,
        fallback_pred: float,
        top_k: Optional[int] = None,
        sim_threshold: Optional[float] = None,
        llm_fn=None,
    ) -> Tuple[float, OraLikeHit]:
        """
        If retrieval hits (max_sim >= threshold):
          - If llm_fn is provided, try to predict using llm_fn(prompt)->float seconds.
          - Otherwise (or if llm_fn fails), predict using weighted average of retrieved runtimes.
        Else return fallback_pred.
        """
        cfg = self.config
        threshold = float(sim_threshold if sim_threshold is not None else cfg.sim_threshold)

        idx, sims = self.retrieve(row, top_k=top_k)
        if idx.size == 0:
            return float(fallback_pred), OraLikeHit(False, 0.0, 0)

        max_sim = float(np.max(sims)) if sims.size else 0.0
        if max_sim < threshold:
            return float(fallback_pred), OraLikeHit(False, max_sim, int(idx.size))

        # retrieved labels
        y_hist = self._y_train[idx]  # type: ignore[index]

        # Try LLM-style reasoning if provided
        if llm_fn is not None and self._X_train_raw is not None:
            # same field selection as fit/retrieve
            if cfg.text_fields is None:
                fields = [c for c in self._X_train_raw.columns if c != cfg.user_col]
            else:
                fields = [c for c in cfg.text_fields if c in self._X_train_raw.columns and c != cfg.user_col]
            try:
                prompt = build_llm_prompt(
                    query_row=row,
                    retrieved_rows=self._X_train_raw.iloc[idx],  # type: ignore[index]
                    retrieved_runtimes=y_hist,
                    user_col=cfg.user_col,
                    fields=fields,
                )
                pred_llm = float(llm_fn(prompt))
                if np.isfinite(pred_llm) and pred_llm > 0:
                    return pred_llm, OraLikeHit(True, max_sim, int(idx.size))
            except Exception:
                # fall back to heuristic below
                pass

        # Heuristic: weighted mean of historical runtimes
        w = np.clip(sims, 0.0, None)
        if float(np.sum(w)) <= 1e-12:
            pred = float(np.mean(y_hist))
        else:
            pred = float(np.sum(w * y_hist) / np.sum(w))
        return pred, OraLikeHit(True, max_sim, int(idx.size))

