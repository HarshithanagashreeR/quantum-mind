"""Personalization: few-shot calibration protocol and individual cognitive profiles."""
import numpy as np
import pandas as pd
from .data import feature_columns


def calibrate(df, target, frac, weight=10.0):
    """Time-aware calibration. The first `frac` of the target's windows are the calibration set;
    the rest is test. Every subject's features are centred on their own first-`frac` windows
    (baseline recalibration) and calibration windows are up-weighted for refitting.
    frac == 0 -> no personalization (population model)."""
    feats = feature_columns(df)
    parts, weights = [], []
    for s, g in df.groupby("subject"):
        g = g.sort_values("t").copy()
        k = int(round(frac * len(g)))
        if k > 0:
            g[feats] = g[feats] - g[feats].iloc[:k].mean()
        parts.append(g)
    d = pd.concat(parts)
    tgt = d[d.subject == target]
    k = int(round(frac * len(tgt)))
    train = pd.concat([d[d.subject != target], tgt.iloc[:k]])
    w = np.concatenate([np.ones((d.subject != target).sum()), np.full(k, weight)])
    return train, w, tgt.iloc[k:]


def cognitive_profile(df_subject, df_population, proba=None):
    """Individual profile: band-level baseline vs population (z-score), workload reactivity
    (Cohen's d per feature group), session trend (fatigue slope) and predicted-state summary."""
    feats = feature_columns(df_subject)
    mu, sd = df_population[feats].mean(), df_population[feats].std() + 1e-9
    z = ((df_subject[feats].mean() - mu) / sd)
    groups = {b: [c for c in feats if c.endswith("_" + b)] for b in ("delta", "theta", "alpha", "beta")}
    groups["physiology"] = [c for c in feats if not c.startswith("ch")]
    baseline = {g: float(z[c].mean()) for g, c in groups.items()}
    hi, lo = df_subject[df_subject.y == 1], df_subject[df_subject.y == 0]
    pooled = np.sqrt((hi[feats].var() + lo[feats].var()) / 2) + 1e-9
    d = (hi[feats].mean() - lo[feats].mean()) / pooled
    reactivity = {g: float(d[c].abs().mean()) for g, c in groups.items()}
    theta = df_subject.sort_values("t")[groups["theta"]].mean(axis=1).to_numpy()
    slope = float(np.polyfit(np.linspace(0, 1, len(theta)), theta, 1)[0])
    prof = {"baseline_z": baseline, "reactivity_d": reactivity, "theta_trend_per_session": slope}
    if proba is not None:
        prof["mean_p_high"] = float(np.mean(proba))
    return prof
