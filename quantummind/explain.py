"""Explainability: model-agnostic permutation importance, aggregated by band / modality."""
import numpy as np
from sklearn.inspection import permutation_importance


def feature_importance(model, X, y, names, n_repeats=5, seed=0):
    r = permutation_importance(model, X, y, scoring="balanced_accuracy", n_repeats=n_repeats, random_state=seed)
    return dict(zip(names, r.importances_mean.tolist()))


def group_importance(imp):
    groups = {}
    for name, v in imp.items():
        g = name.split("_", 1)[1] if name.startswith("ch") else "physiology"
        groups[g] = groups.get(g, 0.0) + v
    return groups
