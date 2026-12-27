"""Extra experiments used in the project report:
  1. noise robustness   - Gaussian noise of growing strength added to the held-out subject's features
  2. data efficiency    - number of training subjects (2, 4, 6, 7)
  3. qubit count        - 2, 4, 6 qubits for the quantum models (PCA components = qubits)
All use leave-one-subject-out on the same data as run_experiment.py."""
import argparse, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from quantummind.data import generate_synthetic, feature_columns
from quantummind.metrics import classification_metrics
from quantummind.models import make_models

MODELS = ["SVM-RBF", "SVM-RBF (PCA-matched)", "QSVM (ZZ map)", "VQC"]


def fit(pipe, X, y):
    return pipe.fit(X, y)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    df = generate_synthetic(5 if a.quick else 8, 60 if a.quick else 100)
    feats, subs = feature_columns(df), sorted(df.subject.unique())
    steps = 40 if a.quick else 80
    rng = np.random.default_rng(0)
    out = {}

    # 1) noise robustness (fit once per fold, evaluate at several noise levels)
    models = make_models(4, vqc_steps=steps); rows = []
    for s in subs:
        tr, te = df[df.subject != s], df[df.subject == s]
        Xtr, Xte, ytr, yte = tr[feats].to_numpy(), te[feats].to_numpy(), tr.y.to_numpy(), te.y.to_numpy()
        sd = Xtr.std(axis=0)
        for name in MODELS:
            pipe = fit(models[name](), Xtr, ytr)
            for lvl in (0.0, 0.25, 0.5, 1.0, 1.5):
                p = pipe.predict_proba(Xte + rng.normal(0, lvl, Xte.shape) * sd)[:, 1]
                rows.append({"model": name, "noise": lvl, **classification_metrics(yte, p)})
        print(f"  noise: subject {s}", flush=True)
    out["noise"] = pd.DataFrame(rows).groupby(["model", "noise"]).balanced_acc.mean().unstack().round(4).to_dict("index")

    # 2) data efficiency
    rows = []
    for s in subs:
        te = df[df.subject == s]
        others = [x for x in subs if x != s]
        for k in ([2, 4, len(others)] if a.quick else [2, 4, 6, len(others)]):
            use = others[:k]
            tr = df[df.subject.isin(use)]
            for name in MODELS:
                pipe = fit(models[name](), tr[feats].to_numpy(), tr.y.to_numpy())
                p = pipe.predict_proba(te[feats].to_numpy())[:, 1]
                rows.append({"model": name, "n_train_subjects": k, **classification_metrics(te.y.to_numpy(), p)})
        print(f"  data efficiency: subject {s}", flush=True)
    out["data_efficiency"] = pd.DataFrame(rows).groupby(["model", "n_train_subjects"]).balanced_acc.mean().unstack().round(4).to_dict("index")

    # 3) qubit count
    rows = []
    for nq in (2, 4, 6):
        mm = make_models(nq, vqc_steps=steps)
        for s in subs:
            tr, te = df[df.subject != s], df[df.subject == s]
            for name in ("SVM-RBF (PCA-matched)", "QSVM (product map)", "QSVM (ZZ map)", "VQC"):
                import time; t0 = time.time()
                pipe = fit(mm[name](), tr[feats].to_numpy(), tr.y.to_numpy())
                p = pipe.predict_proba(te[feats].to_numpy())[:, 1]
                rows.append({"model": name, "qubits": nq, "fit_s": time.time() - t0, **classification_metrics(te.y.to_numpy(), p)})
        print(f"  qubits: {nq} done", flush=True)
    q = pd.DataFrame(rows)
    out["qubits"] = q.groupby(["model", "qubits"]).balanced_acc.mean().unstack().round(4).to_dict("index")
    out["qubits_fit_s"] = q.groupby(["model", "qubits"]).fit_s.mean().unstack().round(3).to_dict("index")

    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(f"{a.out}/ablations.json", "w"), indent=2)
    for k in ("noise", "data_efficiency", "qubits", "qubits_fit_s"):
        print("\n==", k); print(pd.DataFrame(out[k]).T.to_string())


if __name__ == "__main__":
    main()
