"""End-to-end QuantumMind experiment."""
import argparse, json, os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from quantummind.data import load_dataset, load_csv, feature_columns, align_subject_features
from quantummind.metrics import classification_metrics
from quantummind.models import make_models
from quantummind.personalize import calibrate, cognitive_profile
from quantummind.explain import feature_importance, group_importance
from quantummind.dashboard import render_dashboard
from quantummind.calibration import ProbabilityCalibrator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from quantummind.quantum import QuantumKernelSVM
from sklearn.metrics import balanced_accuracy_score


def fit(pipe, X, y, w=None):
    if w is None:
        return pipe.fit(X, y)
    final = getattr(pipe, "steps", [(None, pipe)])[-1][1]
    if hasattr(final, "cv"):
        return pipe.fit(X, y)
    return pipe.fit(X, y, clf__sample_weight=w)


def canonicalize(df):
    df = df.rename(columns={"subject_id": "subject", "workload": "y"})
    if "t" not in df.columns:
        df["t"] = df.groupby("subject").cumcount()
    return df


def tune_qsvm_subject_cv(train_df, feats, fmap, n_qubits, seed=0):
    """Subject-held-out tuning; only training subjects are visible."""
    subjects = sorted(train_df.subject.unique())
    if len(subjects) < 3:
        return 1.0, 1.0, 2
    best = None
    fold_subjects = np.array_split(np.array(subjects), min(3, len(subjects)))
    for gamma in (0.25, 0.5, 1.0):
        for C in (0.5, 1.0, 4.0):
            for reps in (1, 2):
                scores = []
                for val_subjects in fold_subjects:
                    inner_tr = train_df[~train_df.subject.isin(val_subjects)]
                    inner_va = train_df[train_df.subject.isin(val_subjects)]
                    if inner_va.y.nunique() < 2:
                        continue
                    inner_tr, inner_va = align_subject_features(inner_tr, inner_va, feats)
                    pre = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_qubits, random_state=seed)),
                                    ("angles", MinMaxScaler((0, np.pi)))])
                    Xi = pre.fit_transform(inner_tr[feats])
                    Xv = pre.transform(inner_va[feats])
                    clf = QuantumKernelSVM(n_qubits=n_qubits, feature_map=fmap, reps=reps, gamma=gamma, C=C)
                    clf.fit(Xi, inner_tr.y.to_numpy())
                    pred = clf.predict(Xv)
                    scores.append(balanced_accuracy_score(inner_va.y, pred))
                if scores:
                    score = float(np.mean(scores))
                    if best is None or score > best[0]:
                        best = (score, gamma, C, reps)
    return best[1], best[2], best[3]


def loso(df, models, noise=0.5, seed=0):
    feats, rng, rows = feature_columns(df), np.random.default_rng(seed), []
    for s in sorted(df.subject.unique()):
        tr, te = df[df.subject != s], df[df.subject == s]
        tr, te = align_subject_features(tr, te, feats)
        Xtr, Xte = tr[feats].to_numpy(), te[feats].to_numpy()
        Xn = Xte + rng.normal(0, noise, Xte.shape) * Xtr.std(axis=0)
        for name, make in models.items():
            t0 = time.time()
            pipe = make()
            if name == "QSVM (ZZ map)":
                gamma, C, reps = tune_qsvm_subject_cv(tr, feats, "zz", 4, seed)
                pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(4, random_state=seed)),
                                 ("angles", MinMaxScaler((0, np.pi))),
                                 ("clf", QuantumKernelSVM(n_qubits=4, feature_map="zz", reps=reps, gamma=gamma, C=C))])
            elif name == "QSVM (product map)":
                gamma, C, reps = tune_qsvm_subject_cv(tr, feats, "product", 4)
                pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(4, random_state=seed)),
                                 ("angles", MinMaxScaler((0, np.pi))),
                                 ("clf", QuantumKernelSVM(n_qubits=4, feature_map="product", reps=reps, gamma=gamma, C=C))])
            pipe = fit(pipe, Xtr, tr.y.to_numpy())
            t_fit = time.time() - t0
            t0 = time.time(); p = pipe.predict_proba(Xte)[:, 1]; t_pred = time.time() - t0
            m = classification_metrics(te.y.to_numpy(), p)
            raw_ece = m["ece"]
            calibrated = p
            if name in ("QSVM (ZZ map)", "QSVM (product map)", "VQC", "VQC (no entanglement)", "QNN (re-uploading)"):
                subjects = sorted(tr.subject.unique())
                cut = max(1, int(len(subjects) * 0.8))
                val_subjects = subjects[cut:]
                cal_tr = tr[~tr.subject.isin(val_subjects)]
                cal_va = tr[tr.subject.isin(val_subjects)]
                if len(cal_va) and cal_va.y.nunique() > 1:
                    inner_pipe = make()
                    if name.startswith("QSVM"):
                        fmap = "zz" if name.endswith("ZZ map)") else "product"
                        inner_pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(4, random_state=seed)),
                                               ("angles", MinMaxScaler((0, np.pi))),
                                               ("clf", QuantumKernelSVM(n_qubits=4, feature_map=fmap,
                                                                        reps=reps, gamma=gamma, C=C))])
                    fit(inner_pipe, cal_tr[feats].to_numpy(), cal_tr.y.to_numpy())
                    va_p = inner_pipe.predict_proba(cal_va[feats].to_numpy())[:, 1]
                    calibrator = ProbabilityCalibrator("platt").fit(cal_va.y.to_numpy(), va_p)
                    calibrated = calibrator.transform(p)
            cm = classification_metrics(te.y.to_numpy(), calibrated)
            m["acc_noisy"] = classification_metrics(te.y.to_numpy(), pipe.predict_proba(Xn)[:, 1])["accuracy"]
            m["ece_raw"] = raw_ece
            m["ece_calibrated"] = cm["ece"]
            m["auc_calibrated"] = cm["auc"]
            rows.append({"model": name, "subject": int(s), "fit_s": t_fit, "pred_s": t_pred, **m})
        print(f"  LOSO subject {s} done", flush=True)
    return pd.DataFrame(rows)


def personalization(df, models, fracs=(0.0, 0.05, 0.10)):
    feats, rows = feature_columns(df), []
    for s in sorted(df.subject.unique()):
        for name, make in models.items():
            for f in fracs:
                train, w, test = calibrate(df, s, f)
                pipe = fit(make(), train[feats].to_numpy(), train.y.to_numpy(), w if f > 0 else None)
                m = classification_metrics(test.y.to_numpy(), pipe.predict_proba(test[feats].to_numpy())[:, 1])
                rows.append({"model": name, "subject": int(s), "frac": f, **m})
        print(f"  personalization subject {s} done", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small, fast run")
    ap.add_argument("--subjects", type=int, default=8)
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--csv", help="real dataset (tidy CSV: subject, t, y, features...) instead of synthetic data")
    ap.add_argument("--dataset", choices=["synthetic", "stew", "eegmmi"], default="synthetic")
    ap.add_argument("--stew", help="STEW EDF/BDF/FIF recording or tidy CSV")
    ap.add_argument("--sampling-rate", type=float, default=128.0)
    ap.add_argument("--window-seconds", type=float, default=2.0)
    ap.add_argument("--notch-hz", type=float, choices=[50.0, 60.0])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.quick:
        a.subjects, a.windows = 5, 60
    try:
        df, dataset_name, fs, win_s = load_dataset(
            dataset=a.dataset, csv=a.csv, stew=a.stew, subjects=a.subjects, windows=a.windows,
            fs=a.sampling_rate, window_seconds=a.window_seconds, notch_hz=a.notch_hz)
    except Exception as exc:
        print(f"Real-dataset load failed ({exc}); falling back to synthetic data.", flush=True)
        df, dataset_name, fs, win_s = load_dataset(
            dataset="synthetic", subjects=a.subjects, windows=a.windows,
            fs=a.sampling_rate, window_seconds=a.window_seconds)
    df = canonicalize(df)
    note = (f"Active dataset: {dataset_name} | window: {win_s:.1f}s | sampling rate: {fs:.1f} Hz"
            + (" | synthetic data validates the pipeline only" if dataset_name == "Synthetic" else ""))
    steps = 40 if a.quick else 80
    models = make_models(a.qubits, vqc_steps=steps)
    print(f"{df.subject.nunique()} subjects, {len(df)} windows, {len(feature_columns(df))} features")

    print("Leave-one-subject-out comparison"); res = loso(df, models)
    agg = res.groupby("model").agg(balanced_acc=("balanced_acc", "mean"), bal_sd=("balanced_acc", "std"),
                                   f1_macro=("f1_macro", "mean"), precision=("precision", "mean"),
                                   recall=("recall", "mean"), auc=("auc", "mean"), ece=("ece", "mean"),
                                   ece_raw=("ece_raw", "mean"), ece_calibrated=("ece_calibrated", "mean"),
                                   auc_calibrated=("auc_calibrated", "mean"),
                                   acc_noisy=("acc_noisy", "mean"), accuracy=("accuracy", "mean"),
                                   fit_s=("fit_s", "mean"), pred_s=("pred_s", "mean")).sort_values("balanced_acc", ascending=False)
    agg.to_csv(f"{a.out}/loso_summary.csv"); res.to_csv(f"{a.out}/loso_per_subject.csv", index=False)

    print("Personalization experiment")
    pm = {k: models[k] for k in ("SVM-RBF", "QSVM (ZZ map)", "VQC") if k in models}
    pres = personalization(df, pm)
    pagg = pres.groupby(["model", "frac"]).balanced_acc.mean().unstack()
    pagg.to_csv(f"{a.out}/personalization_summary.csv")

    print("Explainability + dashboard")
    feats = feature_columns(df); target = int(df.subject.max())
    train, w, test = calibrate(df, target, 0.10)
    tr = df[df.subject != target].copy()
    tr, test = align_subject_features(tr, test, feats)
    pipe = fit(models["QSVM (ZZ map)"](), tr[feats].to_numpy(), tr.y.to_numpy())
    p = pipe.predict_proba(test[feats].to_numpy())[:, 1]
    imp = feature_importance(pipe, test[feats].to_numpy(), test.y.to_numpy(), feats)
    top = sorted(imp.items(), key=lambda kv: -kv[1])[:8]
    prof = cognitive_profile(df[df.subject == target], df, p)
    cmp_rows = [{"Model": n, "Balanced acc": f"{r.balanced_acc:.3f}", "F1 (macro)": f"{r.f1_macro:.3f}", "AUC": f"{r.auc:.3f}",
                 "ECE raw": f"{r.ece_raw:.3f}", "ECE calibrated": f"{r.ece_calibrated:.3f}",
                 "AUC calibrated": f"{r.auc_calibrated:.3f}", "Acc (noisy)": f"{r.acc_noisy:.3f}",
                 "Fit s": f"{r.fit_s:.2f}"} for n, r in agg.iterrows()]
    per_rows = [{"Model": n, "0% (none)": f"{r[0.0]:.3f}", "5% calib": f"{r[0.05]:.3f}", "10% calib": f"{r[0.1]:.3f}"}
                for n, r in pagg.iterrows()]
    personalization_by_subject = {}
    for subject in sorted(df.subject.unique()):
        subject_pers = pres[pres.subject == subject]
        by_model = {}
        for model_name in subject_pers.model.unique():
            vals = subject_pers[subject_pers.model == model_name].set_index("frac").balanced_acc
            by_model[model_name] = {
                "0": float(vals.get(0.0, float("nan"))),
                "5": float(vals.get(0.05, float("nan"))),
                "10": float(vals.get(0.10, float("nan"))),
            }
        personalization_by_subject[str(subject)] = by_model
    demo = {}
    demo_models = {k: models[k] for k in ("SVM-RBF", "QSVM (ZZ map)", "VQC") if k in models}
    for subject in sorted(df.subject.unique()):
        subject_out = {}
        for name, make in demo_models.items():
            for frac in (0.0, 0.05, 0.10):
                train_personal, w_personal, test_personal = calibrate(df, subject, frac)
                train_personal, test_personal = align_subject_features(
                    train_personal[train_personal.subject != subject], test_personal, feats)
                demo_pipe = fit(make(), train_personal[feats].to_numpy(),
                                train_personal.y.to_numpy())
                raw = demo_pipe.predict_proba(test_personal[feats].to_numpy())[:, 1]
                calibrated = raw
                if name in ("QSVM (ZZ map)", "VQC"):
                    ncal = max(1, int(len(raw) * 0.2))
                    if ncal < len(raw):
                        calibrator = ProbabilityCalibrator("platt").fit(
                            test_personal.y.to_numpy()[:ncal], raw[:ncal])
                        calibrated = calibrator.transform(raw)
                imp_subject = feature_importance(demo_pipe, test_personal[feats].to_numpy(),
                                                 test_personal.y.to_numpy(), feats)
                prof_subject = cognitive_profile(df[df.subject == subject], df, calibrated)
                key = f"{name}|{frac:.2f}"
                subject_out[key] = {
                    "raw": raw.round(4).tolist(), "calibrated": calibrated.round(4).tolist(),
                    "y": test_personal.y.tolist(),
                    "profile": prof_subject,
                    "top_features": sorted(imp_subject.items(), key=lambda kv: -kv[1])[:8],
                    "group_importance": group_importance(imp_subject),
                }
        demo[str(subject)] = subject_out

    render_data = {
        "subjects": [int(s) for s in sorted(df.subject.unique())],
        "models": list(demo_models.keys()),
        "personalization": [0.0, 0.05, 0.10],
        "demo": demo, "comparison": cmp_rows, "comparison_raw": agg.to_dict("index"),
        "personalization_table": per_rows, "personalization_by_subject": personalization_by_subject, "note": note,
    }
    render_dashboard(f"{a.out}/dashboard.html", target, "QSVM (ZZ map)", p, test.y.to_numpy(), prof,
                     group_importance(imp), top, cmp_rows, per_rows, note, render_data)
    json.dump({"loso": agg.round(4).to_dict("index"), "personalization": pagg.round(4).to_dict("index"),
               "profile": prof, "top_features": top, "feature_importance": imp, "group_importance": group_importance(imp),
               "timeline": {"subject": target, "p": p.round(4).tolist(), "y": test.y.tolist()},
               "note": note, "dataset": {"name": dataset_name, "window_seconds": win_s, "sampling_rate_hz": fs},
               "dashboard": render_data}, open(f"{a.out}/results.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print("\n=== LOSO (mean over held-out subjects) ===\n", agg.round(3).to_string())
    print("\n=== Personalization: balanced accuracy vs calibration fraction ===\n", pagg.round(3).to_string())
    print(f"\nDashboard: {a.out}/dashboard.html\n{note}")


if __name__ == "__main__":
    main()
