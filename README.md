# QuantumMind - hybrid quantum-classical cognitive state classification

**Live demo:** [https://capable-kangaroo-0df9e3.netlify.app/](https://capable-kangaroo-0df9e3.netlify.app/)

A runnable reference implementation of the QuantumMind framework from the literature review:
classical signal processing -> compression -> classical **and** quantum classifiers -> subject-independent
comparison -> few-shot personalization -> explainability -> dashboard.

> **Honest status.** The default data is *simulated* EEG + physiology (`quantummind/data.py`).
> It lets the pipeline run offline and be tested; results on it say nothing about real-world
> quantum advantage. The quantum models run on an exact, noiseless statevector simulator.

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q tests                 # simulator, kernel and gradient checks
python run_experiment.py --quick          # ~1 min smoke run
python run_experiment.py                  # full run (8 subjects x 100 windows)
python run_experiment.py --dataset synthetic
python run_experiment.py --dataset stew --stew data.edf --sampling-rate 128 --window-seconds 2 --notch-hz 50
python run_experiment.py --dataset eegmmi --subjects 6 --window-seconds 2 --notch-hz 60
python run_ablations.py                   # noise, training-set size and qubit-count studies (~10 min on 1 CPU)
# open results/dashboard.html
```
Real data: export a tidy CSV (one row per window; columns `subject`, `t`, `y` (0/1), then numeric
features) and run `python run_experiment.py --csv my_data.csv`. Candidate public datasets to evaluate
(check licence and task design first): STEW (multitasking workload EEG), COG-BCI (multi-task, multi-session
EEG/physiology), and other open mental-workload EEG sets.

## Layout
| Path | Purpose |
|---|---|
| `quantummind/data.py` | synthetic multimodal generator; `load_csv` hook for real data |
| `quantummind/features.py` | Welch band power (delta/theta/alpha/beta) per channel |
| `quantummind/quantum.py` | numpy statevector simulator, `VQC` (also re-uploading QNN), `QuantumKernelSVM` |
| `quantummind/models.py` | classical baselines, PCA-matched baseline, quantum models (all tuned by inner CV where applicable) |
| `quantummind/personalize.py` | calibration protocol (time-aware, 5%/10%), cognitive profile |
| `quantummind/explain.py` | permutation importance, grouped by band / modality |
| `quantummind/dashboard.py` | static HTML dashboard: state, confidence, trend, profile, XAI, comparison |
| `run_experiment.py` | end-to-end experiment |
| `run_ablations.py` | noise robustness, training-set size and qubit-count ablations |
| `tests/` | unit tests (norm, kernel PSD, parameter-shift vs finite differences, learnability) |

## Mapping to project objectives
1. Datasets + preprocessing -> `data.py`, `features.py`  2. Features -> band power, physiology
3. Classical ML/DL -> SVM, Random Forest, XGBoost, MLP  4. QSVM, VQC, QNN -> `quantum.py`
5. Hybrid architecture -> standardise -> PCA -> angles -> quantum stage  6. Standardized metrics -> accuracy,
balanced accuracy, precision, recall, macro-F1, AUC, ECE, fit/predict time, noise robustness
7. Feature-map ablations -> product vs ZZ kernel, VQC with/without entanglement, parameter-matched PCA baseline
8. Personalization -> baseline recalibration + weighted refit; `cognitive_profile`  9. XAI -> permutation importance
10. Feasibility/limitations -> see below.

## Evaluation protocol (follows the review's recommendations)
Leave-one-subject-out; PCA/scalers fit on training subjects only; personalization uses the *first* 5%/10% of the
held-out subject's windows and tests on the rest (no shuffling across time); baselines tuned as hard as quantum models.

## Limitations / next steps
- Replace synthetic data with real datasets; add CNN/LSTM baselines on raw windows (PyTorch) and EEGNet.
- Noisy simulation and real hardware (swap `_expval` / `_states` for PennyLane or Qiskit devices); report variance over seeds.
- Only binary low/high workload is implemented; extend to multi-class and other states (fatigue, attention, engagement).
- Tuning of VQC (layers, learning rate) is manual; add inner-CV for it too.
- Dashboard is static; wrap `run_experiment` outputs in a Streamlit app for live streaming.
