import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss, average_precision_score, roc_auc_score
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

def load_table(path):
    path = Path(path)
    if path.suffix == ".csv": return pd.read_csv(path)
    if path.suffix == ".tsv": return pd.read_csv(path, sep="\t")
    if path.suffix == ".parquet": return pd.read_parquet(path)
    raise ValueError(f"Formato não suportado: {path.suffix}")

def multilabel_split(df, label_cols, test_size, seed=42):
    y = df[label_cols].values
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_a, idx_b = next(msss.split(np.zeros(len(df)), y))
    return df.iloc[idx_a].reset_index(drop=True), df.iloc[idx_b].reset_index(drop=True)

def compute_pos_weight(Y, max_weight=20.0):
    pos = Y.sum(0)
    neg = len(Y) - pos
    return torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, max_weight), dtype=torch.float32)

def tune_thresholds(y_true, probs, grid=np.round(np.arange(0.05, 0.951, 0.01), 2), default=0.5):
    y_true, thr = np.asarray(y_true).astype(bool), np.full(y_true.shape[1], default)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0: continue
        y = y_true[:, j][:, None]
        pred = probs[:, j][:, None] >= grid[None, :]
        tp, fp, fn = (pred & y).sum(0), (pred & ~y).sum(0), (~pred & y).sum(0)
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        best = np.flatnonzero(f1 >= f1.max() - 1e-9)
        thr[j] = grid[best[len(best) // 2]]
    return thr

def safe_macro(fn, y, p):
    vals = [fn(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")

def multilabel_metrics(y, probs, thr):
    y = np.asarray(y)
    probs = np.asarray(probs)
    pred = (probs >= thr).astype(int)
    active = y.sum(axis=0) > 0
    y_eval = y[:, active] if active.any() else y
    pred_eval = pred[:, active] if active.any() else pred
    return {
        "f1_macro": f1_score(y_eval, pred_eval, average="macro", zero_division=0),
        "f1_micro": f1_score(y_eval, pred_eval, average="micro", zero_division=0),
        "f1_weighted": f1_score(y_eval, pred_eval, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_eval, pred_eval, average="macro", zero_division=0),
        "recall_macro": recall_score(y_eval, pred_eval, average="macro", zero_division=0),
        "hamming_loss": hamming_loss(y_eval, pred_eval),
        "ap_macro": safe_macro(average_precision_score, y, probs),
        "roc_auc_macro": safe_macro(roc_auc_score, y, probs),
    }
