import argparse
import json
import numpy as np
import pandas as pd
import torch
import wandb
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score
from transformers import AutoTokenizer, DataCollatorWithPadding
from torch.utils.data import DataLoader

from src.models import TransformerTransferLearning
from src.utils import load_table, multilabel_metrics

LABEL_COLS = [
    'aggressive', 'hate', 'ageism', 'aporophobia', 'body_shame', 
    'capacitism', 'lgbtphobia', 'political', 'racism', 
    'religious_intolerance', 'misogyny', 'xenophobia', 'other'
]

RARE_COLS = ['ageism', 'aporophobia', 'capacitism', 'religious_intolerance']

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Avaliação do Modelo")
    parser.add_argument("--test_path", type=str, default="data/test.csv", help="Caminho dos dados de teste")
    parser.add_argument("--model_dir", type=str, default="final_model", help="Caminho do modelo final")
    parser.add_argument("--thresholds_from", type=str, default=None, help="Opcional: sobrescreve os limiares do modelo usando outro config.json")
    parser.add_argument("--no_wandb", action="store_true", help="Desativa o envio das métricas de teste para o W&B")
    return parser.parse_args()

def _add_accuracy_metrics(metrics, y_true, probs, thr):
    y_true = np.asarray(y_true)
    pred = (np.asarray(probs) >= thr).astype(int)
    active = y_true.sum(axis=0) > 0
    y_eval = y_true[:, active] if active.any() else y_true
    pred_eval = pred[:, active] if active.any() else pred
    metrics["hamming_accuracy"] = float(1.0 - metrics["hamming_loss"])
    metrics["subset_accuracy"] = float((pred_eval == y_eval).all(axis=1).mean())
    return metrics

def preprocess_data(df):
    for col in LABEL_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    mask_rare = df[RARE_COLS].sum(axis=1) > 0
    df.loc[mask_rare, 'other'] = 1
    df.loc[mask_rare, RARE_COLS] = 0
    return df

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "config.json").read_text())
    
    model = TransformerTransferLearning(**meta["model_kwargs"])
    model.load_state_dict(torch.load(model_dir / "head.pt", map_location="cpu"), strict=False)
    model.to(device)
    model.eval()

    test_df = load_table(args.test_path)
    test_df = preprocess_data(test_df)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    collator = DataCollatorWithPadding(tokenizer)
    max_length = meta.get("max_length", 128)

    inputs = [tokenizer(t, truncation=True, max_length=max_length) for t in test_df["text"].astype(str).tolist()]
    
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, idx): return self.items[idx]

    loader = DataLoader(SimpleDataset(inputs), batch_size=64, collate_fn=collator)

    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    
    probs = np.concatenate(probs, axis=0)
    y_true = test_df[LABEL_COLS].values

    if args.thresholds_from:
        thr_meta = json.loads(Path(args.thresholds_from).read_text())
        if "thresholds" not in thr_meta or len(thr_meta["thresholds"]) != len(LABEL_COLS):
            raise ValueError(f"Arquivo de limiares inválido: {args.thresholds_from}")
        if "labels" in thr_meta and thr_meta["labels"] != LABEL_COLS:
            raise ValueError(f"Rótulos incompatíveis em {args.thresholds_from}")
        thresholds = np.array([float(t) for t in thr_meta["thresholds"]])
        print(f"Limiares sobrescritos por: {args.thresholds_from}")
    else:
        thresholds = np.array(meta["thresholds"])

    metrics_default = _add_accuracy_metrics(
        multilabel_metrics(y_true, probs, thr=0.5), y_true, probs, thr=0.5
    )
    metrics_tuned = _add_accuracy_metrics(
        multilabel_metrics(y_true, probs, thr=thresholds), y_true, probs, thr=thresholds
    )

    print("\n--- Resultados no Teste ---")
    for k, v in metrics_tuned.items():
        print(f"{k}: {v:.4f}")

    if not args.no_wandb:
        wandb.init(
            project="HateSpeachClassifier-pt",
            job_type="test-evaluation",
            config={**vars(args), **meta.get("model_kwargs", {}), "max_length": max_length},
        )
        pred_default = (probs >= 0.5).astype(int)
        pred_tuned = (probs >= thresholds).astype(int)
        columns = [
            "label", "support", "threshold", "f1_default_0.5",
            "f1_tuned", "precision_tuned", "recall_tuned", "ap", "roc_auc"
        ]
        all_rows = []
        for j, label in enumerate(LABEL_COLS):
            y_col = y_true[:, j]
            support = int(y_col.sum())
            has_both_classes = 0 < support < len(y_true)
            ap_val = float(average_precision_score(y_col, probs[:, j])) if has_both_classes else None
            roc_val = float(roc_auc_score(y_col, probs[:, j])) if has_both_classes else None
            all_rows.append([
                label,
                support,
                float(thresholds[j]),
                float(f1_score(y_col, pred_default[:, j], zero_division=0)),
                float(f1_score(y_col, pred_tuned[:, j], zero_division=0)),
                float(precision_score(y_col, pred_tuned[:, j], zero_division=0)),
                float(recall_score(y_col, pred_tuned[:, j], zero_division=0)),
                ap_val,
                roc_val,
            ])

        full_table = wandb.Table(columns=columns, data=all_rows)
        active_table = wandb.Table(columns=columns, data=[r for r in all_rows if r[1] > 0])

        wandb.log({
            **{f"test/{k}": float(v) for k, v in metrics_tuned.items()},
            **{f"test_default/{k}": float(v) for k, v in metrics_default.items()},
            "test/per_class_metrics": full_table,
            "test/f1_per_class_chart": wandb.plot.bar(
                active_table, "label", "f1_tuned", title="Teste: F1-Score por Classe"
            ),
            "test/thresholds_chart": wandb.plot.bar(
                active_table, "label", "threshold", title="Teste: Limiares Utilizados por Classe"
            ),
        })
        wandb.finish()

if __name__ == "__main__":
    main()
