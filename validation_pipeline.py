import os
import argparse
import inspect
import json
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score
from transformers import AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
from datasets import Dataset

from src.models import TransformerTransferLearning
from src.utils import load_table, multilabel_split, compute_pos_weight, tune_thresholds, multilabel_metrics

os.environ["TOKENIZERS_PARALLELISM"] = "false"

LABEL_COLS = [
    'aggressive', 'hate', 'ageism', 'aporophobia', 'body_shame', 
    'capacitism', 'lgbtphobia', 'political', 'racism', 
    'religious_intolerance', 'misogyny', 'xenophobia', 'other'
]

RARE_COLS = ['ageism', 'aporophobia', 'capacitism', 'religious_intolerance']

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Validação e Ajuste de Limiares")
    parser.add_argument("--model_name", type=str, default="cardiffnlp/twitter-xlm-roberta-base", help="Modelo base do HuggingFace")
    parser.add_argument("--train_path", type=str, default="data/train.csv", help="Caminho dos dados de treino")
    parser.add_argument("--val_size", type=float, default=0.20, help="Proporção de validação")
    parser.add_argument("--epochs", type=int, default=20, help="Número máximo de épocas")
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="Paciência do early stopping em épocas (0 desativa)")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=5.8376e-5, help="Taxa de aprendizado da cabeça")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay do otimizador")
    parser.add_argument("--max_length", type=int, default=128, help="Comprimento máximo de tokens")
    parser.add_argument("--max_pos_weight", type=float, default=3.0, help="Limite máximo do pos_weight na BCE")
    parser.add_argument("--num_last_layers", type=int, default=4, help="Número de últimas camadas do backbone ponderadas")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "mean_max"], help="Tipo de pooling")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Dimensão da camada oculta (0 para linear direta)")
    parser.add_argument("--dropout", type=float, default=0.4, help="Taxa de dropout da cabeça")
    parser.add_argument("--num_dropout_samples", type=int, default=4, help="Número de amostras de multi-sample dropout")
    parser.add_argument("--unfreeze_layers", type=int, default=4, help="Número de últimas camadas do backbone a descongelar (0 = congelado)")
    parser.add_argument("--backbone_lr", type=float, default=4.5251e-5, help="Taxa de aprendizado para camadas descongeladas do backbone")
    parser.add_argument("--output_dir", type=str, default="validation_model", help="Diretório de saída")
    parser.add_argument("--seed", type=int, default=42, help="Seed global")
    parser.add_argument("--skip_save", action="store_true", help="Não salva head.pt/tokenizer em disco (útil em W&B Sweeps)")
    return parser.parse_args()

class WeightedBCETrainer(Trainer):
    def __init__(self, *args, pos_weight=None, backbone_lr=2e-5, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight
        self.backbone_lr = backbone_lr
        self._train_probs = []
        self._train_labels = []

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
        bert_decay, bert_no_decay, head_decay, head_no_decay = [], [], [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            is_no_decay = any(nd in n for nd in no_decay)
            if n.startswith("bert."):
                (bert_no_decay if is_no_decay else bert_decay).append(p)
            else:
                (head_no_decay if is_no_decay else head_decay).append(p)

        param_groups = []
        if bert_decay:
            param_groups.append({"params": bert_decay, "lr": self.backbone_lr, "weight_decay": self.args.weight_decay})
        if bert_no_decay:
            param_groups.append({"params": bert_no_decay, "lr": self.backbone_lr, "weight_decay": 0.0})
        if head_decay:
            param_groups.append({"params": head_decay, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay})
        if head_no_decay:
            param_groups.append({"params": head_no_decay, "lr": self.args.learning_rate, "weight_decay": 0.0})

        self.optimizer = torch.optim.AdamW(param_groups, lr=self.args.learning_rate)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"].float()
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if model.training:
            self._train_probs.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
            self._train_labels.append(labels.detach().cpu().numpy())
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        loss = nn.BCEWithLogitsLoss(pos_weight=pw)(logits.float(), labels)
        return (loss, {"logits": logits}) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and self._train_probs:
            probs = np.concatenate(self._train_probs, axis=0)
            y_true = np.concatenate(self._train_labels, axis=0).astype(int)
            self._train_probs.clear()
            self._train_labels.clear()
            metrics = _add_accuracy_metrics(
                multilabel_metrics(y_true, probs, thr=0.5), y_true, probs, thr=0.5
            )
            logs = {**logs, **{f"train_{k}": float(v) for k, v in metrics.items()}}
        return super().log(logs, *args, **kwargs)

def _add_accuracy_metrics(metrics, y_true, probs, thr):
    y_true = np.asarray(y_true)
    pred = (np.asarray(probs) >= thr).astype(int)
    active = y_true.sum(axis=0) > 0
    y_eval = y_true[:, active] if active.any() else y_true
    pred_eval = pred[:, active] if active.any() else pred
    metrics["hamming_accuracy"] = float(1.0 - metrics["hamming_loss"])
    metrics["subset_accuracy"] = float((pred_eval == y_eval).all(axis=1).mean())
    return metrics

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    probs = torch.sigmoid(torch.from_numpy(np.asarray(logits)).float()).numpy()
    y_true = np.asarray(labels).astype(int)
    metrics = multilabel_metrics(y_true, probs, thr=0.5)
    _add_accuracy_metrics(metrics, y_true, probs, thr=0.5)
    return {k: float(v) for k, v in metrics.items()}

def preprocess_data(df):
    for col in LABEL_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    mask_rare = df[RARE_COLS].sum(axis=1) > 0
    df.loc[mask_rare, 'other'] = 1
    df.loc[mask_rare, RARE_COLS] = 0
    return df

def main():
    args = parse_args()
    set_seed(args.seed)
    
    is_sweep = bool(os.environ.get("WANDB_SWEEP_ID"))
    if is_sweep:
        wandb.init(job_type="validation-sweep", config=vars(args))
    else:
        wandb.init(project="HateSpeachClassifier-pt", job_type="validation-tuning", config=vars(args))
    run_id = wandb.run.id if wandb.run is not None else "local"
    
    print("Carregando e limpando dados...")
    full_train_df = load_table(args.train_path)
    full_train_df = preprocess_data(full_train_df)

    print("Dividindo de forma estratificada...")
    train_df, val_df = multilabel_split(full_train_df, LABEL_COLS, test_size=args.val_size, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DataCollatorWithPadding(tokenizer)

    def tokenize_df(df):
        ds = Dataset.from_dict({
            "text": df["text"].astype(str).tolist(),
            "labels": df[LABEL_COLS].values.astype("float32").tolist()
        })
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length), batched=True, remove_columns=["text"])

    train_ds = tokenize_df(train_df)
    val_ds = tokenize_df(val_df)

    model_kwargs = {
        "model_name": args.model_name,
        "num_labels": len(LABEL_COLS),
        "num_last_layers": args.num_last_layers,
        "pooling": args.pooling,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "num_dropout_samples": args.num_dropout_samples,
        "unfreeze_layers": args.unfreeze_layers,
    }
    model = TransformerTransferLearning(**model_kwargs)
    pos_weight = compute_pos_weight(train_df[LABEL_COLS].values, max_weight=args.max_pos_weight)

    tmp_dir = Path("./tmp_validation_checkpoints") / run_id
    use_early_stopping = args.early_stopping_patience > 0
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwarg = {"warmup_ratio": 0.1} if "warmup_ratio" in ta_params else {"warmup_steps": 0.1}

    training_args = TrainingArguments(
        output_dir=str(tmp_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch" if use_early_stopping else "no",
        save_total_limit=1 if use_early_stopping else None,
        load_best_model_at_end=use_early_stopping,
        metric_for_best_model="eval_f1_macro" if use_early_stopping else None,
        greater_is_better=True if use_early_stopping else None,
        logging_strategy="epoch",
        remove_unused_columns=False,
        label_names=["labels"],
        fp16=torch.cuda.is_available(),
        report_to="wandb",
        seed=args.seed,
        **warmup_kwarg,
    )

    callbacks = (
        [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
        if use_early_stopping
        else None
    )

    trainer = WeightedBCETrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        pos_weight=pos_weight,
        backbone_lr=args.backbone_lr
    )

    print("Treinando...")
    try:
        trainer.train()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    eval_logs = [entry for entry in trainer.state.log_history if "eval_f1_macro" in entry]
    if eval_logs:
        best_entry = max(eval_logs, key=lambda e: e["eval_f1_macro"])
        best_epoch = int(round(best_entry.get("epoch", args.epochs)))
    else:
        best_epoch = args.epochs
    stopped_epoch = int(round(trainer.state.epoch)) if trainer.state.epoch is not None else args.epochs
    print(f"Melhor época (eval_f1_macro): {best_epoch} | Parou na época: {stopped_epoch}")

    print("Ajustando limiares...")
    model.eval()
    val_loader = torch.utils.data.DataLoader(val_ds.remove_columns("labels"), batch_size=64, collate_fn=collator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    probs = []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    
    probs = np.concatenate(probs, axis=0)
    y_val = val_df[LABEL_COLS].values

    tuned_thrs = tune_thresholds(y_val, probs)
    metrics_default = _add_accuracy_metrics(
        multilabel_metrics(y_val, probs, thr=0.5), y_val, probs, thr=0.5
    )
    metrics_tuned = _add_accuracy_metrics(
        multilabel_metrics(y_val, probs, thr=tuned_thrs), y_val, probs, thr=tuned_thrs
    )

    print("\n--- Métricas de Validação (Limiares Otimizados) ---")
    for k, v in metrics_tuned.items():
        print(f"{k}: {v:.4f}")

    pred_default = (probs >= 0.5).astype(int)
    pred_tuned = (probs >= tuned_thrs).astype(int)
    columns = [
        "label", "support", "threshold", "f1_default_0.5",
        "f1_tuned", "precision_tuned", "recall_tuned", "ap", "roc_auc"
    ]
    all_rows = []
    for j, label in enumerate(LABEL_COLS):
        y_col = y_val[:, j]
        support = int(y_col.sum())
        has_both_classes = 0 < support < len(y_val)
        ap_val = float(average_precision_score(y_col, probs[:, j])) if has_both_classes else None
        roc_val = float(roc_auc_score(y_col, probs[:, j])) if has_both_classes else None
        all_rows.append([
            label,
            support,
            float(tuned_thrs[j]),
            float(f1_score(y_col, pred_default[:, j], zero_division=0)),
            float(f1_score(y_col, pred_tuned[:, j], zero_division=0)),
            float(precision_score(y_col, pred_tuned[:, j], zero_division=0)),
            float(recall_score(y_col, pred_tuned[:, j], zero_division=0)),
            ap_val,
            roc_val,
        ])

    full_table = wandb.Table(columns=columns, data=all_rows)
    active_table = wandb.Table(columns=columns, data=[r for r in all_rows if r[1] > 0])

    log_payload = {
        **{f"val_tuned/{k}": float(v) for k, v in metrics_tuned.items()},
        **{f"val_default/{k}": float(v) for k, v in metrics_default.items()},
        "val/best_epoch": best_epoch,
        "val/stopped_epoch": stopped_epoch,
        "val/per_class_metrics": full_table,
        "val/f1_per_class_chart": wandb.plot.bar(
            active_table, "label", "f1_tuned", title="F1-Score por Classe (Limiares Calibrados)"
        ),
        "val/thresholds_chart": wandb.plot.bar(
            active_table, "label", "threshold", title="Limiares Calibrados por Classe"
        ),
    }
    wandb.log(log_payload)

    if not args.skip_save:
        out_path = Path(args.output_dir) / run_id if is_sweep else Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, out_path / "head.pt")
        
        meta = {
            "model_kwargs": model_kwargs,
            "max_length": args.max_length,
            "best_epoch": best_epoch,
            "labels": LABEL_COLS,
            "thresholds": [float(t) for t in tuned_thrs]
        }
        (out_path / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        tokenizer.save_pretrained(out_path)
    else:
        print("Salvamento em disco ignorado (--skip_save).")
    
    print("Sucesso!")
    wandb.finish()

if __name__ == "__main__":
    main()
