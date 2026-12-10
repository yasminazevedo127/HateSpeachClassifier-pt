import os
import argparse
import inspect
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from pathlib import Path
from transformers import AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
from datasets import Dataset

from src.models import TransformerTransferLearning
from src.utils import load_table, compute_pos_weight, multilabel_metrics

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Definição explícita dos 13 rótulos do projeto
LABEL_COLS = [
    'aggressive', 'hate', 'ageism', 'aporophobia', 'body_shame', 
    'capacitism', 'lgbtphobia', 'political', 'racism', 
    'religious_intolerance', 'misogyny', 'xenophobia', 'other'
]

# Classes raras com menos de 100 amostras a serem mescladas sob 'other'
RARE_COLS = ['ageism', 'aporophobia', 'capacitism', 'religious_intolerance']

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Treinamento Final Multirrótulo (Transformer Transfer Learning)")
    parser.add_argument("--model_name", type=str, default="cardiffnlp/twitter-xlm-roberta-base", help="Modelo base do HuggingFace")
    parser.add_argument("--train_path", type=str, default="data/train.csv", help="Caminho dos dados de treino")
    parser.add_argument("--epochs", type=int, default=4, help="Número de épocas")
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
    parser.add_argument("--output_dir", type=str, default="final_model", help="Diretório para salvar o modelo")
    parser.add_argument("--thresholds_from", type=str, default=None, help="Caminho para config.json (ex.: validation_model/config.json) com limiares calibrados")
    parser.add_argument("--seed", type=int, default=42, help="Seed global")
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

def preprocess_data(df):
    # Garante tipo numérico
    for col in LABEL_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    # Agrupa classes raras sob 'other' e zera as originais
    mask_rare = df[RARE_COLS].sum(axis=1) > 0
    df.loc[mask_rare, 'other'] = 1
    df.loc[mask_rare, RARE_COLS] = 0
    return df

def main():
    args = parse_args()
    set_seed(args.seed)
    
    wandb.init(project="HateSpeachClassifier-pt", job_type="hpc-train", config=vars(args))
    
    print("Carregando e limpando dados...")
    df = load_table(args.train_path)
    df = preprocess_data(df)

    print("Processando e tokenizando os textos...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DataCollatorWithPadding(tokenizer)

    dataset = Dataset.from_dict({
        "text": df["text"].astype(str).tolist(),
        "labels": df[LABEL_COLS].values.astype("float32").tolist()
    })
    tokenized_ds = dataset.map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length),
        batched=True,
        remove_columns=["text"]
    )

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
    pos_weight = compute_pos_weight(df[LABEL_COLS].values, max_weight=args.max_pos_weight)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwarg = {"warmup_ratio": 0.1} if "warmup_ratio" in ta_params else {"warmup_steps": 0.1}

    training_args = TrainingArguments( 
        output_dir="./tmp_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        save_strategy="no",
        logging_strategy="epoch",
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
        report_to="wandb",
        seed=args.seed,
        **warmup_kwarg,
    )

    trainer = WeightedBCETrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=collator,
        pos_weight=pos_weight,
        backbone_lr=args.backbone_lr
    )

    print("Iniciando treinamento...")
    trainer.train()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    trainable_state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(trainable_state, out_path / "head.pt")
    
    thresholds = [0.5] * len(LABEL_COLS)
    if args.thresholds_from:
        thr_meta = json.loads(Path(args.thresholds_from).read_text())
        if "thresholds" not in thr_meta or len(thr_meta["thresholds"]) != len(LABEL_COLS):
            raise ValueError(f"Arquivo de limiares inválido: {args.thresholds_from}")
        if "labels" in thr_meta and thr_meta["labels"] != LABEL_COLS:
            raise ValueError(f"Rótulos incompatíveis em {args.thresholds_from}")
        thresholds = [float(t) for t in thr_meta["thresholds"]]
        print(f"Limiares calibrados carregados de: {args.thresholds_from}")

    meta = {
        "model_kwargs": model_kwargs,
        "max_length": args.max_length,
        "labels": LABEL_COLS,
        "thresholds": thresholds
    }
    wandb.config.update({"thresholds_from": args.thresholds_from or "default_0.5"}, allow_val_change=True)
    (out_path / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tokenizer.save_pretrained(out_path)
    
    print(f"Sucesso! Salvo em: {args.output_dir}")
    wandb.finish()

if __name__ == "__main__":
    main()
