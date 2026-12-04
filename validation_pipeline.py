import os
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from pathlib import Path
from transformers import AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
from datasets import Dataset

# Importações locais do pacote 'src'
from src.models import BerTimbauTransferLearning
from src.utils import load_table, multilabel_split, compute_pos_weight, tune_thresholds, multilabel_metrics

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Validação e Ajuste de Limiares")
    parser.add_argument("--model_name", type=str, default="neuralmind/bert-base-portuguese-cased", help="Modelo base")
    parser.add_argument("--train_path", type=str, default="data/train.csv", help="Caminho dos dados de treino")
    parser.add_argument("--val_size", type=float, default=0.20, help="Proporção de validação (ex: 0.20)")
    parser.add_argument("--epochs", type=int, default=10, help="Número máximo de épocas")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=2e-5, help="Taxa de aprendizado")
    parser.add_argument("--output_dir", type=str, default="validation_model", help="Diretório para salvar o checkpoint de validação")
    parser.add_argument("--seed", type=int, default=42, help="Seed global")
    return parser.parse_args()

class WeightedBCETrainer(Trainer):
    def __init__(self, *args, pos_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").float()
        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        loss = nn.BCEWithLogitsLoss(pos_weight=pw)(logits.float(), labels)
        return (loss, {"logits": logits}) if return_outputs else loss

def main():
    args = parse_args()
    set_seed(args.seed)
    
    wandb.init(project="HateSpeachClassifier-pt", job_type="validation-tuning", config=vars(args))
    
    print("Carregando tabelas de dados...")
    full_train_df = load_table(args.train_path)
    label_cols = [c for c in full_train_df.columns if c != "text"]
    full_train_df[label_cols] = full_train_df[label_cols].astype(int)

    print(f"Dividindo a base em {100*(1-args.val_size):.0f}/{100*args.val_size:.0f} de forma estratificada...")
    train_df, val_df = multilabel_split(full_train_df, label_cols, test_size=args.val_size, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DataCollatorWithPadding(tokenizer)

    def tokenize_df(df):
        ds = Dataset.from_dict({
            "text": df["text"].astype(str).tolist(),
            "labels": df[label_cols].values.astype("float32").tolist()
        })
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=128), batched=True, remove_columns=["text"])

    train_ds = tokenize_df(train_df)
    val_ds = tokenize_df(val_df)

    model = BerTimbauTransferLearning(model_name=args.model_name, num_labels=len(label_cols))
    pos_weight = compute_pos_weight(train_df[label_cols].values)

    training_args = TrainingArguments(
        output_dir="./tmp_validation_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
        report_to="wandb",
        seed=args.seed
    )

    trainer = WeightedBCETrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        pos_weight=pos_weight
    )

    print("Treinando...")
    trainer.train()

    print("Obtendo previsões de validação para ajuste fino de limiares...")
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
    y_val = val_df[label_cols].values

    print("Otimizando limiares de decisão por rótulo...")
    tuned_thrs = tune_thresholds(y_val, probs)
    
    # Calcular métricas com limiar 0.5 vs limiares otimizados
    metrics_05 = multilabel_metrics(y_val, probs, thr=0.5)
    metrics_tuned = multilabel_metrics(y_val, probs, thr=tuned_thrs)

    print("\n--- [Resultados na Validação] ---")
    print(f"F1 Macro (Limiar 0.50): {metrics_05['f1_macro']:.4f}")
    print(f"F1 Macro (Limiares Otimizados): {metrics_tuned['f1_macro']:.4f}")

    # Salva o checkpoint final e a configuração dos limiares gerados
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, out_path / "head.pt")
    
    meta = {
        "model_kwargs": {
            "model_name": args.model_name,
            "num_labels": len(label_cols)
        },
        "labels": label_cols,
        "thresholds": [float(t) for t in tuned_thrs]
    }
    (out_path / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tokenizer.save_pretrained(out_path)
    
    print(f"\nValidação concluída com sucesso! Configurações e limiares salvos em: {args.output_dir}")
    wandb.finish()

if __name__ == "__main__":
    main()
