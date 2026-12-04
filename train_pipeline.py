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

from src.models import BerTimbauTransferLearning
from src.utils import load_table, compute_pos_weight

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
    parser = argparse.ArgumentParser(description="Pipeline de Treinamento Autônomo para o BerTimbau")
    parser.add_argument("--model_name", type=str, default="neuralmind/bert-base-portuguese-cased", help="Modelo base")
    parser.add_argument("--train_path", type=str, default="data/train.csv", help="Caminho dos dados de treino")
    parser.add_argument("--epochs", type=int, default=10, help="Número de épocas")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=2e-5, help="Taxa de aprendizado")
    parser.add_argument("--output_dir", type=str, default="final_model", help="Diretório para salvar o modelo")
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
        lambda b: tokenizer(b["text"], truncation=True, max_length=128),
        batched=True,
        remove_columns=["text"]
    )

    model = BerTimbauTransferLearning(model_name=args.model_name, num_labels=len(LABEL_COLS))
    pos_weight = compute_pos_weight(df[LABEL_COLS].values)

    training_args = TrainingArguments( 
        output_dir="./tmp_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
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
        train_dataset=tokenized_ds,
        data_collator=collator,
        pos_weight=pos_weight
    )

    print("Iniciando treinamento...")
    trainer.train()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    trainable_state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(trainable_state, out_path / "head.pt")
    
    meta = {
        "model_kwargs": {
            "model_name": args.model_name,
            "num_labels": len(LABEL_COLS)
        },
        "labels": LABEL_COLS,
        "thresholds": [0.5] * len(LABEL_COLS)
    }
    (out_path / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tokenizer.save_pretrained(out_path)
    
    print(f"Sucesso! Salvo em: {args.output_dir}")
    wandb.finish()

if __name__ == "__main__":
    main()
