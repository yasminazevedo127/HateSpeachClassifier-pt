import argparse
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, DataCollatorWithPadding
from torch.utils.data import DataLoader

# Importações locais do pacote 'src'
from src.models import BerTimbauTransferLearning
from src.utils import load_table, multilabel_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Avaliação do Modelo no Supercomputador")
    parser.add_argument("--test_path", type=str, default="data/test.csv", help="Caminho dos dados de teste")
    parser.add_argument("--model_dir", type=str, default="final_model", help="Caminho do modelo final salvo")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilizando o dispositivo: {device}")

    # Carregar modelo e metadados salvos pelo script de treino
    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "config.json").read_text())
    
    model = BerTimbauTransferLearning(**meta["model_kwargs"])
    model.load_state_dict(torch.load(model_dir / "head.pt", map_location="cpu"), strict=False)
    model.to(device)
    model.eval()

    # Carregar base de testes
    test_df = load_table(args.test_path)
    label_cols = meta["labels"]
    test_df[label_cols] = test_df[label_cols].astype(int)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    collator = DataCollatorWithPadding(tokenizer)

    # Construir DataLoader simples de inferência
    texts = test_df["text"].astype(str).tolist()
    inputs = [tokenizer(t, truncation=True, max_length=128) for t in texts]
    
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, idx): return self.items[idx]

    loader = DataLoader(SimpleDataset(inputs), batch_size=64, collate_fn=collator)

    print("Iniciando previsões...")
    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    
    probs = np.concatenate(probs, axis=0)
    y_true = test_df[label_cols].values
    
    # Avaliação métrica utilizando limiar fixo
    metrics = multilabel_metrics(y_true, probs, thr=np.array(meta["thresholds"]))
    print("\n--- Resultados da Avaliação no Conjunto de Teste ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()
