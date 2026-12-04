import argparse
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, DataCollatorWithPadding
from torch.utils.data import DataLoader

from src.models import BerTimbauTransferLearning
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
    return parser.parse_args()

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
    
    model = BerTimbauTransferLearning(**meta["model_kwargs"])
    model.load_state_dict(torch.load(model_dir / "head.pt", map_location="cpu"), strict=False)
    model.to(device)
    model.eval()

    test_df = load_table(args.test_path)
    test_df = preprocess_data(test_df)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    collator = DataCollatorWithPadding(tokenizer)

    inputs = [tokenizer(t, truncation=True, max_length=128) for t in test_df["text"].astype(str).tolist()]
    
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
    
    metrics = multilabel_metrics(y_true, probs, thr=np.array(meta["thresholds"]))
    print("\n--- Resultados no Teste ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()
