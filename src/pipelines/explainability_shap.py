import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from src.models import TransformerTransferLearning
from src.utils import load_table

LABEL_COLS = [
    "aggressive",
    "hate",
    "ageism",
    "aporophobia",
    "body_shame",
    "capacitism",
    "lgbtphobia",
    "political",
    "racism",
    "religious_intolerance",
    "misogyny",
    "xenophobia",
    "other",
]
ROBERTA_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Explica previsões do classificador multilabel com SHAP."
    )
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=Path("models/final_xlmr"),
        help="Diretório do modelo RoBERTa com config.json, head.pt e tokenizer.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input_path",
        type=Path,
        help="CSV/TSV/Parquet com uma coluna 'text' para explicar.",
    )
    source.add_argument(
        "--text",
        action="append",
        help="Texto a explicar; pode ser informado mais de uma vez.",
    )
    parser.add_argument(
        "--label",
        default="hate",
        help="Rótulo cuja probabilidade será explicada (padrão: hate).",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=5,
        help="Número máximo de linhas selecionadas do arquivo de entrada.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed da amostragem.")
    parser.add_argument(
        "--max_evals",
        type=int,
        default=256,
        help="Orçamento mínimo de avaliações SHAP por texto.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Tamanho dos lotes usados nas previsões do modelo.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("shap_explanations/shap_values.csv"),
        help="Arquivo CSV de saída com atribuições por token.",
    )
    return parser.parse_args()


def load_model(model_dir, device):
    config_path = model_dir / "config.json"
    checkpoint_path = model_dir / "head.pt"
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Esperados config.json e head.pt no diretório: {model_dir}"
        )

    meta = json.loads(config_path.read_text(encoding="utf-8"))
    model_kwargs = meta.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        raise ValueError(f"'model_kwargs' ausente ou inválido em {config_path}")
    if model_kwargs.get("model_name") != ROBERTA_MODEL_NAME:
        raise ValueError(
            "Este script está configurado apenas para o modelo "
            f"{ROBERTA_MODEL_NAME}; verifique o diretório {model_dir}."
        )

    labels = meta.get("labels", LABEL_COLS)
    if not isinstance(labels, list) or len(labels) != model_kwargs.get("num_labels"):
        raise ValueError(
            "A quantidade de rótulos no config.json não corresponde ao modelo."
        )

    model = TransformerTransferLearning(**model_kwargs)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint inválido: {checkpoint_path}")

    incompatible = model.load_state_dict(checkpoint, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "O checkpoint contém parâmetros incompatíveis: "
            + ", ".join(incompatible.unexpected_keys)
        )
    missing_trainable = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name in incompatible.missing_keys
    }
    if missing_trainable:
        raise ValueError(
            "O checkpoint não contém todos os parâmetros treináveis: "
            + ", ".join(sorted(missing_trainable))
        )

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer, meta, labels


def read_texts(args):
    if args.text is not None:
        texts = args.text
        indices = list(range(len(texts)))
    else:
        if args.sample_size < 1:
            raise ValueError("--sample_size deve ser maior que zero.")
        data = load_table(args.input_path)
        if "text" not in data.columns:
            raise ValueError(
                f"O arquivo {args.input_path} precisa ter a coluna 'text'."
            )
        if data.empty:
            raise ValueError(
                f"O arquivo de entrada não contém textos: {args.input_path}"
            )
        sampled = data.sample(
            n=min(args.sample_size, len(data)), random_state=args.seed
        )
        texts = sampled["text"].fillna("").astype(str).tolist()
        indices = sampled.index.tolist()

    if not texts or any(not text.strip() for text in texts):
        raise ValueError("Informe pelo menos um texto não vazio para explicar.")
    return texts, indices


def main():
    args = parse_args()
    if args.max_evals < 1 or args.batch_size < 1:
        raise ValueError("--max_evals e --batch_size devem ser maiores que zero.")

    try:
        import shap
    except ImportError as exc:
        raise SystemExit(
            "SHAP não está instalado. Instale as dependências com "
            "'pip install -r requirements.txt'."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta, labels = load_model(args.model_dir, device)
    if args.label not in labels:
        raise ValueError(
            f"Rótulo desconhecido: {args.label}. Opções: {', '.join(labels)}"
        )
    label_index = labels.index(args.label)
    max_length = int(meta.get("max_length", 128))
    texts, sample_indices = read_texts(args)

    def predict(text_batch):
        if isinstance(text_batch, str):
            text_batch = [text_batch]
        text_batch = [str(text) for text in text_batch]
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(text_batch), args.batch_size):
                batch_texts = text_batch[start : start + args.batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                logits = model(**encoded)
                probabilities = torch.sigmoid(logits.float())[:, label_index]
                predictions.extend(probabilities.cpu().tolist())
        return np.asarray(predictions, dtype=np.float64)

    explainer = shap.Explainer(predict, shap.maskers.Text(tokenizer))
    explanations = []
    for text in texts:
        token_count = len(
            tokenizer.encode(
                text, add_special_tokens=True, truncation=True, max_length=max_length
            )
        )
        eval_budget = max(args.max_evals, 2 * token_count + 1)
        explanations.append(explainer([text], max_evals=eval_budget)[0])

    rows = []
    for sample_index, text, explanation in zip(sample_indices, texts, explanations):
        tokens = np.asarray(explanation.data, dtype=object).reshape(-1)
        values = np.asarray(explanation.values, dtype=np.float64).reshape(-1)
        if len(tokens) != len(values):
            raise ValueError(
                "SHAP retornou quantidades diferentes de tokens e valores."
            )
        base_value = float(np.asarray(explanation.base_values).reshape(-1)[0])
        probability = float(predict([text])[0])
        for token, value in zip(tokens, values):
            rows.append(
                {
                    "sample_index": sample_index,
                    "label": args.label,
                    "text": text,
                    "token": str(token),
                    "shap_value": float(value),
                    "base_value": base_value,
                    "predicted_probability": probability,
                }
            )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_path, index=False, encoding="utf-8-sig")
    print(f"Modelo carregado em: {device}")
    print(f"Rótulo explicado: {args.label}")
    print(f"Textos explicados: {len(texts)}")
    print(f"Atribuições SHAP salvas em: {args.output_path}")


if __name__ == "__main__":
    main()
