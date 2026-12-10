import argparse
from pathlib import Path

from src.data_preprocessor import DatasetHateSpeechPT, HateSpeechPreprocessor


DEFAULT_IDS = {
    "train_id": "1Z4Io0lhCmLeybKhg519-pV9pREmBtDHG",
    "test_id": "10H_QdftvojKYTI_xFYIoCP9AIgsQYjGe",
    "dummy_vote_id": "1iw0KSx1upmWKh0gicI-hf4n4IBfvBo0-",
}
DEFAULT_SYNTHETIC_ID = "1gYC-i48RqyW_Hn1W4abYWzFBzr4Zlqt6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepara, limpa, enriquece e salva os datasets do projeto."
    )
    parser.add_argument("--train_id", default=DEFAULT_IDS["train_id"], help="ID do arquivo de treino no Google Drive.")
    parser.add_argument("--test_id", default=DEFAULT_IDS["test_id"], help="ID do arquivo de teste no Google Drive.")
    parser.add_argument(
        "--dummy_vote_id",
        default=DEFAULT_IDS["dummy_vote_id"],
        help="ID do arquivo dummy_vote no Google Drive.",
    )
    parser.add_argument(
        "--synthetic_id",
        default=DEFAULT_SYNTHETIC_ID,
        help="ID do arquivo sintético no Google Drive (vazio para ignorar).",
    )
    parser.add_argument(
        "--rare_threshold",
        type=int,
        default=100,
        help="Limite mínimo de amostras para manter classe separada antes de agrupar em 'other'.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data"),
        help="Diretório de saída dos CSVs processados.",
    )
    parser.add_argument(
        "--skip_synthetic",
        action="store_true",
        help="Não carrega nem concatena dados sintéticos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = HateSpeechPreprocessor()
    data_manager = DatasetHateSpeechPT(
        train_id=args.train_id,
        test_id=args.test_id,
        dummy_vote_id=args.dummy_vote_id,
        preprocessor=preprocessor,
    )

    data_manager.load_data()
    if data_manager.train_df is None or data_manager.test_df is None:
        raise RuntimeError("Falha ao carregar os datasets obrigatórios de treino e teste.")

    data_manager.clean_texts(column="text")

    if not args.skip_synthetic and args.synthetic_id:
        synthetic_df = data_manager.load_synthetic_data(args.synthetic_id)
        if synthetic_df is not None:
            data_manager.merge_synthetic_data()

    # Agrupa classes raras em 'other' após a fusão para manter consistência entre splits
    data_manager.group_rare_classes(threshold=args.rare_threshold)

    train_path = args.output_dir / "train.csv"
    test_path = args.output_dir / "test.csv"
    augmented_path = args.output_dir / "train_augmented.csv"

    data_manager.train_df.to_csv(train_path, index=False)
    data_manager.test_df.to_csv(test_path, index=False)
    data_manager.train_df.to_csv(augmented_path, index=False)

    if data_manager.dummy_vote_df is not None:
        dummy_path = args.output_dir / "dummy_vote.csv"
        data_manager.dummy_vote_df.to_csv(dummy_path, index=False)

    print(f"Arquivos salvos em '{args.output_dir}'. Treino final: {data_manager.train_df.shape}")


if __name__ == "__main__":
    main()
