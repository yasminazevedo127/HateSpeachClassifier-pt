#!/usr/bin/env bash
#SBATCH --job-name=hatespeech-pt
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
## Descomente e ajuste conforme as filas do seu cluster HPC:
##SBATCH --partition=gpu
##SBATCH --account=seu_projeto

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# Carrega variáveis de ambiente do .env, se existir
if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

# Parâmetros configuráveis via argumento ou variáveis de ambiente
PIPELINE="${1:-${PIPELINE:-all}}"
CONTAINER_RUNTIME="${CONTAINER_RUNTIME:-auto}"
SIF_IMAGE="${SIF_IMAGE:-$PROJECT_DIR/hatespeech-pt.sif}"
DOCKER_IMAGE="${DOCKER_IMAGE:-hatespeech-pt:latest}"
USE_GPU="${USE_GPU:-true}"
RUN_DVC_PULL="${RUN_DVC_PULL:-false}"

MODEL_NAME="${MODEL_NAME:-neuralmind/bert-base-portuguese-cased}"
TRAIN_PATH="${TRAIN_PATH:-data/train.csv}"
TEST_PATH="${TEST_PATH:-data/test.csv}"
VAL_SIZE="${VAL_SIZE:-0.20}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-2e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_LENGTH="${MAX_LENGTH:-128}"
MAX_POS_WEIGHT="${MAX_POS_WEIGHT:-20.0}"
NUM_LAST_LAYERS="${NUM_LAST_LAYERS:-4}"
POOLING="${POOLING:-mean_max}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"
DROPOUT="${DROPOUT:-0.3}"
NUM_DROPOUT_SAMPLES="${NUM_DROPOUT_SAMPLES:-4}"
SEED="${SEED:-42}"
VAL_OUTPUT_DIR="${VAL_OUTPUT_DIR:-validation_model}"
FINAL_OUTPUT_DIR="${FINAL_OUTPUT_DIR:-final_model}"
EVAL_MODEL_DIR="${EVAL_MODEL_DIR:-$FINAL_OUTPUT_DIR}"
THRESHOLDS_FROM="${THRESHOLDS_FROM:-}"

# Diretórios de cache persistentes e graváveis no host
mkdir -p \
    "$PROJECT_DIR/.cache/huggingface" \
    "$PROJECT_DIR/.cache/torch" \
    "$PROJECT_DIR/.cache/matplotlib" \
    "$PROJECT_DIR/.cache/wandb" \
    "$PROJECT_DIR/wandb"

# Detecta o runtime de container disponível
if [[ "$CONTAINER_RUNTIME" == "auto" ]]; then
    if command -v apptainer >/dev/null 2>&1; then
        CONTAINER_RUNTIME="apptainer"
    elif command -v singularity >/dev/null 2>&1; then
        CONTAINER_RUNTIME="singularity"
    elif command -v docker >/dev/null 2>&1; then
        CONTAINER_RUNTIME="docker"
    else
        echo "Erro: nenhum runtime de container encontrado (apptainer, singularity ou docker)." >&2
        exit 1
    fi
fi

usage() {
    cat <<EOF
Uso: $0 [validate|train|evaluate|all|dvc-pull]
  Ou via Slurm: sbatch $0 [validate|train|evaluate|all|dvc-pull]

Variáveis de ambiente opcionais:
  PIPELINE           Estágio a executar (padrão: all)
  CONTAINER_RUNTIME  auto | apptainer | singularity | docker (padrão: auto)
  SIF_IMAGE          Caminho da imagem .sif (padrão: \$PROJECT_DIR/hatespeech-pt.sif)
  DOCKER_IMAGE       Nome/tag da imagem Docker (padrão: hatespeech-pt:latest)
  USE_GPU            true | false (padrão: true)
  RUN_DVC_PULL       true | false (padrão: false)
  WANDB_MODE         online | offline | disabled
EOF
}

run_in_container() {
    case "$CONTAINER_RUNTIME" in
        apptainer|singularity)
            if [[ ! -f "$SIF_IMAGE" ]]; then
                echo "Erro: imagem SIF não encontrada em '$SIF_IMAGE'." >&2
                echo "Gere ou baixe a imagem antes de executar, por exemplo:" >&2
                echo "  apptainer build $SIF_IMAGE docker-archive://hatespeech-pt.tar" >&2
                echo "  # ou: apptainer pull $SIF_IMAGE docker://<seu-registry>/hatespeech-pt:latest" >&2
                exit 1
            fi

            export APPTAINERENV_HF_HOME="/app/.cache/huggingface"
            export APPTAINERENV_TORCH_HOME="/app/.cache/torch"
            export APPTAINERENV_MPLCONFIGDIR="/app/.cache/matplotlib"
            export APPTAINERENV_WANDB_DIR="/app/wandb"
            export APPTAINERENV_WANDB_CACHE_DIR="/app/.cache/wandb"
            export APPTAINERENV_WANDB_CONFIG_DIR="/app/.cache/wandb"

            export SINGULARITYENV_HF_HOME="/app/.cache/huggingface"
            export SINGULARITYENV_TORCH_HOME="/app/.cache/torch"
            export SINGULARITYENV_MPLCONFIGDIR="/app/.cache/matplotlib"
            export SINGULARITYENV_WANDB_DIR="/app/wandb"
            export SINGULARITYENV_WANDB_CACHE_DIR="/app/.cache/wandb"
            export SINGULARITYENV_WANDB_CONFIG_DIR="/app/.cache/wandb"

            local gpu_args=()
            if [[ "$USE_GPU" == "true" ]]; then
                gpu_args+=(--nv)
            fi

            "$CONTAINER_RUNTIME" exec \
                "${gpu_args[@]}" \
                --bind "$PROJECT_DIR:/app" \
                --pwd /app \
                "$SIF_IMAGE" \
                "$@"
            ;;
        docker)
            local docker_args=(
                --rm
                --ipc=host
                --user "$(id -u):$(id -g)"
                -v "$PROJECT_DIR:/app"
                -w /app
                -e "HF_HOME=/app/.cache/huggingface"
                -e "TORCH_HOME=/app/.cache/torch"
                -e "MPLCONFIGDIR=/app/.cache/matplotlib"
                -e "WANDB_DIR=/app/wandb"
                -e "WANDB_CACHE_DIR=/app/.cache/wandb"
                -e "WANDB_CONFIG_DIR=/app/.cache/wandb"
            )

            if [[ "$USE_GPU" == "true" ]]; then
                docker_args+=(--gpus all)
            fi

            if [[ -f "$PROJECT_DIR/.env" ]]; then
                docker_args+=(--env-file "$PROJECT_DIR/.env")
            fi

            if [[ -n "${WANDB_MODE:-}" ]]; then
                docker_args+=(-e "WANDB_MODE=$WANDB_MODE")
            fi

            docker run "${docker_args[@]}" "$DOCKER_IMAGE" "$@"
            ;;
        *)
            echo "Erro: CONTAINER_RUNTIME inválido '$CONTAINER_RUNTIME' (use auto, apptainer, singularity ou docker)." >&2
            exit 1
            ;;
    esac
}

run_validate() {
    echo ">>> Executando pipeline de validação..."
    run_in_container python validation_pipeline.py \
        --model_name "$MODEL_NAME" \
        --train_path "$TRAIN_PATH" \
        --val_size "$VAL_SIZE" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --weight_decay "$WEIGHT_DECAY" \
        --max_length "$MAX_LENGTH" \
        --max_pos_weight "$MAX_POS_WEIGHT" \
        --num_last_layers "$NUM_LAST_LAYERS" \
        --pooling "$POOLING" \
        --hidden_dim "$HIDDEN_DIM" \
        --dropout "$DROPOUT" \
        --num_dropout_samples "$NUM_DROPOUT_SAMPLES" \
        --output_dir "$VAL_OUTPUT_DIR" \
        --seed "$SEED"
}

run_train() {
    echo ">>> Executando pipeline de treinamento..."
    local extra_args=()
    if [[ -n "$THRESHOLDS_FROM" && "$THRESHOLDS_FROM" != "none" ]]; then
        extra_args+=(--thresholds_from "$THRESHOLDS_FROM")
    elif [[ -z "$THRESHOLDS_FROM" && -f "$PROJECT_DIR/$VAL_OUTPUT_DIR/config.json" ]]; then
        extra_args+=(--thresholds_from "$VAL_OUTPUT_DIR/config.json")
    fi

    run_in_container python train_pipeline.py \
        --model_name "$MODEL_NAME" \
        --train_path "$TRAIN_PATH" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --weight_decay "$WEIGHT_DECAY" \
        --max_length "$MAX_LENGTH" \
        --max_pos_weight "$MAX_POS_WEIGHT" \
        --num_last_layers "$NUM_LAST_LAYERS" \
        --pooling "$POOLING" \
        --hidden_dim "$HIDDEN_DIM" \
        --dropout "$DROPOUT" \
        --num_dropout_samples "$NUM_DROPOUT_SAMPLES" \
        --output_dir "$FINAL_OUTPUT_DIR" \
        --seed "$SEED" \
        ${extra_args[@]+"${extra_args[@]}"}
}

run_evaluate() {
    echo ">>> Executando pipeline de avaliação..."
    run_in_container python evaluate_pipeline.py \
        --test_path "$TEST_PATH" \
        --model_dir "$EVAL_MODEL_DIR"
}

echo "=== HateSpeachClassifier-pt | Runtime: $CONTAINER_RUNTIME | Pipeline: $PIPELINE ==="

if [[ "$RUN_DVC_PULL" == "true" ]]; then
    echo ">>> Sincronizando dados com DVC..."
    run_in_container dvc pull
fi

case "$PIPELINE" in
    validate)
        run_validate
        ;;
    train)
        run_train
        ;;
    evaluate)
        run_evaluate
        ;;
    all)
        run_validate
        run_train
        run_evaluate
        ;;
    dvc-pull)
        run_in_container dvc pull
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "Erro: pipeline desconhecido '$PIPELINE'." >&2
        usage
        exit 1
        ;;
esac
