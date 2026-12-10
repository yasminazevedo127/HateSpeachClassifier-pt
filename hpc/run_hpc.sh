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

# Sempre execute sbatch hpc/run_hpc.sh a partir da raiz do projeto
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"

# Carrega variáveis de ambiente do .env, se existir
if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

# Parâmetros configuráveis via argumento ou variáveis de ambiente
PIPELINE="${1:-${PIPELINE:-all}}"
CONDA_ENV="${CONDA_ENV:-}"
VENV_PATH="${VENV_PATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_DVC_PULL="${RUN_DVC_PULL:-false}"

MODEL_NAME="${MODEL_NAME:-cardiffnlp/twitter-xlm-roberta-base}"
TRAIN_PATH="${TRAIN_PATH:-data/train.csv}"
TEST_PATH="${TEST_PATH:-data/test.csv}"
VAL_SIZE="${VAL_SIZE:-0.20}"
EPOCHS="${EPOCHS:-}"
VAL_EPOCHS="${VAL_EPOCHS:-${EPOCHS:-20}}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-3}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-0.000058376}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_LENGTH="${MAX_LENGTH:-128}"
MAX_POS_WEIGHT="${MAX_POS_WEIGHT:-3.0}"
NUM_LAST_LAYERS="${NUM_LAST_LAYERS:-4}"
POOLING="${POOLING:-mean}"
HIDDEN_DIM="${HIDDEN_DIM:-512}"
DROPOUT="${DROPOUT:-0.4}"
NUM_DROPOUT_SAMPLES="${NUM_DROPOUT_SAMPLES:-4}"
UNFREEZE_LAYERS="${UNFREEZE_LAYERS:-4}"
BACKBONE_LR="${BACKBONE_LR:-0.00004525080494898375}"
SEED="${SEED:-42}"
VAL_OUTPUT_DIR="${VAL_OUTPUT_DIR:-validation_model}"
FINAL_OUTPUT_DIR="${FINAL_OUTPUT_DIR:-models/final_model}"
EVAL_MODEL_DIR="${EVAL_MODEL_DIR:-$FINAL_OUTPUT_DIR}"
THRESHOLDS_FROM="${THRESHOLDS_FROM:-}"

usage() {
    cat <<EOF
Uso: hpc/run_hpc.sh [validate|train|evaluate|all|dvc-pull]
  Ou via Slurm (da raiz do projeto): sbatch hpc/run_hpc.sh [validate|train|evaluate|all|dvc-pull]

Variáveis de ambiente opcionais:
  PIPELINE           Estágio a executar (padrão: all)
  CONDA_ENV          Nome do ambiente Conda a ativar (opcional)
  VENV_PATH          Caminho do virtualenv a ativar (opcional)
  PYTHON_BIN         Binário Python (padrão: python)
  RUN_DVC_PULL       true | false (padrão: false)
  THRESHOLDS_FROM    Caminho para config.json com limiares (use "none" para desativar)
  WANDB_MODE         online | offline | disabled
EOF
}

case "$PIPELINE" in
    -h|--help|help)
        usage
        exit 0
        ;;
esac

# Diretórios de cache persistentes e graváveis no projeto
mkdir -p \
    "$PROJECT_DIR/.cache/huggingface" \
    "$PROJECT_DIR/.cache/torch" \
    "$PROJECT_DIR/.cache/matplotlib" \
    "$PROJECT_DIR/.cache/wandb" \
    "$PROJECT_DIR/wandb"

export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export TORCH_HOME="$PROJECT_DIR/.cache/torch"
export MPLCONFIGDIR="$PROJECT_DIR/.cache/matplotlib"
export WANDB_DIR="$PROJECT_DIR/wandb"
export WANDB_CACHE_DIR="$PROJECT_DIR/.cache/wandb"
export WANDB_CONFIG_DIR="$PROJECT_DIR/.cache/wandb"
export TOKENIZERS_PARALLELISM="false"

# Ativa ambiente virtual, se configurado
if [[ -n "$CONDA_ENV" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
elif [[ -n "$VENV_PATH" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_PATH/bin/activate"
fi

run_validate() {
    echo ">>> Executando pipeline de validação (max_epochs=$VAL_EPOCHS, patience=$EARLY_STOPPING_PATIENCE)..."
    "$PYTHON_BIN" -m src.pipelines.validation_pipeline \
        --model_name "$MODEL_NAME" \
        --train_path "$TRAIN_PATH" \
        --val_size "$VAL_SIZE" \
        --epochs "$VAL_EPOCHS" \
        --early_stopping_patience "$EARLY_STOPPING_PATIENCE" \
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
        --unfreeze_layers "$UNFREEZE_LAYERS" \
        --backbone_lr "$BACKBONE_LR" \
        --output_dir "$VAL_OUTPUT_DIR" \
        --seed "$SEED"
}

run_train() {
    local train_epochs="${EPOCHS:-}"
    if [[ -z "$train_epochs" && -f "$PROJECT_DIR/$VAL_OUTPUT_DIR/config.json" ]]; then
        train_epochs=$("$PYTHON_BIN" -c "import json, sys; d = json.load(open(sys.argv[1])); print(d.get('best_epoch', ''))" "$PROJECT_DIR/$VAL_OUTPUT_DIR/config.json" 2>/dev/null || true)
    fi
    train_epochs="${train_epochs:-4}"
    echo ">>> Executando pipeline de treinamento (epochs=$train_epochs)..."
    local extra_args=()
    if [[ -n "$THRESHOLDS_FROM" && "$THRESHOLDS_FROM" != "none" ]]; then
        extra_args+=(--thresholds_from "$THRESHOLDS_FROM")
    elif [[ -z "$THRESHOLDS_FROM" && -f "$PROJECT_DIR/$VAL_OUTPUT_DIR/config.json" ]]; then
        extra_args+=(--thresholds_from "$VAL_OUTPUT_DIR/config.json")
    fi

    "$PYTHON_BIN" -m src.pipelines.train_pipeline \
        --model_name "$MODEL_NAME" \
        --train_path "$TRAIN_PATH" \
        --epochs "$train_epochs" \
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
        --unfreeze_layers "$UNFREEZE_LAYERS" \
        --backbone_lr "$BACKBONE_LR" \
        --output_dir "$FINAL_OUTPUT_DIR" \
        --seed "$SEED" \
        ${extra_args[@]+"${extra_args[@]}"}
}

run_evaluate() {
    echo ">>> Executando pipeline de avaliação..."
    "$PYTHON_BIN" -m src.pipelines.evaluate_pipeline \
        --test_path "$TEST_PATH" \
        --model_dir "$EVAL_MODEL_DIR"
}

echo "=== HateSpeachClassifier-pt | Pipeline: $PIPELINE | Python: $(command -v "$PYTHON_BIN" || echo "$PYTHON_BIN") ==="

if [[ "$RUN_DVC_PULL" == "true" ]]; then
    echo ">>> Sincronizando dados com DVC..."
    dvc pull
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
        dvc pull
        ;;
    *)
        echo "Erro: pipeline desconhecido '$PIPELINE'." >&2
        usage
        exit 1
        ;;
esac