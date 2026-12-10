#!/usr/bin/env bash
#SBATCH --job-name=hatespeech-sweep
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
## Descomente e ajuste conforme as filas do seu cluster HPC:
##SBATCH --partition=gpu
##SBATCH --account=seu_projeto
## Para rodar agentes em paralelo (ex.: 2 GPUs simultâneas), descomente:
##SBATCH --array=1-2

set -euo pipefail

# Sempre execute sbatch hpc/run_sweep_hpc.sh a partir da raiz do projeto
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"

if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

ARG="${1:-}"
CONDA_ENV="${CONDA_ENV:-}"
VENV_PATH="${VENV_PATH:-}"
RUN_DVC_PULL="${RUN_DVC_PULL:-false}"
SWEEP_CONFIG="${SWEEP_CONFIG:-hpc/sweep.yaml}"
SWEEP_COUNT="${SWEEP_COUNT:-20}"
WANDB_PROJECT="${WANDB_PROJECT:-HateSpeachClassifier-pt}"
SWEEP_ID="${SWEEP_ID:-}"

usage() {
    cat <<EOF
Uso (execute sempre a partir da raiz do projeto):
  1) Criar o Sweep uma única vez:
     hpc/run_sweep_hpc.sh init

  2) Executar agente(s) de Sweep via Slurm ou shell:
     SWEEP_ID=entidade/HateSpeachClassifier-pt/xxxxxxxx sbatch hpc/run_sweep_hpc.sh
     hpc/run_sweep_hpc.sh entidade/HateSpeachClassifier-pt/xxxxxxxx

Variáveis de ambiente opcionais:
  SWEEP_ID           ID completo do Sweep (entidade/projeto/id)
  SWEEP_COUNT        Número de runs por agente (padrão: 20; 0 = ilimitado)
  SWEEP_CONFIG       Arquivo YAML do Sweep (padrão: hpc/sweep.yaml)
  WANDB_PROJECT      Projeto no W&B (padrão: HateSpeachClassifier-pt)
  CONDA_ENV          Nome do ambiente Conda a ativar (opcional)
  VENV_PATH          Caminho do virtualenv a ativar (opcional)
  RUN_DVC_PULL       true | false (padrão: false)
EOF
}

case "$ARG" in
    -h|--help|help)
        usage
        exit 0
        ;;
esac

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

if [[ -n "$CONDA_ENV" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
elif [[ -n "$VENV_PATH" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_PATH/bin/activate"
fi

if [[ "$ARG" == "init" ]]; then
    if [[ "${WANDB_MODE:-}" == "offline" ]]; then
        echo "Erro: W&B Sweep requer conexão online (WANDB_MODE=offline não é compatível)." >&2
        exit 1
    fi
    if [[ "$RUN_DVC_PULL" == "true" ]]; then
        dvc pull
    fi
    echo ">>> Criando W&B Sweep a partir de '$SWEEP_CONFIG'..."
    wandb sweep --project "$WANDB_PROJECT" "$SWEEP_CONFIG"
    exit 0
fi

TARGET_SWEEP_ID="${ARG:-$SWEEP_ID}"
if [[ -z "$TARGET_SWEEP_ID" ]]; then
    echo "Erro: informe o SWEEP_ID via argumento ou variável de ambiente SWEEP_ID." >&2
    usage
    exit 1
fi

if [[ "${WANDB_MODE:-}" == "offline" ]]; then
    echo "Erro: W&B Sweep requer conexão com a API do W&B nos nós (WANDB_MODE=offline não é suportado)." >&2
    exit 1
fi

echo "=== HateSpeachClassifier-pt W&B Sweep | Sweep: $TARGET_SWEEP_ID | Count: $SWEEP_COUNT ==="

if [[ "$RUN_DVC_PULL" == "true" ]]; then
    echo ">>> Sincronizando dados com DVC..."
    dvc pull
fi

if [[ "$SWEEP_COUNT" -gt 0 ]]; then
    wandb agent --count "$SWEEP_COUNT" "$TARGET_SWEEP_ID"
else
    wandb agent "$TARGET_SWEEP_ID"
fi