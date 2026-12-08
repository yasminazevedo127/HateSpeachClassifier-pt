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

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

ARG="${1:-}"
CONTAINER_RUNTIME="${CONTAINER_RUNTIME:-auto}"
SIF_IMAGE="${SIF_IMAGE:-$PROJECT_DIR/hatespeech-pt.sif}"
DOCKER_IMAGE="${DOCKER_IMAGE:-hatespeech-pt:latest}"
USE_GPU="${USE_GPU:-true}"
RUN_DVC_PULL="${RUN_DVC_PULL:-false}"
SWEEP_CONFIG="${SWEEP_CONFIG:-sweep.yaml}"
SWEEP_COUNT="${SWEEP_COUNT:-20}"
WANDB_PROJECT="${WANDB_PROJECT:-HateSpeachClassifier-pt}"
SWEEP_ID="${SWEEP_ID:-}"

mkdir -p \
    "$PROJECT_DIR/.cache/huggingface" \
    "$PROJECT_DIR/.cache/torch" \
    "$PROJECT_DIR/.cache/matplotlib" \
    "$PROJECT_DIR/.cache/wandb" \
    "$PROJECT_DIR/wandb"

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
Uso:
  1) Criar o Sweep uma única vez:
     $0 init

  2) Executar agente(s) de Sweep via Slurm ou shell:
     SWEEP_ID=entidade/HateSpeachClassifier-pt/xxxxxxxx sbatch $0
     $0 entidade/HateSpeachClassifier-pt/xxxxxxxx

Variáveis de ambiente opcionais:
  SWEEP_ID           ID completo do Sweep (entidade/projeto/id)
  SWEEP_COUNT        Número de runs por agente (padrão: 20; 0 = ilimitado)
  SWEEP_CONFIG       Arquivo YAML do Sweep (padrão: sweep.yaml)
  WANDB_PROJECT      Projeto no W&B (padrão: HateSpeachClassifier-pt)
  CONTAINER_RUNTIME  auto | apptainer | singularity | docker (padrão: auto)
  SIF_IMAGE          Caminho da imagem .sif (padrão: \$PROJECT_DIR/hatespeech-pt.sif)
  DOCKER_IMAGE       Nome/tag da imagem Docker (padrão: hatespeech-pt:latest)
  USE_GPU            true | false (padrão: true)
  RUN_DVC_PULL       true | false (padrão: false)
EOF
}

run_in_container() {
    case "$CONTAINER_RUNTIME" in
        apptainer|singularity)
            if [[ ! -f "$SIF_IMAGE" ]]; then
                echo "Erro: imagem SIF não encontrada em '$SIF_IMAGE'." >&2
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

            if [[ -n "${WANDB_API_KEY:-}" ]]; then
                docker_args+=(-e "WANDB_API_KEY=$WANDB_API_KEY")
            fi

            if [[ -n "${HF_TOKEN:-}" ]]; then
                docker_args+=(-e "HF_TOKEN=$HF_TOKEN")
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

case "$ARG" in
    -h|--help|help)
        usage
        exit 0
        ;;
    init)
        if [[ "${WANDB_MODE:-}" == "offline" ]]; then
            echo "Erro: W&B Sweep requer conexão online (WANDB_MODE=offline não é compatível)." >&2
            exit 1
        fi
        if [[ "$RUN_DVC_PULL" == "true" ]]; then
            run_in_container dvc pull
        fi
        echo ">>> Criando W&B Sweep a partir de '$SWEEP_CONFIG'..."
        run_in_container wandb sweep --project "$WANDB_PROJECT" "$SWEEP_CONFIG"
        exit 0
        ;;
esac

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

echo "=== HateSpeachClassifier-pt W&B Sweep | Runtime: $CONTAINER_RUNTIME | Sweep: $TARGET_SWEEP_ID | Count: $SWEEP_COUNT ==="

if [[ "$RUN_DVC_PULL" == "true" ]]; then
    echo ">>> Sincronizando dados com DVC..."
    run_in_container dvc pull
fi

if [[ "$SWEEP_COUNT" -gt 0 ]]; then
    run_in_container wandb agent --count "$SWEEP_COUNT" "$TARGET_SWEEP_ID"
else
    run_in_container wandb agent "$TARGET_SWEEP_ID"
fi
