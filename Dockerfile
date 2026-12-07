FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/tmp/cache/huggingface \
    TORCH_HOME=/tmp/cache/torch \
    MPLCONFIGDIR=/tmp/cache/matplotlib \
    WANDB_DIR=/tmp/wandb \
    WANDB_CACHE_DIR=/tmp/cache/wandb \
    WANDB_CONFIG_DIR=/tmp/config/wandb

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN grep -vE '^\s*torch([<>=!~].*)?$' requirements.txt > /tmp/requirements_no_torch.txt \
    && pip install --no-cache-dir -r /tmp/requirements_no_torch.txt \
    && rm -f /tmp/requirements_no_torch.txt

COPY . .
RUN chmod -R a+rX /app

CMD ["python", "train_pipeline.py", "--help"]
