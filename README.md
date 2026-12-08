# Classificador de Hate Speech em Português (BerTimbau Multilabel)

Este repositório contém o pipeline completo para o treinamento, validação e avaliação de um modelo baseado no **BerTimbau (BERT base)** adaptado para a tarefa de classificação multirrótulo de discursos de ódio em português, utilizando a técnica de *Transfer Learning* (extração de features com as últimas camadas ponderadas e cabeça de classificação customizada).

## Estrutura do Projeto

*   `src/models.py`: Definição da arquitetura PyTorch `BerTimbauTransferLearning`.
*   `src/utils.py`: Funções utilitárias (carregamento de dados, divisão estratificada, cálculo de pesos de perda e métricas).
*   `train_pipeline.py`: Script CLI para treinamento completo utilizando o dataset consolidado.
*   `validation_pipeline.py`: Script CLI para treino com validação cruzada e calibração fina de limiares por classe.
*   `evaluate_pipeline.py`: Script CLI para avaliação exclusiva no conjunto de testes usando os limiares gerados.
*   `.env.example`: Modelo das variáveis de ambiente necessárias para o projeto.

---

## Configuração e Instalação

### 1. Clonar e Instalar as Dependências
Recomenda-se criar um ambiente virtual (`venv` ou `conda`):
```bash
pip install -r requirements.txt
```
*(Caso não possua o requirements, instale: `torch transformers datasets accelerate wandb scikit-learn iterative-stratification dvc dvc-azure`)*

### 2. Configurar Variáveis de Ambiente
Copie o arquivo `.env.example` para `.env` e preencha com suas credenciais:
```bash
cp .env.example .env
```
Abra o arquivo `.env` e insira seu token do GitHub, chave de API do Weights & Biases (`WANDB_API_KEY`) e a connection string do Azure Blob Storage caso precise baixar os dados via DVC.

### 3. Sincronizar os Dados via DVC
Se os arquivos de dados em `data/` não estiverem presentes, puxe-os do storage remoto utilizando o DVC:
```bash
dvc pull
```

---

## Como Executar os Pipelines (CLI)

### 1. Pipeline de Validação e Ajuste de Limiares
Este script divide a base de treino de forma estratificada e calibra os limiares de decisão individuais para cada uma das 13 classes na validação:
```bash
python validation_pipeline.py --train_path data/train.csv --val_size 0.20 --epochs 10 --batch_size 32 --lr 2e-5 --output_dir validation_model
```

### 2. Pipeline de Treinamento Final
Treina o modelo na base de treino unificada, utilizando hiperparâmetros específicos:
```bash
python train_pipeline.py --train_path data/train.csv --epochs 10 --batch_size 32 --lr 2e-5 --output_dir final_model
```

### 3. Pipeline de Avaliação
Avalia o modelo final treinado usando a base de teste inédita e os limiares calibrados na validação:
```bash
python evaluate_pipeline.py --test_path data/test.csv --model_dir final_model
```

---

## 📊 Monitoramento (Weights & Biases)
Todos os experimentos são monitorados de forma integrada no **W&B**. Certifique-se de que sua chave esteja ativa no arquivo `.env` para o correto envio dos logs durante as execuções em HPC.

---

## Execução em Container (Docker / Supercomputador HPC)

O projeto inclui `Dockerfile`, `.dockerignore` e o script `run_hpc.sh` com suporte automático a **Apptainer / Singularity** (padrão em supercomputadores) e **Docker**, além de cabeçalhos `#SBATCH` para **Slurm**.

### 1. Construir a imagem Docker
Em máquinas `x86_64` (ou diretamente no servidor de build):
```bash
docker build -t hatespeech-pt:latest .
```
> **Dica para Mac Apple Silicon (ARM64):** se você construir a imagem localmente para rodar em um supercomputador `x86_64`, especifique a plataforma alvo:
> ```bash
> docker build --platform linux/amd64 -t hatespeech-pt:latest .
> ```

### 2. Converter para `.sif` (Apptainer / Singularity no HPC)
Se o cluster possuir acesso a um registry Docker:
```bash
apptainer pull hatespeech-pt.sif docker://<seu-registry>/hatespeech-pt:latest
```
Ou, transferindo a imagem via arquivo `.tar` (sem precisar de registry):
```bash
# Na máquina local:
docker save -o hatespeech-pt.tar hatespeech-pt:latest

# No supercomputador:
apptainer build hatespeech-pt.sif docker-archive://hatespeech-pt.tar
```

### 3. Executar via Slurm ou Shell (`.sh`)
Ajuste os parâmetros `#SBATCH` no topo de `run_hpc.sh` (`--partition`, `--account`, `--gres`, etc.) se necessário e execute:

```bash
# Submeter via Slurm (padrão: executa validate -> train -> evaluate)
sbatch run_hpc.sh

# Submeter apenas um estágio específico
PIPELINE=train sbatch run_hpc.sh

# Ou executar diretamente via shell
./run_hpc.sh validate
./run_hpc.sh train
./run_hpc.sh evaluate
./run_hpc.sh all
```

### 4. Nós de computação sem acesso à internet
Em clusters onde os nós de GPU não têm acesso externo, execute `dvc pull` e faça o pré-cache do modelo HuggingFace no nó de login antes de submeter o job, e ative o modo offline do W&B:
```bash
RUN_DVC_PULL=true ./run_hpc.sh dvc-pull
WANDB_MODE=offline sbatch run_hpc.sh
```

### 5. Busca de Hiperparâmetros (W&B Sweep no HPC)
Se os nós de computação possuírem acesso à internet para se comunicar com o W&B, você pode otimizar `lr`, `batch_size`, `epochs`, `weight_decay`, `num_last_layers`, `pooling`, `hidden_dim`, `dropout`, `num_dropout_samples` e `max_pos_weight` usando `sweep.yaml` e `run_sweep_hpc.sh`:

```bash
# 1. Criar o Sweep uma única vez (no nó de login) e copiar o SWEEP_ID gerado:
./run_sweep_hpc.sh init

# 2. Submeter via Slurm (20 execuções no agente):
SWEEP_ID=entidade/HateSpeachClassifier-pt/xxxxxxxx SWEEP_COUNT=20 sbatch run_sweep_hpc.sh

# Opcional: rodar 2 agentes em paralelo (2 GPUs simultâneas via Slurm Array)
SWEEP_ID=entidade/HateSpeachClassifier-pt/xxxxxxxx SWEEP_COUNT=10 sbatch --array=1-2 run_sweep_hpc.sh

# Ou rodar diretamente no shell:
./run_sweep_hpc.sh entidade/HateSpeachClassifier-pt/xxxxxxxx
```
