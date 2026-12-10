# Classificador de Hate Speech em Português (Twitter-XLM-RoBERTa & BerTimbau Multilabel)

Este repositório contém o pipeline completo para treinamento, validação, busca de hiperparâmetros (W&B Sweep) e avaliação de classificadores multirrótulo de discurso de ódio em português, utilizando *Transfer Learning* com fine-tuning parcial, soma ponderada das últimas camadas, cabeça MLP com Multi-Sample Dropout e calibração de limiares por classe.

O modelo final padrão é baseado no **`cardiffnlp/twitter-xlm-roberta-base`** (pré-treinado em ~198 milhões de tweets), suportando também o **`neuralmind/bert-base-portuguese-cased` (BerTimbau Base)** via `--model_name` para comparação direta.

## Estrutura do Projeto

*   `src/models.py`: Definição da arquitetura PyTorch `TransformerTransferLearning` (com alias `BerTimbauTransferLearning` para retrocompatibilidade).
*   `src/utils.py`: Funções utilitárias (carregamento de dados, divisão estratificada, cálculo de pesos de perda, ajuste de limiares e métricas nas classes ativas).
*   `validation_pipeline.py`: Validação estratificada com Early Stopping, calibração fina de limiares por classe e envio de métricas/tabelas/gráficos ao W&B.
*   `train_pipeline.py`: Treinamento final utilizando 100% da base de treino consolidada e importação dos limiares calibrados (`--thresholds_from`).
*   `evaluate_pipeline.py`: Avaliação exclusiva no conjunto de testes inédito (`data/test.csv`) usando os limiares calibrados.
*   `explainability_shap.py`: Explicabilidade das previsões por token com SHAP para um rótulo multilabel por execução.
*   `sweep.yaml` / `run_sweep_hpc.sh`: Configuração e execução de busca Bayesiana de hiperparâmetros no W&B Sweep via Slurm.
*   `run_hpc.sh`: Script Slurm/Shell para execução completa (`validate`, `train`, `evaluate`, `all`).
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
Divide a base de treino de forma estratificada (80/20), aplica Early Stopping (`patience=3`) e calibra os limiares de decisão para as classes ativas (por padrão já usa o `cardiffnlp/twitter-xlm-roberta-base` e os hiperparâmetros campeões):
```bash
python validation_pipeline.py --train_path data/train.csv --output_dir validation_model

# Para reproduzir o baseline comparativo com BerTimbau Base:
python validation_pipeline.py --model_name neuralmind/bert-base-portuguese-cased --output_dir validation_bertimbau
```

### 2. Pipeline de Treinamento Final
Treina o modelo em 100% da base de treino unificada importando os limiares calibrados na validação:
```bash
python train_pipeline.py --train_path data/train.csv --thresholds_from validation_model/config.json --output_dir final_model
```

### 3. Pipeline de Avaliação
Avalia o modelo final treinado usando a base de teste inédita (`data/test.csv`) e envia as métricas e gráficos por classe ao W&B:
```bash
python evaluate_pipeline.py --test_path data/test.csv --model_dir final_model
```

### 4. Explicabilidade com SHAP
O script carrega por padrão o modelo RoBERTa de `models/final_xlmr` (`config.json`, `head.pt` e tokenizer) e valida que o backbone é `cardiffnlp/twitter-xlm-roberta-base`. Como o backbone pré-treinado não é incluído em `head.pt`, ele também precisa estar disponível no cache do Hugging Face ou acessível para download. Informe textos diretamente ou um arquivo CSV/TSV/Parquet com a coluna `text`; não há um conjunto de teste padrão.

```bash
# Explicar uma amostra de textos de validação, para a classe "hate"
python explainability_shap.py --input_path caminho/validacao.csv --label hate --sample_size 5

# Ou explicar textos específicos
python explainability_shap.py --text "texto a analisar" --label hate
```

O resultado padrão é `shap_explanations/shap_values.csv`, com uma linha por token e seu valor SHAP. Valores positivos aumentam a probabilidade prevista para o rótulo escolhido; valores negativos a reduzem. A execução pode ser custosa, especialmente em textos longos; `--max_evals` controla o orçamento mínimo de avaliações por texto.

---

## Comparativo de Modelos no Conjunto de Teste (`data/test.csv`)

Resultados obtidos sob o mesmo protocolo experimental (mesma cabeça customizada, `unfreeze_layers=4`, `hidden_dim=512`, `pooling=mean`, `dropout=0.4`, `max_pos_weight=3.0` e limiares calibrados na validação):

| Métrica | BerTimbau Base | Twitter-XLM-RoBERTa Base (Modelo Final) |
| :--- | :---: | :---: |
| **F1-Macro** | 0,5615 | **0,5784** |
| **F1-Micro** | 0,6253 | **0,6526** |
| **F1-Weighted** | 0,6278 | **0,6528** |
| **AP Macro (PR-AUC)** | 0,5583 | **0,5863** |
| **ROC-AUC Macro** | 0,9222 | **0,9386** |
| **Precision Macro** | 0,5476 | **0,5936** |
| **Recall Macro** | **0,5889** | 0,5768 |
| **Subset Accuracy** | 73,48% | **75,99%** |
| **Hamming Accuracy** | 94,74% | **95,44%** |

---

## 📊 Monitoramento (Weights & Biases)
Todos os experimentos são monitorados de forma integrada no **W&B**. Certifique-se de que sua chave esteja ativa no arquivo `.env` para o correto envio dos logs durante as execuções em HPC.

---

## Execução em Supercomputador (HPC / Slurm)

Os scripts `run_hpc.sh` e `run_sweep_hpc.sh` já possuem cabeçalhos `#SBATCH` para **Slurm**, carregam automaticamente o `.env` e configuram caches locais em `.cache/` e `wandb/`.

### 1. Executar pipelines via Slurm ou Shell (`.sh`)
Ajuste os parâmetros `#SBATCH` no topo de `run_hpc.sh` (`--partition`, `--account`, `--gres`, etc.) e, se precisar ativar um ambiente virtual no job, informe `CONDA_ENV` ou `VENV_PATH`:

```bash
# Submeter via Slurm (padrão: executa validate -> train -> evaluate)
sbatch run_hpc.sh

# Submeter apenas um estágio específico ativando um ambiente Conda
CONDA_ENV=hatespeech-pt PIPELINE=train sbatch run_hpc.sh

# Ou executar diretamente via shell
./run_hpc.sh validate
./run_hpc.sh train
./run_hpc.sh evaluate
./run_hpc.sh all
```

### 2. Nós de computação sem acesso à internet
Em clusters onde os nós de GPU não têm acesso externo, execute `dvc pull` e faça o pré-cache do modelo HuggingFace no nó de login antes de submeter o job, e ative o modo offline do W&B:
```bash
RUN_DVC_PULL=true ./run_hpc.sh dvc-pull
WANDB_MODE=offline sbatch run_hpc.sh
```

### 3. Busca de Hiperparâmetros (W&B Sweep no HPC)
Se os nós de computação possuírem acesso à internet para se comunicar com o W&B, você pode otimizar `lr`, `batch_size`, `epochs`, `max_pos_weight`, `num_last_layers`, `pooling`, `hidden_dim` e `dropout` usando `sweep.yaml` e `run_sweep_hpc.sh`:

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
