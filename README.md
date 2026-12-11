# Classificador de Hate Speech em Português (Twitter-XLM-RoBERTa & BerTimbau Multilabel)

Este repositório contém o pipeline completo para treinamento, validação, busca de hiperparâmetros (W&B Sweep), avaliação e explicabilidade (SHAP) de classificadores multirrótulo de discurso de ódio em português, utilizando *Transfer Learning* com fine-tuning parcial, soma ponderada das últimas camadas, cabeça MLP com Multi-Sample Dropout e calibração de limiares por classe.

O modelo final padrão é baseado no **`cardiffnlp/twitter-xlm-roberta-base`** (pré-treinado em ~198 milhões de tweets), suportando também o **`neuralmind/bert-base-portuguese-cased` (BerTimbau Base)** via `--model_name` para comparação direta.

## Estrutura do Projeto

```text
HateSpeachClassifier-pt/
├── data/
│   ├── dummy_vote.csv.dvc
│   ├── README.md
│   ├── synthetic_dataset.csv.dvc
│   ├── test.csv.dvc
│   ├── train.csv.dvc
│   └── train_augmented.csv.dvc
├── docs/
│   ├── TRAINING.md
│   └── images/
├── hpc/
│   ├── run_hpc.sh
│   ├── run_sweep_hpc.sh
│   └── sweep.yaml
├── models/
│   ├── final_model.dvc
│   └── final_xlmr.dvc
├── shap_explanations/
│   ├── shap_lgbtphobia.csv
│   ├── shap_racism.csv
│   ├── shap_values.csv
│   ├── train_hate_samples.csv
│   ├── train_lgbtphobia_samples.csv
│   └── train_racism_samples.csv
├── src/
│   ├── __init__.py
│   ├── data_preprocessor.py
│   ├── models.py
│   ├── utils.py
│   └── pipelines/
│       ├── evaluate_pipeline.py
│       ├── explainability_shap.py
│       ├── prepare_data_pipeline.py
│       ├── train_pipeline.py
│       └── validation_pipeline.py
├── .env.example
├── README.md
└── requirements.txt
```

### Descrição dos Módulos e Pastas

*   `src/models.py`: Definição da arquitetura PyTorch `TransformerTransferLearning` (com alias `BerTimbauTransferLearning` para retrocompatibilidade).
*   `src/utils.py`: Funções utilitárias (carregamento de dados, divisão estratificada, cálculo de pesos de perda, ajuste de limiares e métricas nas classes ativas).
*   `src/data_preprocessor.py`: Utilitários de limpeza de texto e ingestão de dados.
*   `src/pipelines/prepare_data_pipeline.py`: Preparação local dos datasets brutos (higienização de texto, integração de dados sintéticos e agrupamento de classes raras em `other`).
*   `src/pipelines/validation_pipeline.py`: Validação estratificada com Early Stopping, calibração fina de limiares por classe e envio de métricas/tabelas/gráficos ao W&B.
*   `src/pipelines/train_pipeline.py`: Treinamento final utilizando 100% da base de treino consolidada e importação dos limiares calibrados (`--thresholds_from`).
*   `src/pipelines/evaluate_pipeline.py`: Avaliação exclusiva no conjunto de testes inédito (`data/test.csv`) usando os limiares calibrados.
*   `src/pipelines/explainability_shap.py`: Explicabilidade das previsões por token com SHAP para um rótulo multilabel por execução.
*   `shap_explanations/`: Amostras de entrada (`train_*_samples.csv`) e atribuições SHAP geradas por token para classes analisadas (`hate`, `lgbtphobia`, `racism`).
*   `hpc/sweep.yaml` / `hpc/run_sweep_hpc.sh`: Configuração e execução de busca Bayesiana de hiperparâmetros no W&B Sweep via Slurm.
*   `hpc/run_hpc.sh`: Script Slurm/Shell para execução completa (`validate`, `train`, `evaluate`, `all`).
*   `models/*.dvc`: Ponteiros DVC dos modelos finais treinados (`models/final_model` e `models/final_xlmr`).
*   `data/*.dvc`: Ponteiros DVC dos conjuntos de dados (`train.csv`, `test.csv`, `train_augmented.csv`, `synthetic_dataset.csv`, `dummy_vote.csv`).
*   `data/README.md`: Documentação do pré-processamento, agrupamento de classes raras e *prompt* do *data augmentation*.
*   `docs/TRAINING.md`: Documentação detalhada do treinamento, gráficos do W&B e discussão científica das métricas.
*   `.env.example`: Modelo das variáveis de ambiente necessárias para o projeto.

---

## Fluxo do Pipeline

```mermaid
flowchart TD
    subgraph Prep["0. Preparação & Versionamento de Dados (prepare_data_pipeline.py)"]
        GD[("CSVs Locais Brutos<br/>Treino, Teste, Dummy Vote & Sintético")] --> CLEAN["Higienização de Texto (HateSpeechPreprocessor)<br/>Correção de encoding CJK/UTF-8 + remoção de quebras de linha"]
        CLEAN --> MERGE["Data Augmentation (LLM Sintético)<br/>+ Agrupamento de classes raras (< 100 amostras) em 'other'<br/>(35.141 linhas no treino)"]
        MERGE --> DVC[("DVC / Azure Blob Storage<br/>data/train.csv & data/test.csv")]
    end

    DVC --> SPLIT["Divisão Estratificada (80/20)<br/>src/utils.py"]
    
    subgraph Tuning["1. Otimização & Validação"]
        SPLIT --> SWEEP["W&B Sweep (hpc/sweep.yaml)<br/>Busca Bayesiana de Hiperparâmetros"]
        SPLIT --> VAL["validation_pipeline.py<br/>Early Stopping + Calibração de Limiares"]
        SWEEP -.-> VAL
        VAL --> CFG["validation_model/config.json<br/>(best_epoch + thresholds por classe)"]
    end

    subgraph Final["2. Treinamento & Avaliação"]
        DVC -->|100% train.csv| TRAIN["train_pipeline.py"]
        CFG --> TRAIN
        TRAIN --> MODEL[("models/final_xlmr<br/>head.pt + config.json + tokenizer")]
        
        DVC -->|test.csv inédito| EVAL["evaluate_pipeline.py"]
        MODEL --> EVAL
        EVAL --> WB[("Weights & Biases<br/>Métricas, Tabelas & Gráficos")]
    end

    subgraph XAI["3. Explicabilidade"]
        MODEL --> SHAP["explainability_shap.py<br/>Atribuição SHAP por Token"]
        SHAP --> CSV["shap_explanations/*.csv"]
    end
```

## Arquitetura do Modelo (`TransformerTransferLearning`)

```mermaid
flowchart LR
    TXT["Texto de Entrada<br/>(Tweet em Português)"] --> TOK["Tokenizer<br/>(Twitter-XLM-RoBERTa / BerTimbau)"]
    TOK --> BB["Backbone Transformer<br/>(Últimas N camadas descongeladas)"]
    BB --> WSUM["Soma Ponderada<br/>(num_last_layers)"]
    WSUM --> POOL["Pooling<br/>(mean / mean_max)"]
    POOL --> LN["LayerNorm"]
    LN --> MSD["Multi-Sample Dropout<br/>(K amostras em paralelo)"]
    MSD --> MLP["Cabeça Classificadora<br/>([Linear + GELU] → Linear)"]
    MLP --> LOGITS["13 Logits Multirrótulo<br/>(9 classes ativas)"]
```

## Preparação de Dados e Data Augmentation

Antes do treinamento, os dados são tratados e versionados via **DVC + Azure Blob Storage** (`src/pipelines/prepare_data_pipeline.py` e `src/data_preprocessor.py`):

1. **Higienização Textual (`HateSpeechPreprocessor`):** correção de falhas de codificação (caracteres CJK/GBK para UTF-8) e normalização de quebras de linha e espaços múltiplos.
2. **Enriquecimento Sintético (LLM):** geração controlada de exemplos curtos em português coloquial da internet (`source = 'synthetic'`) para reforçar categorias minoritárias (`ageism`, `aporophobia`, `capacitism`, `religious_intolerance`, `body_shame`, `racism`, `xenophobia`), totalizando **35.141 amostras** consolidadas no treino (`data/train.csv` e `data/train_augmented.csv`).
3. **Agrupamento de Classes Raras (`threshold = 100`):** categorias com menos de 100 ocorrências reais (`ageism`, `aporophobia`, `capacitism` e `religious_intolerance`) são consolidadas na classe `other` para estabilizar a calibração de limiares e a generalização do modelo.

Para detalhes completos sobre os *datasets*, o agrupamento em `other` e o *prompt* utilizado na geração sintética, veja [`data/README.md`](data/README.md).

---

## Configuração e Instalação

### 1. Clonar e Instalar as Dependências
Recomenda-se criar um ambiente virtual (`venv` ou `conda`):
```bash
pip install -r requirements.txt
```

### 2. Configurar Variáveis de Ambiente
Copie o arquivo `.env.example` para `.env` e preencha com suas credenciais:
```bash
cp .env.example .env
```
Abra o arquivo `.env` e insira seu token do GitHub, chave de API do Weights & Biases (`WANDB_API_KEY`) e a connection string do Azure Blob Storage caso precise baixar os dados e modelos via DVC.

### 3. Sincronizar os Dados e Modelos via DVC
Carregue as variáveis de ambiente e puxe os arquivos rastreados em `data/` e `models/` do storage remoto:
```bash
set -a && source .env && set +a
dvc pull
```

---

## Como Executar os Pipelines (CLI)

Execute sempre a partir da raiz do projeto utilizando `-m` para resolução correta dos pacotes em `src/`:

### 0. Pipeline de Preparação de Dados (Local → DVC)
Lê os CSVs brutos locais, aplica higienização de texto, integra o dataset sintético e agrupa classes raras (`< 100` amostras) em `other` antes de versionar via DVC:
```bash
python -m src.pipelines.prepare_data_pipeline \
  --raw_train raw_data/train.csv \
  --raw_test raw_data/test.csv \
  --synthetic_path raw_data/synthetic_dataset.csv \
  --output_dir data
```

### 1. Pipeline de Validação e Ajuste de Limiares
Divide a base de treino de forma estratificada (80/20), aplica Early Stopping (`patience=3`) e calibra os limiares de decisão para as classes ativas (por padrão já usa o `cardiffnlp/twitter-xlm-roberta-base` e os hiperparâmetros campeões):
```bash
python -m src.pipelines.validation_pipeline --train_path data/train.csv --output_dir validation_model

# Para reproduzir o baseline comparativo com BerTimbau Base:
python -m src.pipelines.validation_pipeline --model_name neuralmind/bert-base-portuguese-cased --output_dir validation_bertimbau
```

### 2. Pipeline de Treinamento Final
Treina o modelo em 100% da base de treino unificada importando os limiares calibrados na validação:
```bash
python -m src.pipelines.train_pipeline --train_path data/train.csv --thresholds_from validation_model/config.json --output_dir models/final_model
```

### 3. Pipeline de Avaliação
Avalia o modelo final treinado usando a base de teste inédita (`data/test.csv`) e envia as métricas e gráficos por classe ao W&B:
```bash
python -m src.pipelines.evaluate_pipeline --test_path data/test.csv --model_dir models/final_model
```

### 4. Explicabilidade com SHAP
O script carrega por padrão o modelo RoBERTa de `models/final_xlmr` (`config.json`, `head.pt` e tokenizer) e valida que o backbone é `cardiffnlp/twitter-xlm-roberta-base`. Como o backbone pré-treinado não é incluído em `head.pt`, ele também precisa estar disponível no cache do Hugging Face ou acessível para download. Informe textos diretamente ou um arquivo CSV/TSV/Parquet com a coluna `text` (como as amostras em `shap_explanations/train_*_samples.csv`):

```bash
# Explicar uma amostra de textos, para a classe "hate"
python -m src.pipelines.explainability_shap --input_path shap_explanations/train_hate_samples.csv --label hate --sample_size 5

# Ou explicar textos específicos
python -m src.pipelines.explainability_shap --text "texto a analisar" --label hate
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

> Para acompanhar as curvas de treino/validação, a busca de hiperparâmetros via W&B Sweeps e a discussão das métricas à luz da literatura (incluindo Bäumler et al., 2025 e Von Helde et al., 2025), consulte **[docs/TRAINING.md](docs/TRAINING.md)**.

---

## Monitoramento (Weights & Biases)
Todos os experimentos são monitorados de forma integrada no **W&B**. Certifique-se de que sua chave esteja ativa no arquivo `.env` para o correto envio dos logs durante as execuções em HPC.

---

## Execução em Supercomputador (HPC / Slurm)

Os scripts `hpc/run_hpc.sh` e `hpc/run_sweep_hpc.sh` já possuem cabeçalhos `#SBATCH` para **Slurm**, carregam automaticamente o `.env` e configuram caches locais em `.cache/` e `wandb/`. Execute os comandos sempre a partir da **raiz do repositório**.

### 1. Executar pipelines via Slurm ou Shell (`.sh`)
Ajuste os parâmetros `#SBATCH` no topo de `hpc/run_hpc.sh` (`--partition`, `--account`, `--gres`, etc.) e, se precisar ativar um ambiente virtual no job, informe `CONDA_ENV` ou `VENV_PATH`:

```bash
# Submeter via Slurm (padrão: executa validate -> train -> evaluate)
sbatch hpc/run_hpc.sh

# Submeter apenas um estágio específico ativando um ambiente Conda
CONDA_ENV=hatespeech-pt PIPELINE=train sbatch hpc/run_hpc.sh

# Ou executar diretamente via shell
hpc/run_hpc.sh validate
hpc/run_hpc.sh train
hpc/run_hpc.sh evaluate
hpc/run_hpc.sh all
```

### 2. Nós de computação sem acesso à internet
Em clusters onde os nós de GPU não têm acesso externo, execute `dvc pull` e faça o pré-cache do modelo HuggingFace no nó de login antes de submeter o job, e ative o modo offline do W&B:
```bash
RUN_DVC_PULL=true hpc/run_hpc.sh dvc-pull
WANDB_MODE=offline sbatch hpc/run_hpc.sh
```

### 3. Busca de Hiperparâmetros (W&B Sweep no HPC)
Se os nós de computação possuírem acesso à internet para se comunicar com o W&B, você pode otimizar `lr`, `batch_size`, `epochs`, `max_pos_weight`, `num_last_layers`, `pooling`, `hidden_dim` e `dropout` usando `hpc/sweep.yaml` e `hpc/run_sweep_hpc.sh`:

```bash
# 1. Criar o Sweep uma única vez (no nó de login) e copiar o SWEEP_ID gerado:
hpc/run_sweep_hpc.sh init

# 2. Submeter via Slurm (20 execuções no agente):
SWEEP_ID=entidade/HateSpeachClassifier-pt/xxxxxxxx SWEEP_COUNT=20 sbatch hpc/run_sweep_hpc.sh

# Opcional: rodar 2 agentes em paralelo (2 GPUs simultâneas via Slurm Array)
SWEEP_ID=entidade/HateSpeachClassifier-pt/xxxxxxxx SWEEP_COUNT=10 sbatch --array=1-2 hpc/run_sweep_hpc.sh

# Ou rodar diretamente no shell:
hpc/run_sweep_hpc.sh entidade/HateSpeachClassifier-pt/xxxxxxxx
```

---

## Referências e Recursos

* **Dataset TuPYe:** [TuPyE Expanded Brazilian Hate Speech Dataset](https://github.com/Silly-Machine/TuPyE-Expanded-Brazilian-Hate-Speech-Dataset.git)
* **Modelo Base (BerTimbau):** [neuralmind/bert-base-portuguese-cased](https://huggingface.co/neuralmind/bert-base-portuguese-cased)
* **Modelo Final (Twitter-XLM-RoBERTa):** [cardiffnlp/twitter-xlm-roberta-base](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base)
* **Explicabilidade:** [SHAP Documentation](https://shap.readthedocs.io/en/latest/)
* **Survey Multirrótulo:** Bäumler et al. (2025) — *A Survey of Machine Learning Models and Datasets for the Multi-label Classification of Textual Hate Speech in English* (`arXiv:2504.08609`).
* **Abordagem Multilabel/Multiclasse em pt-BR:** Von Helde et al. (2025) — *Análise e classificação de discurso de ódio online: uma abordagem multilabel e multiclasse com deep learning* (*Brazilian Journal of Development*, v. 11, n. 5).