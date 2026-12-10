# CLAUDE.md — Contexto e Regras do Projeto

## Regras Obrigatórias para o Claude

### Comunicação e Postura
1. **Sempre responder em português**, de forma direta, clara e concisa.
2. **Manter código, logs, mensagens de CLI, comentários e documentação em português.**
3. **Explicar a causa antes de agir** quando diagnosticar erros (ex.: erros de Slurm, W&B, `transformers` ou métricas), evitando chutes sem inspecionar os arquivos.
4. **Perguntar antes de grandes mudanças experimentais** (ex.: alterar espaço do Sweep, trocar modelo base, mudar função de perda ou renomear projeto no W&B): apresente uma recomendação objetiva com prós/contras curtos e aguarde confirmação.

### Segurança, Git e Escopo
5. **Nunca rodar `git commit`, `git push`, `git reset`, `git checkout` destrutivo ou apagar modelos/dados** sem pedido explícito da usuária.
6. **Nunca ler, imprimir, logar ou commitar credenciais** (`.env`, `WANDB_API_KEY`, `GITHUB_TOKEN`, `AZURE_STORAGE_CONNECTION_STRING`, `HF_TOKEN`).
7. **Nunca adicionar Docker, Apptainer, Singularity ou containers** — este projeto roda diretamente em `venv`/Conda no Mac e no HPC.
8. **Não alterar `requirements.txt`, arquivos em `data/` nem configs locais (`.vscode/`, `pyrefly.toml`) fora do escopo pedido.**
9. **Sempre preservar retrocompatibilidade** nos argumentos CLI e no formato de `config.json` (usando `.get(...)` com padrão para campos novos).

### Rigor Científico e Verificação
10. **Zero vazamento de dados:** nunca usar `data/test.csv` para treino, validação, tuning de hiperparâmetros ou calibração de limiares.
11. **Nunca calcular métricas macro nas 13 colunas brutas:** sempre filtrar apenas as classes ativas (`y.sum(axis=0) > 0`).
12. **Sempre validar antes de responder:** rodar `python3 -m py_compile` nos `.py` alterados, `bash -n` nos `.sh` alterados e, quando mexer em `TrainingArguments`, métricas ou `WeightedBCETrainer`, testar com `/opt/homebrew/Caskroom/miniconda/base/envs/hatespeech-pt/bin/python`.
13. **Ser transparente sobre verificações:** informar sempre o que foi efetivamente testado localmente e o que depende de execução em GPU no HPC.

---

## 1. Visão Geral
- **Projeto:** Classificador multirrótulo de discurso de ódio em português com modelo final baseado em **Twitter-XLM-RoBERTa** (`cardiffnlp/twitter-xlm-roberta-base`) e baseline comparativo em **BerTimbau** (`neuralmind/bert-base-portuguese-cased`), usando PyTorch, HuggingFace `transformers`, DVC (Azure Blob Storage) e Weights & Biases (`HateSpeachClassifier-pt`).
- **Branch principal:** `main` (`exp/bertimbau-multilabel` preserva o histórico inicial do BerTimbau).

---

## 2. Estrutura do Repositório
- `src/models.py`: arquitetura PyTorch `TransformerTransferLearning` (com alias `BerTimbauTransferLearning` para retrocompatibilidade; soma ponderada das últimas `num_last_layers` camadas, pooling `mean` ou `mean_max`, cabeça `LayerNorm -> Dropout -> [Linear+GELU] -> Linear`, multi-sample dropout e suporte a fine-tuning parcial via `unfreeze_layers`).
- `src/utils.py`: `load_table`, `multilabel_split` (estratificado via `iterative-stratification`), `compute_pos_weight`, `tune_thresholds` e `multilabel_metrics`.
- `src/data_preprocessor.py`: utilitários de limpeza de texto (`HateSpeechPreprocessor`) e ingestão legada (`DatasetHateSpeechPT`).
- `src/pipelines/validation_pipeline.py`: validação estratificada, Early Stopping (`patience=3`, teto padrão `20` épocas), calibração de limiares por classe, métricas por época e tabela/gráficos nativos no W&B (executar como módulo: `python -m src.pipelines.validation_pipeline`).
- `src/pipelines/train_pipeline.py`: treinamento final em 100% de `data/train.csv`, suportando `--thresholds_from` para importar os limiares calibrados da validação (executar como módulo: `python -m src.pipelines.train_pipeline`).
- `src/pipelines/evaluate_pipeline.py`: avaliação exclusiva no conjunto de teste (`data/test.csv`), com envio de métricas, tabela por classe e gráficos ao W&B (executar como módulo: `python -m src.pipelines.evaluate_pipeline`).
- `hpc/sweep.yaml`: configuração de busca Bayesiana no W&B Sweep maximizando `val_tuned/f1_macro`.
- `hpc/run_hpc.sh` / `hpc/run_sweep_hpc.sh`: scripts Slurm (`#SBATCH`) e shell para execução no supercomputador **sem Docker/containers** (rodando direto no `venv` ou Conda a partir da raiz do projeto).
- `models/*.dvc`: modelos finais versionados via DVC (`models/final_model` e `models/final_xlmr`).
- `data/*.dvc`: datasets versionados via DVC (`train.csv`, `test.csv`, `train_augmented.csv`, `synthetic_dataset.csv`, `dummy_vote.csv`).
- `.env.example` / `requirements.txt`: modelo de variáveis de ambiente e dependências Python.

---

## 3. Regras Críticas de ML e Código

### Rótulos e Métricas
- `LABEL_COLS` possui 13 colunas; as 4 classes raras (`RARE_COLS = ['ageism', 'aporophobia', 'capacitism', 'religious_intolerance']`) são mescladas em `'other'` e zeradas em `preprocess_data()`.
- **Nunca calcule médias macro sobre as 13 colunas brutas:** as 4 colunas zeradas diluem artificialmente `f1_macro`, `precision_macro` e `recall_macro` em ~31%. `src/utils.py` (`multilabel_metrics`) e `_add_accuracy_metrics` devem sempre filtrar apenas classes ativas (`y.sum(axis=0) > 0`).
- **Sem vazamento de dados:** `data/test.csv` só pode ser tocado em `src/pipelines/evaluate_pipeline.py`. Escolha de hiperparâmetros e calibração de limiares acontecem exclusivamente na validação.

### Arquitetura, Pesos e `config.json`
- Ao salvar `head.pt`, são gravados apenas parâmetros com `requires_grad=True` (cabeça + camadas descongeladas do BERT quando `unfreeze_layers > 0`).
- `config.json` deve sempre salvar `model_kwargs` completos (incluindo `num_last_layers`, `pooling`, `hidden_dim`, `dropout`, `num_dropout_samples`, `unfreeze_layers`), `max_length`, `labels`, `thresholds` e, na validação, `best_epoch`. Isso garante reconstrução exata no `src/pipelines/evaluate_pipeline.py`.
- Quando `unfreeze_layers > 0`, usar **learning rate discriminativa** (`--backbone_lr`, padrão `2e-5`, para `bert.*` e `--lr` para a cabeça) via `WeightedBCETrainer.create_optimizer()`, mantendo `forward()` sem `torch.no_grad()` e apenas as camadas descongeladas em `train(True)`.

### Armadilhas do HuggingFace `Trainer` + `transformers 5.x`
- **`transformers 5.x` (`5.27.0`+):** `warmup_ratio` e `save_safetensors` foram removidos de `TrainingArguments`. Sempre manter a detecção dinâmica (`inspect.signature(TrainingArguments.__init__).parameters`) escolhendo `warmup_ratio` (4.x) ou `warmup_steps=0.1` (5.x), e não passar `save_safetensors`.
- **Logging de métricas de treino por época:** injetar `train_*` sobrescrevendo `WeightedBCETrainer.log()` quando `"loss" in logs`. **Nunca** chamar `trainer.log()` dentro de `TrainerCallback.on_epoch_end`, pois o `DefaultFlowCallback` reseta `control.should_log = False` e suprime `train/loss`.
- **Limpeza de disco no HPC:** `src/pipelines/validation_pipeline.py` isola checkpoints temporários em `tmp_validation_checkpoints/<run_id>` e sempre remove essa pasta no bloco `finally` após `trainer.train()` restaurar o melhor checkpoint.

---

## 4. Ambiente (Local e Supercomputador HPC)
- **Sem Docker/containers:** o cluster HPC (`service0` / nós `gpunode*` com Slurm) não utiliza Docker/Apptainer/Singularity; os jobs rodam diretamente em `(venv)` (passando `VENV_PATH=$VIRTUAL_ENV`) ou Conda (`CONDA_ENV=...`).
- **Ambiente local (Mac):** ambiente Conda `hatespeech-pt` (Python 3.11) em `/opt/homebrew/Caskroom/miniconda/base/envs/hatespeech-pt/bin/python`. As configurações locais da IDE (`.vscode/` e `pyrefly.toml`) são ignoradas no `.gitignore` e não devem ser versionadas.
- **Segredos e artefatos:** nunca commitar `.env`, `*.pt`, `*.bin`, `*.safetensors`, `.cache/`, `wandb/`, `validation_model/`, `models/final_model/`, `models/final_xlmr/`, `tmp_*` ou logs Slurm (`*.out`, `*.err`).

---

## 5. Fluxo Padrão de Execução no HPC
*(Execute todos os comandos sempre a partir da raiz do repositório.)*

1. **Sincronizar código e dados (no nó de login):**
   ```bash
   git pull origin main
   set -a && source .env && set +a
   dvc pull
   ```
2. **Busca de hiperparâmetros (W&B Sweep com `--skip_save`):**
   ```bash
   hpc/run_sweep_hpc.sh init
   VENV_PATH=$VIRTUAL_ENV SWEEP_ID=<entidade>/HateSpeachClassifier-pt/<id> sbatch hpc/run_sweep_hpc.sh
   ```
3. **Validação da configuração vencedora** (salva `validation_model/config.json` com `thresholds` calibrados e `best_epoch`):
   ```bash
   VENV_PATH=$VIRTUAL_ENV PIPELINE=validate LR=... BACKBONE_LR=... UNFREEZE_LAYERS=... sbatch hpc/run_hpc.sh
   ```
4. **Treino final (100% `train.csv`) e avaliação no teste (`test.csv`):**
   ```bash
   VENV_PATH=$VIRTUAL_ENV PIPELINE=train LR=... BACKBONE_LR=... UNFREEZE_LAYERS=... sbatch hpc/run_hpc.sh
   VENV_PATH=$VIRTUAL_ENV PIPELINE=evaluate sbatch hpc/run_hpc.sh
   ```
   *(O `hpc/run_hpc.sh` lê automaticamente `best_epoch` e `thresholds` de `validation_model/config.json` quando não sobrescritos.)*

---

## 6. Verificações Esperadas ao Alterar Código
- Sempre validar sintaxe Python (`python3 -m py_compile <arquivos>`) após editar `.py`.
- Sempre validar sintaxe Bash (`bash -n <scripts>`) após editar `.sh`.
- Quando alterar lógica de métricas, modelo ou `TrainingArguments`, validar com o Python do ambiente `hatespeech-pt` (`/opt/homebrew/Caskroom/miniconda/base/envs/hatespeech-pt/bin/python`).
- Não rodar `git commit` ou `git push` sem solicitação explícita da usuária.
