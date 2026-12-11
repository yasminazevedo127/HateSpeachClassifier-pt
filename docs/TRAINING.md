[← Voltar para o README principal](../README.md)

# Treinamento, Experimentos e Avaliação — Classificação Multirrótulo de Discurso de Ódio (pt-BR)

Este documento detalha o protocolo experimental, as decisões de modelagem e engenharia, a análise comparativa das métricas no conjunto de teste (`data/test.csv`) e a discussão dos resultados à luz da literatura recente sobre classificação multirrótulo de discurso de ódio, incluindo o *survey* de **Bäumler et al. (2025)** e o estudo em português de **Von Helde et al. (2025)**.

---

## 1. Contexto dos Dados e Preparação

* **Dataset base:** **TuPYe** (português do Brasil, textos curtos de redes sociais com anotação multirrótulo).
* **Pré-processamento (`HateSpeechPreprocessor` / `prepare_data_pipeline.py`):** correção de problemas de codificação (*mojibake* / caracteres CJK convertidos de GBK para UTF-8) e normalização de quebras de linha (`\n`, `\r`) e espaços múltiplos, preservando gírias, pontuação e nuances da linguagem coloquial.
* **Consolidação de classes raras (`threshold < 100`):** classes com menos de 100 ocorrências reais no treino original (`ageism` = 45, `aporophobia` = 52, `capacitism` = 88 e `religious_intolerance` = 91) foram agrupadas na classe `other` (`other = 1`, zerando as colunas raras), consolidando **9 classes ativas** para reduzir variância na estimação e estabilizar a calibração de limiares.
* **Data Augmentation via LLM:** geração controlada de exemplos sintéticos em pt-BR coloquial via *prompt* estruturado (enfoque de linguística forense e segurança de IA), com metadados explícitos (`source = 'synthetic'`, `researcher = 'llm_synthetic'`, `year = '2024'`) e fusão ao treino totalizando **35.141 amostras**, mantendo `data/test.csv` isolado para avaliação final.

---

## 2. Arquitetura e Protocolo Experimental

* **Arquitetura (`TransformerTransferLearning` em PyTorch):**
  * *Fine-tuning* parcial das últimas camadas do *backbone* pré-treinado.
  * Soma ponderada das últimas camadas ocultas, *pooling*, *LayerNorm* e *Multi-Sample Dropout*.
  * Cabeça MLP com saída multirrótulo (ativação sigmoide por classe) e calibração de *thresholds* por classe na validação.
* **Modelos comparados sob o mesmo protocolo:**
  * **`cardiffnlp/twitter-xlm-roberta-base`** (modelo final escolhido, pré-treinado em ~198M de tweets).
  * **`neuralmind/bert-base-portuguese-cased` (`BerTimbau Base`)**.
* **Reprodutibilidade e MLOps:**
  * *Pipelines* modulares em CLI (`prepare_data_pipeline.py`, `validation_pipeline.py`, `train_pipeline.py`, `evaluate_pipeline.py`, `explainability_shap.py`).
  * Versionamento de dados e modelos com **DVC** + **Azure Blob Storage**.
  * Rastreamento e busca Bayesiana de hiperparâmetros com **Weights & Biases (W&B Sweeps)** em ambiente **HPC / Slurm**.
  * Auditoria e explicabilidade por token com **SHAP**.

---

## 3. Gráficos de Treinamento e Experimentos (Weights & Biases)

### Curvas de Treino e Validação (Loss e Métricas)
![Curvas de Treino e Validação no W&B](images/wandb_f1_macro.png)
![Curvas de Treino e Validação no W&B](images/wandb_loss.png)

### Busca de Hiperparâmetros (W&B Sweeps)
![W&B Sweep - Hiperparâmetros e Desempenho](images/wandb_sweep.png)

---

## 4. Resultados no Conjunto de Teste (`data/test.csv`)

| Métrica | `Twitter-XLM-RoBERTa Base` (Escolhido) | `BerTimbau Base` | Interpretação |
| :--- | :---: | :---: | :--- |
| **F1-Macro** | **0,5784** | 0,5615 | Média simples por classe (peso igual às categorias) |
| **F1-Weighted** | **[0.6527]** | [0.6278] | Média ponderada pelo suporte (volume) de cada classe |
| **F1-Micro** | **0,6526** | 0,6253 | Agregado global por ocorrência/decisão |
| **Precision Macro** | **0,5936** | 0,5476 | Proporção média de acertos entre as predições positivas |
| **Recall Macro** | 0,5768 | **0,5889** | Taxa média de recuperação dos casos positivos reais |
| **AP Macro (PR-AUC)** | **0,5863** | 0,5583 | Área média sob a curva Precision-Recall por classe |
| **ROC-AUC Macro** | **0,9386** | 0,9222 | Capacidade global de ranqueamento/separação por classe |
| **Subset Accuracy** | **75,99%** | 73,48% | Acerto exato de todos os rótulos de uma amostra simultaneamente |
| **Hamming Accuracy** | **95,44%** | [94,74%] | Proporção global de rótulos individuais previstos corretamente |

---

## 5. Discussão à Luz da Literatura (Bäumler et al., 2025 e Von Helde et al., 2025)

* **Por que formulação multirrótulo e múltiplas métricas?** Bäumler et al. (2025) apontam que abordagens binárias ou multiclasse exclusivas limitam a análise quando um texto combina múltiplos tipos de ataque ou alvos simultaneamente, e destacam a ausência de padronização de bases e métricas na literatura, recomendando reportar métricas complementares (*macro*, *micro*, *ROC-AUC*, *AP* e *Subset Accuracy*).
* **Leitura do F1-Macro vs. F1-Micro e Subset Accuracy:** em cenários multirrótulo com desbalanceamento (*long tail*), é esperado que o **F1-Macro** (`0,5784`) fique abaixo do **F1-Micro** (`0,6526`), já que o *Macro* dá o mesmo peso a cada classe. Já a **Subset Accuracy** (`75,99%`) é uma métrica estrita em cenários multirrótulo (exige acertar o conjunto exato de rótulos da amostra), e o **ROC-AUC Macro** (`0,9386`) indica forte capacidade discriminativa do modelo escolhido.
* **Diálogo com Von Helde et al. (2025) em português:** o estudo de Von Helde et al. (2025) também investiga classificação *multilabel* e *multiclasse* de discurso de ódio em português, evidenciando a escassez de dados anotados no idioma, o impacto do desbalanceamento e a necessidade de lidar com rótulos de baixa frequência (chegando a descartar rótulos com poucos exemplos, como `racismo` em seu recorte em português, e relatando dificuldades de modelos *multilabel* baseados em LSTM sobre XLM-RoBERTa para capturar correlações entre classes). Nosso trabalho avança sobre esse cenário ao aplicar *fine-tuning* com `Twitter-XLM-RoBERTa Base` (superior ao `BerTimbau Base` sob o mesmo protocolo), consolidar classes raras (`< 100`) em `other` de forma estruturada, ampliar o treino via *data augmentation* sintético com LLM (**35.141 amostras**), calibrar *thresholds* por classe e integrar explicabilidade com **SHAP** e **MLOps**.

---

## 6. Limitações e Próximos Passos

* **Limitações:** linguagem coloquial, ironia, gírias e contexto implícito continuam desafiadores; dados sintéticos gerados por LLM podem introduzir vieses estilísticos ou de cobertura caso não sejam auditados; e comparações numéricas diretas entre trabalhos diferentes exigem cautela devido às diferenças de escopo de classes, bases e protocolos de avaliação.
* **Próximos passos:** aprofundar a análise de erro por classe e por limiar (*threshold*), auditar exemplos sintéticos e explicações do **SHAP** em casos ambíguos, e avaliar estratégias adicionais de balanceamento e calibração.

---

## Referências

* BÄUMLER, J. et al. *A Survey of Machine Learning Models and Datasets for the Multi-label Classification of Textual Hate Speech in English*. arXiv preprint arXiv:2504.08609, 2025.
* VON HELDE, R. et al. *Análise e classificação de discurso de ódio online: uma abordagem multilabel e multiclasse com deep learning*. Brazilian Journal of Development, v. 11, n. 5, p. 01–22, 2025.