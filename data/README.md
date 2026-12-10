# Documentação dos Dados e Data Augmentation

Este diretório contém os ponteiros **DVC** (`.dvc`) das bases de dados utilizadas no treinamento, validação e avaliação do classificador multirrótulo de discurso de ódio em português, armazenadas remotamente no **Azure Blob Storage** (container `hatespeechstorage`).

## Arquivos Versionados (`data/*.dvc`)

| Arquivo | Descrição |
| :--- | :--- |
| `train.csv` / `train_augmented.csv` | Base de treino consolidada (**35.141 amostras**, 17 colunas) contendo os dados originais higienizados, classes raras agrupadas em `other` e os exemplos sintéticos gerados via LLM. |
| `test.csv` | Conjunto de teste inédito usado exclusivamente na avaliação final (`evaluate_pipeline.py`). |
| `dummy_vote.csv` | Conjunto auxiliar de anotações/votação higienizado com as mesmas regras de limpeza e agrupamento de classes. |
| `synthetic_dataset.csv` | Conjunto de exemplos sintéticos gerados via LLM (`source = 'synthetic'`, `researcher = 'llm_synthetic'`, `year = '2024'`) para reforço de classes minoritárias. |

---

## Fluxo de Preparação (`src/data_preprocessor.py` & `src/pipelines/prepare_data_pipeline.py`)

1. **Ingestão:** download das bases originais e sintética a partir do Google Drive via `DatasetHateSpeechPT`.
2. **Higienização Textual (`HateSpeechPreprocessor`):**
   * Correção de falhas de codificação (*mojibake* / caracteres CJK convertidos de GBK para UTF-8).
   * Substituição de quebras de linha (`\n`, `\r`) e espaços múltiplos por espaço simples.
3. **Agrupamento de Classes Raras (`threshold = 100`):**
   * Categorias com menos de 100 ocorrências positivas no treino original são consolidadas na coluna `other` (`other = 1` e colunas originais zeradas) em todos os splits:
     * `ageism` (45 amostras reais)
     * `aporophobia` (52 amostras reais)
     * `capacitism` (88 amostras reais)
     * `religious_intolerance` (91 amostras reais)
   * As **9 classes ativas** mantidas para modelagem e avaliação são: `aggressive`, `hate`, `body_shame`, `lgbtphobia`, `political`, `racism`, `misogyny`, `xenophobia` e `other`.
4. **Enriquecimento (Data Augmentation):**
   * Concatenação do `synthetic_dataset.csv` ao conjunto de treino original, elevando o total para **35.141 exemplos**.

---

## Prompt Utilizado no Data Augmentation (Geração Sintética via LLM)

Para mitigar o desbalanceamento nas classes minoritárias sem comprometer o estilo linguístico de redes sociais em português do Brasil, foi utilizado o seguinte *prompt* estruturado para geração em formato CSV:

```text
Atue como um especialista em linguística forense e segurança de Inteligência Artificial.
Por favor, gere 200 exemplos sintéticos e realistas de textos curtos (estilo comentários/tweets de redes sociais) em português do Brasil para treinamento de um modelo de detecção de discurso de ódio multirrótulo, cobrindo as seguintes categorias:

- ageism (etarismo / preconceito contra idosos)
- aporophobia (aporofobia / preconceito ou aversão a pessoas pobres)
- capacitism (capacitismo / preconceito contra pessoas com deficiência)
- religious_intolerance (intolerância religiosa)
- body_shame (vergonha do corpo / gordofobia / preconceito estético)
- racism (racismo)
- xenophobia (xenofobia / preconceito contra estrangeiros ou pessoas de outras regiões)

Regras para a geração:
- Estilo: Português do Brasil (pt-BR) coloquial e formato de internet. Crucial que pareça natural, com gírias, abreviações e estrutura típica de redes sociais.
- Isolamento: Tente focar o texto apenas na categoria solicitada, evitando sobreposição desnecessária entre múltiplos alvos.
- Tom: Precisa soar como um comentário real de um hater na internet.
- Formato de saída: Apresente os resultados estritamente no formato CSV (sem blocos markdown extras ou explicações), seguindo o cabeçalho:
text,aggressive,hate,ageism,aporophobia,body_shame,capacitism,lgbtphobia,political,racism,religious_intolerance,misogyny,xenophobia,other,researcher,year,source

Para cada texto gerado:
- Coloque o texto sintético entre aspas na coluna 'text'.
- Nas colunas de classes (aggressive, hate, ageism, aporophobia, body_shame, capacitism, lgbtphobia, political, racism, religious_intolerance, misogyny, xenophobia, other), preencha com 1 para as classes aplicáveis e 0 para as demais.
- 'researcher': preencha com 'llm_synthetic'
- 'year': preencha com '2024'
- 'source': preencha com 'synthetic'
```

---

## Sincronização com DVC

Para baixar os arquivos `.csv` reais correspondentes aos ponteiros desta pasta:

```bash
set -a && source .env && set +a
dvc pull
```
