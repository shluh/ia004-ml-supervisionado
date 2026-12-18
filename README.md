# IA004 — Classificação de hotéis a partir de imagens

## Contexto

Este projeto compara modelos de classificação multiclasse para identificar o
hotel ao qual uma imagem pertence. Como a atividade não permitia usar imagens
diretamente como atributos do classificador, cada imagem foi convertida em
features numéricas usando uma ResNet50 pré-treinada no ImageNet. O classificador
recebe os embeddings da ResNet50 e atributos visuais calculados a partir das
imagens, não os pixels da imagem.

## Preparação

Use Python 3.10 ou superior e instale as dependências:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Como os dados foram preparados

O script responsável pela extração é
[`preparacao_dados/transformacao_dados.py`](./preparacao_dados/transformacao_dados.py).
Ele seleciona os 50 hotéis com mais imagens e amostra 40 imagens por hotel,
totalizando 2.000 imagens. Os outros hotéis são ignorados nessa amostra. A
amostragem usa `random_state=42`.

O arquivo original da competição tem mais de 15 GB, por isso a amostra reduz o
volume necessário para os experimentos. Para cada imagem, o script gera um
embedding ResNet50 com 2.048 dimensões e atributos visuais adicionais.

**A transformação é descrita aqui para conhecimento e reprodutibilidade; não é
necessário executá-la para rodar os testes.** O dataset já transformado está
publicamente disponível no [Google Drive](https://drive.google.com/file/d/11ql_U0IcsF_BbMY3veG3mUR-nuHGQdfX/view?usp=sharing).
Na primeira execução, os scripts de análise baixam automaticamente
`dataset_hoteis_resnet50_2048.zip` para `dados/`. As execuções seguintes
reutilizam esse mesmo arquivo. O ZIP e os demais dados gerados não são enviados
ao Git.

Para recriar o dataset a partir do arquivo original da competição, use:

```bash
.venv/bin/python preparacao_dados/transformacao_dados.py \
  --zip-path "/caminho/para/arquivo_original_kaggle.zip" \
  --output-dir dados
```

Esse comando gera `dados/dataset_hoteis_tabular.csv`. Para criar o ZIP usado
pelas análises:

```bash
zip -j dados/dataset_hoteis_resnet50_2048.zip \
  dados/dataset_hoteis_tabular.csv
```

## Experimentos

Os scripts de análise estão em `combinacoes_de_testes/`:

| Pasta | O que o experimento avalia |
| --- | --- |
| `teste_001_pca_5` | Redução dos embeddings para 5 componentes PCA. O PCA é ajustado dentro do pipeline em cada fold e somente com os dados de treino, evitando vazamento. |
| `teste_002_pca_200` | Mesmo fluxo, usando 200 componentes PCA. |
| `teste_003_embeddings_completos_sem_pca` | Uso dos 2.048 embeddings sem PCA. |
| `teste_004_feature_selection_anova` | Seleção ANOVA (`f_classif`) de diferentes quantidades de embeddings, incluindo todas as features como controle. |
| `teste_005_anova_l2_vs_sem_l2` | Seleção ANOVA e comparação entre embeddings normalizados com L2 e sem normalização; também busca diferentes valores de `C` para a regressão logística. |

Todos os experimentos usam divisão estratificada treino/teste de 80/20 com
`random_state=42`, validação cruzada estratificada de 5 folds e selecionam a
configuração vencedora pela AUC-ROC OvR macro média da validação cruzada. O
pré-processamento que aprende parâmetros a partir dos dados fica dentro do
pipeline dos folds.

## Executar os cinco testes

Na raiz do repositório, com as dependências instaladas, execute:

```bash
.venv/bin/python combinacoes_de_testes/teste_001_pca_5/analise_modelagem.py &&
.venv/bin/python combinacoes_de_testes/teste_002_pca_200/analise_modelagem.py &&
.venv/bin/python combinacoes_de_testes/teste_003_embeddings_completos_sem_pca/analise_modelagem.py &&
.venv/bin/python combinacoes_de_testes/teste_004_feature_selection_anova/analise_modelagem.py &&
.venv/bin/python combinacoes_de_testes/teste_005_anova_l2_vs_sem_l2/analise_modelagem.py
```

Os testes rodam em sequência; se um comando falhar, os seguintes não serão
executados. Cada análise salva tabelas, gráficos e artefatos na pasta `outputs/`
do respectivo teste, dentro de `combinacoes_de_testes/`.

## Comparar os resultados

Depois de executar os cinco testes, gere a tabela consolidada e os gráficos:

```bash
.venv/bin/python plot_comparacao_testes.py
```

Os resultados consolidados e os plots ficam em
`combinacoes_de_testes/outputs/`. O script reutiliza as métricas de validação
cruzada e os artefatos salvos; não refaz a validação cruzada.

## Dados de origem

**Dataset:** [Hotel-ID to Combat Human Trafficking 2022 — FGVC9](https://www.kaggle.com/competitions/hotel-id-to-combat-human-trafficking-2022-fgvc9).
