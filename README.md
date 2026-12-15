# IA004 — Aprendizado de Máquina Supervisionado

Scripts Python convertidos dos notebooks da entrega parcial. A etapa de
transformação cria um CSV tabular a partir das imagens da competição Hotel-ID;
a etapa de análise faz EDA e compara modelos de classificação multiclasse.

## Preparação

Use Python 3.10 ou superior e instale as dependências:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Transformar imagens em dados tabulares

Baixe o arquivo ZIP da competição Hotel-ID to Combat Human Trafficking 2022
no Kaggle e execute:

```bash
python transformacao_dados.py --zip-path /caminho/para/arquivo.zip
```

O script grava a amostra de imagens, o CSV de controle e
`dataset_hoteis_tabular.csv` em `data/`. Os pesos ImageNet do ResNet50 são
baixados pelo torchvision na primeira execução. Esta etapa é computacionalmente
intensiva.

## Analisar e comparar modelos

Por padrão, se `data/dataset_hoteis_tabular.csv` não existir, o script tenta
baixar a versão tabular pública usada pelo notebook original. Também é possível
informar um CSV local:

```bash
python analise_modelagem.py
python analise_modelagem.py --dataset /caminho/dataset_hoteis_tabular.csv
```

Gráficos, resultados da validação cruzada e artefatos de pré-processamento são
gravados em `outputs/`. Dados e resultados gerados ficam fora do controle de
versão por padrão.
