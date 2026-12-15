# IA004 — Aprendizado de Máquina Supervisionado

Scripts Python convertidos dos notebooks da entrega parcial. A etapa de
transformação cria um CSV tabular a partir das imagens da competição Hotel-ID;
a etapa de análise faz EDA e compara modelos de classificação multiclasse.

Os notebooks originais da entrega parcial estão em `notebooks-base/`. Seus
conteúdos foram convertidos e adaptados para os scripts `transformacao_dados.py`
e `analise_modelagem.py`, respectivamente.

## Preparação

Use Python 3.10 ou superior e instale as dependências:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Analisar e comparar modelos (Reprodução)

Para usar o CSV público no Google Drive, basta executar:

```bash
python analise_modelagem.py
```

O script baixa o CSV do Drive para `data/dataset_hoteis_tabular.csv`
automaticamente. Não é necessário baixar ou indicar o caminho do arquivo
manualmente.

Gráficos, resultados da validação cruzada e artefatos de pré-processamento são
gravados em `outputs/`. Dados e resultados gerados ficam fora do controle de
versão por padrão.

## Transformar imagens em dados tabulares (apenas informativo. Os dados foram convertidos de imagens para numeros usando o script python abaixo.)

Baixe o arquivo ZIP da competição Hotel-ID to Combat Human Trafficking 2022
no Kaggle e execute:

```bash
python transformacao_dados.py --zip-path /caminho/para/arquivo.zip
```

O script grava a amostra de imagens, o CSV de controle e
`dataset_hoteis_tabular.csv` em `data/`. Os pesos ImageNet do ResNet50 são
baixados pelo torchvision na primeira execução. Esta etapa é computacionalmente
intensiva.

Fonte: **Dataset:** Hotel-ID to Combat Human Trafficking 2022 - FGVC9 (Fonte: [Kaggle](https://www.kaggle.com/competitions/hotel-id-to-combat-human-trafficking-2022-fgvc9))   

