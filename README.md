# Previsão de Valores de Imóveis com Perceptron Multicamadas

Train a PyTorch multilayer perceptron to estimate median house values.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python analyze.py
python analyze.py path/to/data.csv
```

The default run uses a reproducible demo dataset. Pass a CSV to replace it. Required target column(s) median_house_value. All remaining columns become predictors. Demo features include longitude latitude housing_median_age total_rooms total_bedrooms population households median_income.

Results are written to `output/`. Synthetic examples illustrate the technique only. Do not use demo results to make real-world decisions.

## Project structure

Label validation lives in `analysis/domain.py`. The workflow accepts a data source, a training function and a reporting adapter. The CLI connects them and accepts an optional --output directory.

## Verification

Run `python -m unittest discover -s tests` and `python analyze.py` from the repository root.

<!-- fluxo -->
## Análise com dados de demonstração

A rede neural aprende com as características dos imóveis e estima os valores reservados para teste. Quanto mais próximo da diagonal, menor a diferença entre valor observado e estimado.

Execute `python analyze.py` sem argumentos para usar a amostra incluída ou gerada pelo projeto. A execução produz `output/evaluation.png` e grava o resumo em `output/summary.csv`.

**1. Valores observados e previstos pela rede neural**

![Valores observados e previstos pela rede neural](docs/fluxo/1.png)
<!-- /fluxo -->
