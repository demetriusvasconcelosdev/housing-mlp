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
