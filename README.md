# kNN from Scratch: Predicting Car Fuel Efficiency

A NumPy/Python implementation of k-nearest neighbours (classification and regression), built from scratch and applied to
a mechanical-engineering question: **how well can engine specifications predict a car's fuel efficiency (mpg)?**

> Status: in progress (started 2026-11-27). Results below are filled in as each experiment is finished.

## Data
`data/auto_mpg.csv`: 392 cars (1970–1982), from the UCI Auto MPG dataset (rows with missing mpg or horsepower removed).

| Column | Meaning |
|---|---|
| mpg | Fuel efficiency (miles per gallon), the target |
| cylinders | Number of engine cylinders |
| displacement | Engine displacement (cubic inches) |
| horsepower | Engine power |
| weight | Car weight (lb) |
| acceleration | Time from 0 to 60 mph (seconds) |
| year, origin, name | Model year, region (USA/Europe/Japan), car name (not used as features) |

## Tasks
1. **Classification:** is a car efficient (mpg above the median) or not?
2. **Regression:** predict the mpg value.

## Experiments
1. Baseline: always predict the majority class / the average mpg
2. Choice of k on a validation set (the test set is used once)
3. Feature scaling: raw vs standardised features
4. Optional: L1 vs L2 distance, random extra features

## Results (TBD)
| Experiment | Setting | Result |
|---|---|---|
| Baseline | Mean mpg predictor | MAE TBD mpg |
| Classification | k = TBD | TBD % accuracy |
| Regression | k = TBD | MAE TBD mpg |
| Scaling | Raw / standardised | TBD / TBD |
| Matches scikit-learn | Same predictions | TBD |

## Files
| File | Purpose |
|---|---|
| `knn.py` | `KNNClassifier` (and `KNNRegressor` later) |
| `notebook.ipynb` | Experiments and plots |
| `data/auto_mpg.csv` | The dataset |
| `requirements.txt` | Dependencies |

## Differences from the course notebook
Started from the Sharif ML (CE 40477) kNN notebook. Changes: k is selected on a validation set (the course notebook
sweeps k on the test set), a real engineering dataset instead of synthetic points, and a baseline and scikit-learn comparison.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
In Colab: `!git clone https://github.com/HatamiM12/knn-from-scratch.git` then `%cd knn-from-scratch`.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
