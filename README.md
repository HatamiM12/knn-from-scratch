# kNN from Scratch: Predicting Car Fuel Efficiency

k-nearest neighbours (classification and regression) written from scratch in Python and applied to a mechanical-engineering
question: **how well can engine specifications predict a car's fuel efficiency (mpg)?**

## Results (79 test cars; k chosen on a validation set)
| Task | Setting | Result |
|---|---|---|
| Classification (efficient = mpg above the median, 22.75) | Majority-class baseline | 53.2% accuracy |
| | kNN, raw features, k = 1 (chosen on validation) | 83.5% |
| | kNN, standardised features, k = 3 (chosen on validation) | **92.4%** |
| Regression (predict mpg) | Mean-predictor baseline | 5.88 mpg MAE |
| | kNN, standardised features, k = 21 (chosen on validation) | **3.25 mpg MAE** |

Predictions of both models are identical to scikit-learn's `KNeighborsClassifier` / `KNeighborsRegressor` on the same data.

![Validation error vs k](mae_vs_k.png)

## What I learned
- Standardising the features matters: `weight` (about 3000) otherwise dominates `acceleration` (about 15) in the distance.
  The scaler is fitted on training data only, to avoid leakage.
- k is chosen on a validation set, never on the test set. The validation score is optimistic
  (regression: 2.64 on validation vs 3.25 on test) because k was picked to maximise it.
- For classification the best k was small (3); for regression the error kept falling up to about k = 21,
  because averaging more neighbours cancels noise.
- Checking predictions element by element against scikit-learn caught a bug that a matching accuracy had hidden.

## Data
`data/auto_mpg.csv`: 392 cars (1970–1982), UCI Auto MPG dataset, rows with missing mpg or horsepower removed.
Features used: cylinders, displacement, horsepower, weight, acceleration. Target: mpg.

## Limitations
One random split with 79 test cars (one car is about 1.3 percentage points), no cross-validation, plain-Python loops
(slow for large data; a vectorised NumPy version is a possible next step).

## Files
| File | Purpose |
|---|---|
| `knn.py` | `KNNClassifier`, `KNNRegressor` |
| `notebook.ipynb` | Experiments and plots |
| `data/auto_mpg.csv` | Dataset |
| `mae_vs_k.png` | Validation error vs k |
| `requirements.txt` | Dependencies |

## Differences from the course notebook
Started from the Sharif ML (CE 40477) kNN notebook. Changes: k selected on a validation set (the course notebook sweeps k
on the test set), a real engineering dataset, baselines, feature scaling, a regressor, and verification against scikit-learn.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
In Colab: `!git clone https://github.com/HatamiM12/knn-from-scratch.git` then `%cd knn-from-scratch`.
