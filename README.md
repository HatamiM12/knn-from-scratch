# kNN from Scratch: What Breaks k-Nearest Neighbours?

A NumPy implementation of k-nearest neighbours (classification and regression), used to show with numbers
**when and why kNN fails**: unscaled features, a badly chosen k, the wrong distance metric, and too many dimensions.

> Status: in progress (started 2026-11-27). Results below are filled in as each experiment is finished.

## What is in this repo
| File | Purpose |
|---|---|
| `knn.py` | `KNNClassifier` and `KNNRegressor`, vectorised NumPy, no loops over samples |
| `notebook.ipynb` | The experiments and plots |
| `requirements.txt` | Dependencies |

## Experiments
1. **Feature scaling:** breast cancer data (30 features), raw vs standardised (scaler fitted on train only).
2. **Choice of k:** k = 1..30 chosen on a validation split; the test set is used once.
3. **Distance metric:** L1 vs L2 vs cosine.
4. **Curse of dimensionality:** pairwise distance distribution for d = 2, 10, 100, 1000.
5. **kNN regression:** noisy 2·sin(x), k = 1, 10, 100.

## Results (TBD)
| Experiment | Setting | Result |
|---|---|---|
| Baseline | Majority class | TBD % test accuracy |
| Scaling | Raw features | TBD % |
| Scaling | Standardised | TBD % |
| Best k (validation) | k = TBD | TBD % test accuracy |
| Matches scikit-learn | `KNeighborsClassifier` on the same split | TBD (same predictions: yes/no) |

## Key takeaways (TBD, write after the experiments)
- ...

## Differences from the course notebook
This project started from the Sharif ML (CE 40477) kNN notebook. Changes: k is selected on a validation set (the course
notebook sweeps k on the test set), distances are vectorised, and the experiments above are added.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
