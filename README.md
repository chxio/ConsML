# Hyperparameter optimization, compared

A single notebook that tunes a Random Forest classifier on the Pima Indians diabetes dataset with six different hyperparameter search techniques, so their accuracy and effort can be compared side by side.

## What's inside

| File | Purpose |
| --- | --- |
| [`Hyper Parameter Optimization.ipynb`](Hyper%20Parameter%20Optimization.ipynb) | The walkthrough, from a baseline model to automated tuning |
| [`diabetes.csv`](diabetes.csv) | Pima Indians diabetes data (768 patients, 8 clinical features, binary outcome) |

## Techniques covered

1. **Baseline**: an untuned `RandomForestClassifier`, then a hand-tuned one.
2. **`RandomizedSearchCV`**: random sampling of the parameter space.
3. **`GridSearchCV`**: exhaustive search around the best random-search result.
4. **Bayesian optimization** with [Hyperopt](https://github.com/hyperopt/hyperopt) (TPE).
5. **Genetic algorithms** with [TPOT](https://github.com/EpistasisLab/tpot).
6. **[Optuna](https://optuna.org/)**: define-by-run search over `n_estimators` and `max_depth`.

Each approach is scored with accuracy, a confusion matrix and a classification report on the same held-out split.

## Why it matters

Choosing a tuning strategy is a cost and quality trade-off: grid search is simple but expensive, while Bayesian and evolutionary methods find good settings with fewer trials. This notebook makes that trade-off concrete.

## Run it

```sh
pip install pandas numpy scikit-learn hyperopt tpot optuna jupyter
jupyter notebook "Hyper Parameter Optimization.ipynb"
```

**Tech:** Python, pandas, scikit-learn, Hyperopt, TPOT, Optuna
