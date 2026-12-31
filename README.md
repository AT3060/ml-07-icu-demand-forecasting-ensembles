# Demand Forecasting with Ensembles: Intensive Care Beds in Germany

How many intensive care beds will be occupied **in 7 days** in each German federal state? This mini project covers **Chapter 7 – Ensemble Learning and Random Forests** of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.) with a real, current German dataset from the **Robert Koch-Institut**.

The same approach (past values, calendar, holidays, test on future data) is used for sales, stock, staff and vehicle planning.

**Result:** a Random Forest is **15 % more accurate** than the simple rule "next week = today" on 18 months of unseen data. The mean error is 2.7 % of the beds.

![Forecast for Niedersachsen](images/05_forecast_niedersachsen.png)

Part of my chapter-by-chapter ML journey:
[Ch. 1](https://github.com/AT3060/car-fuel-consumption-prediction---life-satisfaction-prediction) ·
[Ch. 2](https://github.com/AT3060/ml-02-nrw-land-value-prediction) ·
[Ch. 3](https://github.com/AT3060/ml-03-road-accident-severity-classification) ·
[Ch. 4](https://github.com/AT3060/ml-04-german-power-grid-training-models) ·
[Ch. 5](https://github.com/AT3060/ml-05-german-wind-turbines-svm) ·
[Ch. 6](https://github.com/AT3060/ml-06-rain-or-snow-decision-trees) ·
**Ch. 7**

## How it covers Chapter 7

| Topic | What I did | What I found |
|---|---|---|
| Voting | Alarm "demand rises by 3 % or more" with hard and soft voting; average of three regressors | Voting did not beat the best single classifier (F1 0.525 / 0.510 against 0.543), but the regression average was among the best models |
| Bagging and out-of-bag score | 1 tree against 300 trees; test without a separate validation set | One tree is worse than the simple rule, 300 trees are better. The out-of-bag error is too optimistic for a time series |
| Random Forest and Extra-Trees | Importance inside the forest and permutation importance | The last four weeks and the time of the year drive the forecast |
| Boosting | AdaBoost, gradient boosting by hand, `HistGradientBoosting`, XGBoost | My own gradient boosting gives the same numbers as scikit-learn. Small learning rates are safer |
| Stacking | Blender with quarters as cross-validation groups | Not better than the simple average |
| Honest test | Random split against split by time | The random split makes the Random Forest look 18 % better than the rule instead of 13 % |

## Results on the test period (July 2025 – December 2026)

| Model | MAE (beds) | Better than the rule |
|---|---|---|
| Voting (ridge + forest + boosting) | 17.37 | 14.6 % |
| **Random Forest** (chosen on the validation data) | **17.39** | **14.6 %** |
| Extra-Trees | 17.41 | 14.4 % |
| Stacking | 17.41 | 14.4 % |
| XGBoost | 17.42 | 14.4 % |
| Gradient boosting | 17.49 | 14.1 % |
| HistGradientBoosting | 17.53 | 13.9 % |
| Bagging (300 trees) | 17.55 | 13.7 % |
| Ridge (linear model) | 17.99 | 11.6 % |
| AdaBoost | 18.48 | 9.2 % |
| Rule: next week = today | 20.35 | – |
| One decision tree | 23.04 | -13.3 % |

* The model is better than the rule in all 16 states, and most useful around Christmas and New Year (29 % better).
* Learning the **relative change** instead of the number of beds was more important than the choice of the algorithm: validation error 19.42 instead of 36.52 beds.

![Bagging](images/02_bagging.png)
![Feature importance](images/03_feature_importance.png)

## Data and features

* 39,648 daily rows, 16 states, March 2020 – December 2026
* Training until June 2024, validation July 2024 – June 2025, test from July 2025
* 19 features: values of the last 28 days, change in the same week one year ago, share of free beds, weekday, time of the year, nationwide holidays, distance to Christmas

## How to run

```bash
pip install -r requirements.txt
jupyter notebook 07_icu_demand_forecasting.ipynb
```

The first run downloads one CSV file (about 3 MB) into `data/`. On Kaggle, switch *Internet* on.

## Limits

The data shows reported beds per state, not single hospitals. This is a learning project and not made for medical or staffing decisions.

## Data and licence

* Source: Robert Koch-Institut, [Intensivkapazitäten und Intensivbettenbelegung in Deutschland](https://github.com/robert-koch-institut/Intensivkapazitaeten_und_Intensivbettenbelegung_in_Deutschland)
* Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
* Changes: selected columns, calculated features and forecasts

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Jupyter
