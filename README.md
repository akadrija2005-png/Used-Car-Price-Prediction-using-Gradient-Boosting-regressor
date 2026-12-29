# 🚗 Used Car Price Prediction using Gradient Boosting Regressor

**By** Adrija Kundu , B.Tech Computer Science and Engineering, 5th Semester

## Problem Statement
Estimate the fair selling price of a used car in India from its brand, model, age, usage, seller type, fuel, transmission and specifications. This is a supervised regression problem that helps sellers avoid overpricing and underpricing.

## Dataset
`cardekho_imputated.csv`: 15,411 rows, 14 columns. Target: `selling_price` (₹). After cleaning: 15,242 rows.

## Tech Stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SHAP, joblib, Jupyter Notebook / Google Colab

## Project Files
| File | Purpose |
|---|---|
| `Used_Car_Price_Prediction_Adrija_Kundu.ipynb` | Main notebook with outputs, graphs and interpretations |
| `car_price_prediction.py` | Same code as a script |
| `requirements.txt` | Required libraries |
| `cardekho_imputated.csv` | Required dataset |

## Workflow
1. Import libraries and data
2. Audit and clean the data
3. Exploratory data analysis
4. Preprocessing (cross-fitted target encoding, one-hot encoding, scaling) in one pipeline
5. Compare seven regression models
6. Log-price experiment and hyperparameter tuning
7. Evaluation and error analysis
8. Explainability (feature importance, permutation importance, SHAP)
9. Price prediction with a likely range

## Results (test set)
| Model | R² | MAE (₹) | MAPE |
|---|---|---|---|
| Linear Regression | 0.748 | 2,19,117 | 42.7% |
| Random Forest (default) | 0.928 | 92,790 | 13.1% |
| Gradient Boosting (default) | 0.914 | 1,05,905 | 15.1% |
| Gradient Boosting (tuned, log target) | 0.921 | 94,139 | 12.6% |

Tuned Gradient Boosting has the lowest percentage error of these. Random Forest has slightly higher R² and lower MAE.

**Main price drivers:** car model, vehicle age, maximum power.

## How to Run
1. Keep `cardekho_imputated.csv` in the same folder as the notebook.
2. `pip install -r requirements.txt`
3. `jupyter notebook Used_Car_Price_Prediction_Adrija_Kundu.ipynb`, then choose **Run All**. It takes about 5 minutes on one CPU core.

In **Google Colab**, upload the notebook and the CSV, then choose *Runtime → Run all*.

Running it creates `car_price_pipeline.pkl`, the saved model.

## Limitations
Listed prices only; no condition, accident history or city; very few electric and luxury cars.
