# Lab 05 · Simple Linear Regression (CS-3105)

**Student:** Hasnain Malik (`2024-SE-37`)  
**Course:** CS-3105 · Machine Learning Lab  
**Instructor:** Engr. Muhammad Awais  
**Notebook:** `Lab05/Lab05.ipynb`

---

## Overview
This lab implements **Simple Linear Regression** using ordinary least squares (OLS) on cleaned OLX Pakistan used-car listings (`pakistan_used_cars_clean.csv`) to predict the cash price (`Price_lakh`) of a **Toyota Corolla GLI** from its `Age` (`2020 - Year`).

---

## Workflow & Tasks Completed (Tasks 1–8)
- **Task 1 · Load & Explore:** Loaded `pakistan_used_cars_clean.csv` (`20,484` rows, `11` columns) and filtered for **Corolla GLI**, **Cash** transaction type, `Year` **2005–2018**, and `Price_lakh` between **5 and 40** (`796` rows). Computed summary statistics (`describe()`), correlation (`r ≈ -0.896`), and plotted `Price_lakh` vs. `Age`.
- **Task 2 · Features, Target & Train/Test Split:** Set `X = gli[["Age"]]` (2-D) and `y = gli["Price_lakh"]` (1-D), then split **80% train / 20% test** (`636` train / `160` test) with `test_size=0.2` and `random_state=42`.
- **Task 3 · Least Squares in NumPy (Train Only):** Computed training means ($\bar{x} \approx 6.382$, $\bar{y} \approx 16.653$), slope ($b_1 \approx -1.146\text{ lakh/year}$), and intercept ($b_0 \approx 23.967\text{ lakh}$) using NumPy formulas, and interpreted their physical meaning and units.
- **Task 4 · Train with scikit-learn:** Fitted `LinearRegression()` on `(X_train, y_train)`, printed `coef_` and `intercept_`, and verified equality with NumPy using `np.isclose` (`True`).
- **Task 5 · Evaluate on Test Set:** Computed **MAE** (`~1.185`), **MSE** (`~2.704`), **RMSE** (`~1.644`), and **$R^2$** (`~0.845`) via NumPy formulas and `sklearn.metrics`, compared Train $R^2$ (`~0.790`) vs. Test $R^2$ (`~0.845`), and benchmarked against a training-mean baseline (`MAE ≈ 3.504`, `R² ≈ -0.006`).
- **Task 6 · Visualise Line & Errors:** Plotted training ads, test ads, and the fitted line; plotted test residuals ($y - \hat{y}$) against predicted price with a reference line at `0`; and listed the top 5 largest absolute errors (highlighting listing anomalies/extrapolated variance vs. pure model error).
- **Task 7 · Predict Prices:** Predicted prices for **2018** (`Age = 2`, `~21.67` lakh), **2015** (`Age = 5`, `~18.24` lakh), and **2010** (`Age = 10`, `~12.51` lakh), plus **1995** (`Age = 25`, `~-4.68` lakh) with an explanation of why extrapolation to age 25 is unrealistic.
- **Task 8 · Reflection:** Summarized the modeling pipeline, why test evaluation prevents leakage/memorization bias, which metric (`MAE`) is clearest for a buyer, and limitations of using `Age` as a single feature.

---

## Tools & Environment
- Python, `numpy`, `pandas`, `matplotlib`, `scikit-learn` (Jupyter Notebook)
