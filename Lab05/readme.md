# Lab 05 · Simple Linear Regression (`CS-3105`)

**Author:** Hasnain Malik (`2024-SE-37`)  
**Course:** CS-3105 Machine Learning Lab  
**Submission:** `ML-Lab-2024-SE-37/Lab05/Lab05.ipynb`

---

## Problem & Dataset
- **Objective:** Predict cash selling price (`Price_lakh`) of a **Toyota Corolla GLI** from car `Age` (`2020 - Year`) using Ordinary Least Squares (OLS).
- **Source File:** `pakistan_used_cars_clean.csv` (`20,484` total listings), filtered to **Corolla GLI**, **Cash** ads, **2005–2018**, and `Price_lakh` between **5 and 40** (`796` listings).

---

## Key Results Summary
| Stage / Metric | Value | Notes |
| :--- | :--- | :--- |
| **Correlation (`Age` vs `Price_lakh`)** | `-0.896` | Strong negative linear trend across `796` ads |
| **Train / Test Split (`random_state=42`)** | `636` / `160` | 80% train (`(636, 1)`), 20% test (`(160, 1)`) |
| **OLS Parameters (NumPy & sklearn)** | `b₁ ≈ -1.146`, `b₀ ≈ 23.967` | Verified identical via `np.isclose` (`True`) |
| **Test Metrics** | `MAE ≈ 1.185`, `RMSE ≈ 1.644`, `R² ≈ 0.845` | Train `R² ≈ 0.790` (no overfitting) |
| **Mean Baseline (Test)** | `MAE ≈ 3.504`, `R² ≈ -0.006` | Model cuts average error by ~`2.32` lakh |
| **Sample Predictions** | 2018: `~21.67` · 2015: `~18.24` · 2010: `~12.51` | 1995 (`Age=25`) gives `~ -4.68` lakh (invalid extrapolation) |

---

## Notebook Walkthrough
1. **Exploration & Split (Tasks 1–2):** Dataset filtering, summary stats, scatter plot, 2-D `X` / 1-D `y` setup, and 80/20 split.
2. **Model Training (Tasks 3–4):** Manual least squares calculation in NumPy on training data only, followed by `scikit-learn` `LinearRegression()` verification.
3. **Evaluation & Error Analysis (Tasks 5–6):** Manual vs. `sklearn` metrics, baseline comparison, train/test fitted line plot, residual plot, and top-5 absolute error inspection.
4. **Inference & Reflection (Tasks 7–8):** Target year predictions, extrapolation check on a 1995 model, and concise takeaway reflection.

---

## Pre-Submission Checklist
- Name and Roll No filled in the header cell
- All outputs labeled (`T1a`–`T7b`) and charts titled with axis labels
- Executed top-to-bottom via **Restart and Run All** before pushing
