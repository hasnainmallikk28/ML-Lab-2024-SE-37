# Lab 06 · Multiple Linear Regression (`CS-3105`)

**Student:** Hasnain Malik (`2024-SE-37`)  
**Course:** CS-3105 · Machine Learning Lab  
**Instructor:** Engr. Muhammad Awais  
**Notebook:** `ML-Lab-2024-SE-37/Lab06/Lab06.ipynb`

---

## Overview
This lab extends simple linear regression (Lab 05) to **multiple linear regression** on cleaned OLX Pakistan used-car listings (`pakistan_used_cars_clean.csv`):
1. **Part A (Tasks 1–3 · Corolla GLI):** Models `Price_lakh` using two numeric features (`Age` and `KM_k`), solves the normal equation $b = (X^T X)^{-1} X^T y$ in NumPy alongside `scikit-learn`'s `LinearRegression`, and compares single- vs. two-feature models.
2. **Part B (Tasks 4–7 · Six Popular Cars):** Models `Price_lakh` across six car models using one-hot encoding (`drop_first=True`), `Age`, `KM_k`, and binary `CNG`, evaluates simple vs. full models on a shared 80/20 test split, inspects residuals and largest errors, and predicts prices for new listings[cite: 2, 3].

---

## Key Results Summary

### Part A · Corolla GLI Cash Ads (`2005–2018`, `Price_lakh` `5–40`, `KMs Driven` `1,000–300,000`)
- **Filtered Dataset & Split (`random_state=42`):** `719` listings → `575` train (`(575, 2)`) and `144` test (`(144, 2)`)[cite: 3].
- **Correlations:** `Age` vs. `Price_lakh` has the strongest negative correlation (`r ≈ -0.89`), `KM_k` vs. `Price_lakh` is `r ≈ -0.68`, and `Age` vs. `KM_k` is `r ≈ 0.69`.
- **Normal Equation (`NumPy` vs. `scikit-learn`):** `b ≈ [23.6805, -0.9899, -0.0115]` (`[b₀, b_Age, b_KM_k]`), verified identical with `np.allclose` (`True`)[cite: 3].
- **Feature Comparison (Same Split):**
  - `Age` only: `Test MAE ≈ 1.054`, `Test R² ≈ 0.874`
  - `KM_k` only: `Test MAE ≈ 2.100`, `Test R² ≈ 0.440`
  - `Age + KM_k`: `Test MAE ≈ 1.033`, `Test R² ≈ 0.876` (adding `KM_k` helps only slightly because `Age` and `KM_k` are correlated)[cite: 3].

### Part B · Six Popular Models (`Cash`, `2005–2018`, `Petrol`/`CNG`, `Price_lakh` `1–40`, `KMs Driven` `1,000–300,000`)
- **Filtered Dataset & Split (`random_state=42`):** `3,828` listings (`Cultus VXR`: `1,107`, `Alto`: `971`, `Corolla GLI`: `724`, `Mehran VXR`: `422`, `Civic`: `318`, `City IVTEC`: `286`), split into `3,062` train and `766` test rows.
- **One-Hot Encoding:** `pd.get_dummies(..., columns=["Model"], drop_first=True, dtype=int)` keeps `Alto` as the baseline (`all-zero` `Model_` indicators)[cite: 2, 3].
- **Full Model Coefficients (Intercept `≈ 14.4986`):**
  - Numeric/Fuel: `Age ≈ -0.6786`, `KM_k ≈ -0.0118`, `CNG ≈ -0.1022`
  - Model vs. `Alto`: `Model_Civic ≈ +8.9331`, `Model_Corolla GLI ≈ +6.8303`, `Model_City IVTEC ≈ +5.2120`, `Model_Cultus VXR ≈ +0.2580`, `Model_Mehran VXR ≈ -2.9758`[cite: 3].
- **Simple (`Age` only) vs. Multiple (`All features`, `8` features) on the Same `766` Test Ads:**

| Model | Features | Test MAE (lakh) | Test RMSE (lakh) | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| **Age only** | `1` | `3.0805` | `3.8780` | `0.5389` |
| **All features** | `8` | `1.2432` | `1.8309` | `0.8972` |

- **New Listing Predictions (`reindex` aligned):**
  - `2016 Civic` (`60,000 km`, `Petrol`): `~11.08` lakh
  - `2012 Mehran VXR` (`90,000 km`, `CNG`): `~4.93` lakh
  - `2017 Cultus VXR` (`30,000 km`, `Petrol`): `~12.37` lakh[cite: 2, 3]

---

## Notebook Structure
- **Tasks 1–3:** Corolla GLI filtering, `KM_k`, correlations, scatter plots, normal equation vs. `LinearRegression`, and feature subset comparison[cite: 2].
- **Tasks 4–7:** Six-car filtering and summaries, one-hot encoding + shared split, simple vs. full model evaluation, residual analysis, top-5 largest errors, and new-car predictions[cite: 2].
- **Task 8:** Concise reflection covering multiple regression vs. Lab 05, `"holding other features fixed"`, dropping one dummy column, and when to report `MAE` vs. `R²`[cite: 2].

---

## Submission Checklist
- Header populated with student name (**Hasnain Malik**) and roll number (**2024-SE-37**)[cite: 2, 3]
- All outputs labeled (`T1a`–`T7c`) and all plots titled with labeled axes[cite: 2, 3]
- Executed end-to-end via **Restart and Run All** and uploaded to `ML-Lab-2024-SE-37/Lab06/Lab06.ipynb`[cite: 2, 3]
