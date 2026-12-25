<div align="center">

<img src="assets/hero_banner.png" alt="Taming the Curve Banner" width="100%"/>

# Taming the Curve
### *Bias–Variance Trade-off & Regularization — Powered by Ridge ($L_2$) & Lasso ($L_1$)*

[![Python](https://img.shields.io/badge/Python-3.10%2B-9F1239?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Ridge%20%26%20Lasso-1D4ED8?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Lasso R2](https://img.shields.io/badge/Degree--10%20Lasso%20R%C2%B2-0.8855-D97706?style=for-the-badge)](#actual-results--visual-diagnostics)
[![Sparsity](https://img.shields.io/badge/Weights%20Zeroed-8%20of%2010-9F1239?style=for-the-badge)](#actual-results--visual-diagnostics)

*Visualizing polynomial overfitting, measuring out-of-sample bias–variance curves, and taming high-degree variance through $L_2$ weight shrinkage and $L_1$ sparsity.*

</div>

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Regularization Mechanics: Ridge vs. Lasso](#regularization-mechanics-ridge-vs-lasso)
- [Synthetic Signal & Experimental Setup](#synthetic-signal--experimental-setup)
- [Actual Results & Visual Diagnostics](#actual-results--visual-diagnostics)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Objectives

High-capacity models can memorize training noise while failing on unseen data. **Taming the Curve** ([`notebooks/regularization_bias_variance.ipynb`](notebooks/regularization_bias_variance.ipynb)) turns the bias–variance trade-off into a controlled experiment:

1. **Part 1 — Visual Intuition ($n = 20$):** Contrasts Polynomial Degrees `1`, `2`, and `10` on $y = 2x + 3 + \epsilon$ to show underfitting vs. oscillatory overfitting.
2. **Part 2 — Proper Validation Curve ($n = 60$, 70/30 Split):** Tracks **Train RMSE** vs. **Test RMSE** across polynomial degrees `1..10`.
3. **Part 3 — Taming Degree-10 Overfitting:** Applies `StandardScaler` + **Ridge ($L_2$)** and **Lasso ($L_1$)** across $\alpha \in \{0.001, 0.01, 0.1, 1.0, 10.0, 100.0\}$ directly onto the overfitting Degree-10 polynomial.

---

## Regularization Mechanics: Ridge vs. Lasso

```mermaid
flowchart LR
    A["Overfitting Degree-10<br/>Polynomial Features<br/>(x¹, x², ..., x¹⁰)"] --> B["StandardScaler<br/>(Fit on Train Only)"]
    B --> C["Unregularized OLS<br/>Test RMSE: 3.0354"]
    B --> D["Ridge (L2 Penalty)<br/>+ α Σ wⱼ²<br/>Smooth Shrinkage"]
    B --> E["Lasso (L1 Penalty)<br/>+ α Σ |wⱼ|<br/>Exact Feature Sparsity"]
    D --> F["Best Ridge (α=1.0)<br/>Test RMSE: 2.4868 | R²: 0.8835"]
    E --> G["Best Lasso (α=0.1)<br/>Test RMSE: 2.4648 | R²: 0.8855<br/>8/10 Weights Zeroed"]

    style A fill:#1F2937,color:#fff,stroke:#9F1239
    style C fill:#9F1239,color:#fff,stroke:#1F2937
    style D fill:#1D4ED8,color:#fff,stroke:#1F2937
    style E fill:#D97706,color:#111,stroke:#1F2937
    style G fill:#0D9488,color:#fff,stroke:#1F2937
```

---

## Synthetic Signal & Experimental Setup

* **True Data-Generating Process:** $y = 2x + 3 + \epsilon$ with $\epsilon \sim \mathcal{N}(0, 3^2)$, `seed = 42`, $x \in [0, 10]$.
* **Why This Signal?** Because the true underlying relationship is strictly degree-1 linear, polynomial terms $x^2 \dots x^{10}$ are pure nuisance capacity — creating an ideal testbed to observe whether regularization suppresses spurious high-order terms.

---

## Actual Results & Visual Diagnostics

### Polynomial Complexity Sweep (70/30 Split, $n=60$)

* **Degree 1 (True Complexity):** Train RMSE = `2.2944` | **Test RMSE = `2.4136`** | Test $R^2$ = **`0.8903`**
* **Degree 10 (Unregularized OLS):** Train RMSE = `2.0150` | **Test RMSE = `3.0354`** | Test $R^2$ = `0.8264` *(lowest train error, worst generalization)*

### Taming the Degree-10 Polynomial with Regularization

| Estimator | Optimal $\alpha$ | Test RMSE | Test MAE | Test $R^2$ | Zero Weights (/10) | $L_2$ Norm $\|w\|_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unregularized OLS (Deg-10)** | `0` | `3.0354` | — | `0.8264` | `0` | — |
| **Ridge ($L_2$, Deg-10)** | `1.0` | `2.4868` | `2.0405` | `0.8835` | `0` | `5.8327` |
| **Lasso ($L_1$, Deg-10)** | **`0.1`** | **`2.4648`** | **`1.9830`** | **`0.8855`** | **`8 / 10`** | `5.8758` |

>Note: Excessive $L_1$ regularization (`alpha >= 10.0`) over-penalizes all 10 weights to zero (`Test R² = -0.0056`), illustrating how too much regularization causes **underfitting**.

<div align="center">
  <img src="assets/underfit_vs_overfit.png" alt="Underfitting vs Overfitting" width="88%"/>
  <br/><sub><i>Figure 1: On n = 20 samples, Degree-10 polynomial regression violently oscillates through noise spikes while Degree-1 tracks the underlying trend.</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/bias_variance_tradeoff.png" alt="Bias-Variance Validation Curve" width="88%"/>
  <br/><sub><i>Figure 2: Train RMSE falls monotonically with polynomial degree, while Test RMSE climbs from <code>2.41</code> (Degree 1) to <code>3.04</code> (Degree 10).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/ridge_vs_lasso_regularization.png" alt="Ridge vs Lasso Regularization" width="96%"/>
  <br/><sub><i>Figure 3: Test RMSE across α (left), smoothed Degree-10 predictions (center), and L2 shrinkage vs. L1 exact sparsity zeroing 8 of 10 polynomial weights (right).</i></sub>
</div>

---

## Installation & Execution

```bash
git clone https://github.com/Hadjerkhaw/taming-the-curve.git
cd taming-the-curve
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/regularization_bias_variance.ipynb
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Adding `Lasso(alpha=0.1)` or `Ridge(alpha=1.0)` to an overfitting Degree-10 polynomial reduced Test RMSE by nearly **19%** (`3.0354` → `2.4648`) and raised Test $R^2$ from `0.8264` to **`0.8855`**. Lasso additionally identified and eliminated **8 of 10** unnecessary polynomial weights.
* **Limitations:** Experiments use synthetic 1D data with homoscedastic Gaussian noise and a single 70/30 split rather than cross-validated $\alpha$ selection (`RidgeCV` / `LassoCV`).
* **Future Improvements:** Compare `ElasticNet` ($L_1 + L_2$) alongside `RidgeCV` / `LassoCV` on real-world multicollinear datasets (such as California Housing or Boston-style tabular predictors).
