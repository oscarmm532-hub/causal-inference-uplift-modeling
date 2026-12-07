# Causal Inference & Uplift Modeling Engine (T-Learner & IPW)

A causal machine learning platform built with **Python**, **Scikit-Learn**, **Matplotlib**, and **Streamlit** that estimates **Conditional Average Treatment Effects (CATE)** using a **T-Learner meta-learner**, corrects observational selection bias via **Inverse Probability Weighting (IPW)**, and optimizes marketing ROI through **Uplift / Qini** targeting curves.

🚀 **Live Demo:** [Try the Causal Uplift Simulator Here](https://oscar-causal-uplift.streamlit.app/)

## Causal Architecture
```mermaid
flowchart LR
    A[Observational Campaign Data<br/>Covariates X • Treatment T • Outcome Y] --> B[Propensity Score Model<br/>IPW Debiased Global ATE]
    A --> C[T-Learner Meta-Learner<br/>μ₁(X) Treated vs. μ₀(X) Control]
    C --> D[CATE & Causal Quadrants<br/>Persuadables • Sure Things • Sleeping Dogs]
    D --> E[Streamlit ROI Optimizer<br/>Cumulative Uplift Curve & Net Profit]
```

## Project Structure
* `src/uplift_engine.py` — Simulates confounded treatment assignment, fits a logistic propensity model for IPW average treatment effect estimation, trains dual Gradient Boosting models (`T-Learner`) to predict individual $\text{CATE}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$, ranks customers into causal archetypes, and computes cumulative Uplift curves.
* `app.py` — Interactive Streamlit dashboard for adjusting targeting depth, unit margin, and incentive cost to compare causal targeting profit against mass-campaign baselines.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Selection Bias Correction (IPW):** Estimates propensity scores $e(x) = P(T=1 \mid X=x)$ to compute an unbiased Horvitz–Thompson / IPW Average Treatment Effect from non-randomized observational logs.
* **Heterogeneous Treatment Effects (CATE):** Separates customers into four actionable causal personas—targeting high-lift **Persuadables** while excluding zero-lift **Sure Things** and negative-lift **Sleeping Dogs**.
* **Economics-Driven Policy Optimization:** Links cumulative Uplift curves directly to unit conversion margin and coupon cost to find the profit-maximizing targeting threshold.

<img width="928" height="394" alt="image" src="https://github.com/user-attachments/assets/18ae17ef-6f28-4789-b407-84d4dc6de3a6" />
