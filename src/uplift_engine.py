import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def generate_causal_campaign_data(n_samples: int = 8000, seed: int = 42) -> pd.DataFrame:
  """Simula una campaña de marketing con 4 arquetipos causales y sesgo de selección."""
  rng = np.random.default_rng(seed)

  engagement_score = rng.normal(0.0, 1.0, size=n_samples)
  days_inactive = rng.exponential(scale=30.0, size=n_samples).clip(1, 180)
  past_orders = rng.poisson(lam=4.0, size=n_samples)
  price_sensitivity = rng.uniform(0.0, 1.0, size=n_samples)

  # Sesgo observacional: propensión real a recibir el tratamiento (T=1)
  propensity_logit = -0.35 + 0.55 * engagement_score - 0.008 * days_inactive + 0.25 * price_sensitivity
  true_propensity = 1.0 / (1.0 + np.exp(-propensity_logit))
  treatment = rng.binomial(1, true_propensity)

  # Resultados potenciales latentes Y(0) y Y(1)
  # 1. Sure Things: alto engagement y muchos pedidos -> compran con o sin cupón
  # 2. Persuadables: alta sensibilidad al precio e inactividad moderada -> efecto causal positivo fuerte
  # 3. Sleeping Dogs: muy activos pero sensibles a spam -> efecto causal negativo (-CATE)
  # 4. Lost Causes: muy inactivos y baja sensibilidad -> no compran nunca
  logit_y0 = -1.6 + 1.15 * engagement_score + 0.22 * past_orders - 0.018 * days_inactive
  cate_logit = (
      1.85 * price_sensitivity
      + 0.015 * np.clip(days_inactive - 15, 0, 90)
      - 0.95 * np.maximum(engagement_score, 0)
      - 0.65
  )
  logit_y1 = logit_y0 + cate_logit

  p_y0 = 1.0 / (1.0 + np.exp(-logit_y0))
  p_y1 = 1.0 / (1.0 + np.exp(-logit_y1))
  true_cate = p_y1 - p_y0

  y0 = rng.binomial(1, p_y0)
  y1 = rng.binomial(1, p_y1)
  observed_outcome = np.where(treatment == 1, y1, y0)

  return pd.DataFrame({
      "engagement_score": np.round(engagement_score, 3),
      "days_inactive": np.round(days_inactive, 1),
      "past_orders": past_orders,
      "price_sensitivity": np.round(price_sensitivity, 3),
      "treatment": treatment,
      "outcome": observed_outcome,
      "true_cate": true_cate,
  })


def run_uplift_pipeline(
    target_fraction: float = 0.35,
    margin_per_conversion: float = 45.0,
    incentive_cost: float = 8.0,
):
  """Entrena un T-Learner (CATE), estima Propensity Scores (IPW) y simula ROI causal."""
  df = generate_causal_campaign_data()
  features = ["engagement_score", "days_inactive", "past_orders", "price_sensitivity"]

  train_df, test_df = train_test_split(df, test_size=0.35, random_state=42)
  train_df = train_df.copy()
  test_df = test_df.copy()

  # 1. Estimación de Propensity Score P(T=1 | X) para ponderación IPW
  prop_model = LogisticRegression(random_state=42)
  prop_model.fit(train_df[features], train_df["treatment"])
  e_test = np.clip(prop_model.predict_proba(test_df[features])[:, 1], 0.05, 0.95)
  test_df["propensity_score"] = e_test

  # ATE global ajustado por Inverse Probability Weighting (IPW)
  t_vec = test_df["treatment"].values
  y_vec = test_df["outcome"].values
  ipw_ate = float(
      np.mean((t_vec * y_vec) / e_test - ((1 - t_vec) * y_vec) / (1 - e_test))
  )

  # 2. T-Learner Meta-Learner: dos modelos separados para mu_1(X) y mu_0(X)
  treated_train = train_df[train_df["treatment"] == 1]
  control_train = train_df[train_df["treatment"] == 0]

  model_t1 = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42)
  model_t0 = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42)

  model_t1.fit(treated_train[features], treated_train["outcome"])
  model_t0.fit(control_train[features], control_train["outcome"])

  mu1_hat = model_t1.predict_proba(test_df[features])[:, 1]
  mu0_hat = model_t0.predict_proba(test_df[features])[:, 1]
  test_df["pred_cate"] = mu1_hat - mu0_hat

  # Clasificar clientes en los 4 cuadrantes causales según CATE estimado
  conditions = [
      test_df["pred_cate"] >= 0.08,
      (test_df["pred_cate"] > -0.03) & (test_df["pred_cate"] < 0.08) & (mu0_hat >= 0.35),
      test_df["pred_cate"] <= -0.03,
  ]
  choices = ["Persuadables (+Uplift)", "Sure Things (Zero Lift)", "Sleeping Dogs (-Uplift)"]
  test_df["causal_segment"] = np.select(conditions, choices, default="Lost Causes (Low Conv)")

  # 3. Curva acumulada de Uplift / Qini ordenada por CATE predicho descendente
  ranked = test_df.sort_values(by="pred_cate", ascending=False).reset_index(drop=True)
  n_test = len(ranked)
  fractions = np.linspace(0.05, 1.0, 20)

  uplift_curve_gains = []
  random_curve_gains = []
  total_treated = ranked["treatment"].sum()
  total_control = n_test - total_treated
  overall_lift = (
      ranked[ranked["treatment"] == 1]["outcome"].mean()
      - ranked[ranked["treatment"] == 0]["outcome"].mean()
  )

  for frac in fractions:
    k = int(np.ceil(frac * n_test))
    sub = ranked.iloc[:k]
    n_t = sub["treatment"].sum()
    n_c = k - n_t
    if n_t > 0 and n_c > 0:
      inc_rate = sub[sub["treatment"] == 1]["outcome"].mean() - sub[sub["treatment"] == 0]["outcome"].mean()
      incremental_conversions = inc_rate * k
    else:
      incremental_conversions = 0.0
    uplift_curve_gains.append(incremental_conversions)
    random_curve_gains.append(overall_lift * k)

  curve_df = pd.DataFrame({
      "pct_targeted": fractions * 100,
      "t_learner_incremental": uplift_curve_gains,
      "random_targeting_incremental": random_curve_gains,
  })

  # 4. Simulación financiera: Targeting Causal (Top X%) vs. Campaña Masiva (100%)
  k_target = int(np.ceil(target_fraction * n_test))
  targeted_sub = ranked.iloc[:k_target]
  causal_inc_conv = float(targeted_sub["true_cate"].sum())
  causal_net_profit = causal_inc_conv * margin_per_conversion - (k_target * incentive_cost)

  mass_inc_conv = float(ranked["true_cate"].sum())
  mass_net_profit = mass_inc_conv * margin_per_conversion - (n_test * incentive_cost)

  segment_summary = (
      test_df.groupby("causal_segment", as_index=False)
      .agg(
          customers=("outcome", "count"),
          avg_pred_cate=("pred_cate", "mean"),
          avg_true_cate=("true_cate", "mean"),
      )
      .sort_values(by="avg_pred_cate", ascending=False)
  )

  return {
      "test_df": test_df,
      "curve_df": curve_df,
      "segment_summary": segment_summary,
      "ipw_ate": ipw_ate,
      "k_target": k_target,
      "n_test": n_test,
      "causal_inc_conv": causal_inc_conv,
      "causal_net_profit": causal_net_profit,
      "mass_inc_conv": mass_inc_conv,
      "mass_net_profit": mass_net_profit,
      "profit_gain": causal_net_profit - mass_net_profit,
  }


if __name__ == "__main__":
  res = run_uplift_pipeline()
  print(f"IPW Adjusted ATE: {res['ipw_ate']*100:+.2f}%")
  print(f"Causal Targeting Profit: ${res['causal_net_profit']:,.2f} vs. Mass Campaign: ${res['mass_net_profit']:,.2f}")
  print("\nCausal Segments:\n", res["segment_summary"].to_string(index=False))
