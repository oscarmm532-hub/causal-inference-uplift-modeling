import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from uplift_engine import run_uplift_pipeline

st.set_page_config(
    page_title="Causal Inference & Uplift Modeling", page_icon="🎯", layout="wide"
)

st.title("🎯 Causal Inference & Uplift Modeling Engine (T-Learner & IPW)")
st.markdown(
    "Causal machine learning platform built with **Python**, **Scikit-Learn**,"
    " and **Streamlit** to estimate **Conditional Average Treatment Effects"
    " (CATE)**, isolate **Persuadable** customers, and eliminate wasted"
    " marketing spend on **Sure Things** and **Sleeping Dogs**."
)

with st.sidebar:
  st.header("Campaign Economics & Policy")
  target_pct = st.slider(
      "Top CATE Population Targeted (%)", min_value=10, max_value=100, value=35, step=5
  )
  margin_usd = st.number_input(
      "Net Margin per Incremental Conversion ($)", min_value=10.0, value=45.0, step=5.0
  )
  cost_usd = st.number_input(
      "Incentive / Coupon Cost per Targeted User ($)", min_value=1.0, value=8.0, step=1.0
  )

res = run_uplift_pipeline(
    target_fraction=target_pct / 100.0,
    margin_per_conversion=margin_usd,
    incentive_cost=cost_usd,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("IPW Debiased ATE", f"{res['ipw_ate']*100:+.2f}%")
m2.metric(
    f"Causal Targeting Profit (Top {target_pct}%)",
    f"${res['causal_net_profit']:,.2f}",
    f"{res['profit_gain']:+,.2f} vs. Mass Campaign",
)
m3.metric("Mass Campaign Profit (100%)", f"${res['mass_net_profit']:,.2f}")
m4.metric(
    "Incremental Conversions Captured",
    f"{res['causal_inc_conv']:.1f}",
    f"targeting {res['k_target']:,} of {res['n_test']:,} users",
)

st.divider()

col_left, col_right = st.columns([1.2, 1])

with col_left:
  st.subheader("1. Cumulative Uplift / Qini Curve (T-Learner vs. Random)")
  curve_df = res["curve_df"]
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.2), dpi=150)
  ax1.plot(
      curve_df["pct_targeted"],
      curve_df["t_learner_incremental"],
      color="#2563eb",
      linewidth=2.3,
      marker="o",
      markersize=4,
      label="T-Learner Causal Ranking (CATE)",
  )
  ax1.plot(
      curve_df["pct_targeted"],
      curve_df["random_targeting_incremental"],
      color="#64748b",
      linestyle="--",
      linewidth=1.8,
      label="Untargeted / Random Baseline",
  )
  ax1.axvline(
      target_pct,
      color="#16a34a",
      linestyle=":",
      linewidth=1.8,
      label=f"Selected Cutoff ({target_pct}%)",
  )
  ax1.set_xlabel("Percentage of Population Targeted (%)")
  ax1.set_ylabel("Cumulative Incremental Conversions")
  ax1.set_title("Incremental Gain by Causal Targeting Depth", fontsize=11, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig1)

with col_right:
  st.subheader("2. Predicted CATE Distribution & Quadrants")
  test_df = res["test_df"]
  fig2, ax2 = plt.subplots(figsize=(6.2, 4.2), dpi=150)
  ax2.hist(test_df["pred_cate"] * 100, bins=32, color="#1d4ed8", alpha=0.78, edgecolor="white")
  ax2.axvline(0, color="#dc2626", linestyle="--", linewidth=1.6, label="Zero Treatment Effect (CATE = 0)")
  ax2.set_xlabel("Estimated Individual Treatment Effect — CATE (%)")
  ax2.set_ylabel("Customer Count")
  ax2.set_title("Heterogeneous Treatment Effect Spread", fontsize=11, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

st.subheader("3. Causal Customer Archetypes Breakdown")
seg_df = res["segment_summary"].copy()
seg_df["avg_pred_cate"] = (seg_df["avg_pred_cate"] * 100).round(2)
seg_df["avg_true_cate"] = (seg_df["avg_true_cate"] * 100).round(2)

st.dataframe(
    seg_df.rename(
        columns={
            "causal_segment": "Causal Persona",
            "customers": "Customers",
            "avg_pred_cate": "Avg Predicted CATE (%)",
            "avg_true_cate": "Avg Ground-Truth CATE (%)",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
