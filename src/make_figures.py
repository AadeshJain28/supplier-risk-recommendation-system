"""Regenerate every figure used in the course report.

Run from anywhere:   python src/make_figures.py
Outputs are written to reports/figures/ and a summary of the derived
statistics is written to reports/figures/stats.json.
"""
import os, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "figures"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.0)
PAL = "viridis"

df = pd.read_csv(BASE / "target_supplier_data_refined_new.csv")
for c in ["Order_Date", "Delivery_Date"]:
    df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")
assert df["Order_Date"].isna().sum() == 0, "date parse failure"
raw = pd.read_csv(RAW / "procurement_kpi_dataset.csv")
plan = pd.read_csv(BASE / "supplier_selection_plan_final.csv")

stats = {}

# ---------- Fig 1: raw data quality (missingness + status mix) ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
miss = raw.isnull().sum()
miss = miss[miss > 0].sort_values(ascending=False)
sns.barplot(x=miss.values, y=miss.index, ax=ax[0], palette=PAL, hue=miss.index, legend=False)
for i, v in enumerate(miss.values):
    ax[0].text(v + 2, i, f"{v} ({v/len(raw)*100:.1f}%)", va="center", fontsize=9)
ax[0].set_xlim(0, miss.max() * 1.45)
ax[0].set_ylabel(""); ax[0].set_title("Missing values in raw dataset (n=777)")
ax[0].set_xlabel("Count of missing records")

st = raw["Order_Status"].str.strip().str.lower().value_counts()
sns.barplot(x=st.values, y=st.index, ax=ax[1], palette=PAL, hue=st.index, legend=False)
for i, v in enumerate(st.values):
    ax[1].text(v + 3, i, str(v), va="center", fontsize=9)
ax[1].set_xlim(0, st.max() * 1.25)
ax[1].set_ylabel(""); ax[1].set_title("Order status distribution (standardised)")
ax[1].set_xlabel("Purchase orders")
plt.tight_layout(); plt.savefig(OUT / "01_data_quality.png", dpi=200); plt.close()
stats["missing"] = miss.to_dict(); stats["status"] = st.to_dict()

# ---------- Fig 2: risk class distribution + continuous risk histogram ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
lab = {0: "Low (0)", 1: "Medium (1)", 2: "High (2)"}
rc = df["Risk_Score_Categorical"].value_counts().sort_index()
sns.barplot(x=[lab[i] for i in rc.index], y=rc.values, ax=ax[0], palette=PAL, hue=[lab[i] for i in rc.index], legend=False)
for i, v in enumerate(rc.values):
    ax[0].text(i, v + 5, f"{v}\n({v/len(df)*100:.1f}%)", ha="center", fontsize=9)
ax[0].set_ylim(0, rc.max() * 1.28)
ax[0].set_xlabel(""); ax[0].set_title("Categorical risk label distribution (n=776)")
ax[0].set_ylabel("Purchase orders")

sns.histplot(df["Risk_Score_Continuous"].dropna(), bins=30, ax=ax[1], color="#3b7dd8", kde=True)
ax[1].axvline(df["Risk_Score_Continuous"].mean(), color="crimson", ls="--",
              label=f"mean = {df['Risk_Score_Continuous'].mean():.3f}")
ax[1].legend()
ax[1].set_title("Continuous composite risk score")
ax[1].set_xlabel("Risk score (0-1)")
plt.tight_layout(); plt.savefig(OUT / "02_risk_distribution.png", dpi=200); plt.close()
stats["risk_counts"] = rc.to_dict()

# ---------- Fig 3: supplier risk profile heatmap ----------
prof = df.groupby("Supplier").agg(
    Defect_Rate=("Defect_Rate", "mean"),
    Rolling_Defect=("Rolling_Defect_Rate", "mean"),
    Days_to_Deliver=("Days_to_Deliver", "mean"),
    On_Time_Rate=("On_Time_Delivery", "mean"),
    Cost_Savings=("Cost_Savings", "mean"),
    Risk_Score=("Risk_Score_Continuous", "mean"),
)
znorm = (prof - prof.min()) / (prof.max() - prof.min())
# invert columns where a HIGH value is GOOD, so red always marks the worse end
for _c in ["On_Time_Rate", "Cost_Savings"]:
    znorm[_c] = 1 - znorm[_c]
fig, ax = plt.subplots(figsize=(8.6, 3.4))
sns.heatmap(znorm, annot=prof.round(3), fmt="", cmap="RdYlGn_r", cbar_kws={"label": "min-max normalised"}, ax=ax,
            linewidths=.5, annot_kws={"size": 9})
ax.set_title("Supplier performance profile (cell text = raw mean, colour = normalised)")
ax.set_ylabel("")
plt.tight_layout(); plt.savefig(OUT / "03_supplier_profile.png", dpi=200); plt.close()
stats["profile"] = prof.round(4).to_dict()

# ---------- Fig 4: feature correlation heatmap ----------
cols = ["Quantity", "Unit_Price", "Negotiated_Price", "Defective_Units", "Days_to_Deliver",
        "Defect_Rate", "Cost_Savings", "Rolling_Defect_Rate", "Rolling_Delivery_Time",
        "On_Time_Delivery", "Seasonal_Trend", "Risk_Score_Continuous", "Risk_Score_Categorical"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(7.4, 5.6))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
            linewidths=.4, annot_kws={"size": 9}, cbar_kws={"label": "Pearson r"})
ax.set_title("Feature correlation matrix", fontsize=13)
ax.tick_params(labelsize=10)
plt.tight_layout(); plt.savefig(OUT / "04_correlation_matrix.png", dpi=200); plt.close()
stats["corr_risk"] = corr["Risk_Score_Continuous"].round(3).to_dict()

# ---------- Fig 5: confusion matrices (baseline vs tuned) ----------
cm_base = np.array([[20, 0, 0], [1, 25, 3], [5, 6, 41]])
cm_tuned = np.array([[20, 0, 0], [0, 26, 3], [6, 6, 40]])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for a, cm, t in zip(ax, [cm_base, cm_tuned],
                    ["Baseline RF (100 trees) - 85.15%", "Tuned RF (GridSearchCV) - 85.15%"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["Low", "Med", "High"], yticklabels=["Low", "Med", "High"])
    a.set_title(t, fontsize=10); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
plt.tight_layout(); plt.savefig(OUT / "05_confusion_matrices.png", dpi=200); plt.close()

# ---------- Fig 6: precision / recall by class ----------
metrics = pd.DataFrame({
    "Class": ["Low", "Medium", "High"] * 2,
    "Metric": ["Precision"] * 3 + ["Recall"] * 3,
    "Value": [0.7692, 0.8125, 0.9302, 1.0000, 0.8966, 0.7692],
})
fig, ax = plt.subplots(figsize=(7.2, 3.4))
sns.barplot(data=metrics, x="Class", y="Value", hue="Metric", palette=["#3b7dd8", "#f0a30a"], ax=ax)
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=9, padding=2)
ax.set_ylim(0, 1.15); ax.axhline(0.8515, color="crimson", ls="--", lw=1, label="Overall accuracy 0.8515")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("Tuned Random Forest - per-class precision and recall (test set, n=101)")
plt.tight_layout(); plt.savefig(OUT / "10_precision_recall.png", dpi=200); plt.close()

# ---------- Fig 7: monthly defect-rate series + ARIMA forecasts ----------
d = df.copy()
d["Month"] = d["Order_Date"].dt.to_period("M").dt.to_timestamp()
ts = d.groupby(["Supplier", "Month"])["Defect_Rate"].mean().reset_index()
fc = {  # first-3-month ARIMA(1,1,1) forecasts from the tuned pipeline
    "Alpha_Inc": [0.02900, 0.03103, 0.03149],
    "Beta_Supplies": [0.11116, 0.10667, 0.10520],
    "Delta_Logistics": [0.15945, 0.16285, 0.16320],
    "Epsilon_Group": [0.03307, 0.03460, 0.03514],
    "Gamma_Co": [0.05295, 0.05299, 0.05300],
}
fig, ax = plt.subplots(figsize=(9.6, 4.0))
colors = sns.color_palette("tab10", 5)
last = ts["Month"].max()
fdates = pd.date_range(last + pd.offsets.MonthBegin(1), periods=3, freq="MS")
for (sup, g), c in zip(ts.groupby("Supplier"), colors):
    ax.plot(g["Month"], g["Defect_Rate"], marker="o", ms=3, lw=1.2, color=c, label=sup)
    ax.plot(fdates, fc[sup], ls="--", marker="s", ms=4, color=c, alpha=.9)
ax.axvline(last, color="grey", ls=":", lw=1)
ax.text(last, ax.get_ylim()[1] * .96, " forecast horizon", fontsize=8, color="grey")
ax.set_title("Monthly mean defect rate by supplier with 3-month ARIMA(1,1,1) forecast (dashed)")
ax.set_ylabel("Defect rate"); ax.set_xlabel("")
ax.legend(fontsize=8, ncol=5, loc="upper left")
plt.tight_layout(); plt.savefig(OUT / "06_arima_forecasts.png", dpi=200); plt.close()

# ---------- Fig 8: ARIMA validation MAE ----------
mae = pd.Series({"Alpha_Inc": 0.0372, "Beta_Supplies": 0.0072, "Delta_Logistics": 0.0255,
                 "Epsilon_Group": 0.0088, "Gamma_Co": 0.0033}).sort_values()
lb = {"Alpha_Inc": 0.997, "Beta_Supplies": 0.819, "Delta_Logistics": 0.493,
      "Epsilon_Group": 0.666, "Gamma_Co": 0.976}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
sns.barplot(x=mae.values, y=mae.index, palette=PAL, hue=mae.index, legend=False, ax=ax[0])
ax[0].bar_label(ax[0].containers[0], fmt="%.4f", fontsize=9, padding=3)
ax[0].set_xlim(0, mae.max() * 1.35); ax[0].set_ylabel(""); ax[0].set_title("ARIMA validation MAE (Apr-Sep 2023)")
ax[0].set_xlabel("Mean absolute error (defect rate)")
lbs = pd.Series(lb).loc[mae.index]
sns.barplot(x=lbs.values, y=lbs.index, palette="crest", hue=lbs.index, legend=False, ax=ax[1])
ax[1].axvline(0.05, color="crimson", ls="--", lw=1, label="p = 0.05")
ax[1].bar_label(ax[1].containers[0], fmt="%.3f", fontsize=9, padding=3)
ax[1].set_xlim(0, 1.2); ax[1].legend(fontsize=8)
ax[1].set_ylabel(""); ax[1].set_title("Ljung-Box p-value (lag 10) - residual whiteness")
ax[1].set_xlabel("p-value")
plt.tight_layout(); plt.savefig(OUT / "11_arima_validation.png", dpi=200); plt.close()

# ---------- Fig 9: allocation heatmap ----------
alloc = plan.pivot_table(index="Supplier", columns="Category", values="Quantity", aggfunc="sum").fillna(0)
order_c = ["Electronics", "MRO", "Office Supplies", "Packaging", "Raw Materials"]
alloc = alloc.reindex(columns=[c for c in order_c if c in alloc.columns]).fillna(0)
for c in order_c:
    if c not in alloc.columns:
        alloc[c] = 0.0
alloc = alloc[order_c]
fig, ax = plt.subplots(figsize=(8.4, 3.2))
sns.heatmap(alloc, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=.5, ax=ax,
            cbar_kws={"label": "Allocated quantity (scaled units)"}, annot_kws={"size": 9})
ax.set_title("Optimal supplier x category allocation (LP solution)")
ax.set_ylabel("")
plt.tight_layout(); plt.savefig(OUT / "07_allocation_heatmap.png", dpi=200); plt.close()
stats["alloc"] = alloc.round(4).to_dict()

# ---------- Fig 10: demand vs fulfilled vs unmet ----------
demand = {"Electronics": 5.8527, "MRO": 9.3997, "Office Supplies": 7.3366,
          "Packaging": 6.7173, "Raw Materials": 5.3881}
unmet = {"Electronics": 0.0, "MRO": 3.6326, "Office Supplies": 0.0,
         "Packaging": 6.7173, "Raw Materials": 1.8646}
cat = order_c
ful = [demand[c] - unmet[c] for c in cat]
un = [unmet[c] for c in cat]
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
x = np.arange(len(cat))
ax[0].bar(x, ful, label="Fulfilled", color="#2a9d8f")
ax[0].bar(x, un, bottom=ful, label="Unmet", color="#e76f51")
for i, c in enumerate(cat):
    ax[0].text(i, demand[c] + .18, f"{demand[c]:.2f}", ha="center", fontsize=8.5)
ax[0].set_xticks(x); ax[0].set_xticklabels(cat, rotation=18, ha="right", fontsize=8.5)
ax[0].set_ylabel("Demand (scaled units)"); ax[0].legend(fontsize=8)
ax[0].set_ylim(0, max(demand.values()) * 1.22)
ax[0].set_title("Demand coverage by category")

cap = {"Alpha_Inc": 4.2228, "Beta_Supplies": 5.6953, "Delta_Logistics": 3.5235,
       "Epsilon_Group": 4.1935, "Gamma_Co": 4.8448}
used = alloc.sum(axis=1).to_dict()
sup = list(cap.keys())
w = .38
ax[1].bar(np.arange(len(sup)) - w / 2, [cap[s] for s in sup], w, label="Available capacity", color="#8ecae6")
ax[1].bar(np.arange(len(sup)) + w / 2, [used.get(s, 0) for s in sup], w, label="Allocated", color="#023047")
ax[1].set_xticks(np.arange(len(sup))); ax[1].set_xticklabels(sup, rotation=18, ha="right", fontsize=8.5)
ax[1].legend(fontsize=8); ax[1].set_ylabel("Scaled units")
ax[1].set_title("Supplier capacity utilisation")
plt.tight_layout(); plt.savefig(OUT / "08_demand_coverage.png", dpi=200); plt.close()

util = {s: used.get(s, 0) / cap[s] * 100 for s in sup}
stats["utilisation_pct"] = {k: round(v, 1) for k, v in util.items()}
stats["total_demand"] = round(sum(demand.values()), 4)
stats["total_unmet"] = round(sum(unmet.values()), 4)
stats["service_level_pct"] = round((1 - sum(unmet.values()) / sum(demand.values())) * 100, 2)

# ---------- Fig 11: cost comparison of scenarios ----------
names = ["Variant A\n(untuned RF, 69 eligible rows)", "Variant B\n(tuned RF, 58 eligible rows)"]
fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.6))
sns.barplot(x=names, y=[210.41, 182.76], palette=["#adb5bd", "#2a9d8f"], hue=names, legend=False, ax=ax[0])
[ax[0].bar_label(c, fmt="%.2f", fontsize=10, padding=3) for c in ax[0].containers]
ax[0].set_ylim(0, 250); ax[0].set_ylabel("LP objective (scaled cost units)")
ax[0].annotate("-13.1%", xy=(1, 218), fontsize=11, color="#2a9d8f", ha="center", weight="bold")
ax[0].set_xlabel(""); ax[0].set_title("Allocation cost of the two pipeline variants", fontsize=10.5)
ax[0].tick_params(axis="x", labelsize=8.5)

sl = [76.90, 64.79]
sns.barplot(x=names, y=sl, palette=["#adb5bd", "#e76f51"], hue=names, legend=False, ax=ax[1])
[ax[1].bar_label(c, fmt="%.1f%%", fontsize=10, padding=3) for c in ax[1].containers]
ax[1].set_ylim(0, 100); ax[1].set_ylabel("Demand served (% of total)")
ax[1].annotate("-12.1 pp", xy=(1, 87), fontsize=11, color="#e76f51", ha="center", weight="bold")
ax[1].set_xlabel(""); ax[1].set_title("Service level achieved by the same variants", fontsize=10.5)
ax[1].tick_params(axis="x", labelsize=8.5)
plt.tight_layout(); plt.savefig(OUT / "09_cost_service_tradeoff.png", dpi=200); plt.close()

with open(OUT / "stats.json", "w") as f:
    json.dump(stats, f, indent=1, default=str)
print(json.dumps(stats, indent=1, default=str)[:4000])
print("\nFigures written to", OUT)
