# Cost-Optimal Supplier Risk Recommendation System

A decision-support system for procurement that couples **predictive risk modelling** with **prescriptive cost optimisation**. It classifies purchase orders into risk bands with a Random Forest, forecasts each supplier's defect rate with ARIMA, and then solves a linear program that allocates demand across suppliers subject to capacity, coverage and risk constraints.

Built as a course project for *Quantitative Supply Chain Models* (Jan–May 2025).

📄 **[Full course report](reports/Supplier_Risk_Recommendation_System_Course_Report.docx)** — methodology, results and a critique of the limitations.

---

## Why this exists

Two suppliers quoting the same unit price can differ enormously in how many units arrive defective and how often an order is cancelled. In this dataset the correlation between price and risk is essentially zero (**r = 0.03**), so a price-only sourcing rule carries an unpriced quality exposure.

The usual answer is a supplier scorecard, which has two structural weaknesses:

- it is **descriptive** — it says who performed badly last quarter, not how much to order from whom this quarter;
- it is **static** — a supplier whose defect rate has climbed for three months gets the same rating as one whose rate is flat.

This project addresses both: it predicts risk forward in time, and converts that prediction into an order quantity.

---

## Headline results

| Component | Technique | Result |
|---|---|---|
| Supplier risk classification | Random Forest (scikit-learn) | **85.15%** test accuracy; 93.0% precision on high-risk |
| Defect-rate forecasting | ARIMA(1,1,1) per supplier (statsmodels) | MAE **0.0033 – 0.0372**; Ljung-Box p > 0.49 for all suppliers |
| Allocation optimisation | Linear programming (PuLP / CBC) | Objective cost **182.76** (scaled units) |
| Interface | Streamlit | Ranked supplier shortlist from a buyer's order parameters |

### An honest caveat on the cost figure

The 182.76 objective is **not** an unqualified efficiency gain, and the report says so explicitly. Two pipeline variants were run:

| Measure | Variant A (untuned RF) | Variant B (tuned RF) |
|---|---|---|
| Eligible test rows | 69 of 101 | 58 of 101 |
| LP objective (scaled cost) | 210.41 | **182.76** |
| Unmet demand (scaled units) | 8.01 | 12.21 |
| Service level | 76.9% | **64.8%** |
| Categories left short | MRO only | MRO, Packaging, Raw Materials |

The cheaper allocation is cheaper **partly because a stricter risk filter shrinks the eligible supplier pool, so it simply buys less**: a 13.1% cost reduction bought at the price of a 12.1 percentage-point drop in service level. What the system really provides is a frontier a buyer can pick a point on, not a single optimum.

![Cost versus service trade-off](reports/figures/09_cost_service_tradeoff.png)

---

## Method

**Data.** 777 purchase orders, 11 raw attributes, five suppliers and five item categories, spanning January 2022 to January 2024.

**Cleaning.** Multi-format date parsing, supplier-median imputation of lead times and defective units, IQR winsorisation of outliers (34 records, 33 of them from one supplier — kept as signal rather than deleted), and status standardisation. 776 rows survive.

**Features.** 42 modelling columns in four families: base economics (defect rate, cost savings, on-time flag), time series (cyclical month encoding, 3-period rolling defect and delivery means, seasonal flag), one-hot supplier and category indicators, and MinMax-scaled numeric copies reused as LP coefficients.

**Target.** No risk label exists in the source, so one is constructed — a three-band categorical score from a rule hierarchy, and a continuous 0–1 composite weighted `0.40 × defect rate + 0.30 × lead time + 0.20 × order status + 0.10 × rolling defect rate`. Distribution: 345 high / 253 medium / 178 low.

**Split.** Strictly chronological at 2023-10-01 (675 train / 101 test). A random split would leak future information through the rolling features.

**Classifier.** Random Forest over 25 features. Grid search across 108 candidates × 5 folds (540 fits) selected `n_estimators=200, max_depth=None, min_samples_split=10, min_samples_leaf=2`.

**Forecasting.** One ARIMA(1,1,1) per supplier on the monthly mean defect-rate series; the 3-month-ahead forecast joins back onto every order and feeds both the classifier and the optimiser's penalty term.

**Optimisation.** Minimise `Σ [cost(s) + 100 × arima_defect(s)] × x(s,c) + Σ 1000 × slack(c)` subject to demand coverage, supplier capacity, supplier-category validity, and a hard risk-eligibility filter. The penalty hierarchy is deliberate: at 1000 per unit, unmet demand is roughly an order of magnitude more expensive than any realistic quality penalty.

---

## Selected figures

**Supplier performance profiles** — quality, not speed or price, is what separates this supplier base. Lead times cluster between 10.2 and 11.3 days across all five vendors and negotiated savings vary by under 10%, but defect rates range from 2.8% to 16.7%.

![Supplier profile](reports/figures/03_supplier_profile.png)

**ARIMA forecasts** — Delta_Logistics and Beta_Supplies sit in a persistently elevated band; the rest track below 7%.

![ARIMA forecasts](reports/figures/06_arima_forecasts.png)

**Optimal allocation** — every supplier is driven to exactly 100% of estimated capacity, so the capacity constraints, not the cost coefficients, are what bind.

![Allocation heatmap](reports/figures/07_allocation_heatmap.png)

---

## Repository layout

```
data/
  raw/           procurement_kpi_dataset.csv — 777 original records
  processed/     cleaned, engineered, target-labelled and split datasets
  legacy_run/    artefacts from the earlier untuned run (Variant A)
models/          rf_model.pkl, rf_model_optimized.pkl, scaler.pkl
  legacy/        models from Variant A
notebooks/
  01_supplier_risk_and_optimisation.ipynb      main pipeline: clean → engineer → train → tune → optimise
  02_alternative_run_and_streamlit_app.ipynb   Variant A run, validation reporting, Streamlit app
reports/
  Supplier_Risk_Recommendation_System_Course_Report.docx
  figures/       all 11 figures, regenerable from src/
src/
  make_figures.py    regenerates every figure from the processed data
```

## Getting started

```bash
git clone https://github.com/<your-username>/supplier-risk-recommendation-system.git
cd supplier-risk-recommendation-system

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/make_figures.py          # regenerate all figures
jupyter notebook notebooks/         # run the full pipeline
```

### A parsing gotcha worth knowing

The CSVs store dates as `dd-mm-yyyy`. A default `pd.read_csv` followed by `pd.to_datetime` silently coerces 468 of 776 dates to `NaT`. Always pass `dayfirst=True`:

```python
df["Order_Date"] = pd.to_datetime(df["Order_Date"], dayfirst=True)
```

---

## Known limitations

These are stated up front because they constrain how the results should be read:

1. **The target is engineered, not observed.** The risk label comes from thresholds chosen by judgement, so 85.15% accuracy measures how well a Random Forest recovers a rule the analyst wrote — not how well it predicts an external loss event.
2. **Partially delivered orders fall through the mapping.** The continuous score is undefined for the 73 partially delivered orders, silently dropping 9.4% of the data from any analysis that uses it.
3. **Capacity is a proxy, and it binds.** Supplier capacity is estimated from historical eligible volume, conflating observed demand with productive capability. Since all five capacity constraints bind at 100%, this assumption drives the entire allocation.
4. **The objective is in scaled units.** 182.76 is not a currency figure and cannot be compared to a budget; mapping it back requires re-solving on unscaled inputs.

## Possible extensions

- Restate the objective in currency by re-solving on unscaled prices and quantities.
- Replace the capacity proxy with contracted or supplier-declared limits.
- Sweep the risk threshold to trace the full cost-versus-service frontier rather than two points.
- Add a chance constraint or CVaR term so the plan is robust to forecast error.
- Validate against realised loss events (line stoppages, warranty claims, contract breaches).
- Extend to a rolling-horizon multi-period formulation with inventory carryover.

## Stack

`pandas` · `numpy` · `scikit-learn` · `statsmodels` · `PuLP` · `seaborn` · `matplotlib` · `streamlit` · `joblib`

## Licence

MIT — see [LICENSE](LICENSE).
