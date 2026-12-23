# Customer Spend Pattern Anomaly and Cross-Sell Propensity Engine

**Question:** Which card customers changed behaviour this month, judged
against their own history rather than a portfolio average, and which of
them are plausible candidates for an adjacent product, so a behaviour
change becomes a relevant conversation instead of generic marketing?

**Data: simulated.** 12 months of monthly spend across 6 categories
(grocery, fuel, travel, dining, ecommerce, utilities) for 8,000 customers,
generated with a fixed seed inside `analysis.py`. Behaviour changes
(spend spike, spend drop, new category) are injected into the final month
for 1,372 customers with known labels, so detection quality can be scored
honestly. No real customer data is used.

## Method

1. **SQL exploration** (`queries.sql`, run against SQLite): portfolio
   category mix by month, final-month movers versus each customer's own
   11-month history, and adjacent-product take-up by travel spend share.
2. **Anomaly detection:** robust z-score (median and MAD) for the final
   month against each customer's own per-category history, plus a
   total-spend z-score to catch portfolio-wide drops. Flagged at
   category |z| > 4 or total |z| > 3.5.
3. **Cross-sell propensity:** logistic regression for adjacent-product
   take-up on wallet size and travel/ecommerce spend share, trained on
   5,600 customers and scored on 2,400 held-out customers. The two outputs
   are then crossed: behaviour change x propensity decides the action.

## Findings (simulated data)

- Detection works against own-history baselines: **98.0% recall** of the
  1,372 injected changes at **65.7% precision** (2,046 customers flagged).
  New-category behaviour is caught almost perfectly (99.8%), spend drops at
  97.8% and spikes at 96.6%. The cost of that recall is about 700 false
  flags, which is why the flag starts a review queue, not an automatic
  customer contact.
- Spend mix predicts cross-sell better than spend size. Customers with
  travel share above 15% take the adjacent product at **27.84%**, versus
  **13.42%** below 5% travel share, at near-identical average wallet.
  Category affinity, not wallet, is the targeting signal.
- Held-out propensity quality: **AUC 0.655**, with the top decile taking
  the product at **32.1%**, a **1.82x lift** over the 17.39% base rate.
  Useful for prioritising a queue, far too weak to treat as certainty.
- Crossing the two signals gives an actionable queue: **433 customers**
  are both behaviour-change flagged and in the top cross-sell propensity
  quintile. A spend drop in that group is a retention conversation; a new
  travel category is a product conversation. Same flag, opposite action,
  decided by the direction of change.

## How to run

```bash
pip install -r requirements.txt
python3 analysis.py
```

Outputs land in `results/`: `metrics.json`, the SQL tables and
`anomaly_x_cross_sell.csv`. Seeded, so reruns reproduce the numbers above
exactly.

## Limitations

- Simulated data with clean injected anomalies; real spend has festivals,
  salary cycles, refunds, EMI conversions and merchant reclassification
  that raise false positives well above the level seen here.
- Thresholds (z > 4, z > 3.5) are chosen, not optimised against a cost of
  false contact; a production version should tune them to review capacity.
- Propensity is associational. It ranks who takes a product, not who takes
  it because of an offer; that incrementality question needs a randomised
  holdout, covered in the companion campaign targeting project.
- Category shares can proxy for income and lifestyle; any live cross-sell
  use needs a fairness and suitability review before customers are targeted.
