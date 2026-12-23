"""Customer spend pattern anomaly and cross-sell propensity engine.

Data: SIMULATED monthly category spend (seeded, generated in this file).
No real customer data. Two linked questions for a cards portfolio:
1) Which customers changed behaviour this month (spike, drop, new category),
   detected against each customer's own history, not a portfolio average?
2) Which customers are most likely to take an adjacent product, so a
   behaviour change becomes a relevant cross-sell conversation, not spam?
Run: python3 analysis.py   (writes results/*.csv, prints headline metrics)
"""
import json, sqlite3
import numpy as np
import pandas as pd

rng = np.random.default_rng(987654)
N, MONTHS = 8_000, 12
CATS = ["grocery", "fuel", "travel", "dining", "ecommerce", "utilities"]
def sigmoid(z): return 1 / (1 + np.exp(-z))

def simulate():
    # Each customer has a stable category mix; monthly spend wobbles around it.
    mix = rng.dirichlet([3, 1.5, 1, 1.5, 2.5, 2], N)
    wallet = rng.lognormal(10.0, .55, N)
    spend = np.zeros((N, MONTHS, len(CATS)))
    for m in range(MONTHS):
        spend[:, m] = wallet[:, None] * mix * rng.lognormal(0, .22, (N, len(CATS)))
    # Inject labelled behaviour changes in the final month (ground truth).
    truth = np.zeros(N, dtype=object); truth[:] = "none"
    kind = rng.choice(["spike", "drop", "new_category", "none"], N,
                      p=[.06, .06, .05, .83])
    for i in range(N):
        c = rng.integers(0, len(CATS))
        if kind[i] == "spike": spend[i, -1, c] *= rng.uniform(2.5, 4.5); truth[i] = "spike"
        elif kind[i] == "drop": spend[i, -1] *= rng.uniform(.15, .4); truth[i] = "drop"
        elif kind[i] == "new_category":
            spend[i, -1, c] += wallet[i] * rng.uniform(.5, 1.0); truth[i] = "new_category"
    # Adjacent-product take-up: driven by travel/ecommerce share and wallet.
    travel_share, ecom_share = mix[:, 2], mix[:, 4]
    p = sigmoid(-2.8 + 5.5 * travel_share + 3.0 * ecom_share
                + .45 * (np.log(wallet) - 10))
    took_product = (rng.random(N) < p).astype(int)
    rows = [dict(customer_id=i + 1, month=m + 1, category=CATS[c],
                 spend_inr=round(float(spend[i, m, c]), 0))
            for i in range(N) for m in range(MONTHS) for c in range(len(CATS))]
    cust = pd.DataFrame(dict(customer_id=np.arange(1, N + 1),
                             wallet_inr=wallet.round(0),
                             travel_share=travel_share.round(3),
                             ecommerce_share=ecom_share.round(3),
                             truth=truth, took_adjacent_product=took_product))
    return pd.DataFrame(rows), cust, spend

def run_sql(long_df, cust):
    con = sqlite3.connect(":memory:")
    long_df.to_sql("spend", con, index=False); cust.to_sql("customers", con, index=False)
    out = {}
    for block in open("queries.sql").read().split(";"):
        lines = [l for l in block.splitlines() if l.strip() and not l.strip().startswith("--")]
        if not lines: continue
        name = [l.split(":", 1)[1].strip() for l in block.splitlines() if l.strip().startswith("-- name:")][0]
        out[name] = pd.read_sql_query("\n".join(lines), con)
    return out

def fit_logistic(X, y, lr=.5, epochs=600, l2=1e-3):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1])
    for _ in range(epochs):
        w -= lr * (Xb.T @ (sigmoid(Xb @ w) - y) / len(y) + l2 * np.r_[0, w[1:]])
    return w

def auc(y, s):
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

def main():
    long_df, cust, spend = simulate()
    for name, t in run_sql(long_df, cust).items(): t.to_csv(f"results/{name}.csv", index=False)

    # Robust per-customer, per-category z-score: final month vs own history.
    hist, last = spend[:, :-1], spend[:, -1]
    med = np.median(hist, axis=1)
    mad = np.median(np.abs(hist - med[:, None]), axis=1) * 1.4826 + 50
    z = (last - med) / mad
    total_z = (last.sum(1) - np.median(hist.sum(2), axis=1)) / (
        np.median(np.abs(hist.sum(2) - np.median(hist.sum(2), axis=1)[:, None]),
                  axis=1) * 1.4826 + 100)
    flagged = (np.abs(z).max(1) > 4) | (np.abs(total_z) > 3.5)
    actual = cust.truth.values != "none"
    tp = int((flagged & actual).sum()); fp = int((flagged & ~actual).sum())
    fn = int((~flagged & actual).sum())
    by_type = {}
    for k in ["spike", "drop", "new_category"]:
        m = cust.truth.values == k
        by_type[k] = dict(customers=int(m.sum()),
                          detection_rate=round(float(flagged[m].mean()), 3))

    # Cross-sell propensity, scored out of sample.
    feats = ["wallet_inr", "travel_share", "ecommerce_share"]
    idx = rng.permutation(N); test, train = idx[:2400], idx[2400:]
    M = np.c_[np.log(cust.wallet_inr), cust.travel_share, cust.ecommerce_share]
    mu, sd = M[train].mean(0), M[train].std(0)
    w = fit_logistic((M[train] - mu) / sd, cust.took_adjacent_product.values[train])
    score = sigmoid(np.c_[np.ones(N), (M - mu) / sd] @ w)
    y = cust.took_adjacent_product.values
    top = test[np.argsort(-score[test])[:240]]
    cust["cross_sell_score"] = score.round(4); cust["anomaly_flag"] = flagged.astype(int)
    action = cust.groupby(["truth", "anomaly_flag"]).agg(
        customers=("customer_id", "count"),
        avg_cross_sell_score=("cross_sell_score", "mean"),
        product_takeup=("took_adjacent_product", "mean")).round(3)
    action.to_csv("results/anomaly_x_cross_sell.csv")

    metrics = dict(
        customers=N, months=MONTHS, categories=CATS,
        injected_anomalies=int(actual.sum()), flagged=int(flagged.sum()),
        anomaly_precision=round(tp / max(tp + fp, 1), 3),
        anomaly_recall=round(tp / max(tp + fn, 1), 3),
        detection_by_type=by_type,
        cross_sell_base_rate=round(float(y.mean()), 4),
        cross_sell_test_auc=round(auc(y[test], score[test]), 3),
        cross_sell_top_decile_takeup=round(float(y[top].mean()), 3),
        cross_sell_top_decile_lift=round(float(y[top].mean() / y[test].mean()), 2),
        flagged_and_top_quintile_cross_sell=int(
            ((flagged) & (score >= np.quantile(score, .8))).sum()))
    json.dump(metrics, open("results/metrics.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2)); print(action.to_string())

if __name__ == "__main__":
    main()
