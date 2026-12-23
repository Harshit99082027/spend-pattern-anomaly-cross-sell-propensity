-- name: category_mix_trend
-- Portfolio category mix by month: is a shift customer-level or portfolio-wide?
SELECT month, category, COUNT(DISTINCT customer_id) AS active_customers,
       ROUND(SUM(spend_inr), 0) AS total_spend_inr,
       ROUND(AVG(spend_inr), 0) AS avg_spend_per_customer_inr
FROM spend GROUP BY month, category ORDER BY month, total_spend_inr DESC;

-- name: final_month_movers
-- Final month vs each customer's own 11-month median, biggest movers first.
WITH hist AS (
  SELECT customer_id, category, AVG(spend_inr) AS hist_avg
  FROM spend WHERE month < 12 GROUP BY 1, 2),
last AS (SELECT customer_id, category, spend_inr FROM spend WHERE month = 12)
SELECT l.customer_id, l.category, ROUND(h.hist_avg, 0) AS hist_avg_inr,
       l.spend_inr AS final_month_inr,
       ROUND(l.spend_inr / NULLIF(h.hist_avg, 0), 2) AS multiple_of_history
FROM last l JOIN hist h USING (customer_id, category)
WHERE l.spend_inr / NULLIF(h.hist_avg, 0) > 3 OR l.spend_inr / NULLIF(h.hist_avg, 0) < 0.3
ORDER BY multiple_of_history DESC LIMIT 100;

-- name: cross_sell_read_by_share_band
-- Adjacent-product take-up by travel spend share band.
SELECT CASE WHEN travel_share < 0.05 THEN 'travel share <5%'
            WHEN travel_share < 0.15 THEN 'travel share 5-15%'
            ELSE 'travel share 15%+' END AS travel_band,
       COUNT(*) AS customers,
       ROUND(AVG(took_adjacent_product), 4) AS product_takeup_rate,
       ROUND(AVG(wallet_inr), 0) AS avg_wallet_inr
FROM customers GROUP BY 1 ORDER BY product_takeup_rate DESC;
