-- 项目二 · 阶段二：构建严格无未来泄露的实时时序滑窗特征宽表（185 万笔交易）
-- 所有滑窗聚合严格限定在 PRECEDING（不含当前交易与未来交易），真实还原线上实时风控计算口径

WITH ordered AS (
    SELECT
        txn_id,
        ts,
        STRFTIME(ts, '%Y-%m') AS ym,
        CASE
            WHEN ts < TIMESTAMP '2020-07-01' THEN 'train'
            WHEN ts < TIMESTAMP '2020-10-01' THEN 'val'
            ELSE 'oot'
        END AS split,
        account,
        counterparty,
        amount,
        category,
        location,
        label,
        EXTRACT(HOUR FROM ts)::INTEGER AS hour,
        EXTRACT(DOW FROM ts)::INTEGER AS dow,
        CASE WHEN EXTRACT(HOUR FROM ts) IN (22, 23, 0, 1, 2, 3) THEN 1 ELSE 0 END AS is_night_22_03,
        CASE WHEN EXTRACT(DOW FROM ts) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
        CASE WHEN category LIKE '%_net' THEN 1 ELSE 0 END AS is_online_cat,
        CASE WHEN amount >= 700 AND amount <= 1200 THEN 1 ELSE 0 END AS is_high_risk_amt_band,

        -- 账户级前序交易间隔（秒）
        COALESCE(
            EPOCH(ts) - EPOCH(LAG(ts) OVER (PARTITION BY account ORDER BY ts, txn_id)),
            999999.0
        ) AS secs_since_prev_txn,

        -- 账户级 1h / 24h / 7d 实时滑窗（严格不含当前笔）
        COUNT(*) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ) AS acct_cnt_1h,
        COALESCE(SUM(amount) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ), 0.0) AS acct_amt_1h,

        COUNT(*) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ) AS acct_cnt_24h,
        COALESCE(SUM(amount) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ), 0.0) AS acct_amt_24h,
        COALESCE(MAX(amount) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ), 0.0) AS acct_max_amt_24h,

        COUNT(*) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ) AS acct_cnt_7d,
        COALESCE(AVG(amount) OVER (
            PARTITION BY account ORDER BY ts
            RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ), 0.0) AS acct_avg_amt_7d,

        -- 账户历史累计行为（严格前序）
        COUNT(*) OVER (
            PARTITION BY account ORDER BY ts, txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS acct_hist_cnt,
        COALESCE(AVG(amount) OVER (
            PARTITION BY account ORDER BY ts, txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ), 0.0) AS acct_hist_avg_amt,

        -- 商户级 24h 实时滑窗
        COUNT(*) OVER (
            PARTITION BY counterparty ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ) AS merch_cnt_24h,
        COALESCE(AVG(amount) OVER (
            PARTITION BY counterparty ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ), 0.0) AS merch_avg_amt_24h
    FROM '{parquet_path}'
)
SELECT
    *,
    ROUND(amount / NULLIF(acct_avg_amt_7d + 1.0, 0), 3) AS amt_ratio_to_7d_avg,
    ROUND(amount / NULLIF(acct_hist_avg_amt + 1.0, 0), 3) AS amt_ratio_to_hist_avg,
    ROUND(amount / NULLIF(merch_avg_amt_24h + 1.0, 0), 3) AS amt_ratio_to_merch_24h,
    ROUND(LN(amount + 1.0), 4) AS log_amount
FROM ordered
