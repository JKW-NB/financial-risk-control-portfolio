"""
项目二 · 阶段一：交易反欺诈大盘 SQL 诊断（185 万笔真实交易流水）
重点挖掘：时间跨度、基点(bps)欺诈率、小时级夜间攻防规律、消费类目与金额分段风险分布
"""
from pathlib import Path
import duckdb
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce")
RAW_PARQUET = PROJECT_DIR / "data" / "raw" / "sparkov.parquet"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    con = duckdb.connect()
    p = str(RAW_PARQUET).replace("\\", "/")

    # 1. 大盘概览
    print("=== 1. 交易大盘与欺诈基点 (bps) 概览 ===")
    overview = con.execute(f"""
        SELECT
            COUNT(*) AS total_txns,
            COUNT(DISTINCT account) AS unique_accounts,
            COUNT(DISTINCT counterparty) AS unique_merchants,
            MIN(ts) AS min_ts,
            MAX(ts) AS max_ts,
            ROUND(SUM(amount) / 1e6, 2) AS total_gmv_m,
            SUM(label) AS fraud_txns,
            ROUND(SUM(label) * 10000.0 / COUNT(*), 2) AS fraud_rate_bps,
            ROUND(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END) / 1e6, 2) AS fraud_loss_m,
            ROUND(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END) * 10000.0 / SUM(amount), 2) AS fraud_amt_bps
        FROM '{p}'
    """).df()
    print(overview.T.to_string(header=False))

    # 2. 按自然月盘点交易量与欺诈率（确定 OOT 切分窗口）
    print("\n=== 2. 按自然月交易量与欺诈率 (bps) 趋势 ===")
    monthly = con.execute(f"""
        SELECT
            STRFTIME(ts, '%Y-%m') AS ym,
            COUNT(*) AS txns,
            SUM(label) AS fraud_cnt,
            ROUND(SUM(label) * 10000.0 / COUNT(*), 1) AS fraud_bps,
            ROUND(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END) / 1e3, 1) AS fraud_loss_k
        FROM '{p}'
        GROUP BY ym
        ORDER BY ym
    """).df()
    print(monthly.to_string(index=False))

    # 3. 小时级攻防规律 (0-23点)
    print("\n=== 3. 小时级欺诈分布 (识别夜间盗刷窗口) ===")
    hourly = con.execute(f"""
        SELECT
            EXTRACT(HOUR FROM ts)::INTEGER AS hour,
            COUNT(*) AS txns,
            SUM(label) AS fraud_cnt,
            ROUND(SUM(label) * 10000.0 / COUNT(*), 1) AS fraud_bps,
            ROUND(AVG(CASE WHEN label = 1 THEN amount END), 1) AS avg_fraud_amt,
            ROUND(AVG(CASE WHEN label = 0 THEN amount END), 1) AS avg_legit_amt
        FROM '{p}'
        GROUP BY hour
        ORDER BY hour
    """).df()
    print(hourly.to_string(index=False))

    # 4. 消费类目 (Category) 风险拆解
    print("\n=== 4. 消费类目 (Category) 风险与涉案金额拆解 ===")
    cat_df = con.execute(f"""
        SELECT
            category,
            COUNT(*) AS txns,
            SUM(label) AS fraud_cnt,
            ROUND(SUM(label) * 10000.0 / COUNT(*), 1) AS fraud_bps,
            ROUND(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END) / 1e3, 1) AS fraud_loss_k,
            ROUND(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END) * 100.0 / SUM(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END)) OVER(), 1) AS loss_share_pct
        FROM '{p}'
        GROUP BY category
        ORDER BY fraud_loss_k DESC
    """).df()
    print(cat_df.to_string(index=False))

    # 5. 金额分段风险拆解
    print("\n=== 5. 交易金额分段风险分布 ===")
    amt_df = con.execute(f"""
        WITH b AS (
            SELECT
                CASE
                    WHEN amount < 20 THEN '1. <$20 (小额)'
                    WHEN amount < 100 THEN '2. $20-$100'
                    WHEN amount < 300 THEN '3. $100-$300'
                    WHEN amount < 700 THEN '4. $300-$700'
                    WHEN amount < 1200 THEN '5. $700-$1200'
                    ELSE '6. >=$1200 (超大额)'
                END AS amt_bucket,
                amount,
                label
            FROM '{p}'
        )
        SELECT
            amt_bucket,
            COUNT(*) AS txns,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS txn_share_pct,
            SUM(label) AS fraud_cnt,
            ROUND(SUM(label) * 10000.0 / COUNT(*), 1) AS fraud_bps,
            ROUND(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END) * 100.0 / SUM(SUM(CASE WHEN label = 1 THEN amount ELSE 0 END)) OVER(), 1) AS loss_share_pct
        FROM b
        GROUP BY amt_bucket
        ORDER BY amt_bucket
    """).df()
    print(amt_df.to_string(index=False))

    # 6. 绘制反欺诈大盘诊断图（3 合 1）
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # (1) 小时级欺诈基点
    ax = axes[0]
    colors_h = ["#E45756" if v >= 150 else "#4C78A8" for v in hourly["fraud_bps"]]
    ax.bar(hourly["hour"], hourly["fraud_bps"], color=colors_h, alpha=0.88)
    ax.set_title("小时级盗刷率分布 (bps) — 夜间攻击特征显著")
    ax.set_xlabel("交易小时 (0–23)")
    ax.set_ylabel("欺诈率 (bps, 100bps=1%)")
    ax.set_xticks(range(0, 24, 2))

    # (2) 消费类目涉案损失占比 Top 10
    ax = axes[1]
    top_cat = cat_df.head(10).iloc[::-1]
    ax.barh(top_cat["category"], top_cat["loss_share_pct"], color="#F58518", alpha=0.88)
    ax.set_title("Top 10 消费类目欺诈损失金额占比 (%)")
    ax.set_xlabel("占总欺诈损失比例 (%)")

    # (3) 金额分段欺诈率 (bps)
    ax = axes[2]
    ax.bar(range(len(amt_df)), amt_df["fraud_bps"], color="#54A24B", alpha=0.88)
    ax.set_xticks(range(len(amt_df)))
    ax.set_xticklabels(["<$20", "$20-100", "$100-300", "$300-700", "$700-1.2k", ">=$1.2k"], rotation=20, fontsize=8.5)
    ax.set_title("交易金额分段欺诈率 (bps)")
    ax.set_ylabel("欺诈率 (bps)")

    plt.tight_layout()
    fig_path = FIG_DIR / "01_fraud_landscape_audit.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n反欺诈大盘诊断图已保存至: {fig_path}")

    monthly.to_csv(PROCESSED_DIR / "audit_monthly.csv", index=False)
    hourly.to_csv(PROCESSED_DIR / "audit_hourly.csv", index=False)
    cat_df.to_csv(PROCESSED_DIR / "audit_category.csv", index=False)
    amt_df.to_csv(PROCESSED_DIR / "audit_amount.csv", index=False)


if __name__ == "__main__":
    main()
