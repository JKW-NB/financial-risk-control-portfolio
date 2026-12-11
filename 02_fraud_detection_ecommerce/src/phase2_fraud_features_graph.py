"""
项目二 · 阶段二（Part 1）：SQL 实时滑窗特征 + NetworkX 卡-商户关联图谱特征工程
严格防泄露：图谱结构与商户风险密度仅在 Train (2019-01 ~ 2020-06) 上构建并映射到 Val / OOT
"""
from pathlib import Path
import time
import duckdb
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce")
RAW_PARQUET = PROJECT_DIR / "data" / "raw" / "sparkov.parquet"
SQL_PATH = PROJECT_DIR / "sql" / "02_build_fraud_features.sql"
OUT_PARQUET = PROJECT_DIR / "data" / "processed" / "fraud_feature_mart.parquet"
FIG_DIR = PROJECT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    print("1. 执行 DuckDB SQL 构建 185 万笔交易实时滑窗特征...")
    sql = SQL_PATH.read_text(encoding="utf-8").replace("{parquet_path}", str(RAW_PARQUET).replace("\\", "/"))
    con = duckdb.connect()
    df = con.execute(sql).df()
    print(f"   SQL 完成，耗时 {time.time() - t0:.1f}s，shape={df.shape}")

    summary = (
        df.groupby("split", observed=False)
        .agg(
            txns=("label", "count"),
            fraud_cnt=("label", "sum"),
            fraud_bps=("label", lambda s: round(s.mean() * 10000, 1)),
            fraud_loss_k=("amount", lambda s: round(s[df.loc[s.index, "label"] == 1].sum() / 1e3, 1)),
        )
        .reindex(["train", "val", "oot"])
    )
    print("\n=== 严格时间切分汇总 ===")
    print(summary.to_string())

    # 2. 基于 Train 窗口构建 卡-商户 二部图 (NetworkX)
    print("\n2. 基于 Train 窗口构建 Account ↔ Counterparty 二部图并计算图谱特征...")
    t1 = time.time()
    train_df = df[df["split"] == "train"]
    prior_rate = float(train_df["label"].mean())

    # 商户级贝叶斯平滑欺诈率（仅 Train，防小样本过拟合）
    m_stats = train_df.groupby("counterparty")["label"].agg(cnt="count", bad="sum").reset_index()
    m_stats["merch_train_fraud_rate"] = (m_stats["bad"] + 50 * prior_rate) / (m_stats["cnt"] + 50)
    high_risk_merchants = set(m_stats[m_stats["merch_train_fraud_rate"] >= 0.015]["counterparty"])

    # 构建加权边表（account <-> counterparty）
    edges = train_df.groupby(["account", "counterparty"]).size().reset_index(name="weight")
    G = nx.Graph()
    for a, m, w in zip(edges["account"], edges["counterparty"], edges["weight"]):
        G.add_edge(f"A:{a}", f"M:{m}", weight=int(w))

    pr = nx.pagerank(G, alpha=0.85, max_iter=50)
    deg = dict(G.degree())

    # 1-hop 邻域风险传导：账户在 Train 中连接的高危商户比例
    acct_1hop_risk = {}
    for a in train_df["account"].unique():
        node = f"A:{a}"
        if node in G:
            nbrs = [n[2:] for n in G.neighbors(node)]
            hr_cnt = sum(1 for m in nbrs if m in high_risk_merchants)
            acct_1hop_risk[a] = hr_cnt / max(len(nbrs), 1)
        else:
            acct_1hop_risk[a] = 0.0

    # 映射图谱特征到全量数据
    merch_deg_map = {m: deg.get(f"M:{m}", 0) for m in m_stats["counterparty"]}
    merch_pr_map = {m: pr.get(f"M:{m}", 0.0) for m in m_stats["counterparty"]}
    merch_fr_map = dict(zip(m_stats["counterparty"], m_stats["merch_train_fraud_rate"]))

    acct_deg_map = {a: deg.get(f"A:{a}", 0) for a in acct_1hop_risk}
    acct_pr_map = {a: pr.get(f"A:{a}", 0.0) for a in acct_1hop_risk}

    df["merch_degree"] = df["counterparty"].map(merch_deg_map).fillna(0).astype("float32")
    df["merch_pagerank"] = df["counterparty"].map(merch_pr_map).fillna(0.0).astype("float32")
    df["merch_train_fraud_rate"] = df["counterparty"].map(merch_fr_map).fillna(prior_rate).astype("float32")
    df["acct_degree"] = df["account"].map(acct_deg_map).fillna(0).astype("float32")
    df["acct_pagerank"] = df["account"].map(acct_pr_map).fillna(0.0).astype("float32")
    df["acct_1hop_hr_merch_ratio"] = df["account"].map(acct_1hop_risk).fillna(0.0).astype("float32")

    print(f"   图谱特征完成，耗时 {time.time() - t1:.1f}s | 节点数={G.number_of_nodes():,}, 边数={G.number_of_edges():,}, 高危商户数={len(high_risk_merchants)}")

    # 3. 可视化高危商户团伙欺诈子图（Top 6 高危商户及其关联欺诈账户）
    fraud_train = train_df[train_df["label"] == 1]
    top_m = fraud_train.groupby("counterparty")["amount"].sum().nlargest(6).index.tolist()
    sub_edges = fraud_train[fraud_train["counterparty"].isin(top_m)].groupby(["account", "counterparty"]).size().reset_index(name="w")
    # 每个高危商户取 Top 6 关联欺诈账户，保证图谱清晰可读
    sub_edges = sub_edges.sort_values("w", ascending=False).groupby("counterparty").head(6)

    SG = nx.Graph()
    for _, r in sub_edges.iterrows():
        m_lbl = r["counterparty"].replace("fraud_", "")[:16]
        a_lbl = f"Card_{str(r['account'])[-4:]}"
        SG.add_node(m_lbl, ntype="merchant")
        SG.add_node(a_lbl, ntype="account")
        SG.add_edge(a_lbl, m_lbl, weight=r["w"])

    plt.figure(figsize=(11, 7))
    pos = nx.spring_layout(SG, k=0.65, seed=42)
    m_nodes = [n for n, d in SG.nodes(data=True) if d["ntype"] == "merchant"]
    a_nodes = [n for n, d in SG.nodes(data=True) if d["ntype"] == "account"]

    nx.draw_networkx_edges(SG, pos, alpha=0.45, edge_color="#90A4AE", width=1.5)
    nx.draw_networkx_nodes(SG, pos, nodelist=m_nodes, node_color="#E45756", node_size=750, label="高危涉诈商户 (Top 6)")
    nx.draw_networkx_nodes(SG, pos, nodelist=a_nodes, node_color="#4C78A8", node_size=260, label="涉诈关联账户 (Card)")
    nx.draw_networkx_labels(SG, pos, font_size=7.5)
    plt.title("卡-商户二部图谱：Top 6 高危涉诈商户与多卡共享聚集子图 (Train)", fontsize=12)
    plt.legend(scatterpoints=1, loc="upper right")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_fraud_graph_network.png", dpi=150)
    plt.close()

    # 4. 保存特征宽表
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"特征宽表已保存: {OUT_PARQUET} (shape={df.shape})")


if __name__ == "__main__":
    main()
