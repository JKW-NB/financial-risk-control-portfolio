"""
项目二 · 阶段二（Part 2）：无监督异常检测 (Isolation Forest) + 有监督反欺诈 (LightGBM) + 消融实验 + SHAP
重点评估支付风控核心指标：PR-AUC、极低误杀率下的拦截率 (Recall@FPR=0.1% / 0.5%) 与金额挽损率
"""
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce")
DATA_PATH = PROJECT_DIR / "data" / "processed" / "fraud_feature_mart.parquet"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BASE_NUM = ["amount", "log_amount", "hour", "dow", "is_night_22_03", "is_weekend", "is_online_cat", "is_high_risk_amt_band"]
VELOCITY_NUM = [
    "secs_since_prev_txn",
    "acct_cnt_1h", "acct_amt_1h",
    "acct_cnt_24h", "acct_amt_24h", "acct_max_amt_24h",
    "acct_cnt_7d", "acct_avg_amt_7d",
    "acct_hist_cnt", "acct_hist_avg_amt",
    "merch_cnt_24h", "merch_avg_amt_24h",
    "amt_ratio_to_7d_avg", "amt_ratio_to_hist_avg", "amt_ratio_to_merch_24h",
]
GRAPH_NUM = [
    "merch_degree", "merch_pagerank", "merch_train_fraud_rate",
    "acct_degree", "acct_pagerank", "acct_1hop_hr_merch_ratio",
]
CAT_COLS = ["category", "location"]

UNSUP_FEATURES = BASE_NUM + [
    "secs_since_prev_txn", "acct_cnt_1h", "acct_amt_1h", "acct_cnt_24h",
    "acct_amt_24h", "amt_ratio_to_7d_avg", "amt_ratio_to_hist_avg", "merch_cnt_24h"
]
ALL_FEATURES = BASE_NUM + VELOCITY_NUM + GRAPH_NUM + CAT_COLS
BASE_ONLY_FEATURES = BASE_NUM + CAT_COLS


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray, target_fpr: float) -> tuple[float, float]:
    """计算指定正常用户误杀率 (FPR) 下的：1) 欺诈笔数召回率  2) 欺诈金额挽损率"""
    legit_scores = scores[y_true == 0]
    thresh = np.quantile(legit_scores, 1.0 - target_fpr)
    flagged = scores >= thresh
    cnt_rec = float(y_true[flagged].sum() / max(y_true.sum(), 1))
    amt_rec = float(amounts[flagged & (y_true == 1)].sum() / max(amounts[y_true == 1].sum(), 1e-6))
    return cnt_rec, amt_rec


def calc_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    eps = 1e-6
    edges = np.unique(np.percentile(expected, np.linspace(0, 100, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_cnt, _ = np.histogram(expected, bins=edges)
    a_cnt, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_cnt / max(e_cnt.sum(), 1), eps, 1)
    a_pct = np.clip(a_cnt / max(a_cnt.sum(), 1), eps, 1)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA_PATH)
    for c in CAT_COLS:
        df[c] = df[c].fillna("MISSING").astype("category")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    oot_df = df[df["split"] == "oot"]

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_oot = oot_df["label"].values
    amt_oot = oot_df["amount"].values

    print(f"加载完成 ({time.time()-t0:.1f}s): Train={len(train_df):,}, Val={len(val_df):,}, OOT={len(oot_df):,}")

    # =====================================================
    # 轨道一：无监督异常检测 (Isolation Forest — 冷启动零标签攻防)
    # =====================================================
    print("\n--- [轨道一] 训练无监督 Isolation Forest (零标签冷启动) ---")
    iso_sample = train_df[UNSUP_FEATURES].sample(n=120_000, random_state=42).fillna(0)
    iso = IsolationForest(n_estimators=150, max_samples=2048, contamination=0.006, random_state=42, n_jobs=-1)
    iso.fit(iso_sample)
    # decision_function 越低越异常，取负号作为异常风险分
    iso_oot_score = -iso.decision_function(oot_df[UNSUP_FEATURES].fillna(0))

    # =====================================================
    # 轨道二 A：消融基线 LightGBM（仅基础交易特征，无滑窗/无图谱）
    # =====================================================
    print("\n--- [轨道二 A] 训练消融基线 LightGBM (仅基础特征) ---")
    lgb_base = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=31, max_depth=6,
        min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1
    )
    lgb_base.fit(
        train_df[BASE_ONLY_FEATURES], y_train,
        eval_set=[(val_df[BASE_ONLY_FEATURES], y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    base_oot_prob = lgb_base.predict_proba(oot_df[BASE_ONLY_FEATURES])[:, 1]

    # =====================================================
    # 轨道二 B：全量主模型 LightGBM（基础 + SQL 滑窗 + NetworkX 图谱）
    # =====================================================
    print("\n--- [轨道二 B] 训练全量主模型 LightGBM (基础 + SQL滑窗 + 图谱特征) ---")
    lgb_full = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.04, num_leaves=63, max_depth=8,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=2.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1
    )
    lgb_full.fit(
        train_df[ALL_FEATURES], y_train,
        eval_set=[(val_df[ALL_FEATURES], y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    print(f"LightGBM 全量模型最佳迭代轮数: {lgb_full.best_iteration_}")

    full_train_prob = lgb_full.predict_proba(train_df[ALL_FEATURES])[:, 1]
    full_val_prob = lgb_full.predict_proba(val_df[ALL_FEATURES])[:, 1]
    full_oot_prob = lgb_full.predict_proba(oot_df[ALL_FEATURES])[:, 1]

    # =====================================================
    # 3. 支付反欺诈核心指标评估表 (OOT 2020 Q4)
    # =====================================================
    rows = []
    for name, sc in [
        ("无监督 Isolation Forest (零标签冷启动)", iso_oot_score),
        ("消融基线: LightGBM (仅基础字段)", base_oot_prob),
        ("主模型: LightGBM (基础+滑窗+图谱)", full_oot_prob),
    ]:
        r01_c, r01_a = recall_at_fpr(y_oot, sc, amt_oot, 0.001)
        r05_c, r05_a = recall_at_fpr(y_oot, sc, amt_oot, 0.005)
        r10_c, r10_a = recall_at_fpr(y_oot, sc, amt_oot, 0.010)
        rows.append({
            "Model": name,
            "ROC_AUC": round(roc_auc_score(y_oot, sc), 4),
            "PR_AUC": round(average_precision_score(y_oot, sc), 4),
            "笔数召回@FPR=0.1%": f"{r01_c*100:.1f}%",
            "金额挽损@FPR=0.1%": f"{r01_a*100:.1f}%",
            "笔数召回@FPR=0.5%": f"{r05_c*100:.1f}%",
            "金额挽损@FPR=0.5%": f"{r05_a*100:.1f}%",
            "金额挽损@FPR=1.0%": f"{r10_a*100:.1f}%",
        })
    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(REPORTS_DIR / "fraud_model_evaluation.csv", index=False)
    print("\n=== OOT (2020 Q4, 28.1万笔) 双轨反欺诈评估总表 ===")
    print(eval_df.to_string(index=False))

    psi_oot = calc_psi(full_train_prob, full_oot_prob)
    print(f"\n主模型跨时间稳定性 PSI (Train vs OOT): {psi_oot:.4f}")

    # =====================================================
    # 4. SHAP 归因与单笔拦截告警 Reason Codes
    # =====================================================
    print("\n--- 计算 SHAP 全局归因与高危拦截原因码 ---")
    # 采样 2000 正常 + 全部 OOT 欺诈样本做 SHAP，清晰展示欺诈驱动因子
    oot_fraud_idx = np.where(y_oot == 1)[0]
    oot_legit_idx = np.random.RandomState(42).choice(np.where(y_oot == 0)[0], size=3000, replace=False)
    shap_idx = np.concatenate([oot_fraud_idx, oot_legit_idx])
    X_shap = oot_df[ALL_FEATURES].iloc[shap_idx]

    explainer = shap.TreeExplainer(lgb_full)
    shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(shap_vals, X_shap, max_display=15, show=False)
    plt.title("LightGBM 交易反欺诈 SHAP 特征归因 (OOT 2020 Q4)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_fraud_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 输出 Top 10 拦截告警单笔 Reason Codes
    shap_probs = lgb_full.predict_proba(X_shap)[:, 1]
    top10 = np.argsort(-shap_probs)[:10]
    feat_names = list(X_shap.columns)
    rc_rows = []
    for rk, i in enumerate(top10, 1):
        sv = shap_vals[i]
        t3 = np.argsort(-sv)[:3]
        reasons = [f"{feat_names[j]}={X_shap.iloc[i, j]} (+{sv[j]:.2f})" for j in t3]
        rc_rows.append({
            "rank": rk,
            "fraud_prob_%": round(float(shap_probs[i]) * 100, 2),
            "amount_$": round(float(X_shap.iloc[i]["amount"]), 2),
            "hour": int(X_shap.iloc[i]["hour"]),
            "reason_1": reasons[0],
            "reason_2": reasons[1],
            "reason_3": reasons[2],
        })
    pd.DataFrame(rc_rows).to_csv(REPORTS_DIR / "fraud_alert_reason_codes.csv", index=False)

    # =====================================================
    # 5. 绘制模型评估 3 合 1 核心图
    # =====================================================
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # (1) PR 曲线（不平衡反欺诈核心图）
    ax = axes[0]
    for lbl, sc, col, ls in [
        (f"主模型: LightGBM 全量 (PR-AUC={average_precision_score(y_oot, full_oot_prob):.4f})", full_oot_prob, "#2E7D32", "-"),
        (f"消融基线: 仅基础特征 (PR-AUC={average_precision_score(y_oot, base_oot_prob):.4f})", base_oot_prob, "#4C78A8", "--"),
        (f"无监督: Isolation Forest (PR-AUC={average_precision_score(y_oot, iso_oot_score):.4f})", iso_oot_score, "#F58518", ":"),
    ]:
        prec, rec, _ = precision_recall_curve(y_oot, sc)
        ax.plot(rec, prec, color=col, linestyle=ls, linewidth=2.2, label=lbl)
    ax.set_title("OOT Precision-Recall 曲线 (极度不平衡核心指标)")
    ax.set_xlabel("欺诈召回率 (Recall)")
    ax.set_ylabel("精准率 (Precision)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (2) 极低误杀率区间的金额挽损曲线 (FPR 0% ~ 2.0%)
    ax = axes[1]
    fpr_grid = np.linspace(0.0005, 0.02, 40)
    for lbl, sc, col, ls in [
        ("主模型: LightGBM 全量", full_oot_prob, "#2E7D32", "-"),
        ("消融基线: 仅基础特征", base_oot_prob, "#4C78A8", "--"),
        ("无监督: Isolation Forest", iso_oot_score, "#F58518", ":"),
    ]:
        amt_recs = [recall_at_fpr(y_oot, sc, amt_oot, f)[1] * 100 for f in fpr_grid]
        ax.plot(fpr_grid * 100, amt_recs, color=col, linestyle=ls, linewidth=2.2, label=lbl)
    ax.axvline(0.2, color="#E45756", linestyle="--", alpha=0.7, label="直接误杀红线 (0.2%)")
    ax.axvline(1.0, color="gray", linestyle=":", alpha=0.7, label="总打扰红线 (1.0%)")
    ax.set_title("极低误杀率下的金额挽损率 (Dollar Recall @ Low FPR)")
    ax.set_xlabel("正常用户误杀率 FPR (%)")
    ax.set_ylabel("拦截欺诈金额占比 (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (3) 特征重要性 Top 12 (Gain)
    ax = axes[2]
    imp = pd.Series(lgb_full.booster_.feature_importance(importance_type="gain"), index=ALL_FEATURES).sort_values(ascending=False).head(12).iloc[::-1]
    bar_cols = ["#E45756" if c in GRAPH_NUM else ("#2E7D32" if c in VELOCITY_NUM else "#4C78A8") for c in imp.index]
    ax.barh(imp.index, imp.values / 1e3, color=bar_cols, alpha=0.88)
    ax.set_title("Top 12 特征增益 (绿=时序滑窗, 红=图谱, 蓝=基础)")
    ax.set_xlabel("Gain Importance (千)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_fraud_model_eval.png", dpi=150)
    plt.close()

    # =====================================================
    # 6. 保存 OOT 与 Val 预测结果供阶段三策略与阶段四看板使用
    # =====================================================
    keep_cols = [
        "txn_id", "ts", "ym", "account", "counterparty", "amount", "category", "location",
        "hour", "is_night_22_03", "is_online_cat", "is_high_risk_amt_band",
        "secs_since_prev_txn", "acct_cnt_1h", "acct_cnt_24h", "amt_ratio_to_7d_avg",
        "amt_ratio_to_hist_avg", "merch_train_fraud_rate", "acct_1hop_hr_merch_ratio", "label"
    ]
    oot_out = oot_df[keep_cols].copy()
    oot_out["lgb_full_prob"] = full_oot_prob
    oot_out["lgb_base_prob"] = base_oot_prob
    oot_out["iso_score"] = iso_oot_score
    oot_out.to_parquet(PROCESSED_DIR / "oot_fraud_predictions.parquet", index=False)

    val_out = val_df[keep_cols].copy()
    val_out["lgb_full_prob"] = full_val_prob
    val_out.to_parquet(PROCESSED_DIR / "val_fraud_predictions.parquet", index=False)

    joblib.dump({"lgb_full": lgb_full, "iso": iso, "features": ALL_FEATURES, "cat_cols": CAT_COLS}, PROCESSED_DIR / "fraud_models.joblib")
    print(f"\n阶段二反欺诈模型与产物已保存至 {PROCESSED_DIR} 和 {REPORTS_DIR}")


if __name__ == "__main__":
    main()
