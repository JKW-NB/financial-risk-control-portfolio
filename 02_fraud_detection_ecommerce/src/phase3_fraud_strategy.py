"""
项目二 · 阶段三：硬规则引擎 + 四级分级处置策略 (Block / MFA / Manual Review / Pass) + 挽损与误杀商业测算
阈值严格在 Val (2020 Q3) 上寻优，并在独立 OOT (2020 Q4) 上回测！
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce")
VAL_PATH = PROJECT_DIR / "data" / "processed" / "val_fraud_predictions.parquet"
OOT_PATH = PROJECT_DIR / "data" / "processed" / "oot_fraud_predictions.parquet"
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 业务负责人拍板确认的支付反欺诈单位经济参数
FEE_RATE = 0.02              # 正常交易支付手续费率 2.0%
FP_BLOCK_CHURN_COST = 15.0   # 直接误杀 1 笔正常交易的客诉/流失成本 $15
MFA_FRAUD_CATCH = 0.85       # 强验证 (MFA) 欺诈拦截率 85%
MFA_LEGIT_DROPOFF = 0.05     # 强验证 (MFA) 正常用户摩擦流失率 5%
MFA_OPS_COST = 0.50          # 强验证单次成本 $0.5
REVIEW_FRAUD_CATCH = 0.95    # 人工核查欺诈拦截率 95%
REVIEW_LEGIT_DROPOFF = 0.02  # 人工核查正常用户流失率 2%
REVIEW_OPS_COST = 8.0        # 人工核查单笔人力成本 $8


def eval_tiered_strategy(df: pd.DataFrame, actions: np.ndarray, name: str) -> dict:
    """
    评估任意处置策略在 OOT 上的业务与财务表现
    actions 取值: 'BLOCK', 'REVIEW', 'MFA', 'PASS'
    """
    y = df["label"].values
    amt = df["amount"].values
    total_txns = len(df)
    total_legit = int((y == 0).sum())
    total_fraud = int((y == 1).sum())
    total_fraud_amt = float(amt[y == 1].sum())

    # 计算每笔交易的财务净贡献 (收益 - 赔付 - 风控运营/误杀成本)
    net_pnl = np.zeros(total_txns, dtype=float)
    residual_fraud_amt = 0.0
    residual_fraud_cnt = 0.0

    # PASS
    m_pass = actions == "PASS"
    net_pnl[m_pass & (y == 0)] = FEE_RATE * amt[m_pass & (y == 0)]
    net_pnl[m_pass & (y == 1)] = -1.0 * amt[m_pass & (y == 1)]
    residual_fraud_amt += float(amt[m_pass & (y == 1)].sum())
    residual_fraud_cnt += float((m_pass & (y == 1)).sum())

    # MFA
    m_mfa = actions == "MFA"
    net_pnl[m_mfa & (y == 0)] = (1.0 - MFA_LEGIT_DROPOFF) * FEE_RATE * amt[m_mfa & (y == 0)] - MFA_OPS_COST
    net_pnl[m_mfa & (y == 1)] = -(1.0 - MFA_FRAUD_CATCH) * amt[m_mfa & (y == 1)] - MFA_OPS_COST
    residual_fraud_amt += (1.0 - MFA_FRAUD_CATCH) * float(amt[m_mfa & (y == 1)].sum())
    residual_fraud_cnt += (1.0 - MFA_FRAUD_CATCH) * float((m_mfa & (y == 1)).sum())

    # REVIEW
    m_rev = actions == "REVIEW"
    net_pnl[m_rev & (y == 0)] = (1.0 - REVIEW_LEGIT_DROPOFF) * FEE_RATE * amt[m_rev & (y == 0)] - REVIEW_OPS_COST
    net_pnl[m_rev & (y == 1)] = -(1.0 - REVIEW_FRAUD_CATCH) * amt[m_rev & (y == 1)] - REVIEW_OPS_COST
    residual_fraud_amt += (1.0 - REVIEW_FRAUD_CATCH) * float(amt[m_rev & (y == 1)].sum())
    residual_fraud_cnt += (1.0 - REVIEW_FRAUD_CATCH) * float((m_rev & (y == 1)).sum())

    # BLOCK
    m_blk = actions == "BLOCK"
    net_pnl[m_blk & (y == 0)] = -FP_BLOCK_CHURN_COST  # 既失去手续费，又承担 $15 客诉流失成本
    net_pnl[m_blk & (y == 1)] = 0.0

    direct_fpr = float((m_blk & (y == 0)).sum()) * 100.0 / total_legit
    total_friction = float(((~m_pass) & (y == 0)).sum()) * 100.0 / total_legit
    amt_saved_pct = (1.0 - residual_fraud_amt / max(total_fraud_amt, 1e-6)) * 100.0
    res_bps = residual_fraud_cnt * 10000.0 / total_txns
    res_amt_bps = residual_fraud_amt * 10000.0 / float(amt.sum())

    return {
        "策略方案": name,
        "直接误杀率_FPR_%": round(direct_fpr, 3),
        "正常用户总打扰率_%": round(total_friction, 3),
        "欺诈金额挽损率_%": round(amt_saved_pct, 2),
        "剩余欺诈率_笔数bps": round(res_bps, 2),
        "剩余欺诈率_金额bps": round(res_amt_bps, 1),
        "支付业务净收益_$k": round(net_pnl.sum() / 1e3, 1),
        "较无风控净增挽损_$k": 0.0,  # 稍后统一减基准
    }


def main():
    val_df = pd.read_parquet(VAL_PATH)
    oot_df = pd.read_parquet(OOT_PATH)

    total_oot = len(oot_df)
    total_legit = int((oot_df["label"] == 0).sum())
    total_fraud_amt = float(oot_df.loc[oot_df["label"] == 1, "amount"].sum())
    print(f"OOT (2020 Q4) 总交易: {total_oot:,} 笔 | 欺诈笔数: {int(oot_df['label'].sum()):,} | 欺诈总损失: ${total_fraud_amt/1e3:.1f}k")

    # =====================================================
    # 1. 实时反欺诈硬规则引擎评估 (OOT 2020 Q4)
    # =====================================================
    rules = {
        "F1_深夜高危金额带+线上 (22-03点 & $700-$1200 & 线上)": (oot_df["is_night_22_03"] == 1) & (oot_df["is_high_risk_amt_band"] == 1) & (oot_df["is_online_cat"] == 1),
        "F2_深夜高危金额带+商超 (22-03点 & $250-$400 & grocery_pos)": (oot_df["is_night_22_03"] == 1) & (oot_df["amount"].between(250, 400)) & (oot_df["category"] == "grocery_pos"),
        "F3_金额暴增+高危金额带 (金额>历史均值8倍 & $700-$1200)": (oot_df["amt_ratio_to_hist_avg"] > 8.0) & (oot_df["is_high_risk_amt_band"] == 1),
        "F4_深夜大额+高危商户图谱 (22-03点 & 金额>$500 & 商户欺诈率>1.5%)": (oot_df["is_night_22_03"] == 1) & (oot_df["amount"] > 500) & (oot_df["merch_train_fraud_rate"] > 0.015),
    }

    rule_rows = []
    any_rule = np.zeros(total_oot, dtype=bool)
    for rname, mask in rules.items():
        m = mask.values
        any_rule |= m
        hit = int(m.sum())
        tp = int(oot_df.loc[m, "label"].sum())
        fp = hit - tp
        saved_k = float(oot_df.loc[m & (oot_df["label"] == 1), "amount"].sum()) / 1e3
        rule_rows.append({
            "规则名称": rname,
            "命中笔数": hit,
            "精准率_Precision_%": round(tp * 100.0 / max(hit, 1), 2),
            "误杀率_FPR_%": round(fp * 100.0 / total_legit, 4),
            "挽损金额_$k": round(saved_k, 1),
            "占总欺诈损失_%": round(saved_k * 1000.0 * 100.0 / total_fraud_amt, 1),
        })

    tp_all = int(oot_df.loc[any_rule, "label"].sum())
    fp_all = int(any_rule.sum()) - tp_all
    saved_all_k = float(oot_df.loc[any_rule & (oot_df["label"] == 1), "amount"].sum()) / 1e3
    rule_rows.append({
        "规则名称": "【组合】硬规则层并集",
        "命中笔数": int(any_rule.sum()),
        "精准率_Precision_%": round(tp_all * 100.0 / max(int(any_rule.sum()), 1), 2),
        "误杀率_FPR_%": round(fp_all * 100.0 / total_legit, 4),
        "挽损金额_$k": round(saved_all_k, 1),
        "占总欺诈损失_%": round(saved_all_k * 1000.0 * 100.0 / total_fraud_amt, 1),
    })
    rules_df = pd.DataFrame(rule_rows)
    rules_df.to_csv(REPORTS_DIR / "fraud_hard_rules.csv", index=False)
    print("\n=== 1. 实时硬规则引擎评估表 (OOT 2020 Q4) ===")
    print(rules_df.to_string(index=False))

    # =====================================================
    # 2. 在 Val (2020 Q3) 上标定四级处置阈值：
    #    - 传统二元策略: 直接拦截线按 Val FPR=0.12% 标定
    #    - 四级分级处置: 极高精准区 (p >= 0.30) 直接拦截，大幅压低直接误杀投诉；
    #                    中高危灰区 (t_mfa <= p < 0.30) 用低摩擦 MFA / 大额人工复核承接！
    # =====================================================
    val_legit_probs = val_df.loc[val_df["label"] == 0, "lgb_full_prob"].values
    t_binary = float(np.quantile(val_legit_probs, 1.0 - 0.0012))  # 传统二元模型线 (FPR ~0.12%)
    t_block = 0.30                                                 # 四级处置极高危直接拦截线 (超高精准度)
    t_mfa = float(np.quantile(val_legit_probs, 1.0 - 0.0025))      # 四级处置强验证/复核线 (总打扰 <0.3%)
    print(f"\nVal (2020 Q3) 标定阈值: t_binary={t_binary:.4f} | 四级处置 t_block={t_block:.4f}, t_mfa={t_mfa:.4f}")

    # 策略 0: 无风控 (Pass All)
    act_none = np.full(total_oot, "PASS", dtype=object)

    # 策略 1: 纯硬规则拦截
    act_rules = np.where(any_rule, "BLOCK", "PASS")

    # 策略 2: 传统二元模型拦截 (仅 Block / Pass，FPR<=0.2%)
    act_binary = np.where(oot_df["lgb_full_prob"].values >= t_binary, "BLOCK", "PASS")

    # 策略 3 (推荐): 四级分级处置策略 (规则+LightGBM 联动: Block / Manual Review / MFA / Pass)
    probs = oot_df["lgb_full_prob"].values
    amts = oot_df["amount"].values
    act_tiered = np.full(total_oot, "PASS", dtype=object)
    act_tiered[(probs >= t_mfa) & (probs < t_block) & (amts < 600)] = "MFA"
    act_tiered[(probs >= t_mfa) & (probs < t_block) & (amts >= 600)] = "REVIEW"
    act_tiered[probs >= t_block] = "BLOCK"

    res_list = [
        eval_tiered_strategy(oot_df, act_none, "基准0: 无风控 (全量放行)"),
        eval_tiered_strategy(oot_df, act_rules, "策略1: 纯硬规则拦截"),
        eval_tiered_strategy(oot_df, act_binary, "策略2: 传统二元模型拦截 (仅Block)"),
        eval_tiered_strategy(oot_df, act_tiered, "策略3 (推荐): 规则+ML 四级分级处置"),
    ]
    base_pnl = res_list[0]["支付业务净收益_$k"]
    for r in res_list:
        r["较无风控净增挽损_$k"] = round(r["支付业务净收益_$k"] - base_pnl, 1)

    comp_df = pd.DataFrame(res_list)
    comp_df.to_csv(REPORTS_DIR / "fraud_strategy_comparison.csv", index=False)
    print("\n=== 2. 四级处置策略 vs 传统方案商业对比 (OOT 2020 Q4) ===")
    print(comp_df.to_string(index=False))

    # 3. 四级处置各动作明细表
    tier_rows = []
    for act_name in ["BLOCK", "REVIEW", "MFA", "PASS"]:
        m = act_tiered == act_name
        cnt = int(m.sum())
        f_cnt = int(oot_df.loc[m, "label"].sum())
        l_cnt = cnt - f_cnt
        tier_rows.append({
            "处置动作": act_name,
            "交易笔数": cnt,
            "笔数占比_%": round(cnt * 100.0 / total_oot, 3),
            "命中欺诈笔数": f_cnt,
            "精准率_%": round(f_cnt * 100.0 / max(cnt, 1), 2),
            "涉及欺诈金额_$k": round(float(oot_df.loc[m & (oot_df["label"] == 1), "amount"].sum()) / 1e3, 1),
            "影响正常交易数": l_cnt,
        })
    tier_detail = pd.DataFrame(tier_rows)
    tier_detail.to_csv(REPORTS_DIR / "fraud_tiered_action_breakdown.csv", index=False)
    print("\n=== 3. 推荐四级处置策略分动作明细 (OOT 2020 Q4) ===")
    print(tier_detail.to_string(index=False))

    # 4. 绘制策略商业对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    labels_short = ["无风控\n(基准)", "纯硬规则", "二元模型\n(仅Block)", "四级分级处置\n(推荐)"]

    ax = axes[0]
    bars = ax.bar(labels_short, comp_df["支付业务净收益_$k"], color=["#B0BEC5", "#F58518", "#4C78A8", "#2E7D32"], alpha=0.9)
    for b, v in zip(bars, comp_df["支付业务净收益_$k"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"${v:.1f}k", ha="center", fontsize=9.5)
    ax.set_title("OOT (2020 Q4) 不同风控策略下的支付业务净收益 ($k)")
    ax.set_ylabel("净收益 ($ 千美元)")
    ax.set_ylim(0, comp_df["支付业务净收益_$k"].max() * 1.18)

    ax = axes[1]
    x = np.arange(len(labels_short))
    w = 0.35
    ax.bar(x - w / 2, comp_df["欺诈金额挽损率_%"], w, color="#2E7D32", label="欺诈金额挽损率 (%)")
    ax.bar(x + w / 2, comp_df["剩余欺诈率_金额bps"] / 10.0, w, color="#E45756", alpha=0.85, label="剩余金额欺诈率 (×10 bps)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short)
    ax.set_title("挽损率提升 vs 剩余风险压缩对比 (OOT 2020 Q4)")
    ax.set_ylabel("百分比 / 指标值")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_fraud_strategy_roi.png", dpi=150)
    plt.close()
    print(f"\n阶段三全部反欺诈策略产物已保存至 {REPORTS_DIR}")


if __name__ == "__main__":
    main()
