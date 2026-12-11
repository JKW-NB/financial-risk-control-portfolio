r"""
项目二 · 阶段四：互联网交易反欺诈策略与图谱决策模拟器 (Streamlit)
启动方式:
    D:\DevTools\PythonEnvs\main\python.exe -m streamlit run D:\Projects\金融风控\02_fraud_detection_ecommerce\app\streamlit_app.py --server.port 8502
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="交易反欺诈策略与图谱决策模拟器", page_icon="🚨", layout="wide")

PROJECT_DIR = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce")
OOT_PATH = PROJECT_DIR / "data" / "processed" / "oot_fraud_predictions.parquet"
REPORTS_DIR = PROJECT_DIR / "reports"


@st.cache_data
def load_oot():
    return pd.read_parquet(OOT_PATH)


@st.cache_data
def load_csv(name: str):
    return pd.read_csv(REPORTS_DIR / name)


def simulate_tiered(df: pd.DataFrame, t_block: float, t_mfa: float, review_amt: float,
                    fee_rate: float, fp_churn: float, mfa_catch: float, mfa_drop: float,
                    mfa_cost: float, rev_catch: float, rev_cost: float):
    y = df["label"].values
    amt = df["amount"].values
    probs = df["lgb_full_prob"].values
    n = len(df)
    total_legit = int((y == 0).sum())
    total_fraud_amt = float(amt[y == 1].sum())

    actions = np.full(n, "PASS", dtype=object)
    actions[(probs >= t_mfa) & (probs < t_block) & (amt < review_amt)] = "MFA"
    actions[(probs >= t_mfa) & (probs < t_block) & (amt >= review_amt)] = "REVIEW"
    actions[probs >= t_block] = "BLOCK"

    pnl = np.zeros(n, dtype=float)
    res_amt = 0.0
    res_cnt = 0.0

    m_pass = actions == "PASS"
    pnl[m_pass & (y == 0)] = fee_rate * amt[m_pass & (y == 0)]
    pnl[m_pass & (y == 1)] = -amt[m_pass & (y == 1)]
    res_amt += float(amt[m_pass & (y == 1)].sum())
    res_cnt += float((m_pass & (y == 1)).sum())

    m_mfa = actions == "MFA"
    pnl[m_mfa & (y == 0)] = (1.0 - mfa_drop) * fee_rate * amt[m_mfa & (y == 0)] - mfa_cost
    pnl[m_mfa & (y == 1)] = -(1.0 - mfa_catch) * amt[m_mfa & (y == 1)] - mfa_cost
    res_amt += (1.0 - mfa_catch) * float(amt[m_mfa & (y == 1)].sum())
    res_cnt += (1.0 - mfa_catch) * float((m_mfa & (y == 1)).sum())

    m_rev = actions == "REVIEW"
    pnl[m_rev & (y == 0)] = 0.98 * fee_rate * amt[m_rev & (y == 0)] - rev_cost
    pnl[m_rev & (y == 1)] = -(1.0 - rev_catch) * amt[m_rev & (y == 1)] - rev_cost
    res_amt += (1.0 - rev_catch) * float(amt[m_rev & (y == 1)].sum())
    res_cnt += (1.0 - rev_catch) * float((m_rev & (y == 1)).sum())

    m_blk = actions == "BLOCK"
    pnl[m_blk & (y == 0)] = -fp_churn
    pnl[m_blk & (y == 1)] = 0.0

    base_pnl = (fee_rate * amt[y == 0].sum() - amt[y == 1].sum()) / 1e3
    return {
        "actions": actions,
        "net_pnl_k": pnl.sum() / 1e3,
        "uplift_k": pnl.sum() / 1e3 - base_pnl,
        "direct_fpr_pct": (m_blk & (y == 0)).sum() * 100.0 / total_legit,
        "total_friction_pct": ((~m_pass) & (y == 0)).sum() * 100.0 / total_legit,
        "saved_pct": (1.0 - res_amt / max(total_fraud_amt, 1e-6)) * 100.0,
        "res_amt_bps": res_amt * 10000.0 / amt.sum(),
        "res_cnt_bps": res_cnt * 10000.0 / n,
    }


st.sidebar.title("🎛️ 反欺诈四级处置控制台")
st.sidebar.markdown("实时调节拦截/强验证阈值与成本参数，动态评估 **OOT 2020 Q4（281,521 笔）** 净挽损与误杀率。")

t_block = st.sidebar.slider("直接拦截阈值 (Block Prob ≥)", 0.05, 0.80, 0.30, 0.05)
t_mfa = st.sidebar.slider("强验证/复核阈值 (MFA Prob ≥)", 0.002, 0.150, 0.014, 0.002, format="%.3f")
review_amt = st.sidebar.slider("大额人工核查门槛 ($)", 200, 1200, 600, 100)
st.sidebar.divider()
st.sidebar.subheader("支付风控成本假设")
fee_rate = st.sidebar.slider("支付手续费率 (%)", 1.0, 3.5, 2.0, 0.25) / 100.0
fp_churn = st.sidebar.slider("直接误杀客诉/流失成本 ($)", 5, 50, 15, 5)
mfa_catch = st.sidebar.slider("MFA 强验证欺诈拦截率 (%)", 60, 95, 85, 5) / 100.0
mfa_drop = st.sidebar.slider("MFA 正常用户流失率 (%)", 1, 15, 5, 1) / 100.0

df = load_oot()
res = simulate_tiered(df, t_block, min(t_mfa, t_block - 0.001), review_amt, fee_rate, fp_churn, mfa_catch, mfa_drop, 0.5, 0.95, 8.0)

st.title("🚨 互联网交易反欺诈策略与团伙图谱决策模拟器")
st.caption("全量流水：185.2 万笔（2019–2020） | 独立 OOT 回测集：2020 Q4（281,521 笔，GMV $19.5M，欺诈损失 $489.9k）")

tab1, tab2, tab3 = st.tabs([
    "⚖️ 四级分级处置与挽损模拟器",
    "🕸️ 团伙图谱 & 双轨模型消融评估",
    "🧱 硬规则引擎与单笔告警 Reason Codes",
])

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("支付业务净收益", f"${res['net_pnl_k']:.1f}k", f"较无风控 +{res['uplift_k']:.1f}k")
    c2.metric("欺诈金额挽损率", f"{res['saved_pct']:.2f}%", f"剩余 {res['res_amt_bps']:.1f} bps")
    c3.metric("直接误杀率 (FPR)", f"{res['direct_fpr_pct']:.3f}%", "红线 ≤ 0.20%", delta_color="inverse" if res["direct_fpr_pct"] > 0.2 else "normal")
    c4.metric("正常用户总打扰率", f"{res['total_friction_pct']:.3f}%", "红线 ≤ 1.00%", delta_color="inverse" if res["total_friction_pct"] > 1.0 else "normal")
    c5.metric("剩余笔数欺诈率", f"{res['res_cnt_bps']:.2f} bps", "原大盘 33.25 bps")

    # 动作分布明细
    acts = res["actions"]
    b_rows = []
    for a in ["BLOCK", "REVIEW", "MFA", "PASS"]:
        m = acts == a
        cnt = int(m.sum())
        fc = int(df.loc[m, "label"].sum())
        b_rows.append({
            "处置动作": a,
            "交易笔数": cnt,
            "笔数占比 (%)": round(cnt * 100.0 / len(df), 3),
            "命中欺诈数": fc,
            "精准率 (%)": round(fc * 100.0 / max(cnt, 1), 2),
            "涉及欺诈金额 ($k)": round(df.loc[m & (df["label"] == 1), "amount"].sum() / 1e3, 1),
            "影响正常交易数": cnt - fc,
        })
    st.subheader("📋 当前阈值下的四级处置分动作明细")
    st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)

    st.subheader("📈 商业方案对比（无风控 vs 纯规则 vs 二元模型 vs 四级分级处置）")
    st.dataframe(load_csv("fraud_strategy_comparison.csv"), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("🧠 无监督冷启动 + 有监督消融实验总表 (OOT 2020 Q4)")
    st.dataframe(load_csv("fraud_model_evaluation.csv"), use_container_width=True, hide_index=True)
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(REPORTS_DIR / "figures" / "02_fraud_graph_network.png"), caption="NetworkX 卡-商户高危涉诈团伙子图")
    with col2:
        st.image(str(REPORTS_DIR / "figures" / "03_fraud_model_eval.png"), caption="PR 曲线 / 极低 FPR 挽损曲线 / 特征增益")
    st.image(str(REPORTS_DIR / "figures" / "04_fraud_shap_summary.png"), caption="LightGBM 反欺诈 SHAP 特征归因")

with tab3:
    st.subheader("🧱 实时硬规则引擎评估表 (OOT 2020 Q4)")
    st.dataframe(load_csv("fraud_hard_rules.csv"), use_container_width=True, hide_index=True)
    st.subheader("🔍 高危拦截告警单笔 Top 3 SHAP 归因 (Reason Codes)")
    st.dataframe(load_csv("fraud_alert_reason_codes.csv"), use_container_width=True, hide_index=True)
