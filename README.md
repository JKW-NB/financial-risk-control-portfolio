# 🛡️ 金融与互联网风控求职作品集（策略 + 机器学习 + AI Agent 全链路）

本仓库整合了面向 **金融信贷风控、支付/电商交易反欺诈、AI + 风控策略** 岗位的三大核心实战项目，全程以**业务商业收益（ROI / 净挽损）与工业界真实风控标准（零泄露、OOT、KS/PSI/CSI、概率校准、误杀红线、Oaxaca 归因）**为导向。

---

## 📂 作品集总览

| 项目 | 赛道定位 | 数据规模 | 核心技术与风控方法论 | 量化商业成果（独立 OOT 回测） | 交付物入口 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[01 消费信贷全链路风控](./01_credit_risk_lending_club/)** | 银行 / 消金 / 助贷<br>贷前风控策略与建模 | Lending Club<br>**39.6 万笔**真实信贷 | DuckDB SQL 零泄露宽表、右删失排查、WOE/IV 逻辑回归评分卡、LightGBM + Isotonic 校准 + SHAP、Cut-off 利润寻优、Swap-in/out、5 档定价、宏观压力测试 | 最优策略净收益 **\$19.15M（较原平台 +117.6%，ROI 翻倍至 1.50%）**；同通过率 Swap-in/out 净增 **+\$11.11M**；校准后 ECE 降 93% | [评审报告](./01_credit_risk_lending_club/reports/credit_risk_strategy_review.md) · [Streamlit 模拟器](./01_credit_risk_lending_club/app/streamlit_app.py) |
| **[02 互联网交易反欺诈与图谱](./02_fraud_detection_ecommerce/)** | 支付 / 电商 / 本地生活<br>交易反欺诈与业务风控 | Sparkov<br>**185.2 万笔**交易流水 | DuckDB 1h/24h/7d 严格前序滑窗、NetworkX 卡-商户二部图（48万边/PageRank/1-hop 传导）、Isolation Forest 零标签冷启动、LightGBM 消融实验、四级分级处置（Block/Review/MFA/Pass） | 引入滑窗+图谱后 **PR-AUC 0.808→0.964**，FPR=0.1% 下拦住 **98.4% 欺诈金额**；四级处置扭亏为盈 **+\$370.8k（净增挽损 +\$480.5k）**，直接误杀率仅 **0.017%** | [复盘报告](./02_fraud_detection_ecommerce/reports/fraud_strategy_review.md) · [Streamlit 模拟器](./02_fraud_detection_ecommerce/app/streamlit_app.py) |
| **[03 AI 风控异动归因 Agent](./03_ai_risk_copilot_agent/)** | 前沿方向<br>AI + 风控 Copilot | 复用前两大项目<br>**218 万+**真实记录 | 控制图 Z-Score 异动捕获、**Oaxaca Mix vs Rate 数学分解**、多维贡献度下钻、特征 CSI 监控、应急策略仿真、Tool-Use Agent 编排（离线零幻觉 + 可选 LLM 追问） | 秒级定位 2015 信贷恶化（Mix +2.02% / Rate +5.88%）与 2020-05 深夜盗刷突袭（深夜贡献 +10.2bps），自动生成《异动排查日报》与 3 套应急收紧仿真 | [信贷日报](./03_ai_risk_copilot_agent/reports/credit_anomaly_daily_report.md) · [反欺诈日报](./03_ai_risk_copilot_agent/reports/fraud_anomaly_daily_report.md) · [Copilot 看板](./03_ai_risk_copilot_agent/app/streamlit_app.py) |

---

## 🚀 快速启动三大交互式决策模拟器

```powershell
# 项目一：消费信贷风控策略与风险定价模拟器 (端口 8501)
& "D:\DevTools\PythonEnvs\main\python.exe" -m streamlit run "D:\Projects\金融风控\01_credit_risk_lending_club\app\streamlit_app.py" --server.port 8501

# 项目二：互联网交易反欺诈与团伙图谱模拟器 (端口 8502)
& "D:\DevTools\PythonEnvs\main\python.exe" -m streamlit run "D:\Projects\金融风控\02_fraud_detection_ecommerce\app\streamlit_app.py" --server.port 8502

# 项目三：AI 风控大盘异动归因 Copilot Agent (端口 8503)
& "D:\DevTools\PythonEnvs\main\python.exe" -m streamlit run "D:\Projects\金融风控\03_ai_risk_copilot_agent\app\streamlit_app.py" --server.port 8503
```
