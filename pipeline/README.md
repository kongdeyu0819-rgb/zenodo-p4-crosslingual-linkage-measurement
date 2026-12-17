# P4 方法管道 M1–M5（2026-12-07 骨架版）

> 全部代码读冻结启动包的真实语料，无模拟数据。全部设定冻结于 `SAP.md` 与 `config_p4.yaml`。
> 本机 Python：`C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe`

## 模块与实跑状态

| 模块 | 脚本 | 状态 | 真实输出 |
|---|---|---|---|
| M1 跨语言实体链接 | `m1_entity_linkage.py` | ✅ 跑通 | `out/m1_linkage_scored.csv`（500 对，嵌入降级 TFIDF-char，一对一冲突 2 对） |
| M2 文本变量抽取 | `m2_text_extraction.py` | ✅ 跑通 | `out/m2_g2_date_extraction.csv`（277，证据校验通过 230）、`m2_g3_hs_use_extraction.csv`（300/258） |
| M3 概率校准 | `m3_calibration.py` | ✅ 跑通 | `out/m3_calibration_status.csv`；ECE/Brier **不伪造**，三态阈值待 κ 标定 |
| M4 误差传播 | `m4_error_propagation.py` | ✅ 跑通 | `out/m4_error_propagation_deltas.csv`（12 行，5/10/20%）、`m4_network_bounds.csv` |
| M5 因果估计层 | `m5_causal.py` | ✅ 跑通 | `out/m5_dml_demo.csv`（n=2270，示范 ATT）、`m5_causal_interface_status.csv` |
| 评估协议 | `evaluate.py` | ✅ 跑通 | `out/eval_baseline_scores.csv`、`eval_strata_distribution.csv`、`eval_protocol_status.csv` |

## 关键诚实约束（均已写进代码）

1. **金标准只能由人写**：所有模块只读模型输出（待评估系统），不产生也不冒充金标准。
2. **ECE/Brier 不伪造**：模型 confidence 是标量非类别概率，无标准映射口径，留占位与说明。
3. **三态阈值待标定**：κ≥0.8 前一律 `pending_calibration`，不人工拍脑袋放行。
4. **行政事实不生成**：M2 的 date_verbatim/evidence_span 做逐字子串校验，不满足即丢弃，不补全。
5. **不重报三篇结论**：M4 基线取三篇已定稿结果作锚点，只叠加错分扰动的 Δ；M5 为方法示范，与 CS/BJS 并列不替代。
6. **断网可复跑**：嵌入优先 BGE-M3，失败自动降级 TF-IDF 字符 n-gram；LLM 付费 API suspended，本地开源兜底配置就位。

## 复跑顺序

```bash
python common.py            # 仅导入，无输出
python m1_entity_linkage.py
python m2_text_extraction.py
python m3_calibration.py
python m4_error_propagation.py
python m5_causal.py
python evaluate.py
```

## 待金标准就绪后补做（当前不做，避免伪造）

- κ 达标后用人工金标准计算 precision/recall/F1/PR-AUC、模型 macro-F1（评分脚本 `score_annotations.py` v3 已备）。
- 用金标准标定三态阈值，重跑 M1 的 tri_state 与 M3 的选择性风险—覆盖曲线。
- 确定 confidence→类别概率映射口径后补 ECE/Brier。
- 三个 Case 用真实错分率（来自金标准对照）替换方法演示的扰动框架。
