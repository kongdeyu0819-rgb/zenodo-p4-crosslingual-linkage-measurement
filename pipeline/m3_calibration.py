# -*- coding: utf-8 -*-
r"""
M3 概率校准（诚实版）
=====================================================================
- 三态阈值：设计为由金标准标定（κ≥0.8 为前置门槛），阈值由模型 confidence 排序 + 目标复核负担确定；
  本轮未应用，config_p4.yaml 的三个阈值保持 null，输出停留在标定前阶段。
- 选择性风险—覆盖曲线：按模型 confidence 降序，逐个阈值给覆盖率与累计错误率。
  κ 达标后改用 score_results 的配对明细（含 gold/pred/conf/agree）真实计算；
  状态表报「coverage 不超过 0.80 / 0.50 的最后一点」（floor，2026-12-16 统一取点方向），
  不改用区间最小值。
- ECE / Brier：模型输出 confidence 是标量、非类别概率，无标准概率映射口径 →
  本模块明确不伪造，输出占位说明，待口径确定后补。
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from common import CFG, set_seed

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
RES = Path(CFG["pack_root"]) / "annotation_workbench" / "score_results"

def selection_curve(df, conf_col="conf"):
    d = df.dropna(subset=[conf_col, "agree"]).sort_values(conf_col, ascending=False).reset_index(drop=True)
    n = len(d)
    if n == 0:
        return pd.DataFrame()
    correct = d["agree"].astype(int).cumsum()
    total = np.arange(1, n + 1)
    return pd.DataFrame(dict(
        rank=total,
        threshold=d[conf_col].values,
        coverage=total / n,
        selective_error=1 - correct / total,
    ))

def run():
    set_seed()
    notes = []
    for g in ["G1", "G2", "G3"]:
        p = RES / f"{g}_配对明细.csv"
        if p.exists():
            df = pd.read_csv(p)
            curve = selection_curve(df)
            curve.to_csv(OUT / f"m3_{g}_selection_curve.csv", index=False, encoding="utf-8-sig")
            # 口径：取 coverage 不超过 0.80 / 0.50 的最后一点（floor），
            # 与 Figure 2 的读法一致（2026-12-16 round C, m-8：三处取点方向统一）。
            # 旧写法取绝对值最近点，G2 在 0.80 会落到上方点 0.8014 → 0.2613。
            i80 = curve.index[curve["coverage"] <= 0.80 + 1e-12][-1]
            i50 = curve.index[curve["coverage"] <= 0.50 + 1e-12][-1]
            e80 = float(curve.loc[i80, "selective_error"])
            e50 = float(curve.loc[i50, "selective_error"])
            curve_note = f"真实曲线已算(n={len(df)})：coverage=0.80 处错误率={e80:.4f}，coverage=0.50 处={e50:.4f}"
            print(f"[M3] {g}: {curve_note}")
        else:
            curve_note = "配对明细缺失，待κ达标后算"
            print(f"[M3] {g}: {curve_note}")
        notes.append(dict(
            套=g, 三态阈值="未应用：config 三个阈值为 null，本轮输出停留在标定前阶段",
            选择性风险覆盖曲线=curve_note,
            ECE="不伪造：confidence为标量非类别概率，映射口径未定",
            Brier="不伪造：同上"))
    pd.DataFrame(notes).to_csv(OUT / "m3_calibration_status.csv", index=False, encoding="utf-8-sig")
    print("[M3] 已更新 out/m3_calibration_status.csv 与三套选择曲线；ECE/Brier 仍不伪造")

if __name__ == "__main__":
    run()
