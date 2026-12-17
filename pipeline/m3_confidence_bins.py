# -*- coding: utf-8 -*-
r"""M3 分档经验错误率（可复跑）。

读取评分脚本产出的配对明细（gold/pred/conf/agree），按 confidence 分档统计经验错误率。
ECE/Brier 不计算：模型输出为标量 confidence，无类别概率映射口径。
分母随金标准可用条数变化：2026-12-08 收尾后 G1 由 428 → 445。

输入：PACK/annotation_workbench/score_results/G{1,2,3}_配对明细.csv
输出：P4/pipeline/out/m3_confidence_bin_error.csv
"""
import pandas as pd
from pathlib import Path

ROOT = Path(r"D:\D\我的论文\新设计全球卫生")
RES = ROOT / "AI语料与金标准启动包_2026-11-28" / "annotation_workbench" / "score_results"
OUT = ROOT / "论文P4" / "pipeline" / "out"

BINS = [0, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
LABELS = ["≤0.70", "0.70-0.80", "0.80-0.90", "0.90-0.95", "0.95-0.99", "0.99-1.00"]


def main():
    rows = []
    for g in ["G1", "G2", "G3"]:
        d = pd.read_csv(RES / f"{g}_配对明细.csv")
        d["conf_bin"] = pd.cut(d["conf"], bins=BINS, labels=LABELS)
        gb = d.groupby("conf_bin", observed=True)["agree"].agg(n="size", accuracy="mean")
        for idx, r in gb.iterrows():
            rows.append(dict(套=g, confidence档=str(idx), n=int(r["n"]),
                             经验错误率=round(1 - r["accuracy"], 4)))
        print(f"[{g}] n={len(d)}")
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "m3_confidence_bin_error.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print(f"已落盘 {OUT / 'm3_confidence_bin_error.csv'}")


if __name__ == "__main__":
    main()
