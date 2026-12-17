# -*- coding: utf-8 -*-
r"""
Bootstrap confidence intervals for Cohen's kappa and macro-F1 (P4, 2026-12-09)
================================================================================
Adds percentile-bootstrap intervals to already-frozen point values.
It does NOT change any point value, sample size, gold label, or frozen setting.

Design (fixed to match scripts/score_annotations.py v3, not chosen after results):
  * resampling unit  = annotated unit (G1 pair_id / G2 unit_id / G3 unit_id)
  * scheme           = case resampling with replacement, n = observed n
  * replicates       = 1000
  * seed             = 20261128   (same seed frozen in pipeline/config_p4.yaml)
  * interval         = percentile, 2.5th and 97.5th
  * kappa            : on double-annotated pairs, same call as frozen scorer
  * macro-F1         : gold vs model pairs, same call as frozen scorer
  * degenerate replicate (kappa undefined) -> NaN, dropped, counted

Run:
  C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe scripts/bootstrap_ci_2026-12-09.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

PACK = Path(r"D:\D\我的论文\新设计全球卫生\AI语料与金标准启动包_2026-11-28")
WB = PACK / "annotation_workbench"
RES = WB / "score_results"
OUT = Path(r"D:\D\我的论文\新设计全球卫生\论文P4\outputs\bootstrap")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261128
N_REP = 1000
ALPHA = 0.05

IDCOL = {"G1": "pair_id", "G2": "unit_id", "G3": "unit_id"}
LABELS = {
    "G1": ["same", "different", "uncertain"],
    "G2": ["explicit_timepoint", "status_only", "no_evidence"],
    "G3": ["antimalarial", "other_medicine", "undetermined"],
}


def valid(v, g):
    return str(v).strip() in LABELS[g]


def kappa_of(a, b, g):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            k = cohen_kappa_score(a, b, labels=LABELS[g])
        except Exception:
            return np.nan
    return float(k) if k is not None else np.nan


def macrof1_of(gold, pred, g):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(f1_score(gold, pred, labels=LABELS[g], average="macro", zero_division=0))


def pct_ci(x, alpha=ALPHA):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return (np.nan, np.nan, 0)
    lo = float(np.percentile(x, 100 * alpha / 2))
    hi = float(np.percentile(x, 100 * (1 - alpha / 2)))
    return (lo, hi, int(x.size))


def main():
    frozen = pd.read_csv(RES / "汇总指标.csv", encoding="utf-8-sig", dtype=str).set_index("套")
    rng = np.random.default_rng(SEED)

    rows, rep_rows, checks = [], [], []

    for g in ["G1", "G2", "G3"]:
        idc = IDCOL[g]
        task = pd.read_csv(WB / f"{g}_标注任务.csv", encoding="utf-8-sig", dtype=str).fillna("")

        m_a = task["label_A"].apply(lambda v: valid(v, g))
        m_b = task["label_B"].apply(lambda v: valid(v, g))
        both = task[m_a & m_b].reset_index(drop=True)
        ka = both["label_A"].to_numpy()
        kb = both["label_B"].to_numpy()
        n_kappa = len(both)
        k_point = kappa_of(ka, kb, g)

        d = pd.read_csv(RES / f"{g}_配对明细.csv", encoding="utf-8-sig")
        gold = d["gold"].astype(str).to_numpy()
        pred = d["pred"].astype(str).to_numpy()
        agree = d["agree"].astype(int).to_numpy()
        n_f1 = len(d)
        f_point = macrof1_of(gold, pred, g)
        agree_point = float(agree.mean())

        checks.append(dict(
            set=g, n_kappa_units=n_kappa, n_f1_units=n_f1,
            kappa_recomputed=round(k_point, 4), kappa_frozen=float(frozen.loc[g, "Cohen_kappa"]),
            macroF1_recomputed=round(f_point, 4), macroF1_frozen=float(frozen.loc[g, "模型macro_F1"]),
            agree_recomputed=round(agree_point, 4), agree_frozen=float(frozen.loc[g, "模型一致率"]),
        ))

        idx_k = rng.integers(0, n_kappa, size=(N_REP, n_kappa))
        idx_f = rng.integers(0, n_f1, size=(N_REP, n_f1))
        k_reps, f_reps, a_reps = [], [], []
        for r in range(N_REP):
            ik, iff = idx_k[r], idx_f[r]
            k_reps.append(kappa_of(ka[ik], kb[ik], g))
            f_reps.append(macrof1_of(gold[iff], pred[iff], g))
            a_reps.append(float(agree[iff].mean()))

        k_lo, k_hi, k_used = pct_ci(k_reps)
        f_lo, f_hi, f_used = pct_ci(f_reps)
        a_lo, a_hi, a_used = pct_ci(a_reps)

        rows += [
            dict(set=g, quantity="Cohen_kappa", point=round(k_point, 4), ci_low=round(k_lo, 4),
                 ci_high=round(k_hi, 4), n_units=n_kappa, n_replicates=N_REP,
                 n_replicates_used=k_used, seed=SEED, resample_unit="annotated unit",
                 method="percentile bootstrap"),
            dict(set=g, quantity="macro_F1", point=round(f_point, 4), ci_low=round(f_lo, 4),
                 ci_high=round(f_hi, 4), n_units=n_f1, n_replicates=N_REP,
                 n_replicates_used=f_used, seed=SEED, resample_unit="annotated unit",
                 method="percentile bootstrap"),
            dict(set=g, quantity="model_agreement", point=round(agree_point, 4), ci_low=round(a_lo, 4),
                 ci_high=round(a_hi, 4), n_units=n_f1, n_replicates=N_REP,
                 n_replicates_used=a_used, seed=SEED, resample_unit="annotated unit",
                 method="percentile bootstrap"),
        ]
        for r in range(N_REP):
            rep_rows += [
                dict(set=g, replicate=r, quantity="Cohen_kappa", value=k_reps[r]),
                dict(set=g, replicate=r, quantity="macro_F1", value=f_reps[r]),
                dict(set=g, replicate=r, quantity="model_agreement", value=a_reps[r]),
            ]
        print(f"[{g}] kappa {k_point:.4f} [{k_lo:.4f},{k_hi:.4f}] n={n_kappa} | "
              f"F1 {f_point:.4f} [{f_lo:.4f},{f_hi:.4f}] n={n_f1} | used={k_used},{f_used}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bootstrap_ci_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rep_rows).to_csv(OUT / "bootstrap_ci_replicates.csv", index=False,
                                  encoding="utf-8-sig")

    chk = pd.DataFrame(checks)
    ok = ((chk["kappa_recomputed"] == chk["kappa_frozen"]).all()
          and (chk["macroF1_recomputed"] == chk["macroF1_frozen"]).all()
          and (chk["agree_recomputed"] == chk["agree_frozen"]).all())

    lines = [
        "# Bootstrap 区间报告（P4，2026-12-09）",
        "",
        f"- 脚本：`{Path(__file__).resolve()}`",
        f"- 结果：`{OUT / 'bootstrap_ci_results.csv'}`",
        f"- 重抽明细：`{OUT / 'bootstrap_ci_replicates.csv'}`",
        "- 重抽样单元：标注单元；放回；n = 观测 n",
        f"- 次数 {N_REP}；种子 {SEED}；区间口径 2.5–97.5 百分位",
        "- κ 在双人配对单元上算；macro-F1 在金标准×模型配对上算，均沿用冻结评分器同一调用",
        "- 退化重抽记 NaN 并剔除，`n_replicates_used` 记录实际参与数",
        "",
        "## 点值复算校验（须与冻结 `汇总指标.csv` 逐位一致）",
        "",
        chk.to_markdown(index=False),
        "",
        "## 区间",
        "",
        out.to_markdown(index=False),
        "",
        f"## 判定：点值与冻结值{'完全一致' if ok else '★不一致★'}",
        "",
        "点值未改；区间只含标注单元抽样不确定性，不含模型或 prompt 选择不确定性。",
    ]
    (OUT / "bootstrap_ci_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n点值一致性校验:", "PASS" if ok else "FAIL")
    print(chk.to_string(index=False))
    if not ok:
        raise SystemExit("point values do not reproduce the frozen summary -- abort")


if __name__ == "__main__":
    main()
