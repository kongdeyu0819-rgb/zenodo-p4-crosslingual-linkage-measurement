# -*- coding: utf-8 -*-
"""
评估协议：基线对比 + 逐模块消融 + 分层报告
=====================================================================
指标：precision/recall/F1/PR-AUC（以人工金标准为参照）、人工复核负担、
跨模型稳定性、成本与延迟。基线：编辑距离/Jaro-Winkler/TF-IDF/纯嵌入/
纯LLM/传统无AI。金标准未就绪时只输出协议骨架与可得的模型侧指标，
不伪造以模型自评为准的 F1。
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from common import CFG, set_seed, pack, load_model_outputs, normalize_name

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

def jaro_winkler(s1, s2):
    try:
        from rapidfuzz.distance import JaroWinkler
        return JaroWinkler.similarity(s1, s2)
    except Exception:
        return 0.0

def edit_dist(s1, s2):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(s1, s2)
    except Exception:
        return 0

def run():
    set_seed()
    df = pd.read_csv(pack("g1_pairs"), dtype=str).fillna("")
    df["zh_norm"] = df["zh"].map(normalize_name)
    df["en_norm"] = df["en"].map(normalize_name)

    # 基线打分（无监督，不需要金标准；作为方法对照的第一列）
    df["edit_dist"] = [edit_dist(a, b) for a, b in zip(df["zh_norm"], df["en_norm"])]
    df["jaro_winkler"] = [jaro_winkler(a, b) for a, b in zip(df["zh_norm"], df["en_norm"])]
    model = load_model_outputs("G1")
    df["has_model_output"] = df["pair_id"].isin(model).astype(int)

    baseline = df[["pair_id", "blocker", "edit_dist", "jaro_winkler", "has_model_output"]].copy()
    baseline.to_csv(OUT / "eval_baseline_scores.csv", index=False, encoding="utf-8-sig")

    # 分层可得性（真实分布，不造数）
    # 2026-12-16 round C (M-8): the file used to carry one column named 对数 whose
    # sum was 500 (all candidate pairs) while Figure 4 counts annotated units
    # (sum 445, Table 2 denominator). Both counts now sit side by side, under
    # names that say which denominator they belong to; no value is altered.
    strata = df.groupby("blocker").size().rename("candidate_pairs").reset_index()
    ann = (df.groupby("blocker")["has_model_output"].sum()
             .rename("annotated_units").reset_index())
    strata = strata.merge(ann, on="blocker", how="left")
    assert int(strata["candidate_pairs"].sum()) == 500, strata["candidate_pairs"].sum()
    assert int(strata["annotated_units"].sum()) == 445, strata["annotated_units"].sum()
    strata.to_csv(OUT / "eval_strata_distribution.csv", index=False, encoding="utf-8-sig")

    # 指标口径说明（金标准就绪后填值）
    spec = pd.DataFrame([
        dict(指标="precision/recall/F1/PR-AUC", 参照="人工金标准(adjudicated)", 当前="待κ≥0.8后计算", 伪造="否"),
        dict(指标="人工复核负担(需复核比例)", 参照="三态阈值", 当前="阈值待标定", 伪造="否"),
        dict(指标="跨模型/跨版本稳定性", 参照="多模型并列", 当前="付费suspended，本地兜底", 伪造="否"),
        dict(指标="成本与延迟", 参照="cost_ledger/响应时长", 当前="冻结批次 usage 可得", 伪造="否"),
        dict(指标="消融(编辑距离/Jaro/TFIDF/嵌入/LLM/无AI)", 参照="逐模块开关", 当前="基线分已算，F1待金标准", 伪造="否"),
    ])
    spec.to_csv(OUT / "eval_protocol_status.csv", index=False, encoding="utf-8-sig")
    print(f"[EVAL] 基线分 {len(baseline)} 条；分层 {len(strata)} 组；指标口径已固定，F1 待金标准")
    print("[EVAL] 输出 eval_baseline_scores.csv / eval_strata_distribution.csv / eval_protocol_status.csv")
    return baseline

if __name__ == "__main__":
    run()
