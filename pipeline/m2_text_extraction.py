# -*- coding: utf-8 -*-
"""
M2 文本变量抽取（带证据跨度，不生成行政事实）
=====================================================================
G2 开工时点、G1 治疗领域/剂型、G3 HS6 用途，统一结构化输出。
规则：date_verbatim / evidence_span 必须是输入文本逐字子串；无证据输出 none，
      不许推测日期/贸易额/病例数/注册状态。模型输出仅为待评估系统。
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from common import CFG, set_seed, pack, load_model_outputs

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

def span_ok(span, text) -> bool:
    return isinstance(span, str) and span.strip() != "" and span in str(text)

def run():
    set_seed()
    # ---- G2 开工时点抽取（严格证据校验）----
    # 模型输出键是 unit_id(G2-0001)，语料表键是 record_id(G2F-xxxxx)；
    # 标注工作台表同时含两者与 text_blob，作为映射主表（277 条 = 有模型输出者）。
    import json
    PACK = __import__("common").PACK
    wb = Path(PACK) / "annotation_workbench" / "G2_标注任务.csv"
    g2 = pd.read_csv(wb, dtype=str).fillna("")
    # 2026-12-16 round C (m-10): the workbench carries AidData `status`, not the
    # date-evidence stratum S1-S3. Keep both, under names that say which is which:
    #   aiddata_status  <- workbench `status`
    #   s1_s2_s3        <- corpus gcdf_health_text.csv `stratum` (keyed by record_id)
    cor = pd.read_csv(pack("g2_text"), dtype=str).fillna("")
    s_map = dict(zip(cor["record_id"], cor["stratum"]))
    m2 = load_model_outputs("G2")
    rows = []
    for _, r in g2.iterrows():
        uid = r["unit_id"]                      # 与模型输出 custom_id 对齐
        resp = m2.get(uid, {}).get("response", {})
        label = resp.get("label", "")
        dv = resp.get("date_verbatim", "") or ""
        span = resp.get("evidence_span", "") or ""
        # 逐字子串校验：不满足则不接受该抽取（禁止推测行政事实）
        valid = span_ok(span, r["text_blob"])
        dv_valid = (not dv) or span_ok(dv, r["text_blob"])
        rows.append(dict(
            unit_id=uid, record_id=r.get("record_id", ""), model_label=label,
            date_verbatim=dv if dv_valid else "",
            evidence_span=span if valid else "",
            evidence_valid=int(valid and dv_valid) if label else 0,
            aiddata_status=r.get("status", ""),
            s1_s2_s3=s_map.get(r.get("record_id", ""), "")))
    g2o = pd.DataFrame(rows)
    g2o.to_csv(OUT / "m2_g2_date_extraction.csv", index=False, encoding="utf-8-sig")
    print(f"[M2] G2 抽取 {len(g2o)} 条；证据跨度校验通过 {int(g2o['evidence_valid'].sum())} 条")

    # ---- G3 HS 用途抽取 ----
    g3 = pd.read_csv(pack("g3_units"), dtype=str).fillna("")
    m3 = load_model_outputs("G3")
    rows = []
    for _, r in g3.iterrows():
        uid = r["unit_id"]
        resp = m3.get(uid, {}).get("response", {})
        label = resp.get("label", "")
        span = resp.get("evidence_span", "") or ""
        ev_text = str(r.get("candidate_product_text", "")) + " " + str(r.get("therapeutic_area", ""))
        valid = span_ok(span, ev_text) if span else int(label == "undetermined")
        rows.append(dict(unit_id=uid, code=r.get("code", ""), code_level=r.get("code_level", ""),
                         model_label=label, evidence_span=span,
                         evidence_valid=int(valid), stratum=r.get("stratum", "")))
    g3o = pd.DataFrame(rows)
    g3o.to_csv(OUT / "m2_g3_hs_use_extraction.csv", index=False, encoding="utf-8-sig")
    print(f"[M2] G3 抽取 {len(g3o)} 条；证据跨度校验通过 {int(g3o['evidence_valid'].sum())} 条")

    # ---- G1 治疗领域/剂型（从产品证据池派生，供下游控制变量）----
    pq = pd.read_csv(pack("pq_product_evidence"), dtype=str).fillna("")
    print(f"[M2] G1 产品证据池 {len(pq)} 条（治疗领域字段供下游控制变量，非金标准）")
    return g2o, g3o

if __name__ == "__main__":
    run()
