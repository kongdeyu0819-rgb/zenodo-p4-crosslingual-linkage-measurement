# -*- coding: utf-8 -*-
"""
M1 跨语言实体链接管道
=====================================================================
归一化 -> 阻塞 -> 多语语义嵌入召回 -> LLM 结构化精排(读冻结输出) ->
图一致性全局分配(一对一/一对多约束) -> 三态输出(自动接受/人工复核/拒绝)

输入：冻结启动包 corups/entity/g1_candidate_pairs.csv + 模型输出_隔离_G1.jsonl
输出：pipeline/out/m1_linkage_scored.csv（打分与三态判定；κ 达标后阈值才生效）
注意：模型输出是待评估系统，金标准只能来自人工；本模块不产生金标准。
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from common import CFG, set_seed, pack, load_model_outputs, get_embedder, normalize_name, sha256

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

def block_key(row) -> str:
    """阻塞键：候选对已由构建器按 B1-B5 生成，这里叠加归一化名首 token 做复核。"""
    return f"{row.get('blocker','')}|{normalize_name(str(row.get('zh','')))[:6]}"

def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def run():
    set_seed()
    df = pd.read_csv(pack("g1_pairs"), dtype=str).fillna("")
    print(f"[M1] 候选对 {len(df)} 条；源 SHA256 {sha256(pack('g1_pairs'))[:16]}")

    # 1) 归一化
    df["zh_norm"] = df["zh"].map(normalize_name)
    df["en_norm"] = df["en"].map(normalize_name)

    # 2) 阻塞（本批候选已是阻塞输出，记录键便于审计）
    df["block_key"] = df.apply(block_key, axis=1)

    # 3) 嵌入召回相似度（本地兜底可跑）
    emb_name, embed = get_embedder()
    texts = (df["zh"].astype(str) + " " + df["en"].astype(str)).tolist()
    vecs = embed(texts)
    # 中英混排单向量相似度无意义，这里用归一化名的字符 Jaccard 作为跨名召回分；
    # 嵌入向量留作后续双塔精排接口（本地/付费模型可替换）。
    def char_jac(a, b):
        a, b = set(str(a)), set(str(b))
        return len(a & b) / len(a | b) if a | b else 0.0
    df["recall_jaccard"] = [char_jac(z, e) for z, e in zip(df["zh_norm"], df["en_norm"])]
    df["embed_dim"] = len(vecs[0]) if vecs else 0
    print(f"[M1] 召回器={emb_name}，嵌入维度={df['embed_dim'].iloc[0]}")

    # 4) LLM 结构化精排：读取冻结输出（待评估系统）
    model = load_model_outputs("G1")
    df["model_decision"] = df["pair_id"].map(
        lambda i: model.get(i, {}).get("response", {}).get("decision", ""))
    df["model_confidence"] = df["pair_id"].map(
        lambda i: model.get(i, {}).get("response", {}).get("confidence", np.nan))
    df["model_needs_review"] = df["pair_id"].map(
        lambda i: model.get(i, {}).get("response", {}).get("needs_human_review", ""))

    # 5) 图一致性全局分配：同 en 对多 zh 时，只允许一个 same（硬约束审计提示）
    en_same = {}
    conflicts = []
    for _, r in df.iterrows():
        if r["model_decision"] == "same":
            e = r["en"]
            if e in en_same and en_same[e] != r["pair_id"]:
                conflicts.append((en_same[e], r["pair_id"]))
            en_same[e] = r["pair_id"]
    df["graph_one_to_one_flag"] = df["pair_id"].isin(
        [x for pair in conflicts for x in pair]).astype(int)

    # 6) 三态输出：阈值未标定前一律人工复核（不伪造阈值）
    thr = CFG["tri_state"]
    if thr["auto_accept"] is None:
        df["tri_state"] = "pending_calibration"
        print("[M1] 三态阈值未标定（需金标准 κ≥0.8），暂标 pending_calibration，不自动放行")
    else:
        c = pd.to_numeric(df["model_confidence"], errors="coerce")
        df["tri_state"] = np.where(
            c >= thr["auto_accept"], "auto_accept",
            np.where(c <= thr["reject"], "reject", "human_review"))

    cols = ["pair_id", "zh", "en", "blocker", "zh_norm", "en_norm", "block_key",
            "recall_jaccard", "embed_dim", "model_decision", "model_confidence",
            "model_needs_review", "graph_one_to_one_flag", "tri_state"]
    df[cols].to_csv(OUT / "m1_linkage_scored.csv", index=False, encoding="utf-8-sig")
    print(f"[M1] 输出 out/m1_linkage_scored.csv（{len(df)} 行）；一对一冲突 {len(conflicts)} 对")
    return df

if __name__ == "__main__":
    run()
