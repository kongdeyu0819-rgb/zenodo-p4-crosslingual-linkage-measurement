# -*- coding: utf-8 -*-
"""P4 管道公共工具：配置加载、路径解析、嵌入降级、可复现种子。"""
from __future__ import annotations
import json, random, hashlib
from pathlib import Path
import yaml

P4 = Path(__file__).resolve().parent
CFG = yaml.safe_load((P4 / "config_p4.yaml").read_text(encoding="utf-8"))
PACK = Path(CFG["pack_root"])

def set_seed(seed: int | None = None):
    s = seed or CFG["seed"]
    random.seed(s)
    try:
        import numpy as np
        np.random.seed(s)
    except Exception:
        pass
    return s

def pack(path_key: str) -> Path:
    """解析启动包内相对路径。"""
    return PACK / CFG["corpus"][path_key]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_model_outputs(g: str) -> dict:
    """读取冻结模型输出（待评估系统），按 custom_id 索引。"""
    out = {}
    p = PACK / CFG["model_outputs"][g]
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["custom_id"])] = r
    return out

def get_embedder():
    """本地开源嵌入模型优先，失败用 TF-IDF 字符 n-gram 兜底（断网可跑）。
    返回 (name, callable(list[str])->list[list[float]])。"""
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("BAAI/bge-m3", cache_folder=str(P4 / CFG["embedding"]["cache_dir"]))
        return "BGE-M3", (lambda texts: m.encode(texts, normalize_embeddings=True).tolist())
    except Exception:
        pass
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        def tfidf(texts):
            v = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
            return v.fit_transform(texts).toarray().tolist()
        return "TFIDF-char-fallback", tfidf
    except Exception as e:
        raise RuntimeError("无可用嵌入兜底：需 scikit-learn") from e

def normalize_name(s: str) -> str:
    """公司名归一化：全角->半角、去法律后缀、小写、压缩空白。繁简/拼音留给嵌入层。"""
    if not isinstance(s, str):
        return ""
    s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
    s = s.replace("　", " ").lower()
    for suf in ["co., ltd", "co.,ltd", "co ltd", "limited", "ltd", "inc", "corp",
                "股份有限公司", "有限公司", "有限责任公司", "公司", " biotech", " pharmaceutical"]:
        s = s.replace(suf, " ")
    return " ".join(s.split())
