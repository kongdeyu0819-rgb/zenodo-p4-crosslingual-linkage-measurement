# -*- coding: utf-8 -*-
r"""
Authoritative word count for the submission copy (revise round, 2026-12-09).

Two numbers are printed for the body:
  RAW      every token from "## 1. Introduction" up to "## Declarations",
           table rows, image links and table notes included.
  JOURNAL  the same span with markdown table rows and image links removed,
           which is what a journal counts when it excludes tables and figures.

The manuscript now carries four tables and four figures, so the two numbers
differ. Both are reported; the four synced places carry the JOURNAL value and
record the RAW value alongside it so nothing is hidden.

Counts tokens as [A-Za-z0-9]+ matches, unchanged from the v3/v4 convention.

Usage:
  python scripts/count_words.py
  python scripts/count_words.py manuscript/main_draft_v4.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BASE = Path(r"D:\D\我的论文\新设计全球卫生\论文P4")
DEFAULT = BASE / "manuscript" / "main_draft_v4.md"
MD = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
if not MD.is_absolute():
    MD = BASE / MD

START = "## 1. Introduction"

wc = lambda s: len(re.findall(r"[A-Za-z0-9]+", s))
t = MD.read_text(encoding="utf-8")

abstract = re.search(r"(\*\*Objective\.\*\*.*?)\n---", t, re.S).group(1)
body = START + t.split(START, 1)[1].split("## Declarations", 1)[0]
decl = "## Declarations" + t.split("## Declarations", 1)[1].split("## References", 1)[0]
refs = "## References" + t.split("## References", 1)[1]

kept = [ln for ln in body.splitlines()
        if not ln.lstrip().startswith("|") and not ln.lstrip().startswith("![")]
body_journal = "\n".join(kept)

resid = {w: t.count(w) for w in ["*Source:*", "Source:", "D:/", "not part of the manuscript",
                                 "标注协议", "汇总指标", "论文P4", "本文件", "主控", "交付"]}
resid = {k: v for k, v in resid.items() if v}

print(f"FILE: {MD}")
print(f"Abstract (structured, 5 headings) : {wc(abstract)} / 250")
print(f"Body RAW (tables + image links in): {wc(body)}")
print(f"Body JOURNAL (tables/figures out) : {wc(body_journal)} / 4000   <-- enter this in system")
print(f"Declarations (excluded from count) : {wc(decl)}")
print(f"References (excluded from count)   : {wc(refs)}")
print(f"Residual local paths / meta-talk   : {resid or 'none'}")
print(f"VERDICT: abstract {'OK' if wc(abstract) <= 250 else 'OVER'}, "
      f"body {'OK' if wc(body_journal) <= 4000 else 'OVER'}")
