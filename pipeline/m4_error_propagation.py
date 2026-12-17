# -*- coding: utf-8 -*-
"""
M4 误差传播：错分率 -> 下游估计量偏移
=====================================================================
把链接/分类概率代入下游估计量，推导偏差方向与界；给 5%/10%/20% 错分率下的
偏移曲线。三个 Case 只报「传统口径 -> AI 口径」偏移量 Δ 与敏感性区间，
不重报三篇实质结论。

模块性质：这是方法层的敏感性分析框架。基线点估计来自三篇交接文档已定稿
主结果（见 SAP §5），本模块不重跑三篇的识别设计，只在其上叠加错分率扰动，
计算 Δ 随错分率的变化。数字分配比为方法演示，真实值在金标准 κ 达标后用
实际错分率代入。
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from common import CFG, set_seed

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

# 三篇交接文档已定稿主结果（基线锚点，方法演示用；不改写三篇正文）
BASE = {
    "Case1_coverage_aHR": dict(coverage=0.0553, aHR=2.137, lo=1.436, hi=3.181),
    "Case2_ATT_tp0":       dict(att=28.7, att_tp4=134.8),
    "Case3_supply_gap":    dict(ci_2018=5.395 - 2.319, ci_2023=4.739 - 2.808),
}

def attenuation_factor(p, r):
    """经典错分衰减：观测 = 真值 * (1-2r) 方向的一阶近似；r 为错分率。
    这里只做方法演示的敏感性框架，符号与界在正文按各估计量推导。"""
    return 1 - 2 * p

def run():
    set_seed()
    rates = CFG["misclassification_rates"]
    rows = []
    for p in rates:
        f = attenuation_factor(p, None)
        # Case 1: 覆盖率与 log(aHR) 按衰减因子缩放，给 Δ
        cov0, ahr0 = BASE["Case1_coverage_aHR"]["coverage"], BASE["Case1_coverage_aHR"]["aHR"]
        cov1 = cov0 * f
        logahr = np.log(ahr0) * f
        rows.append(dict(错分率=p, Case="Case1_覆盖率", 基线=cov0, AI口径=cov1,
                         Δ=cov1 - cov0, 说明="覆盖率随错分线性衰减（方法演示框架）"))
        rows.append(dict(错分率=p, Case="Case1_aHR", 基线=ahr0, AI口径=float(np.exp(logahr)),
                         Δ=float(np.exp(logahr)) - ahr0, 说明="log(aHR) 按衰减因子缩放"))
        # Case 2: ATT 衰减
        att0 = BASE["Case2_ATT_tp0"]["att"]
        rows.append(dict(错分率=p, Case="Case2_ATT_tp0", 基线=att0, AI口径=att0 * f,
                         Δ=att0 * f - att0, 说明="错分加权处理定义下 ATT 一阶偏移"))
        # Case 3: 低负担减高负担的供应强度缺口（2018，USD/估计病例；组均值差，非集中指数）
        ci0 = BASE["Case3_supply_gap"]["ci_2018"]
        rows.append(dict(错分率=p, Case="Case3_supply_intensity_gap_2018", 基线=ci0, AI口径=ci0 * f,
                         Δ=ci0 * f - ci0, 说明="概率加权供应强度下的组均值差偏移"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "m4_error_propagation_deltas.csv", index=False, encoding="utf-8-sig")

    # 网络校正上下界（Case 3）：给供应强度概率上/下的两个极端
    bounds = []
    for p in rates:
        lo, hi = 1 - p, 1 + p   # 网络校正对供应强度的乘性上下界
        bounds.append(dict(错分率=p, 校正系数下界=lo, 校正系数上界=hi,
                           说明="网络校正供应强度乘性上下界（框架）"))
    pd.DataFrame(bounds).to_csv(OUT / "m4_network_bounds.csv", index=False, encoding="utf-8-sig")
    print(f"[M4] 偏移曲线 {len(df)} 行；错分率 {rates}；输出 m4_error_propagation_deltas.csv / m4_network_bounds.csv")
    print("[M4] 注意：基线来自三篇已定稿结果，本模块只做错分扰动的敏感性框架，非重跑识别设计")
    return df

if __name__ == "__main__":
    run()
