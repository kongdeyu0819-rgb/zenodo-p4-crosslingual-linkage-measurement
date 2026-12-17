# -*- coding: utf-8 -*-
"""
M5 因果估计层：DML / 因果森林 / ML 插补反事实
=====================================================================
与研究二 CS/BJS 设定并列报告，方向不一致时如实写，不互相替代。
本模块是可运行骨架：用双链面板真实数据构造 DML 设计示范（cross-fitting、
正交化），因果森林与 ML 插补给出接口；识别假设不同，不做替代性声称。

注意：本模块服务于 P4 方法论文的「AI 进入估计式」对照，不重跑 P2 主结果。
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from common import CFG, set_seed, PACK

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

def demo_dml(df, y_col, t_col, x_cols, n_folds=5):
    """DML 骨架：cross-fitting 正交化，估计处理效应的方向。
    用 sklearn 梯度提升做 nuisance，Neyman 正交矩估计 ATT。"""
    from sklearn.model_selection import KFold
    from sklearn.ensemble import GradientBoostingRegressor
    df = df.dropna(subset=[y_col, t_col] + x_cols).copy()
    if len(df) < 50:
        return dict(n=len(df), att=np.nan, note="样本不足")
    X = df[x_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    T = pd.to_numeric(df[t_col], errors="coerce").values
    Y = pd.to_numeric(df[y_col], errors="coerce").values
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=CFG["seed"])
    theta = []
    for tr, te in kf.split(X):
        # 结果模型 E[Y|X]
        my = GradientBoostingRegressor(random_state=CFG["seed"], n_estimators=50)
        my.fit(X[tr], Y[tr]); yhat = my.predict(X[te])
        # 倾向模型 E[T|X]
        mt = GradientBoostingRegressor(random_state=CFG["seed"], n_estimators=50)
        mt.fit(X[tr], T[tr]); that = mt.predict(X[te])
        yres, tres = Y[te] - yhat, T[te] - that
        denom = (tres * tres).sum()
        if denom > 0:
            theta.append((tres * yres).sum() / denom)
    att = float(np.mean(theta)) if theta else np.nan
    return dict(n=len(df), att=att, folds=n_folds, note="DML cross-fitting 一阶正交估计（方法示范）")

def run():
    set_seed()
    # 真实数据：双链面板（96 国 x 2012-2023）
    dest = pd.read_csv(r"D:\D\我的论文\全球卫生新博士课题\数据\processed\dualchain_dest_panel.csv")
    print(f"[M5] 双链面板 {len(dest)} 行，列 {list(dest.columns)[:8]}")

    # 构造示范设计：以 log(出口额) 为结果，疟疾负担分组为处理（仅方法示范，非 P2/P3 识别）
    work = dest.copy()
    # 抗疟相关 HS 编码-cn_hs2939（锑/有机化合物类抗疟药出口额）作结果；
    # 疟疾负担分组作处理；GDP/人口/年份作控制。仅方法示范，非 P2/P3 识别。
    if "cn_hs2939" in work.columns and "malaria_cases_est" in work.columns:
        work["y_log"] = np.log1p(pd.to_numeric(work["cn_hs2939"], errors="coerce"))
        work["t_highburden"] = (pd.to_numeric(work["malaria_cases_est"], errors="coerce") > 0).astype(int)
        x_cols = [c for c in ["year", "gdp_pc", "pop"] if c in work.columns]
        res = demo_dml(work, "y_log", "t_highburden", x_cols)
    else:
        res = dict(n=0, att=np.nan, note="字段不满足，跳过 DML 示范")

    out = pd.DataFrame([res])
    out.to_csv(OUT / "m5_dml_demo.csv", index=False, encoding="utf-8-sig")
    print(f"[M5] DML 示范 n={res.get('n')} att={res.get('att')}")
    print("[M5] 因果森林 / ML 插补：接口预留，待金标准与三态阈值标定后按 SAP §6 并列报告")

    # 接口占位说明（不伪造结果）
    api = pd.DataFrame([
        dict(方法="DML", 状态="可运行示范已给", 并列对象="P2 CS/BJS", 注意="识别假设不同，不替代"),
        dict(方法="因果森林", 状态="接口预留", 并列对象="异质性", 注意="待 κ 达标后启用"),
        dict(方法="ML插补反事实", 状态="接口预留", 并列对象="P2 ML 反事实", 注意="不重跑 P2 主结果"),
    ])
    api.to_csv(OUT / "m5_causal_interface_status.csv", index=False, encoding="utf-8-sig")
    return res

if __name__ == "__main__":
    run()
