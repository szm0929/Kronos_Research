"""把 Kronos 不确定性特征并入因子词表, 加当日截面 z(csz_kro_*), 存扩展表供第二轮演化。"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--feats", required=True)
ap.add_argument("--unc", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

F = pd.read_parquet(a.feats)
F["symbol"] = F["symbol"].astype(str)
U = pd.read_parquet(a.unc)
U["symbol"] = U["symbol"].astype(str)
F = F.merge(U, on=["symbol", "date"], how="left")
for c in ["kro_ent", "kro_mxp", "kro_cn"]:
    F[c] = F[c].fillna(F[c].median())
    F["csz_" + c] = F.groupby("date")[c].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
F = F.replace([np.inf, -np.inf], 0.0).fillna(0.0)
F.to_parquet(a.out)
print(f"扩展表 {F.shape} 已存 {a.out}")
print("新增列:", [c for c in F.columns if "kro" in c])
