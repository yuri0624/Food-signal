# -*- coding: utf-8 -*-
"""
学習済み TransE を使って (food, affects, target) のスコアを推定
- 既知の (food, affects, target) は除外（2-hop から合成済み）
- 上位候補を CSV 出力
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

DATA_DIR = Path("data")
MODEL_DIR = Path("models")

class TransE(nn.Module):
    def __init__(self, n_ent, n_rel, dim=128, margin=1.0):
        super().__init__()
        self.ent = nn.Embedding(n_ent, dim)
        self.rel = nn.Embedding(n_rel, dim)
        self.margin = margin
        self.L1 = True
    def score(self, h, r, t):
        x = self.ent(h) + self.rel(r) - self.ent(t)
        return -x.abs().sum(dim=1)

def main(topk=200):
    # メタ・モデル読込
    meta = json.load(open(MODEL_DIR/"kge_meta.json"))
    e2i, r2i = meta["e2i"], meta["r2i"]
    i2e = {int(v):k for k,v in e2i.items()}
    i2r = {int(v):k for k,v in r2i.items()}
    n_ent, n_rel, dim = len(e2i), len(r2i), meta["dim"]

    model = TransE(n_ent, n_rel, dim=dim, margin=meta["margin"])
    model.load_state_dict(torch.load(MODEL_DIR/"kge_simple.pt", map_location="cpu"))
    model.eval()

    # エンティティIDの集合
    foods   = pd.read_csv(DATA_DIR/"foods.csv", dtype=str)["food_id"].tolist()
    targets = pd.read_csv(DATA_DIR/"targets.csv", dtype=str)["target_id"].tolist()
    foods   = [f for f in foods if f in e2i]
    targets = [t for t in targets if t in e2i]

    # 既知 (food, affects, target) を除外
    tri = pd.read_csv(DATA_DIR/"_triples_train.tsv", sep="\t")
    known = set(map(tuple, tri.values.tolist()))
    r_aff = "affects"
    if r_aff not in r2i:
        raise SystemExit("affects relation not found in trained model.")

    # スコア計算（バッチ）
    cand = []
    r_idx = torch.tensor([r2i[r_aff]], dtype=torch.long).repeat(1024)
    for f in foods:
        f_idx = torch.tensor([e2i[f]], dtype=torch.long).repeat(1024)
        buf = []
        for j in range(0, len(targets), 1024):
            ts = targets[j:j+1024]
            t_idx = torch.tensor([e2i[t] for t in ts], dtype=torch.long)
            f_batch = f_idx[:len(ts)]
            r_batch = r_idx[:len(ts)]
            with torch.no_grad():
                s = model.score(f_batch, r_batch, t_idx).numpy()
            for t,score in zip(ts, s):
                if (f, r_aff, t) not in known:
                    buf.append((f, t, float(score)))
        if buf:
            cand.extend(buf)

    df = pd.DataFrame(cand, columns=["food_id","target_id","score"])
    df = df.sort_values("score", ascending=False).head(topk).reset_index(drop=True)

    # わかりやすい名前付与
    foods_df   = pd.read_csv(DATA_DIR/"foods.csv", dtype=str)
    targets_df = pd.read_csv(DATA_DIR/"targets.csv", dtype=str)
    df = df.merge(foods_df, on="food_id", how="left")
    # targets: gene_symbol / target_nameのどちらか
    name_col = "gene_symbol" if "gene_symbol" in targets_df.columns else ( "target_name" if "target_name" in targets_df.columns else None )
    if name_col:
        targets_df = targets_df[["target_id", name_col]].rename(columns={name_col:"target_name"})
    df = df.merge(targets_df, on="target_id", how="left")

    outp = DATA_DIR/"novel_food_target_scores.csv"
    df.to_csv(outp, index=False)
    print(f"✅ Saved: {outp}  rows={len(df)}")

if __name__ == "__main__":
    main()
