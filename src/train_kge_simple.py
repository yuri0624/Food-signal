# -*- coding: utf-8 -*-
"""
Lightweight TransE for FoodSignal (CPU only)
- 学習対象の三つ組: 
  (food, contains, compound), (compound, relation, target), そして
  (food, affects, target)  ※2-hop(Food-Compound-Target)から合成
- 出力:
  models/kge_simple.pt   ... PyTorch state_dict
  models/kge_meta.json   ... id→index の辞書など
  data/_triples_train.tsv... 学習に使った三つ組
"""

import os, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

random.seed(42); np.random.seed(42); torch.manual_seed(42)

DATA_DIR = Path("data")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)

def load_triples():
    # 1) food-compound
    fc = pd.read_csv(DATA_DIR/"food_compound.csv", dtype=str)
    fc = fc.dropna()[["food_id","compound_id"]].drop_duplicates()
    triples = [(f, "contains", c) for f,c in fc.values]

    # 2) compound-target（関係ラベルをそのまま利用）
    ct = pd.read_csv(DATA_DIR/"compound_target.csv", dtype=str)
    if "relation" not in ct.columns:
        ct["relation"] = "modulates"
    ct = ct.dropna(subset=["compound_id","target_id","relation"])
    # 代表ラベルのみ（ノイズ列対策）
    ok = {"activates","inhibits","modulates","binds"}
    ct["relation"] = ct["relation"].str.strip().str.lower()
    ct = ct[ct["relation"].isin(ok)]
    triples += [(c, r, t) for c,r,t in ct[["compound_id","relation","target_id"]].values]

    # 3) 2-hop から (food, affects, target) を合成（学習に効く）
    #    Food --contains--> Compound --(r)--> Target が存在する組
    ct_map = {}
    for c,r,t in ct[["compound_id","relation","target_id"]].values:
        ct_map.setdefault(c, set()).add((r,t))
    affects = set()
    for f,c in fc.values:
        if c in ct_map:
            for r,t in ct_map[c]:
                affects.add((f,"affects",t))
    triples += list(affects)

    df = pd.DataFrame(triples, columns=["h","r","t"]).drop_duplicates()
    df.to_csv(DATA_DIR/"_triples_train.tsv", sep="\t", index=False)
    return df

class TransE(nn.Module):
    def __init__(self, n_ent, n_rel, dim=128, margin=1.0):
        super().__init__()
        self.ent = nn.Embedding(n_ent, dim)
        self.rel = nn.Embedding(n_rel, dim)
        nn.init.uniform_(self.ent.weight, -6/np.sqrt(dim), 6/np.sqrt(dim))
        nn.init.uniform_(self.rel.weight, -6/np.sqrt(dim), 6/np.sqrt(dim))
        self.margin = margin
        self.L1 = True

    def score(self, h, r, t):
        # -||h + r - t||
        x = self.ent(h) + self.rel(r) - self.ent(t)
        s = -x.abs().sum(dim=1) if self.L1 else -(x**2).sum(dim=1)
        return s

    def forward(self, pos, neg):
        hp, rp, tp = pos[:,0], pos[:,1], pos[:,2]
        hn, rn, tn = neg[:,0], neg[:,1], neg[:,2]
        sp = self.score(hp, rp, tp)
        sn = self.score(hn, rn, tn)
        loss = torch.relu(self.margin - sp + sn).mean()
        return loss

def build_index(triples):
    ents = sorted(set(triples["h"]).union(set(triples["t"])))
    rels = sorted(set(triples["r"]))
    e2i = {e:i for i,e in enumerate(ents)}
    r2i = {r:i for i,r in enumerate(rels)}
    return e2i, r2i

def to_idx(triples, e2i, r2i):
    h = triples["h"].map(e2i).values
    r = triples["r"].map(r2i).values
    t = triples["t"].map(e2i).values
    arr = np.stack([h,r,t], axis=1).astype(np.int64)
    return torch.from_numpy(arr)

def negative_sampling(pos_idx, n_ent):
    # t をランダム置換
    neg = pos_idx.clone()
    neg[:,2] = torch.randint(0, n_ent, (len(pos_idx),), dtype=torch.long)
    return neg

def main():
    triples = load_triples()
    e2i, r2i = build_index(triples)
    pos_all = to_idx(triples, e2i, r2i)

    n_ent, n_rel = len(e2i), len(r2i)
    print(f"Triples: {len(triples)}  Entities: {n_ent}  Relations: {n_rel}")

    model = TransE(n_ent, n_rel, dim=128, margin=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 学習ループ
    epochs = 10
    batch = 2048
    for ep in range(1, epochs+1):
        perm = torch.randperm(len(pos_all))
        losses = []
        for i in range(0, len(pos_all), batch):
            idx = perm[i:i+batch]
            pos = pos_all[idx]
            neg = negative_sampling(pos, n_ent)
            loss = model(pos, neg)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"[epoch {ep:02d}] loss={np.mean(losses):.4f}  batches={len(losses)}")

    # 保存
    torch.save(model.state_dict(), MODEL_DIR/"kge_simple.pt")
    meta = {"e2i": e2i, "r2i": r2i, "dim": 128, "margin": 1.0}
    with open(MODEL_DIR/"kge_meta.json","w") as f:
        json.dump(meta, f)
    print("✅ Saved: models/kge_simple.pt, models/kge_meta.json")

if __name__ == "__main__":
    main()
