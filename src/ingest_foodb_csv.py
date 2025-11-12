# -*- coding: utf-8 -*-
"""
FooDB のエクスポートCSV（食品-化合物の対応）を取り込み、
- data/compounds.csv（化合物マスター）
- data/food_compound.csv（食品-化合物リンク）
を 追記＋重複除去 で更新するユーティリティ。

想定入力: --infile に指定するCSVに少なくとも以下の列があること
  - food_name        (必須)
  - compound_name    (必須)
  - [任意] food_synonym, compound_synonym などは無視されます

使い方:
  python src/ingest_foodb_csv.py --infile data/_foodb_export.csv
"""

import re
import argparse
import pandas as pd
from pathlib import Path

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True, help="FooDBのエクスポートCSV（食品-化合物）")
    args = ap.parse_args()

    Path("data").mkdir(exist_ok=True)

    # 入力読み込み
    raw = pd.read_csv(args.infile)
    cols = [c.strip().lower() for c in raw.columns]
    raw.columns = cols

    # 必須列チェック
    required = ["food_name", "compound_name"]
    for col in required:
        if col not in raw.columns:
            raise SystemExit(f"[ERROR] 必須列が見つかりません: {col}  入力列={raw.columns.tolist()}")

    df = raw[["food_name", "compound_name"]].dropna().copy()
    df = df[(df["food_name"].str.strip() != "") & (df["compound_name"].str.strip() != "")]
    if df.empty:
        raise SystemExit("[ERROR] 有効な行がありません（空のfood_name/compound_nameばかり）")

    # 既存テーブル読み込み
    foods = pd.read_csv("data/foods.csv")  # food_id, food_name
    comps = pd.read_csv("data/compounds.csv") if Path("data/compounds.csv").exists() else pd.DataFrame(columns=["compound_id","compound_name"])
    fc_old = pd.read_csv("data/food_compound.csv") if Path("data/food_compound.csv").exists() else pd.DataFrame(columns=["food_id","compound_id"])

    # food名→ID
    food_name2id = {str(n): fid for fid, n in zip(foods["food_id"], foods["food_name"])}
    # compound 正規化名→ID
    comp_norm2id = {norm(n): cid for cid, n in zip(comps.get("compound_id", []), comps.get("compound_name", []))}

    # 既存compoundの次ID
    next_idx = 1
    if not comps.empty:
        try:
            nums = [int(str(cid).replace("C","")) for cid in comps["compound_id"]]
            next_idx = max(nums) + 1
        except Exception:
            next_idx = len(comps) + 1

    new_compounds = []
    links = []

    # 取り込み
    for _, r in df.iterrows():
        fn = str(r["food_name"]).strip()
        cn = str(r["compound_name"]).strip()

        # Foodは既存 foods.csv に載っている名前だけ採用（未登録食品はスキップ）
        fid = food_name2id.get(fn)
        if not fid:
            # 同義語ゆれ（大文字小文字違い）の救済
            fid = next((food_name2id[k] for k in food_name2id.keys() if k.lower() == fn.lower()), None)
        if not fid:
            # 未登録食品はスキップ（必要なら foods.csv を拡張する）
            continue

        key = norm(cn)
        if key not in comp_norm2id:
            cid = f"C{next_idx:03d}"
            comp_norm2id[key] = cid
            new_compounds.append((cid, cn))
            next_idx += 1
        else:
            cid = comp_norm2id[key]

        links.append((fid, cid))

    # 更新: compounds.csv
    if new_compounds:
        comps_new = pd.DataFrame(new_compounds, columns=["compound_id","compound_name"])
        comps = pd.concat([comps, comps_new], ignore_index=True)
        comps = comps.drop_duplicates(subset=["compound_id"]).reset_index(drop=True)
        comps.to_csv("data/compounds.csv", index=False)
        print(f"Updated: data/compounds.csv (+{len(new_compounds)} new)")
    else:
        print("No new compounds to add.")

    # 更新: food_compound.csv
    if links:
        fc = pd.DataFrame(links, columns=["food_id","compound_id"])
        fc = pd.concat([fc_old, fc], ignore_index=True).drop_duplicates().reset_index(drop=True)
        fc.to_csv("data/food_compound.csv", index=False)
        print(f"Updated: data/food_compound.csv (rows={len(fc)})")
    else:
        print("No new links added (check food names match foods.csv).")

    print("✅ Done FooDB CSV ingest.")

if __name__ == "__main__":
    main()
