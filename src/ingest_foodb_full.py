# -*- coding: utf-8 -*-
"""
FooDB dump から（Food.csv / Compound.csv / Content.csv または FoodCompound.csv）
- data/foods.csv に載っている食品だけ対象に
- food_name × compound_name ペアを抽出
- data/compounds.csv / data/food_compound.csv を追記（重複除去）

使い方:
  python src/ingest_foodb_full.py --root data/raw --export data/_foodb_export.csv
"""

import argparse, re
from pathlib import Path
import pandas as pd

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()

def pick(df, *cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

def read_local_foods() -> pd.DataFrame:
    f = pd.read_csv("data/foods.csv", dtype=str)
    f["food_name"] = f["food_name"].astype(str)
    return f

def load_food_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    c_id   = pick(df, "id", "food_id", "foodid")
    c_name = pick(df, "name", "food_name")
    if not c_id or not c_name:
        raise SystemExit(f"[ERROR] Food.csv 必要列が見つかりません: cols={list(df.columns)[:12]}...")
    out = df[[c_id, c_name]].rename(columns={c_id:"food_id", c_name:"food_name"}).dropna()
    return out

def load_compound_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    c_id   = pick(df, "id", "compound_id", "compoundid")
    c_name = pick(df, "name", "compound_name")
    if not c_id or not c_name:
        raise SystemExit(f"[ERROR] Compound.csv 必要列が見つかりません: cols={list(df.columns)[:12]}...")
    out = df[[c_id, c_name]].rename(columns={c_id:"compound_id", c_name:"compound_name"}).dropna()
    return out

def load_links_table(root: Path) -> pd.DataFrame:
    """
    食品-化合物リンクを返す。下記優先順位:
      1) FoodCompound.csv（あれば最優先）
      2) Content.csv に compound_id がある
      3) Content.csv に compound_id は無いが source_type/source_id があり、
         source_type に 'compound' を含む → compound_id = source_id
    """
    # 1) FoodCompound.csv の探索
    for name in ["FoodCompound.csv", "Food_Compound.csv", "FoodCompoundLinks.csv"]:
        p = root / name
        if p.exists():
            df = pd.read_csv(p, dtype=str, low_memory=False)
            df.columns = [c.strip().lower() for c in df.columns]
            c_fid = pick(df, "food_id", "foodid")
            c_cid = pick(df, "compound_id", "compoundid")
            if c_fid and c_cid:
                links = df[[c_fid, c_cid]].rename(columns={c_fid:"food_id", c_cid:"compound_id"}).dropna()
                print(f"[INFO] Using {name} for links. rows={len(links)}")
                return links

    # 2) Content.csv を利用
    content = root / "Content.csv"
    if not content.exists():
        raise SystemExit("[ERROR] Content.csv / FoodCompound.csv が見つかりません。--root を確認してください。")

    dfc = pd.read_csv(content, dtype=str, low_memory=False)
    dfc.columns = [c.strip().lower() for c in dfc.columns]
    c_fid = pick(dfc, "food_id", "foodid")
    if not c_fid:
        raise SystemExit(f"[ERROR] Content.csv に food_id が見つかりません: cols={list(dfc.columns)[:12]}...")

    # 2-a) compound_id 直持ち
    c_cid = pick(dfc, "compound_id", "compoundid")
    if c_cid:
        links = dfc[[c_fid, c_cid]].rename(columns={c_fid:"food_id", c_cid:"compound_id"}).dropna()
        print(f"[INFO] Using Content.csv (compound_id present). rows={len(links)}")
        return links

    # 2-b) source_type / source_id から復元
    c_sid = pick(dfc, "source_id", "sourceid")
    c_st  = pick(dfc, "source_type", "sourcetype", "source_kind")
    if not c_sid or not c_st:
        raise SystemExit(f"[ERROR] Content.csv に compound_id も source_id/source_type もありません: cols={list(dfc.columns)[:12]}...")

    tmp = dfc[[c_fid, c_sid, c_st]].dropna().copy()
    tmp.columns = ["food_id", "source_id", "source_type"]
    mask = tmp["source_type"].str.contains("compound", case=False, na=False)
    tmp = tmp[mask].copy()
    if tmp.empty:
        raise SystemExit("[ERROR] Content.csv に 'compound' ソースが見つかりません。")
    links = tmp.rename(columns={"source_id":"compound_id"})[["food_id", "compound_id"]].dropna()
    print(f"[INFO] Using Content.csv via source_type/source_id. rows={len(links)}")
    return links

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="FooDB CSV フォルダ (Food.csv/Compound.csv/Content.csv 等がある)")
    ap.add_argument("--export", default="", help="抽出ペアの確認用CSV（任意）")
    args = ap.parse_args()

    root = Path(args.root)
    # 入力の存在チェック
    for req in ["Food.csv", "Compound.csv", "Content.csv"]:
        p = root / req
        if not p.exists():
            print(f"[WARN] {req} が見つかりません: {p}")
    # 実体読み込み
    local_foods   = read_local_foods()
    foods_tbl     = load_food_table(root / "Food.csv")
    compounds_tbl = load_compound_table(root / "Compound.csv")
    links_tbl     = load_links_table(root)

    # ローカル foods.csv の名前と FooDB 食品名を正規化で突合
    local_norm = {norm(n): n for n in local_foods["food_name"].tolist()}
    foods_tbl["_norm"] = foods_tbl["food_name"].map(norm)
    foods_tbl["_hit"]  = foods_tbl["_norm"].isin(local_norm.keys())
    hit_foods = foods_tbl[foods_tbl["_hit"]].copy()
    if hit_foods.empty:
        print("[WARN] FooDB側の食品名とローカル foods.csv が一致しません。表記を寄せてください。")
        return

    target_fids = set(hit_foods["food_id"])
    links = links_tbl[links_tbl["food_id"].isin(target_fids)].drop_duplicates()

    # compound名を付与
    compounds_tbl = compounds_tbl.dropna().drop_duplicates(subset=["compound_id"])
    links = links.merge(compounds_tbl, on="compound_id", how="left")
    links = links.merge(foods_tbl[["food_id","food_name"]], on="food_id", how="left")
    pairs = links[["food_name","compound_name"]].dropna().drop_duplicates().reset_index(drop=True)

    # 確認用の中間CSV
    if args.export:
        Path(args.export).parent.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(args.export, index=False)
        print(f"Exported pairs: {args.export}  rows={len(pairs)}")

    # === 既存 master 更新 ===
    # compounds.csv
    comp_path = Path("data/compounds.csv")
    comp_master = pd.read_csv(comp_path, dtype=str) if comp_path.exists() else pd.DataFrame(columns=["compound_id","compound_name"])
    comp_norm2id = {norm(n): cid for cid, n in zip(comp_master.get("compound_id", []), comp_master.get("compound_name", []))}

    # 次ID
    next_idx = 1
    if not comp_master.empty:
        try:
            nums = [int(str(cid).replace("C","")) for cid in comp_master["compound_id"]]
            next_idx = max(nums) + 1
        except Exception:
            next_idx = len(comp_master) + 1

    local_food_map = {n: fid for fid, n in zip(local_foods["food_id"], local_foods["food_name"])}
    new_compounds, links_rows = [], []

    for _, r in pairs.iterrows():
        fn, cn = str(r["food_name"]).strip(), str(r["compound_name"]).strip()
        ln = local_norm.get(norm(fn))
        if not ln: 
            continue
        fid = local_food_map.get(ln)
        if not fid:
            continue

        key = norm(cn)
        if key not in comp_norm2id:
            cid = f"C{next_idx:03d}"
            comp_norm2id[key] = cid
            new_compounds.append((cid, cn))
            next_idx += 1
        else:
            cid = comp_norm2id[key]

        links_rows.append((fid, cid))

    # write compounds
    if new_compounds:
        comp_new = pd.DataFrame(new_compounds, columns=["compound_id","compound_name"])
        comp_master = pd.concat([comp_master, comp_new], ignore_index=True)
        comp_master = comp_master.drop_duplicates(subset=["compound_id"]).reset_index(drop=True)
        comp_master.to_csv(comp_path, index=False)
        print(f"Updated: data/compounds.csv (+{len(new_compounds)} new)")
    else:
        print("No new compounds to add.")

    # write food_compound
    fc_path = Path("data/food_compound.csv")
    fc_master = pd.read_csv(fc_path, dtype=str) if fc_path.exists() else pd.DataFrame(columns=["food_id","compound_id"])
    if links_rows:
        fc_add = pd.DataFrame(links_rows, columns=["food_id","compound_id"])
        fc_master = pd.concat([fc_master, fc_add], ignore_index=True)
        fc_master = fc_master.drop_duplicates().reset_index(drop=True)
        fc_master.to_csv(fc_path, index=False)
        print(f"Updated: data/food_compound.csv (rows={len(fc_master)})")
    else:
        print("No new food-compound links (names may not match).")

    print("✅ Done FooDB full ingest.")

if __name__ == "__main__":
    main()
