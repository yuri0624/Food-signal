# -*- coding: utf-8 -*-
"""
Wikidata から食品が含む化合物を取得して
- data/_wikidata_food_compounds.csv（生データ）
- data/compounds.csv（化合物マスターに追記・重複除去）
- data/food_compound.csv（食品と化合物のリンクに追記・重複除去）
を更新する。

依存: requests, pandas
"""
import time
import requests
import pandas as pd
from pathlib import Path

WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "FoodSignal/0.1 (academic research)"}

# SPARQL: 食品ラベルから、その「含有」/「部分」関係の化合物を引く
SPARQL_TEMPLATE = """
SELECT ?food ?foodLabel ?compound ?compoundLabel WHERE {
  VALUES ?foodLabel { %FOODS% }
  ?food rdfs:label ?foodLabel FILTER (lang(?foodLabel) = "en").
  { ?food wdt:P527 ?compound } UNION { ?food wdt:P3781 ?compound } .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""

def run_query(food_labels):
    values = " ".join([f'"{f}"@en' for f in food_labels])
    q = SPARQL_TEMPLATE.replace("%FOODS%", values)
    r = requests.get(WIKIDATA_SPARQL, params={"query": q, "format": "json"}, headers=UA, timeout=60)
    r.raise_for_status()
    return r.json()

def normalize_name(s: str) -> str:
    return " ".join(str(s).strip().split()).lower()

def main(batch=12, sleep_sec=0.6):
    Path("data").mkdir(exist_ok=True)

    foods = pd.read_csv("data/foods.csv")  # food_id,food_name
    food_names = foods["food_name"].dropna().unique().tolist()
    if not food_names:
        print("No foods in data/foods.csv")
        return

    rows = []
    for i in range(0, len(food_names), batch):
        chunk = food_names[i:i+batch]
        try:
            data = run_query(chunk)
        except Exception as e:
            print(f"[WARN] SPARQL failed at batch {i}: {e}")
            time.sleep(2.0)
            continue
        for b in data.get("results", {}).get("bindings", []):
            food_label = b["foodLabel"]["value"]
            comp_label = b["compoundLabel"]["value"]
            rows.append((food_label, comp_label))
        time.sleep(sleep_sec)  # polite rate

    if not rows:
        print("No rows returned from Wikidata.")
        return

    df_raw = pd.DataFrame(rows, columns=["food_name", "compound_name"]).drop_duplicates()
    df_raw.to_csv("data/_wikidata_food_compounds.csv", index=False)
    print(f"Saved: data/_wikidata_food_compounds.csv  rows={len(df_raw)}")

    # 既存テーブルの読み込み
    foods_map = dict(zip(foods["food_name"], foods["food_id"]))

    try:
        comps = pd.read_csv("data/compounds.csv")  # compound_id,compound_name
    except FileNotFoundError:
        comps = pd.DataFrame(columns=["compound_id", "compound_name"])

    try:
        fc_old = pd.read_csv("data/food_compound.csv")  # food_id,compound_id
    except FileNotFoundError:
        fc_old = pd.DataFrame(columns=["food_id", "compound_id"])

    # 既存 compound 名 → ID の辞書（正規化名で比較）
    name2id = {normalize_name(n): cid for cid, n in zip(comps.get("compound_id", []),
                                                        comps.get("compound_name", []))}

    new_compounds = []
    fc_links = []
    next_idx = 1
    if not comps.empty:
        # 既存の最大IDから次番号を作る（C001 形式を想定）
        try:
            nums = [int(str(cid).replace("C", "")) for cid in comps["compound_id"]]
            next_idx = max(nums) + 1
        except Exception:
            next_idx = len(comps) + 1

    for _, r in df_raw.iterrows():
        food_name = r["food_name"]
        comp_name = r["compound_name"]

        fid = foods_map.get(food_name)
        if not fid:
            continue

        key = normalize_name(comp_name)
        if key not in name2id:
            cid = f"C{next_idx:03d}"
            name2id[key] = cid
            new_compounds.append((cid, comp_name))
            next_idx += 1
        else:
            cid = name2id[key]

        fc_links.append((fid, cid))

    # compounds.csv を更新
    if new_compounds:
        comps_new = pd.DataFrame(new_compounds, columns=["compound_id", "compound_name"])
        comps = pd.concat([comps, comps_new], ignore_index=True)
        comps = comps.drop_duplicates(subset=["compound_id"]).reset_index(drop=True)
        comps.to_csv("data/compounds.csv", index=False)
        print(f"Updated: data/compounds.csv (+{len(new_compounds)} new)")
    else:
        print("No new compounds to add.")

    # food_compound.csv を更新
    fc = pd.DataFrame(fc_links, columns=["food_id", "compound_id"])
    fc = pd.concat([fc_old, fc], ignore_index=True).drop_duplicates().reset_index(drop=True)
    fc.to_csv("data/food_compound.csv", index=False)
    print(f"Updated: data/food_compound.csv (rows={len(fc)})")

    print("✅ Done Wikidata ingest.")

if __name__ == "__main__":
    main()
