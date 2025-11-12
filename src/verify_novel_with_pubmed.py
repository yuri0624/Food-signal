import time, re, csv, argparse
import pandas as pd
import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
HEADERS = {"User-Agent": "FoodSignal/0.1 (academic research)"}

REL_MAP = {
    "activates": ["activate", "activation", "upregulate", "agonist"],
    "inhibits":  ["inhibit", "inhibition", "downregulate", "antagonist", "suppress"],
    "modulates": ["modulate", "modulation", "regulate", "regulation", "affect"],
    "binds":     ["bind", "binding", "interact", "interaction"]
}

def term_quote(s: str) -> str:
    s = re.sub(r'["]+', '', str(s)).strip()
    return f'"{s}"'

def eutils_count(term: str, email: str = "", timeout=20, retries=3, delay=0.5):
    params = {"db": "pubmed", "term": term, "retmode": "json", "retmax": 1, "sort": "relevance"}
    if email: params["email"] = email
    last_err = None
    for _ in range(retries):
        try:
            r = requests.get(EUTILS, params=params, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            cnt = int(data["esearchresult"].get("count", "0"))
            ids = data["esearchresult"].get("idlist", [])
            return {"count": cnt, "pmid": ids[0] if ids else ""}
        except Exception as e:
            last_err = e
            time.sleep(delay)
    # 連続失敗でも落とさず0件として返す
    return {"count": 0, "pmid": ""}

def load_names():
    foods = pd.read_csv("data/foods.csv")     # food_id,food_name
    targets = pd.read_csv("data/targets.csv") # target_id,gene_symbol(等)
    tcol = "gene_symbol" if "gene_symbol" in targets.columns else targets.columns[1]
    return dict(zip(foods["food_id"], foods["food_name"])), dict(zip(targets["target_id"], targets[tcol]))

def load_comp_alias(max_per_food=2):
    # 食品→主要化合物（検索精度UP用、無くてもOK）
    try:
        fc = pd.read_csv("data/food_compound.csv")
        comps = pd.read_csv("data/compounds.csv")
        cname = dict(zip(comps["compound_id"], comps["compound_name"]))
        food2comps = {}
        for _, r in fc.iterrows():
            food2comps.setdefault(r["food_id"], []).append(cname.get(r["compound_id"], ""))
        return {k: [x for x in v if x][:max_per_food] for k, v in food2comps.items()}
    except Exception:
        return {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="data/novel_relations.csv")
    ap.add_argument("--outfile", default="data/novel_relations_checked.csv")
    ap.add_argument("--email", default="")
    ap.add_argument("--delay", type=float, default=0.34, help="API polite rate (sec/query)")
    ap.add_argument("--limit", type=int, default=0, help="0=all; >0 to check first N rows")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    foods_name, targets_name = load_names()
    food2comps = load_comp_alias(max_per_food=2)

    df = pd.read_csv(args.infile)  # food_id,target_id,pred_relation,score
    if args.limit and args.limit > 0:
        df = df.head(args.limit)

    rows = []
    total = len(df)
    for i, r in df.reset_index(drop=True).iterrows():
        fid, tid = r["food_id"], r["target_id"]
        rel = str(r["pred_relation"]).lower()
        rel_words = REL_MAP.get(rel, [rel])

        food_label = foods_name.get(fid, fid)
        gene = targets_name.get(tid, tid)
        comp_list = food2comps.get(fid, [])

        # 検索語：食品名 or 主要化合物 × 遺伝子 × 関係類義語
        bases = [food_label] + comp_list if comp_list else [food_label]
        best = {"count": 0, "pmid": "", "term": ""}

        for base in bases:
            for rw in rel_words:
                term = f'{term_quote(gene)} AND {term_quote(base)} AND {term_quote(rw)}'
                rs = eutils_count(term, email=args.email)
                if rs["count"] > best["count"]:
                    best = {"count": rs["count"], "pmid": rs["pmid"], "term": term}
                time.sleep(args.delay)

        rows.append({
            "food_id": fid,
            "target_id": tid,
            "gene_symbol": gene,
            "pred_relation": rel,
            "score": float(r["score"]),
            "pmid_hit": best["pmid"],
            "hit_count": best["count"],
            "query": best["term"]
        })

        if args.verbose:
            print(f"[{i+1}/{total}] {food_label} → {gene} ({rel})  hits={best['count']}  pmid={best['pmid']}")

    out = pd.DataFrame(rows).sort_values(["hit_count","score"], ascending=[False, False])
    out.to_csv(args.outfile, index=False)
    print(f"Saved: {args.outfile}  rows={len(out)}")
