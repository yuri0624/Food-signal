# -*- coding: utf-8 -*-
"""
CTD chem-gene (CTD_chem_gene_ixns.tsv.gz) を取得し、
現在の compounds.csv / targets.csv に存在するものにマッチする行のみ抽出。
data/compound_target.csv に追記（重複除去）。

・# コメント行が長くてもOK
・ヘッダー行が欠落/変形でも既知ヘッダーを強制適用
・列数ズレを吸収（切り詰め/パディング）
・Homo sapiens を優先
"""

import re
import gzip
import requests
import pandas as pd

URL = "https://ctdbase.org/reports/CTD_chem_gene_ixns.tsv.gz"
UA = {"User-Agent": "FoodSignal/0.1 (academic research)"}

# CTD 公式の代表的なカラム（11列）
KNOWN_HEADER = [
    "ChemicalName","ChemicalID","CasRN",
    "GeneSymbol","GeneID","GeneForms",
    "Organism","OrganismID",
    "Interaction","InteractionActions","PubMedIDs"
]

REL_MAP = {
    "increases^activity": "activates",
    "decreases^activity": "inhibits",
    "increases^expression": "activates",
    "decreases^expression": "inhibits",
    "affects^binding": "binds",
    "binds": "binds",
    "activates": "activates",
    "inhibits": "inhibits",
    "affects": "modulates",
    "regulates": "modulates",
}

def norm_space_lower(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()

def load_ctd_dataframe() -> pd.DataFrame:
    r = requests.get(URL, headers=UA, timeout=180)
    r.raise_for_status()
    text = gzip.decompress(r.content).decode("utf-8", errors="ignore")
    lines = text.splitlines()

    # 1) 最初の「非コメント行」を探す（これがヘッダー or 最初のデータ）
    idx = 0
    while idx < len(lines) and (not lines[idx] or lines[idx].startswith("#")):
        idx += 1
    if idx >= len(lines):
        raise RuntimeError("No non-comment lines in CTD file.")

    # 2) 仮ヘッダー候補
    header_candidate = [c.strip() for c in lines[idx].split("\t")]
    # 代表的なヘッダー判定
    looks_like_header = (
        len(header_candidate) >= 3 and
        any(h.lower().startswith("chemical") for h in header_candidate) and
        any(h.lower().startswith("gene") for h in header_candidate)
    )

    if looks_like_header:
        header = header_candidate
        data_start = idx + 1
    else:
        # ヘッダーが欠落/変形：既知ヘッダーを強制採用し、現在行からデータとみなす
        header = KNOWN_HEADER[:]
        data_start = idx

    # 3) データ行のパース（列数ズレを吸収）
    rows = []
    for ln in lines[data_start:]:
        if not ln or ln.startswith("#"):
            continue
        cols = [c.strip() for c in ln.split("\t")]
        if len(cols) < len(header):
            cols += [""] * (len(header) - len(cols))   # 足りなければ埋める
        elif len(cols) > len(header):
            cols = cols[:len(header)]                  # 多ければ切る
        rows.append(cols)

    if not rows:
        raise RuntimeError("No data rows found in CTD file.")

    df = pd.DataFrame(rows, columns=header)

    # 4) カラム名を正規化（小文字＋空白除去）
    df.columns = [norm_space_lower(c).replace(" ", "") for c in df.columns]
    return df

def main():
    comp = pd.read_csv("data/compounds.csv")     # compound_id,compound_name
    tg   = pd.read_csv("data/targets.csv")       # target_id,gene_symbol(推奨)
    tcol = "gene_symbol" if "gene_symbol" in tg.columns else tg.columns[1]

    gene2tid  = {str(n).upper(): tid for tid, n in zip(tg["target_id"], tg[tcol])}
    cname2cid = {norm_space_lower(n): cid for cid, n in zip(comp["compound_id"], comp["compound_name"])}

    print("Downloading & parsing CTD chem-gene interactions...")
    df = load_ctd_dataframe()

    # 別名を吸収
    def pick(*cands):
        for c in cands:
            if c in df.columns:
                return c
        return None

    c_chem  = pick("chemicalname", "chemical", "chemicalid", "chemicalnameid")  # 念のため候補拡張
    c_gene  = pick("genesymbol", "gene", "geneid", "genesym")
    c_org   = pick("organism", "taxon", "organismid")
    c_act   = pick("interactionactions", "interactionaction")
    c_pmids = pick("pubmedids", "pubmedid")

    if not c_chem or not c_gene:
        print(f"[ERROR] Required columns not found. columns={list(df.columns)[:12]} ...")
        return

    # ヒト限定（列があれば）
    if c_org and c_org in df.columns:
        df = df[df[c_org].str.contains("homo sapiens", case=False, na=False)]

    if df.empty:
        print("No rows for Homo sapiens in CTD (after filter).")
        return

    # ローカル辞書にマッチする行のみ
    df["_cid"] = df[c_chem].map(lambda x: cname2cid.get(norm_space_lower(x)))
    df["_tid"] = df[c_gene].map(lambda x: gene2tid.get(str(x).upper()))
    df = df[df["_cid"].notna() & df["_tid"].notna()].copy()

    if df.empty:
        print("No matched rows (check your compounds/targets).")
        return

    # relation マップ
    def map_relation(x: str) -> str:
        if not isinstance(x, str) or not x:
            return "modulates"
        key = x.split("|")[0].replace(" ", "").lower()
        return REL_MAP.get(key, "modulates")

    df["relation"] = df[c_act].map(map_relation) if (c_act and c_act in df.columns) else "modulates"

    # PMID・その他
    def first_pmid(x: str) -> str:
        if not isinstance(x, str) or not x:
            return ""
        return x.split("|")[0]

    df["pmid"]          = df[c_pmids].map(first_pmid) if (c_pmids and c_pmids in df.columns) else ""
    df["evidence_type"] = "human"
    df["year"]          = ""
    df["confidence"]    = 0.9

    out = df.rename(columns={"_cid": "compound_id", "_tid": "target_id"})[
        ["compound_id", "target_id", "relation", "evidence_type", "year", "pmid", "confidence"]
    ]

    # 既存に追記＆重複除去
    try:
        base = pd.read_csv("data/compound_target.csv")
        merged = pd.concat([base, out], ignore_index=True)
    except FileNotFoundError:
        merged = out

    merged = merged.drop_duplicates(subset=["compound_id", "target_id", "relation", "pmid"]).reset_index(drop=True)
    merged.to_csv("data/compound_target.csv", index=False)
    added = len(merged) - (len(base) if 'base' in locals() else 0)
    print(f"Updated: data/compound_target.csv (rows={len(merged)}, added≈{added})")
    print("✅ Done CTD ingest.")

if __name__ == "__main__":
    main()
