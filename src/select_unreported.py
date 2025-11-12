import pandas as pd
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="data/novel_relations_checked.csv")
    ap.add_argument("--outfile", default="data/unreported_candidates.csv")
    ap.add_argument("--min_score", type=float, default=0.85)
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    # 未報告っぽい＝hit_count==0 を高スコア優先で抽出
    unrep = df[(df["hit_count"] == 0) & (df["score"] >= args.min_score)] \
               .sort_values(["score"], ascending=False)
    unrep.to_csv(args.outfile, index=False)
    print(f"Saved: {args.outfile}  rows={len(unrep)}")
