# src/find_novel_links.py
import pandas as pd
from build_graph import load_graph

THRESHOLD = 0.70  # スコア閾値（必要に応じて調整）

def two_hop_exists(G, f, t) -> bool:
    # Food f → Compound → Target t の2ホップがグラフに存在するか
    for c in G.neighbors(f):
        if G.nodes[c].get("type") != "compound":
            continue
        if G.has_edge(c, t):
            return True
    return False

if __name__ == "__main__":
    G = load_graph("data")
    pred = pd.read_csv("data/pair_scores_test.csv").sort_values("score", ascending=False)

    # ノードID→ラベル辞書
    label = {n: d.get("label", n) for n, d in G.nodes(data=True)}

    # 2ホップが「存在しない」＝本当に新規な候補だけにフィルタ
    novel_rows = []
    for _, r in pred.iterrows():
        f, t, s = r["food_id"], r["target_id"], float(r["score"])
        if s < THRESHOLD:
            continue
        if not two_hop_exists(G, f, t):  
            novel_rows.append({
                "food_id": f,
                "food_name": label.get(f, f),
                "target_id": t,
                "target_name": label.get(t, t),
                "score": s
            })

    novel_df = pd.DataFrame(novel_rows)
    novel_df.to_csv("data/novel_links.csv", index=False)
    print(f"💡 {len(novel_df)} truly novel links saved to data/novel_links.csv (score >= {THRESHOLD})")
    if len(novel_df):
        print(novel_df.head(10).to_string(index=False))
