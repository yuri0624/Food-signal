# src/train_baseline.py
import argparse, random
import numpy as np, pandas as pd, networkx as nx
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from build_graph import load_graph

# 再現性
random.seed(42); np.random.seed(42)

# -------------------------
# DeepWalk (簡易版)
# -------------------------
def deepwalk(G: nx.Graph, num_walks=20, walk_length=16):
    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for n in nodes:
            w = [n]
            while len(w) < walk_length:
                nbrs = list(G.neighbors(w[-1]))
                if not nbrs:
                    break
                w.append(random.choice(nbrs))
            walks.append([str(x) for x in w])
    return walks

def get_embeddings(G: nx.Graph, dim=96, num_walks=20, walk_length=16, window=6, epochs=12):
    walks = deepwalk(G, num_walks=num_walks, walk_length=walk_length)
    w2v = Word2Vec(
        sentences=walks,
        vector_size=dim,
        window=window,
        min_count=0,
        sg=1,
        workers=2,
        epochs=epochs,
    )
    # 文字列キーで保存されるので注意
    emb = {}
    for n in G.nodes():
        key = str(n)
        if key in w2v.wv:
            emb[n] = w2v.wv[key]
    return emb

def hadamard(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u * v

# -------------------------
# データ作成（正例/負例）
# -------------------------
def sample_pairs(G: nx.Graph):
    foods = [n for n, d in G.nodes(data=True) if d.get("type") == "food"]
    targets = [n for n, d in G.nodes(data=True) if d.get("type") == "target"]

    # 正例：Food-Compound-Target の2ホップが存在
    pos = set()
    for f in foods:
        for c in G.neighbors(f):
            if G.nodes[c].get("type") != "compound":
                continue
            for t in G.neighbors(c):
                if G.nodes[t].get("type") == "target":
                    pos.add((f, t))
    pos = list(pos)

    # 負例：2ホップが存在しない Food-Target
    all_pairs = {(f, t) for f in foods for t in targets}
    neg = list(all_pairs - set(pos))
    random.shuffle(neg)
    neg = neg[: min(len(pos), len(neg))]  # バランス
    return pos, neg

# -------------------------
# サニティ（AIなし2ホップカウント）
# -------------------------
def two_hop_score(G: nx.Graph, f, t) -> float:
    cnt = 0
    for c in G.neighbors(f):
        if G.nodes[c].get("type") != "compound":
            continue
        if G.has_edge(c, t):
            cnt += 1
    return float(cnt)

# -------------------------
# メイン
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--model", choices=["logreg", "rf"], default="logreg",
                    help="logreg=ロジスティック回帰 / rf=ランダムフォレスト")
    # 埋め込みの強さ
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--num-walks", type=int, default=20)
    ap.add_argument("--walk-length", type=int, default=16)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()

    # グラフ読み込み
    G = load_graph(args.data_dir)

    # 診断プリント（内訳）
    n_foods = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "food")
    n_compounds = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "compound")
    n_targets = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "target")
    print(f"Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
    print(f"foods: {n_foods}  compounds: {n_compounds}  targets: {n_targets}")

    # ペア作成
    pos, neg = sample_pairs(G)
    print(f"pos pairs: {len(pos)}  neg pairs: {len(neg)}")
    if len(pos) == 0 or len(neg) == 0:
        print("ERROR: 正例か負例が0です。CSVを増やしてください。")
        return

    # 埋め込み
    emb = get_embeddings(
        G,
        dim=args.dim,
        num_walks=args.num_walks,
        walk_length=args.walk_length,
        window=args.window,
        epochs=args.epochs,
    )
    print(f"embedded nodes: {len(emb)} / {G.number_of_nodes()}")

    # 特徴量（Hadamard＋度数2つを追加）
    deg = dict(G.degree())

    def make_features(pairs):
        X_, y_, keep_pairs = [], [], []
        for (f, t), label in pairs:
            if f in emb and t in emb:
                hv = hadamard(emb[f], emb[t])
                feat = np.concatenate([hv, np.array([deg.get(f, 0), deg.get(t, 0)], dtype=float)])
                X_.append(feat)
                y_.append(label)
                keep_pairs.append((f, t))
        return np.array(X_), np.array(y_), keep_pairs

    # pos/neg をラベル付きでまとめる
    pairs_labeled = [((f, t), 1) for f, t in pos] + [((f, t), 0) for f, t in neg]
    random.shuffle(pairs_labeled)

    X, y, pairs_all = make_features(pairs_labeled)

    if len(np.unique(y)) < 2 or len(y) < 10:
        print("WARNING: 学習データが極端に少ない/単一クラスです。CSVを増やしてください。")
    # 学習/テスト分割
    X_tr, X_te, y_tr, y_te, pairs_tr, pairs_te = train_test_split(
        X, y, pairs_all, test_size=args.test_size, random_state=42, stratify=y
    )

    print(f"X shape: {X.shape}  train: {len(y_tr)}  test: {len(y_te)}")
    if len(y_te) < 10:
        print("WARNING: テスト件数が少ないため、AUROCが不安定です。")

    # モデル選択
    if args.model == "logreg":
        clf = LogisticRegression(max_iter=2000)
    else:
        clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")

    # 学習
    clf.fit(X_tr, y_tr)
    prob = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, prob)
    print(f"AUROC: {auc:.3f}  (test_pairs={len(y_te)})")

    # スコア保存
    out = pd.DataFrame(pairs_te, columns=["food_id", "target_id"])
    out["score"] = prob
    out.sort_values("score", ascending=False).to_csv(f"{args.data_dir}/pair_scores_test.csv", index=False)
    print(f"Saved: {args.data_dir}/pair_scores_test.csv")

    # サニティ（AIなし2ホップ指標）
    scores = np.array([two_hop_score(G, f, t) for (f, t) in pairs_te], dtype=float)
    if scores.max() > 0:
        scores = scores / scores.max()
    try:
        auc_sanity = roc_auc_score(y_te, scores)
        print(f"Sanity AUROC (2-hop count): {auc_sanity:.3f}")
    except Exception as e:
        print(f"Sanity AUROC could not be computed: {e}")

if __name__ == "__main__":
    main()
