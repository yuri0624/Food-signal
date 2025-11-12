# src/eval_time_split.py
import argparse, random
import numpy as np, pandas as pd, networkx as nx
from gensim.models import Word2Vec
from sklearn.metrics import roc_auc_score

random.seed(42); np.random.seed(42)

def load_tables(data_dir):
    foods = pd.read_csv(f"{data_dir}/foods.csv")
    compounds = pd.read_csv(f"{data_dir}/compounds.csv")
    food_comp = pd.read_csv(f"{data_dir}/food_compound.csv")
    targets = pd.read_csv(f"{data_dir}/targets.csv")
    comp_tgt = pd.read_csv(f"{data_dir}/compound_target.csv")
    return foods, compounds, food_comp, targets, comp_tgt

def build_graph_from_tables(foods, compounds, food_comp, targets, comp_tgt):
    G = nx.Graph()
    for _, r in foods.iterrows():
        G.add_node(r.food_id, label=r.food_name, type="food")
    for _, r in compounds.iterrows():
        G.add_node(r.compound_id, label=r.compound_name, type="compound")
    for _, r in targets.iterrows():
        G.add_node(r.target_id, label=r.gene_symbol, type="target")
    for _, r in food_comp.iterrows():
        G.add_edge(r.food_id, r.compound_id, type="food_compound")
    # compound_target は呼び出し側でフィルタ済みを渡す
    for _, r in comp_tgt.iterrows():
        G.add_edge(r.compound_id, r.target_id, type="compound_target",
                   relation=r.get("relation",""), year=r.get("year", np.nan),
                   evidence_type=r.get("evidence_type",""), pmid=r.get("pmid",""),
                   confidence=r.get("confidence", np.nan))
    return G

def deepwalk(G, num_walks=20, walk_length=16):
    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for n in nodes:
            w = [n]
            while len(w) < walk_length:
                nbrs = list(G.neighbors(w[-1]))
                if not nbrs: break
                w.append(random.choice(nbrs))
            walks.append([str(x) for x in w])
    return walks

def get_embeddings(G, dim=96):
    walks = deepwalk(G, num_walks=30, walk_length=18)
    w2v = Word2Vec(sentences=walks, vector_size=dim, window=6, min_count=0, sg=1, workers=2, epochs=15)
    emb = {n: w2v.wv[str(n)] for n in G.nodes() if str(n) in w2v.wv}
    return emb

def hadamard(u, v): return u * v

def make_pairs(G_train, foods, targets):
    # 正例：trainには無いが testで現れたFood-Target ではなく、「評価時にtest側から作る」方針
    foods_ = [n for n,d in G_train.nodes(data=True) if d.get("type")=="food"]
    targets_ = [n for n,d in G_train.nodes(data=True) if d.get("type")=="target"]
    return foods_, targets_

def two_hop_exists(G, f, t):
    # Food-Compound-Target の2ホップ有無
    for c in G.neighbors(f):
        if G.nodes[c].get("type")!="compound": continue
        if G.has_edge(c, t):
            return True
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--cutoff-year", type=int, default=2016, help="この年以下で学習、より新しい年でテスト")
    args = ap.parse_args()

    foods, compounds, food_comp, targets, comp_tgt_all = load_tables(args.data_dir)
    if "year" not in comp_tgt_all.columns:
        raise SystemExit("compound_target.csv に 'year' 列が必要です。まず列を追加してください。")

    # 学習・テストに分割
    train_edges = comp_tgt_all[comp_tgt_all["year"] <= args.cutoff_year].copy()
    test_edges  = comp_tgt_all[comp_tgt_all["year"] >  args.cutoff_year].copy()

    # グラフ（train）を構築し埋め込みは train だけで学習
    G_train = build_graph_from_tables(foods, compounds, food_comp, targets, train_edges)
    emb = get_embeddings(G_train, dim=96)

    # テスト用の Food-Target 正例/負例を作る
    # 正例：test_edges に含まれる compound-target を2ホップ化した Food-Target
    pos = set()
    G_test_full = build_graph_from_tables(foods, compounds, food_comp, targets, test_edges)
    foods_nodes = [n for n,d in G_train.nodes(data=True) if d.get("type")=="food"]  # trainに存在するfoodのみ評価
    targets_nodes = [n for n,d in G_train.nodes(data=True) if d.get("type")=="target"]

    # testで新規に成立した2ホップ（Food-Compound-Target）
    for f in foods_nodes:
        for c in G_train.neighbors(f):
            if G_train.nodes[c].get("type")!="compound": continue
            for t in targets_nodes:
                if G_test_full.has_edge(c, t) and not G_train.has_edge(c, t):
                    pos.add((f,t))
    pos = list(pos)

    # 負例：trainにもtestにも2ホップが無いFood-Targetをサンプル
    all_pairs = {(f,t) for f in foods_nodes for t in targets_nodes}
    def has_twohop(G, f, t):
        for c in G.neighbors(f):
            if G.nodes[c].get("type")!="compound": continue
            if G.has_edge(c, t): return True
        return False
    neg = [p for p in all_pairs if not has_twohop(G_train, *p) and not has_twohop(G_test_full, *p)]
    random.shuffle(neg)
    neg = neg[:min(len(pos), len(neg))]

    # 特徴量作成（Hadamard + degree）
    deg = dict(G_train.degree())
    X, y, pairs = [], [], []
    for f,t in pos + neg:
        if f in emb and t in emb:
            hv = hadamard(emb[f], emb[t])
            feat = np.concatenate([hv, np.array([deg.get(f,0), deg.get(t,0)], dtype=float)])
            X.append(feat); y.append(1 if (f,t) in pos else 0); pairs.append((f,t))

    X, y = np.array(X), np.array(y)
    # ここはAUCをそのまま計算（分類器を介さず、cos類似度等でもOKだが簡潔にLRを使わず「スコア=内積」で判定）
    # 内積スコア
    scores = []
    for f,t in pairs:
        scores.append(float((emb[f] * emb[t]).sum()))
    scores = np.array(scores)
    # 正規化
    if scores.ptp() > 0:
        scores = (scores - scores.min()) / (scores.max() - scores.min())

    auc = roc_auc_score(y, scores) if len(set(y))==2 else float("nan")
    print(f"[Time-split @ {args.cutoff_year}] pairs={len(y)}  positives={sum(y)}  AUROC={auc:.3f}")

    # 参考：Hit@k（上位kに正例がどれだけ含まれるか）
    def hit_at_k(scores, labels, k=10):
        idx = np.argsort(scores)[::-1][:k]
        return (np.array(labels)[idx].sum()) / max(1,k)
    for k in [5,10,20]:
        if len(y) >= k:
            print(f"Hit@{k}: {hit_at_k(scores, y, k):.3f}")

if __name__ == "__main__":
    main()
