import argparse, pandas as pd, numpy as np, networkx as nx
from node2vec import Node2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from build_graph import load_graph

REL_KEEP = {"activates","inhibits","modulates","binds"}

def embed_graph(G, dim=64, walk_len=10, nwalks=100):
    n2v = Node2Vec(G, dimensions=dim, walk_length=walk_len, num_walks=nwalks, workers=1, quiet=True)
    model = n2v.fit(window=5, min_count=1)
    return {n: model.wv[n] for n in G.nodes()}

def foods_targets(G):
    foods = [n for n,d in G.nodes(data=True) if d.get("type")=="food"]
    targets = [n for n,d in G.nodes(data=True) if d.get("type")=="target"]
    return foods, targets

def two_hop_exists(G, f, t):
    for c in G.neighbors(f):
        if G.nodes[c].get("type")!="compound": continue
        if G.has_edge(c, t):
            return True
    return False

def train_relation_clf(G, emb):
    X, y = [], []
    for u, v, d in G.edges(data=True):
        if d.get("type")!="compound-target": continue
        rel = str(d.get("relation","")).lower()
        if rel not in REL_KEEP: continue
        uvec, vvec = emb[u], emb[v]
        X.append(np.concatenate([uvec, vvec, uvec*vvec, np.abs(uvec-vvec)]))
        y.append(rel)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(np.array(X), y_enc)
    return clf, le

def predict_rel(emb, clf, le, f, t):
    if f not in emb or t not in emb: return "unknown", 0.0
    u, v = emb[f], emb[t]
    x = np.concatenate([u, v, u*v, np.abs(u-v)]).reshape(1,-1)
    probs = clf.predict_proba(x)[0]
    k = probs.argmax()
    return le.inverse_transform([k])[0], float(probs[k])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-score", type=float, default=0.7, help="min prob for relation")
    ap.add_argument("--topk", type=int, default=50)
    args = ap.parse_args()

    G = load_graph("data")
    emb = embed_graph(G)
    clf, le = train_relation_clf(G, emb)

    foods, targets = foods_targets(G)
    rows = []
    for f in foods:
        for t in targets:
            # 既知の青線は pair_scores_rel で見る想定。ここは “真に見えていない” を探索
            if two_hop_exists(G, f, t): 
                continue  # 2-hopがある＝既知経路の延長は除外
            rel, p = predict_rel(emb, clf, le, f, t)
            if p >= args.min_score and rel in REL_KEEP:
                rows.append((f, t, rel, p))

    rows.sort(key=lambda x: x[3], reverse=True)
    rows = rows[:args.topk]
    out = pd.DataFrame(rows, columns=["food_id","target_id","pred_relation","score"])
    outpath = "data/novel_relations.csv"
    out.to_csv(outpath, index=False)
    print(f"💡 {len(out)} novel relations saved to {outpath} (score >= {args.min_score})")
