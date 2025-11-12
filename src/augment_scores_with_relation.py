import pandas as pd
import networkx as nx
import numpy as np
from node2vec import Node2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from build_graph import load_graph

REL_KEEP = {"activates","inhibits","modulates","binds"}

def embed_graph(G, dim=64, walk_len=10, nwalks=100):
    n2v = Node2Vec(G, dimensions=dim, walk_length=walk_len, num_walks=nwalks, workers=1, quiet=True)
    model = n2v.fit(window=5, min_count=1)
    return {n: model.wv[n] for n in G.nodes()}

def build_relation_dataset(G, emb):
    X, y, pairs = [], [], []
    for u, v, d in G.edges(data=True):
        if d.get("type") != "compound-target": 
            continue
        rel = str(d.get("relation","")).lower()
        if rel not in REL_KEEP: 
            continue
        vec = np.concatenate([emb[u], emb[v], emb[u]*emb[v], np.abs(emb[u]-emb[v])])
        X.append(vec); y.append(rel); pairs.append((u,v))
    return np.array(X), np.array(y)

def predict_rel_for_pairs(G, emb, clf, le, pairs):
    out = []
    for f, t in pairs:
        if f not in emb or t not in emb: 
            out.append(("unknown", 0.0)); continue
        vec = np.concatenate([emb[f], emb[t], emb[f]*emb[t], np.abs(emb[f]-emb[t])]).reshape(1,-1)
        probs = clf.predict_proba(vec)[0]
        i = probs.argmax()
        out.append((le.inverse_transform([i])[0], float(probs[i])))
    return out

if __name__ == "__main__":
    G = load_graph("data")
    emb = embed_graph(G)

    # 関係分類器を学習
    X, y = build_relation_dataset(G, emb)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y_enc)

    # 既存の Food→Target スコア表を読み込み
    df = pd.read_csv("data/pair_scores_test.csv")  # columns: food_id,target_id,score
    preds = predict_rel_for_pairs(G, emb, clf, le, df[["food_id","target_id"]].itertuples(index=False,name=None))
    df["pred_relation"] = [p for p,_ in preds]
    df["pred_rel_conf"] = [c for _,c in preds]

    outp = "data/pair_scores_rel.csv"
    df.to_csv(outp, index=False)
    print(f"Saved: {outp}  rows={len(df)}")
