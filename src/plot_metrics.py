# src/plot_metrics.py
import argparse, numpy as np
import matplotlib.pyplot as plt
from eval_time_split import load_tables, build_graph_from_tables, deepwalk, get_embeddings
import pandas as pd
import networkx as nx

def cos_sim(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na==0 or nb==0: return 0.0
    return float(np.dot(a,b) / (na*nb))

def twohop_exists(G, f, t):
    for c in G.neighbors(f):
        if G.nodes[c].get("type")!="compound": continue
        if G.has_edge(c, t): return True
    return False

def eval_cutoff(data_dir, cutoff_year):
    foods, compounds, food_comp, targets, comp_tgt_all = load_tables(data_dir)
    train_edges = comp_tgt_all[comp_tgt_all["year"] <= cutoff_year].copy()
    test_edges  = comp_tgt_all[comp_tgt_all["year"] >  cutoff_year].copy()

    G_train = build_graph_from_tables(foods, compounds, food_comp, targets, train_edges)
    emb = get_embeddings(G_train, dim=96)

    G_test_full = build_graph_from_tables(foods, compounds, food_comp, targets, test_edges)
    foods_nodes = [n for n,d in G_train.nodes(data=True) if d.get("type")=="food"]
    targets_nodes = [n for n,d in G_train.nodes(data=True) if d.get("type")=="target"]

    pos = set()
    for f in foods_nodes:
        for c in G_train.neighbors(f):
            if G_train.nodes[c].get("type")!="compound": continue
            for t in targets_nodes:
                if G_test_full.has_edge(c, t) and not G_train.has_edge(c, t):
                    pos.add((f,t))
    pos = list(pos)

    all_pairs = {(f,t) for f in foods_nodes for t in targets_nodes}
    neg = [p for p in all_pairs if not twohop_exists(G_train, *p) and not twohop_exists(G_test_full, *p)]
    neg = neg[:min(len(pos), len(neg))]

    pairs = pos + neg
    y = np.array([1]*len(pos) + [0]*len(neg))

    scores, labels = [], []
    for (f,t), label in zip(pairs, y):
        if f in emb and t in emb:
            scores.append(cos_sim(emb[f], emb[t]))
            labels.append(label)

    scores = np.array(scores); labels = np.array(labels)

    # AUROC計算（手動台形積分）
    order = np.argsort(scores)[::-1]
    labels_sorted = labels[order]
    P = max(1, labels.sum()); N = max(1, len(labels)-labels.sum())
    tps = np.cumsum(labels_sorted==1); fps = np.cumsum(labels_sorted==0)
    tpr = tps / P; fpr = fps / N
    auc = np.trapz(tpr, fpr)

    def hit_at_k(k):
        idx = order[:k]
        return float(labels[idx].sum())/max(1,k) if len(labels)>=k else float(labels.mean())

    return {
        "cutoff": cutoff_year,
        "pairs": len(labels),
        "positives": int(labels.sum()),
        "auc": float(auc),
        "hit5": hit_at_k(5),
        "hit10": hit_at_k(10),
        "hit20": hit_at_k(20),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--cutoffs", nargs="+", type=int, default=[2014, 2016, 2018])
    ap.add_argument("--focus-cutoff", type=int, default=2018)
    args = ap.parse_args()

    rows = []
    for c in args.cutoffs:
        m = eval_cutoff(args.data_dir, c)
        print(f"[cutoff={c}] pairs={m['pairs']} pos={m['positives']} AUROC={m['auc']:.3f} "
              f"Hit@5={m['hit5']:.3f} Hit@10={m['hit10']:.3f} Hit@20={m['hit20']:.3f}")
        rows.append(m)
    df = pd.DataFrame(rows).sort_values("cutoff")
    df.to_csv(f"{args.data_dir}/time_split_metrics.csv", index=False)
    print(f"Saved: {args.data_dir}/time_split_metrics.csv")

    # 図1: cutoff vs AUROC
    plt.figure()
    plt.plot(df["cutoff"], df["auc"], marker="o")
    plt.xlabel("Cutoff year")
    plt.ylabel("AUROC")
    plt.title("Time-split AUROC by cutoff")
    plt.tight_layout()
    plt.savefig(f"{args.data_dir}/time_split_auc.png", dpi=150)

    # 図2: focus-cutoffのHit@k棒グラフ
    row = df[df["cutoff"]==args.focus_cutoff].iloc[0]
    plt.figure()
    ks = ["hit5","hit10","hit20"]
    vals = [row[k] for k in ks]
    plt.bar(ks, vals)
    plt.ylim(0,1)
    plt.xlabel("Metric")
    plt.ylabel("Score")
    plt.title(f"Hit@k at cutoff={args.focus_cutoff}")
    plt.tight_layout()
    plt.savefig(f"{args.data_dir}/time_split_hits_{args.focus_cutoff}.png", dpi=150)

if __name__ == "__main__":
    main()
