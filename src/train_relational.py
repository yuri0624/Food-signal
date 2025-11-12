import pandas as pd
import networkx as nx
from node2vec import Node2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import numpy as np

# === 1. グラフ読み込み ===
def load_graph(data_dir="data"):
    G = nx.Graph()

    # Foods
    foods = pd.read_csv(f"{data_dir}/foods.csv")
    for _, row in foods.iterrows():
        G.add_node(row["food_id"], name=row["food_name"], type="food")

    # Compounds
    compounds = pd.read_csv(f"{data_dir}/compounds.csv")
    for _, row in compounds.iterrows():
        G.add_node(row["compound_id"], name=row["compound_name"], type="compound")

    # Targets
    targets = pd.read_csv(f"{data_dir}/targets.csv")
    possible_name_cols = ["target_name", "target_gene", "gene_symbol"]
    name_col = next((c for c in possible_name_cols if c in targets.columns), None)
    for _, row in targets.iterrows():
        G.add_node(row["target_id"], name=row[name_col] if name_col else row["target_id"], type="target")

    # Food–Compound edges
    fc = pd.read_csv(f"{data_dir}/food_compound.csv")
    for _, row in fc.iterrows():
        G.add_edge(row["food_id"], row["compound_id"], type="food-compound", relation="contains")

    # Compound–Target edges（ここが学習対象）
    ct = pd.read_csv(f"{data_dir}/compound_target.csv")
    for _, row in ct.iterrows():
        relation = str(row["relation"]).strip().lower()
        if relation in ["activates", "inhibits", "modulates", "binds"]:
            G.add_edge(row["compound_id"], row["target_id"], type="compound-target", relation=relation)
    return G

# === 2. 埋め込み（Node2Vec） ===
def embed_graph(G):
    node2vec = Node2Vec(G, dimensions=64, walk_length=10, num_walks=100, workers=1, quiet=True)
    model = node2vec.fit(window=5, min_count=1)
    embeddings = {node: model.wv[node] for node in G.nodes()}
    return embeddings

# === 3. 特徴量とラベルを作成 ===
def build_dataset(G, embeddings):
    X, y = [], []
    for u, v, data in G.edges(data=True):
        if data["type"] == "compound-target":
            rel = data["relation"]
            if rel not in ["activates", "inhibits", "modulates", "binds"]:
                continue
            vec = np.concatenate([embeddings[u], embeddings[v]])
            X.append(vec)
            y.append(rel)
    return np.array(X), np.array(y)

# === 4. モデル学習 ===
def train_relation_classifier(X, y):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y_encoded)

    preds = model.predict(X)
    print("\n=== Relation Classification Report ===")
    print(classification_report(y_encoded, preds, target_names=le.classes_))

    return model, le

# === メイン ===
if __name__ == "__main__":
    print("Building graph and embeddings...")
    G = load_graph("data")
    embeddings = embed_graph(G)
    print("Graph embedded successfully.")

    print("Building dataset for relation classification...")
    X, y = build_dataset(G, embeddings)
    print(f"Samples: {len(X)}  Features: {X.shape[1]}")

    model, le = train_relation_classifier(X, y)
    print("\nTraining completed.")
