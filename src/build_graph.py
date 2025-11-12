import pandas as pd
import networkx as nx

def load_graph(data_dir="data"):
    G = nx.Graph()

    # === Foods ===
    foods = pd.read_csv(f"{data_dir}/foods.csv")
    for _, row in foods.iterrows():
        G.add_node(row["food_id"], name=row["food_name"], type="food")

    # === Compounds ===
    compounds = pd.read_csv(f"{data_dir}/compounds.csv")
    for _, row in compounds.iterrows():
        G.add_node(row["compound_id"], name=row["compound_name"], type="compound")

    # === Targets ===
    targets = pd.read_csv(f"{data_dir}/targets.csv")

    # ターゲット名の列名を自動検出
    possible_name_cols = ["target_name", "target_gene", "gene_symbol"]
    name_col = None
    for c in possible_name_cols:
        if c in targets.columns:
            name_col = c
            break

    for _, row in targets.iterrows():
        G.add_node(
            row["target_id"],
            name=row[name_col] if name_col else row["target_id"],
            type="target"
        )

    # === Food-Compound edges ===
    food_comp = pd.read_csv(f"{data_dir}/food_compound.csv")
    for _, row in food_comp.iterrows():
        G.add_edge(
            row["food_id"],
            row["compound_id"],
            type="food-compound",
            relation="contains",
            confidence=1.0
        )

    # === Compound-Target edges ===
    comp_target = pd.read_csv(f"{data_dir}/compound_target.csv")
    for _, row in comp_target.iterrows():
        G.add_edge(
            row["compound_id"],
            row["target_id"],
            type="compound-target",
            relation=row.get("relation", "unknown"),
            evidence=row.get("evidence_type", "unknown"),
            confidence=row.get("confidence", 0.5),
            year=row.get("year", None)
        )

    print(f"{G.number_of_nodes()} nodes {G.number_of_edges()} edges")
    return G

if __name__ == "__main__":
    G = load_graph("data")
