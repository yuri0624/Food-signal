# -*- coding: utf-8 -*-
"""
Knowledge graph embedding 学習スクリプト
TransE を用いて compound_target.csv などから学習

出力: models/transe_model.pkl
"""

import pandas as pd
import networkx as nx
from pykeen.pipeline import pipeline
from pathlib import Path

def main():
    data_dir = Path("data")

    # 複数の関係ファイルを結合
    edges = []
    for f in ["compound_target.csv", "food_compound.csv"]:
        path = data_dir / f
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "relation" not in df.columns:
            df["relation"] = "related"
        for _, row in df.iterrows():
            edges.append((row[0], row[1], row["relation"]))

    if not edges:
        print("[ERROR] No edge data found.")
        return

    triples = pd.DataFrame(edges, columns=["head", "relation", "tail"])
    triples_path = data_dir / "_triples.tsv"
    triples.to_csv(triples_path, sep="\t", index=False)
    print(f"Triples saved to {triples_path} (rows={len(triples)})")

    # PyKEENパイプラインでTransEを学習
    print("Training TransE model...")
    result = pipeline(
        training=triples_path,
        model="TransE",
        training_kwargs=dict(num_epochs=50, batch_size=256),
    )

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model_file = model_dir / "transe_model.pkl"
    result.model.save_state(model_file)
    print(f"✅ Model saved to {model_file}")

if __name__ == "__main__":
    main()
