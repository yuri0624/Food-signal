import pandas as pd
import re

def norm(s): return re.sub(r'\s+', ' ', str(s)).strip().lower()

if __name__ == "__main__":
    # --- compounds ---
    comp = pd.read_csv("data/compounds.csv")
    comp["__key"] = comp["compound_name"].map(norm)
    comp = comp.drop_duplicates(subset="__key", keep="first").drop(columns="__key").reset_index(drop=True)
    # 再採番（既存IDは維持、欠番のみ付与）
    if "compound_id" not in comp.columns: comp["compound_id"] = [f"C{i+1:03d}" for i in range(len(comp))]
    comp.to_csv("data/compounds.csv", index=False)

    # --- foods ---
    foods = pd.read_csv("data/foods.csv")
    foods["__key"] = foods["food_name"].map(norm)
    foods = foods.drop_duplicates(subset="__key", keep="first").drop(columns="__key").reset_index(drop=True)
    if "food_id" not in foods.columns: foods["food_id"] = [f"F{i+1:03d}" for i in range(len(foods))]
    foods.to_csv("data/foods.csv", index=False)

    # --- targets ---
    targets = pd.read_csv("data/targets.csv")
    name_col = "gene_symbol" if "gene_symbol" in targets.columns else targets.columns[1]
    targets["__key"] = targets[name_col].map(str).map(str.upper)  # 遺伝子は大文字統一
    targets = targets.drop_duplicates(subset="__key", keep="first").drop(columns="__key").reset_index(drop=True)
    if "target_id" not in targets.columns: targets["target_id"] = [f"T{i+1:03d}" for i in range(len(targets))]
    targets.to_csv("data/targets.csv", index=False)

    print("✅ normalized foods/compounds/targets (deduped & ids checked)")
