# src/app_streamlit.py
import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from io import StringIO
from build_graph import load_graph

st.set_page_config(page_title="FoodSignal Explorer", layout="wide")

# =========================
# Data loading
# =========================
@st.cache_data(show_spinner=False)
def load_tables():
    foods = pd.read_csv("data/foods.csv")              # food_id, food_name
    compounds = pd.read_csv("data/compounds.csv")      # compound_id, compound_name
    targets = pd.read_csv("data/targets.csv")          # target_id, gene_symbol (or other)
    # relation 付きスコア（augment_scores_with_relation.py の出力）
    try:
        pairs = pd.read_csv("data/pair_scores_rel.csv")  # food_id,target_id,score,pred_relation,pred_rel_conf
    except FileNotFoundError:
        # フォールバック（最小限表示）
        pairs = pd.read_csv("data/pair_scores_test.csv")
        if "pred_relation" not in pairs.columns:
            pairs["pred_relation"] = "unknown"
            pairs["pred_rel_conf"] = 0.0
    return foods, compounds, targets, pairs

@st.cache_data(show_spinner=False)
def build_graph_cached():
    return load_graph("data")

G = build_graph_cached()
foods, compounds, targets, pairs = load_tables()

# gene symbol / name の列を自動検出
target_name_col = None
for c in ["gene_symbol", "target_name", "target_gene"]:
    if c in targets.columns:
        target_name_col = c
        break
if target_name_col is None:
    target_name_col = targets.columns[1]  # 保険：2列目

t_name = dict(zip(targets["target_id"], targets[target_name_col]))

# =========================
# Helpers
# =========================
def edge_color_by_relation(rel: str) -> str:
    rel = (rel or "").lower()
    if rel == "activates": return "#4CAF50"   # green
    if rel == "inhibits":  return "#E53935"   # red
    if rel == "binds":     return "#00897B"   # teal
    if rel == "modulates": return "#FB8C00"   # orange
    return "#9E9E9E"                           # gray

def two_hop_exists(G: nx.Graph, f: str, t: str) -> bool:
    """Food f → Compound → Target t が存在するか"""
    for c in G.neighbors(f):
        if G.nodes[c].get("type") != "compound":
            continue
        if G.has_edge(c, t):
            return True
    return False

def mediating_compounds(G: nx.Graph, f: str, t: str):
    """Food→Compound→Target を作る化合物IDのリスト"""
    comps = []
    for c in G.neighbors(f):
        if G.nodes[c].get("type") != "compound":
            continue
        if G.has_edge(c, t):
            comps.append(c)
    return comps

# =========================
# Sidebar
# =========================
st.sidebar.title("🍎 FoodSignal Explorer")

food_choice = st.sidebar.selectbox("Select a food", foods["food_name"].tolist())
food_id = foods.loc[foods["food_name"] == food_choice, "food_id"].values[0]

top_k = st.sidebar.slider("Top-K", min_value=3, max_value=50, value=10)
thr = st.sidebar.slider("Score threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

rel_opts = ["activates","inhibits","modulates","binds","unknown"]
rel_sel = st.sidebar.multiselect("Filter predicted relation", rel_opts, default=rel_opts)

# =========================
# Filter predictions
# =========================
pred = pairs[pairs["food_id"] == food_id].copy()
if "pred_relation" in pred.columns:
    pred = pred[pred["pred_relation"].isin(rel_sel)]
pred["gene_symbol"] = pred["target_id"].map(t_name)
pred = pred.sort_values("score", ascending=False)
pred = pred[(pred["score"] >= thr)].head(top_k)

# novel 判定 & 媒介化合物（オンザフライ計算）
pred["two_hop"] = pred["target_id"].apply(lambda tid: two_hop_exists(G, food_id, tid))
pred["novel"] = ~pred["two_hop"]
pred["compounds"] = pred["target_id"].apply(lambda tid: ",".join(mediating_compounds(G, food_id, tid)))

# =========================
# Header
# =========================
st.title("🔬 FoodSignal: AI-based Food–Health Pathway Explorer")
st.markdown(f"Explore molecular connections predicted by AI for **{food_choice}**")

# =========================
# Table
# =========================
st.subheader("Top Predicted Targets")

cols_to_show = ["target_id","gene_symbol","score","novel","compounds"]
if "pred_relation" in pred.columns:
    cols_to_show.insert(3, "pred_relation")
if "pred_rel_conf" in pred.columns:
    cols_to_show.insert(4, "pred_rel_conf")

show = pred[cols_to_show].rename(columns={
    "novel":"novel(⭐)", "compounds":"via_compounds"
})
st.dataframe(show, width="stretch")

# Download CSV
csv_buf = StringIO()
show.to_csv(csv_buf, index=False)
st.download_button(
    "Download CSV",
    data=csv_buf.getvalue(),
    file_name=f"{food_choice}_predictions.csv",
    mime="text/csv"
)

# =========================
# Network View
# =========================
st.subheader("Network View")

# 可視化用サブグラフ：Food + (Top-K targets) + その媒介化合物
H = nx.Graph()
H.add_node(food_choice, type="food")

for _, r in pred.iterrows():
    tid = r["target_id"]
    tlabel = t_name.get(tid, tid)
    H.add_node(tlabel, type="target")

    # 予測エッジ（Food→Target）
    H.add_edge(
        food_choice, tlabel,
        type="pred",
        score=float(r.get("score", 0.0)),
        pred_relation=r.get("pred_relation", "unknown"),
        pred_conf=float(r.get("pred_rel_conf", 0.0))
    )

    # Food→Compound→Target の化合物
    comps = mediating_compounds(G, food_id, tid)
    for c in comps:
        H.add_node(c, type="compound")
        # 食品→化合物
        H.add_edge(food_choice, c, type="food-compound", relation="contains")
        # 化合物→ターゲット（元グラフの属性をコピー）
        data = G.get_edge_data(c, tid, default={})
        rel = data.get("relation", "unknown")
        ev = data.get("evidence_type", data.get("evidence", "unknown"))
        yr = data.get("year", "–")
        pmid = data.get("pmid", "")
        conf = data.get("confidence", "–")
        pmid_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if (pmid and str(pmid) != "nan") else ""
        H.add_edge(
            c, tlabel,
            type="compound-target",
            relation=rel, evidence=ev, year=yr,
            pmid_link=pmid_link, confidence=conf
        )

# レイアウト
pos = nx.spring_layout(H, seed=42, k=0.7)

edge_traces = []

# (A) 予測エッジ（Food→Target）：ライン + 中点透明マーカー（hover表示）
pred_x, pred_y, pred_mx, pred_my, pred_html = [], [], [], [], []
for u, v, d in H.edges(data=True):
    if d.get("type") != "pred":
        continue
    x0, y0 = pos[u]; x1, y1 = pos[v]
    pred_x += [x0, x1, None]; pred_y += [y0, y1, None]
    pred_mx.append((x0+x1)/2); pred_my.append((y0+y1)/2)
    pred_html.append(
        f"<b>{u} → {v}</b><br>"
        f"Pred relation: {d.get('pred_relation','–')} ({d.get('pred_conf',0):.2f})<br>"
        f"Score: {d.get('score',0):.2f}"
    )
edge_traces.append(go.Scatter(
    x=pred_x, y=pred_y, mode="lines",
    line=dict(width=3, color="#607D8B"),
    opacity=0.35, name="AI-predicted", hoverinfo="skip"
))
edge_traces.append(go.Scatter(
    x=pred_mx, y=pred_my, mode="markers",
    marker=dict(size=18, opacity=0.0),
    hovertemplate=[h+"<extra></extra>" for h in pred_html],
    name="AI details"
))

# (B) 食品→化合物（緑ライン）
fc_x, fc_y = [], []
for u, v, d in H.edges(data=True):
    if d.get("type") != "food-compound":
        continue
    x0, y0 = pos[u]; x1, y1 = pos[v]
    fc_x += [x0, x1, None]; fc_y += [y0, y1, None]
edge_traces.append(go.Scatter(
    x=fc_x, y=fc_y, mode="lines",
    line=dict(width=1, color="#66BB6A"),
    name="contains"
))

# (C) 化合物→ターゲット（関係タイプ別色）：ライン + 中点透明マーカー（hover）
ct_segments = []
ct_mx, ct_my, ct_html = [], [], []
for u, v, d in H.edges(data=True):
    if d.get("type") != "compound-target":
        continue
    x0, y0 = pos[u]; x1, y1 = pos[v]
    xm, ym = (x0+x1)/2, (y0+y1)/2
    rel = (d.get("relation") or "unknown").lower()
    col = edge_color_by_relation(rel)

    # 線
    edge_traces.append(go.Scatter(
        x=[x0, x1], y=[y0, y1],
        mode="lines",
        line=dict(width=2, color=col),
        hoverinfo="skip",
        name=f"compound-target: {rel}"
    ))
    # 中点 hover
    pmid_link = d.get("pmid_link", "")
    hover_html = (
        f"<b>{u} → {v}</b><br>"
        f"Relation: {d.get('relation','–')}<br>"
        f"Evidence: {d.get('evidence','–')}<br>"
        f"Year: {d.get('year','–')}<br>"
        f"Confidence: {d.get('confidence','–')}<br>"
        f"PMID: " + (f'<a href="{pmid_link}" target="_blank">{pmid_link}</a>' if pmid_link else "–")
    )
    ct_mx.append(xm); ct_my.append(ym); ct_html.append(hover_html)

edge_traces.append(go.Scatter(
    x=ct_mx, y=ct_my, mode="markers",
    marker=dict(size=18, opacity=0.0),
    hovertemplate=[h+"<extra></extra>" for h in ct_html],
    name="evidence"
))

# ノード
node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
for n, d in H.nodes(data=True):
    x, y = pos[n]
    node_x.append(x); node_y.append(y)
    node_text.append(n)
    if d.get("type") == "food":
        node_color.append("#2E7D32"); node_size.append(22)
    elif d.get("type") == "compound":
        node_color.append("#FFD54F"); node_size.append(12)
    else:
        node_color.append("#1E88E5"); node_size.append(16)

node_trace = go.Scatter(
    x=node_x, y=node_y, mode="markers+text",
    text=node_text, textposition="top center",
    marker=dict(size=node_size, color=node_color),
    hoverinfo="text", name="nodes"
)

fig = go.Figure(data=edge_traces + [node_trace])
fig.update_layout(
    showlegend=True,
    hovermode="closest",
    margin=dict(l=0, r=0, t=10, b=0),
    height=650
)

# Streamlit 1.50+ 推奨の幅指定
st.plotly_chart(fig, width="stretch")

# =========================
# Novel-only section
# =========================
st.subheader("⭐ Novel predictions (no known Food→Compound→Target path)")

# 画面内での novel（2hopなし）
novel_only = show[show["novel(⭐)"] == True]
if len(novel_only) == 0:
    st.info("No novel predictions under current threshold/Top-K.")
else:
    st.dataframe(novel_only, width="stretch")

# 追加: スクリプト出力の “真の novel” CSV を読み込み（任意で別タブ風に）
import os
if os.path.exists("data/novel_relations.csv"):
    import pandas as pd
    st.markdown("### 🔭 Novel relations from model (global search)")
    nov = pd.read_csv("data/novel_relations.csv")
    # ターゲット記号を付与
    nov["gene_symbol"] = nov["target_id"].map(t_name)
    # 参考検索リンク（PubMed/Scholar）を作る
    def make_links(row):
        q = f'{row["gene_symbol"]} {food_choice} {row["pred_relation"]}'
        pm = f'https://pubmed.ncbi.nlm.nih.gov/?term={q.replace(" ","+")}'
        gs = f'https://scholar.google.com/scholar?q={q.replace(" ","+")}'
        return pm, gs
    links = nov.apply(make_links, axis=1, result_type="expand")
    nov["PubMed"] = [f"[open]({u})" for u in links[0]]
    nov["Scholar"] = [f"[open]({u})" for u in links[1]]
    st.dataframe(nov[["food_id","target_id","gene_symbol","pred_relation","score","PubMed","Scholar"]], width="stretch")
else:
    st.caption("Run `python src/find_novel_relations.py --min-score 0.75` to generate global novel candidates.")

