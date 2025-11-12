from build_graph import load_graph
from pyvis.network import Network

G = load_graph("data")

focus = "F001"  # Green tea を例
nbrs1 = set(G.neighbors(focus))
nbrs2 = set()
for n in nbrs1:
    nbrs2.update(G.neighbors(n))
sub_nodes = {focus} | nbrs1 | nbrs2
H = G.subgraph(sub_nodes).copy()

net = Network(height="650px", width="100%")
for n,d in H.nodes(data=True):
    color = {"food":"#66c2a5","compound":"#ffd92f","target":"#8da0cb"}.get(d.get("type"), "#cccccc")
    net.add_node(n, label=d.get("label", n), color=color, shape="dot")
for u,v,d in H.edges(data=True):
    net.add_edge(u,v, title=d.get("type",""))
net.show("foodsignal_subgraph.html")
print("Saved to foodsignal_subgraph.html")
