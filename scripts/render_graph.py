"""Render the persisted knowledge graph as a PNG."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg_store import DEFAULT_STORE_PATH, KnowledgeGraphStore


def render_graph(
    store_path: Path = DEFAULT_STORE_PATH, output_path: Path = Path("docs/assets/kg.png")
) -> Path:
    store = KnowledgeGraphStore.load(store_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    plt.rcParams["axes.unicode_minus"] = False

    selected_nodes = sorted(
        store.graph.degree(), key=lambda item: (-item[1], str(item[0]))
    )[:60]
    graph = store.graph.subgraph(node for node, _ in selected_nodes).copy()
    positions = nx.spring_layout(graph, seed=42, k=0.8, iterations=100)
    figure, axis = plt.subplots(figsize=(16, 12))
    nx.draw_networkx(graph, positions, ax=axis, with_labels=True, node_color="#bde0fe")
    labels = {
        (u, v, key): data.get("predicate", "")
        for u, v, key, data in graph.edges(keys=True, data=True)
    }
    nx.draw_networkx_edge_labels(graph, positions, edge_labels=labels, ax=axis)
    axis.set_axis_off()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


if __name__ == "__main__":
    render_graph()
