"""Render the persisted knowledge graph as a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from src.kg_store import DEFAULT_STORE_PATH, KnowledgeGraphStore


def render_graph(
    store_path: Path = DEFAULT_STORE_PATH, output_path: Path = Path("docs/assets/kg.png")
) -> Path:
    store = KnowledgeGraphStore.load(store_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    positions = nx.spring_layout(store.graph, seed=42)
    figure, axis = plt.subplots(figsize=(10, 7))
    nx.draw_networkx(store.graph, positions, ax=axis, with_labels=True, node_color="#bde0fe")
    labels = {
        (u, v, key): data.get("predicate", "")
        for u, v, key, data in store.graph.edges(keys=True, data=True)
    }
    nx.draw_networkx_edge_labels(store.graph, positions, edge_labels=labels, ax=axis)
    axis.set_axis_off()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


if __name__ == "__main__":
    render_graph()
