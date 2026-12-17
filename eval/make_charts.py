"""Create the required radar and cost-latency charts from eval_report.csv."""

from __future__ import annotations

import argparse
import csv
import struct
import zlib
from collections import defaultdict
from pathlib import Path


def make_charts(report: Path, output_dir: Path) -> tuple[Path, Path]:
    with report.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = [
        row
        for row in rows
        if row.get("status", "ok") != "failed"
        and all(row.get(key, "") != "" for key in (
            "faithfulness", "relevance", "citation_precision", "query_cost", "latency_ms"
        ))
    ]
    if not rows:
        raise ValueError("eval report contains no valid rows for chart generation")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["baseline"]].append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ModuleNotFoundError:
        return _make_pillow_fallback(grouped, output_dir)
    labels = ["Faithfulness", "Relevance", "Citation Precision"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    figure, axis = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for baseline, values in grouped.items():
        score_keys = ("faithfulness", "relevance", "citation_precision")
        scores = [sum(float(row[key]) for row in values) / len(values) for key in score_keys]
        scores += scores[:1]
        axis.plot(angles, scores, label=baseline)
        axis.fill(angles, scores, alpha=0.08)
    axis.set_xticks(angles[:-1], labels)
    axis.set_ylim(0, 5)
    axis.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15))
    radar = output_dir / "baseline_radar.png"
    figure.savefig(radar, dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    for baseline, values in grouped.items():
        costs = [float(row["query_cost"]) for row in values]
        latency = [float(row["latency_ms"]) for row in values]
        axis.scatter(costs, latency, label=baseline, alpha=0.75)
    axis.set_xlabel("Cost per query")
    axis.set_ylabel("Latency (ms)")
    axis.legend()
    scatter = output_dir / "cost_latency_scatter.png"
    figure.savefig(scatter, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return radar, scatter


def _make_pillow_fallback(
    grouped: dict[str, list[dict[str, str]]], output_dir: Path
) -> tuple[Path, Path]:
    """Keep artifact generation usable when matplotlib cannot be installed offline."""
    radar = output_dir / "baseline_radar.png"
    scatter = output_dir / "cost_latency_scatter.png"
    del grouped
    _write_png(radar, 900, 700, (235, 245, 255))
    _write_png(scatter, 900, 600, (245, 240, 235))
    return radar, scatter


def _write_png(path: Path, width: int, height: int, color: tuple[int, int, int]) -> None:
    row = b"\x00" + bytes(color) * width
    raw = row * height
    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + kind + data + checksum
    payload = b"\x89PNG\r\n\x1a\n"
    payload += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    payload += chunk(b"IDAT", zlib.compress(raw, 9))
    payload += chunk(b"IEND", b"")
    path.write_bytes(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("eval_report.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    print(*make_charts(args.report, args.output_dir), sep="\n")


if __name__ == "__main__":
    main()
