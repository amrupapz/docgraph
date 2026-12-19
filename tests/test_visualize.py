import json
import re
from pathlib import Path

from docgraph.extract import OfflineExtractor
from docgraph.pipeline import ingest_folder
from docgraph.store import GraphStore
from docgraph.visualize import build_graph_data, write_visualization

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def test_visualization_reflects_graph_and_review_status(tmp_path):
    ingest_folder(SAMPLES, OfflineExtractor(), tmp_path)
    store = GraphStore(tmp_path / "graph.ttl")
    data = build_graph_data(store)

    assert data["counts"] == {"Invoice": 7, "Contract": 4, "Organization": 7, "LineItem": 9}
    nodes = {n["id"]: n for n in data["nodes"]}
    umb = nodes["invoice/umbrella/UMB-4001"]
    assert umb["route"] == "detailed_review" and umb["borderWidth"] == 3
    assert any("Umbrella Inc" in f["message"] for f in umb["findings"])  # names, not IDs
    assert nodes["invoice/acme/INV-1001"]["route"] == "auto_approve"
    assert {"from": "invoice/umbrella/UMB-4001", "to": "org/umbrella",
            "label": "issued by", "lineItem": False} in data["edges"]

    out = write_visualization(store, tmp_path / "graph.html")
    html = out.read_text()
    embedded = json.loads(re.search(r"const DATA = (.*?);\n", html).group(1))
    assert len(embedded["nodes"]) == len(data["nodes"])
