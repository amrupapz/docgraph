"""One place that locates and loads the ontology files.

The directory defaults to ./ontology in the repo and can be pointed elsewhere with
DOCGRAPH_ONTOLOGY_DIR (tests use a temporary copy). Parsed files are cached by path
and modification time, so an approved ontology change is picked up immediately.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from rdflib import Graph

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "ontology"


def ontology_dir() -> Path:
    return Path(os.environ.get("DOCGRAPH_ONTOLOGY_DIR") or DEFAULT_DIR)  # empty means unset


def path(name: str) -> Path:
    return ontology_dir() / name


def _stamp(p: Path) -> tuple[str, int]:
    return str(p), p.stat().st_mtime_ns


@lru_cache(maxsize=16)
def _graph(p: str, _mtime: int) -> Graph:
    return Graph().parse(p, format="turtle")


@lru_cache(maxsize=16)
def _json(p: str, _mtime: int) -> dict:
    return json.loads(Path(p).read_text())


def ontology_graph() -> Graph:
    """The OWL ontology (docgraph.ttl). Treat as read-only."""
    return _graph(*_stamp(path("docgraph.ttl")))


def shapes_graph() -> Graph:
    """The SHACL shapes (shapes.ttl). Treat as read-only."""
    return _graph(*_stamp(path("shapes.ttl")))


def context() -> dict:
    """The JSON-LD @context object."""
    return _json(*_stamp(path("context.jsonld")))["@context"]
