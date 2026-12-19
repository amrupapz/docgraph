"""Entity resolution for organizations.

"ACME Corp.", "Acme Corporation" and "ACME CORP" should become one dg:Organization
node, or the graph can't answer "total spend per vendor".

Two passes:
1. Normalized key: lowercase, strip punctuation and legal suffixes.
2. Fuzzy match (difflib ratio) against known keys, for typos and OCR noise.

The resolver is seeded from the graph, so identities stay stable across runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
    "llc", "llp", "plc", "pte", "gmbh", "ag", "sa", "bv", "pty", "the",
}


def _is_suffix(token: str) -> bool:
    if token in LEGAL_SUFFIXES:
        return True
    # OCR noise inside a long suffix ("corporaton", "limted") still counts.
    return len(token) >= 5 and any(
        len(sfx) >= 5 and SequenceMatcher(None, token, sfx).ratio() >= 0.85
        for sfx in LEGAL_SUFFIXES
    )


def normalize(name: str) -> str:
    tokens = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    core = [t for t in tokens if not _is_suffix(t)]
    return " ".join(core or tokens)


def name_quality(name: str) -> tuple:
    """Rank printed forms for the canonical name. Prefer more words ("Acme Corporation"
    over "Acme"), mixed case over ALL CAPS, fewer punctuation marks ("Initech LLC" over
    "Initech, LLC"), then longer. Simple, explainable, easy to override."""
    words = len(name.split())
    punct = len(re.findall(r"[^\w\s]", name))
    return (words, not name.isupper(), -punct, len(name))


def slug(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", key).strip("-")


@dataclass
class Org:
    key: str
    iri_slug: str
    legal_name: str
    names: set[str] = field(default_factory=set)


@dataclass
class OrgResolver:
    threshold: float = 0.88
    orgs: dict[str, Org] = field(default_factory=dict)

    def seed(self, iri_slug: str, legal_name: str, names: set[str]) -> None:
        key = normalize(legal_name)
        self.orgs[key] = Org(key, iri_slug, legal_name, set(names) | {legal_name})

    def _match(self, key: str) -> Org | None:
        if key in self.orgs:
            return self.orgs[key]
        best, score = None, 0.0
        for k, org in self.orgs.items():
            s = SequenceMatcher(None, key, k).ratio()
            if s > score:
                best, score = org, s
        return best if score >= self.threshold else None

    def resolve(self, surface: str) -> Org:
        """Return the organization for a surface name, creating it if new."""
        surface = surface.strip()
        key = normalize(surface)
        org = self._match(key)
        if org is None:
            org = Org(key, slug(key), surface, {surface})
            self.orgs[key] = org
        else:
            org.names.add(surface)
            if name_quality(surface) > name_quality(org.legal_name):
                org.legal_name = surface
        return org
