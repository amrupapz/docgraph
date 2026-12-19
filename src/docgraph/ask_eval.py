"""Score natural-language-to-SPARQL against a golden question set.

Metric: execution match. A generated query passes if running it returns the same
answer as the reference query, regardless of how it was written. Comparison is
deliberately tolerant of presentation:

- row order and column order don't matter;
- extra columns are fine (returning the vendor alongside the invoice number);
- numbers compare by value (2654.15 == 2654.150);
- an IRI matches either its path or its last segment (invoice/acme/INV-1001 == INV-1001).

Row counts must match, and every reference value must appear in the matched row.
Questions with "gold": null are out of scope; they pass if the system declines.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .llm import StructuredLLM
from .nl2sparql import check_query, generate_sparql
from .store import GraphStore

PREFIXES = ("PREFIX dg: <https://example.org/docgraph/ontology#>\n"
            "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n")
EVAL_DIR = Path(__file__).resolve().parents[2] / "evals"
DEFAULT_SET = EVAL_DIR / "ask_questions.json"
HOLDOUT_SET = EVAL_DIR / "ask_questions_holdout.json"


def _tokens(value: str) -> set[str]:
    v = value.strip()
    out = {v.lower()}
    try:
        out.add(format(Decimal(v).normalize(), "f"))
    except (InvalidOperation, ValueError):
        pass
    if "/" in v:
        out.add(v.rsplit("/", 1)[-1].lower())
    return out


def rows_match(gold: list[list[str]], got: list[list[str]]) -> bool:
    if len(gold) != len(got):
        return False
    remaining = [[_tokens(c) for c in row] for row in got]
    for grow in gold:
        need = [_tokens(c) for c in grow]
        for i, cand in enumerate(remaining):
            if all(any(n & c for c in cand) for n in need):
                remaining.pop(i)
                break
        else:
            return False
    return True


def run_gold(store: GraphStore, gold: str):
    check = check_query(PREFIXES + gold)
    if not check.ok:
        raise ValueError(f"Reference query is invalid: {check.errors}")
    if check.query_type == "AskQuery":
        return bool(store.graph.query(check.query).askAnswer)
    return store.query(check.query)[1]


@dataclass
class QuestionResult:
    id: str
    question: str
    passed: bool
    attempts: int
    guardrail_rejections: int
    sparql: str | None
    note: str = ""


def evaluate(store: GraphStore, llm: StructuredLLM, path: Path = DEFAULT_SET) -> dict:
    questions = json.loads(Path(path).read_text())
    results: list[QuestionResult] = []
    for q in questions:
        try:
            r = generate_sparql(q["question"], store, llm)
        except Exception as e:  # noqa: BLE001 - a provider error fails one question, not the run
            results.append(QuestionResult(q["id"], q["question"], False, 0, 0, None, f"error: {e}"))
            continue
        rej = len(r.rejected)
        if q["gold"] is None:
            ok = r.sparql is None
            note = "declined correctly" if ok else "answered an out-of-scope question"
        elif r.sparql is None:
            ok, note = False, r.error or "no valid query"
        else:
            expected = run_gold(store, q["gold"])
            if isinstance(expected, bool):
                ok = r.ask_value is not None and r.ask_value == expected or (
                    r.ask_value is None and (len(r.rows) > 0) == expected)
            else:
                ok = rows_match(expected, r.rows)
            note = "" if ok else f"expected {expected}, got {r.ask_value if r.ask_value is not None else r.rows[:5]}"
        results.append(QuestionResult(q["id"], q["question"], ok, r.attempts, rej, r.sparql, note))

    n = len(results)
    passed = sum(r.passed for r in results)
    return {
        "model": llm.name,
        "questions": n,
        "passed": passed,
        "accuracy": round(passed / n, 3) if n else 0.0,
        "provider_errors": sum(r.note.startswith("error:") for r in results),
        "first_try_valid": sum(r.guardrail_rejections == 0 and r.sparql is not None for r in results),
        "recovered_after_rejection": sum(r.guardrail_rejections > 0 and r.sparql is not None for r in results),
        "results": [asdict(r) for r in results],
    }
