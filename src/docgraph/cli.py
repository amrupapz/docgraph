"""Command line: docgraph ingest | validate | query | queries."""

from __future__ import annotations

import os
from pathlib import Path

import typer

from .extract import get_extractor
from .pipeline import ingest_folder, validate_store
from .store import GraphStore

try:  # read API keys and settings from a local .env file if present
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

app = typer.Typer(add_completion=False, help="Documents -> knowledge graph, validated with SHACL.")
QUERY_DIR = Path(__file__).resolve().parents[2] / "queries"
ROUTE_ORDER = ("detailed_review", "fast_review", "auto_approve")


def _print_routes(summary) -> None:
    for route in ROUTE_ORDER:
        docs = [r for r in summary.routes if r.route == route]
        if not docs:
            continue
        typer.secho(f"\n{route} ({len(docs)})", bold=True)
        for r in docs:
            typer.echo(f"  {r.document}  [{r.source_file}]")
            for f in r.findings:
                colour = typer.colors.RED if f.severity == "Violation" else typer.colors.YELLOW
                typer.secho(f"     {f.severity}: {f.message}", fg=colour)


@app.command()
def ingest(
    folder: Path = typer.Argument(..., exists=True, file_okay=False),
    extractor: str = typer.Option(
        os.getenv("DOCGRAPH_EXTRACTOR", "offline"),
        help="'offline' or a provider/model, e.g. openai/gpt-4o-mini",
    ),
    data_dir: Path = typer.Option(Path("data")),
):
    """Extract every document in FOLDER, load it into the graph and validate."""
    summary = ingest_folder(folder, get_extractor(extractor), data_dir)
    typer.echo(f"Processed {summary.processed} documents with {extractor}; "
               f"graph has {summary.triples} triples; {summary.contract_links} contract links added.")
    for s in summary.skipped:
        typer.secho(f"  skipped {s}", fg=typer.colors.YELLOW)
    _print_routes(summary)
    typer.echo(f"\nRoutes: {summary.counts()}  ->  {data_dir}/review_queue.json")
    if summary.unmapped:
        from .evolve import load_proposals

        decided = {p.label: p for p in load_proposals() if p.status != "approved"}
        open_ = {k: n for k, n in summary.unmapped.items() if k not in decided}
        kept_out = {k: n for k, n in summary.unmapped.items() if k in decided}
        if open_:
            typer.secho("\nFields the ontology has no property for (not in the graph yet):", bold=True)
            for label, n in open_.items():
                typer.echo(f"  '{label}' on {n} document(s)")
            typer.echo("Run `docgraph evolve propose` to draft ontology changes for them.")
        for label, n in kept_out.items():
            p = decided[label]
            why = f"rejected: {p.reason}" if p.status == "rejected" else "proposal pending review"
            typer.echo(f"  '{label}' on {n} document(s) not added ({why})")


@app.command()
def validate(data_dir: Path = typer.Option(Path("data"))):
    """Re-run SHACL over the stored graph (e.g. after editing shapes.ttl)."""
    summary = validate_store(GraphStore(data_dir / "graph.ttl"), data_dir)
    typer.echo(f"Conforms: {summary.conforms}")
    _print_routes(summary)


@app.command()
def query(
    name_or_file: str = typer.Argument(..., help="Name in queries/ (without .rq) or a path"),
    data_dir: Path = typer.Option(Path("data")),
):
    """Run a SPARQL query against the graph and print a table."""
    p = Path(name_or_file)
    if not p.exists():
        p = QUERY_DIR / f"{name_or_file}.rq"
    cols, rows = GraphStore(data_dir / "graph.ttl").query(p.read_text())
    widths = [max([len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(cols)]
    typer.echo("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    typer.echo("  ".join("-" * w for w in widths))
    for r in rows:
        typer.echo("  ".join(v.ljust(w) for v, w in zip(r, widths)))
    typer.echo(f"({len(rows)} rows)")


def _llm_or_exit(model: str):
    if model == "offline":
        typer.secho("Asking questions needs an LLM. Set DOCGRAPH_EXTRACTOR in .env or pass "
                    "--model openai/<model-id>.", fg=typer.colors.RED)
        raise typer.Exit(1)
    from .llm import InstructorLLM

    return InstructorLLM(model)


@app.command()
def ask(
    question: str = typer.Argument(..., help='e.g. "How much have we spent with Globex?"'),
    model: str = typer.Option(os.getenv("DOCGRAPH_EXTRACTOR", "offline"), help="provider/model"),
    data_dir: Path = typer.Option(Path("data")),
    show_sparql: bool = typer.Option(True, help="Print the generated SPARQL"),
):
    """Answer a question from the graph: LLM writes SPARQL, guardrails check it, results ground the answer."""
    from .nl2sparql import answer_question

    r = answer_question(question, GraphStore(data_dir / "graph.ttl"), _llm_or_exit(model))
    for i, errs in enumerate(r.rejected, start=1):
        typer.secho(f"Attempt {i} rejected:", fg=typer.colors.YELLOW)
        for e in errs:
            typer.secho(f"  - {e}", fg=typer.colors.YELLOW)
    if r.sparql and show_sparql:
        typer.secho("\nSPARQL:", bold=True)
        typer.echo(r.sparql)
    if r.columns:
        typer.secho(f"\nResults ({len(r.rows)} rows):", bold=True)
        typer.echo("  " + " | ".join(r.columns))
        for row in r.rows[:20]:
            typer.echo("  " + " | ".join(row))
    if r.error:
        typer.secho(f"\n{r.error}", fg=typer.colors.RED)
    if r.answer:
        typer.secho("\nAnswer:", bold=True)
        typer.echo(r.answer)


@app.command("eval-ask")
def eval_ask(
    model: str = typer.Option(os.getenv("DOCGRAPH_EXTRACTOR", "offline"), help="provider/model"),
    data_dir: Path = typer.Option(Path("data")),
    questions: Path = typer.Option(None, help="Question set (default evals/ask_questions.json)"),
    holdout: bool = typer.Option(False, "--holdout", help="Use the held-out set the prompt was never tuned on"),
):
    """Score question answering against the golden question set."""
    import json

    from .ask_eval import DEFAULT_SET, HOLDOUT_SET, evaluate

    qset = questions or (HOLDOUT_SET if holdout else DEFAULT_SET)
    report = evaluate(GraphStore(data_dir / "graph.ttl"), _llm_or_exit(model), qset)
    for r in report["results"]:
        mark = typer.style("PASS", fg=typer.colors.GREEN) if r["passed"] else typer.style("FAIL", fg=typer.colors.RED)
        retry = f" (after {r['guardrail_rejections']} rejection(s))" if r["guardrail_rejections"] else ""
        typer.echo(f"{mark} {r['id']} {r['question']}{retry}")
        if r["note"] and not r["passed"]:
            typer.echo(f"       {r['note'][:200]}")
    out = data_dir / f"ask_eval_{Path(qset).stem}_{model.replace('/', '_')}.json"
    if report["provider_errors"]:
        typer.secho(f"\n{report['provider_errors']} question(s) failed with an API error, not a wrong "
                    "answer. Fix the error and rerun before quoting this score.", fg=typer.colors.RED)
    out.write_text(json.dumps(report, indent=2))
    typer.secho(f"\n{report['passed']}/{report['questions']} correct ({report['accuracy']:.0%}) with {model} on {Path(qset).name}. "
                f"Valid on first try: {report['first_try_valid']}; recovered after guardrail rejection: "
                f"{report['recovered_after_rejection']}.", bold=True)
    typer.echo(f"Full report: {out}")


@app.command()
def visualize(
    data_dir: Path = typer.Option(Path("data")),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page in your browser"),
):
    """Write an interactive picture of the graph to data/graph.html and open it."""
    import webbrowser

    from .visualize import write_visualization

    out = write_visualization(GraphStore(data_dir / "graph.ttl"), data_dir / "graph.html")
    typer.echo(f"Wrote {out}")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())


evolve_app = typer.Typer(help="Propose, review and apply ontology changes.", no_args_is_help=True)
app.add_typer(evolve_app, name="evolve")


def _print_proposal(p, rep=None) -> None:
    from .evolve import XSD_SHORT, context_entry, ontology_addition, shapes_addition

    status_colour = {"pending": typer.colors.YELLOW, "approved": typer.colors.GREEN,
                     "rejected": typer.colors.RED}[p.status]
    typer.secho(f"{p.id}  [{p.status}]", bold=True, fg=status_colour)
    typer.echo(f"  Add dg:{p.property} to dg:{p.domain}: {XSD_SHORT.get(p.datatype, p.datatype)}, optional"
               f"{', at most one per document' if p.max_count == 1 else ''}")
    typer.echo(f"  Printed as: {', '.join(repr(x) for x in p.printed_labels)}")
    typer.echo(f"  Evidence ({len(p.evidence)}): " + ", ".join(
        f"{e['document'].rsplit('/', 1)[-1]}={e['value']}" for e in p.evidence))
    if p.reason:
        typer.echo(f"  Reason: {p.reason}")
    if rep is None:
        return
    typer.secho(f"\nChange (ontology {rep.version_from} -> {rep.version_to}):", bold=True)
    typer.secho("ontology/docgraph.ttl", fg=typer.colors.CYAN)
    typer.echo(ontology_addition(p, rep.version_to).strip("\n"))
    typer.secho("\nontology/shapes.ttl", fg=typer.colors.CYAN)
    typer.echo(shapes_addition(p, rep.version_to).strip("\n"))
    term, value = context_entry(p)
    typer.secho("\nontology/context.jsonld", fg=typer.colors.CYAN)
    typer.echo(f'  "{term}": {value if isinstance(value, str) else value}')
    typer.secho("\nCompatibility check (dry run, nothing written):", bold=True)
    for c in rep.checks:
        mark = typer.style("PASS", fg=typer.colors.GREEN) if c.passed else typer.style("FAIL", fg=typer.colors.RED)
        typer.echo(f"  {mark} {c.name}" + (f"  ({c.detail})" if c.detail else ""))
    typer.echo(f"  Backfill: {len(rep.backfill)} value(s) from documents already in the graph")
    for f in rep.backfill_findings:
        typer.secho(f"    {f['severity']} on {f['document']}: {f['message']}", fg=typer.colors.YELLOW)


@evolve_app.command("propose")
def evolve_propose(data_dir: Path = typer.Option(Path("data"))):
    """Draft ontology changes for fields the ontology doesn't cover yet."""
    from .evolve import propose

    new, skipped = propose(data_dir)
    for p in new:
        _print_proposal(p)
    for s in skipped:
        typer.echo(f"skipped {s}")
    if not new:
        typer.echo("No new proposals.")
    else:
        typer.echo(f"\n{len(new)} proposal(s) drafted in ontology/proposals/. "
                   "Review with `docgraph evolve show <id>`.")


@evolve_app.command("list")
def evolve_list():
    """List proposals and their status."""
    from .evolve import load_proposals

    ps = load_proposals()
    for p in ps:
        _print_proposal(p)
    if not ps:
        typer.echo("No proposals yet. Ingest documents, then run `docgraph evolve propose`.")


@evolve_app.command("show")
def evolve_show(pid: str, data_dir: Path = typer.Option(Path("data"))):
    """Show a proposal: the exact change and a dry-run compatibility check."""
    from .evolve import check, get_proposal

    p = get_proposal(pid)
    _print_proposal(p, check(p, GraphStore(data_dir / "graph.ttl")) if p.status == "pending" else None)


@evolve_app.command("approve")
def evolve_approve(
    pid: str,
    data_dir: Path = typer.Option(Path("data")),
    force: bool = typer.Option(False, help="Apply even if the compatibility check fails"),
):
    """Apply a proposal to ontology, shapes and context; bump the version; backfill; re-validate."""
    from .evolve import approve

    store = GraphStore(data_dir / "graph.ttl")
    try:
        res = approve(pid, store, data_dir, force=force)
    except (KeyError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1)
    typer.secho(f"Approved {pid}. Ontology is now version {res.version}.", fg=typer.colors.GREEN, bold=True)
    typer.echo(f"Backfilled {res.backfilled} value(s). Changelog: ontology/CHANGELOG.md")
    for f in res.backfill_findings:
        typer.secho(f"  {f['severity']} on {f['document']}: {f['message']}", fg=typer.colors.YELLOW)
    summary = validate_store(store, data_dir)
    typer.echo(f"Re-validated: {summary.counts()}")


@evolve_app.command("reject")
def evolve_reject(pid: str, reason: str = typer.Option(..., help="Why, for the record")):
    """Reject a proposal; it won't be proposed again."""
    from .evolve import reject

    try:
        reject(pid, reason)
    except (KeyError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1)
    typer.echo(f"Rejected {pid}.")


@app.command("queries")
def list_queries():
    """List the saved SPARQL queries."""
    for p in sorted(QUERY_DIR.glob("*.rq")):
        first = p.read_text().splitlines()[0].lstrip("# ")
        typer.echo(f"{p.stem:32} {first}")


if __name__ == "__main__":
    app()
