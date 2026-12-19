"""Render the knowledge graph as an interactive HTML page.

One self-contained file (data/graph.html): nodes are coloured by ontology class,
documents get a red or amber ring when SHACL sent them to review, and clicking a
node shows every fact the graph holds about it plus its validation findings.
The page loads vis-network from a CDN, so it needs an internet connection.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from rdflib import Literal, URIRef
from rdflib.namespace import RDF

from .store import DG, GraphStore, _short
from .validate import route_documents, run_shacl

CLASS_STYLE = {
    "Invoice": {"color": "#D3D1C7", "border": "#5F5E5A", "shape": "box"},
    "Contract": {"color": "#9FE1CB", "border": "#0F6E56", "shape": "box"},
    "Organization": {"color": "#CECBF6", "border": "#534AB7", "shape": "ellipse"},
    "LineItem": {"color": "#F1EFE8", "border": "#B4B2A9", "shape": "dot"},
}
ROUTE_BORDER = {"detailed_review": "#E24B4A", "fast_review": "#EF9F27"}
LABEL_PROPS = (DG.invoiceNumber, DG.contractNumber, DG.legalName, DG.description)
EDGE_PROPS = {
    DG.issuedBy: "issued by",
    DG.billedTo: "billed to",
    DG.governedBy: "billed under",
    DG.hasParty: "party",
    DG.hasLineItem: "line",
}


def _local(term) -> str:
    return str(term).rsplit("#", 1)[-1]


def build_graph_data(store: GraphStore) -> dict:
    """Nodes and edges for the page, plus findings and routes from a fresh SHACL run."""
    g = store.graph
    _, _, findings = run_shacl(store)
    routes = {r.document: r for r in route_documents(store, findings)}

    nodes, edges = [], []
    for cls, style in CLASS_STYLE.items():
        for s in sorted(g.subjects(RDF.type, DG[cls])):
            if not isinstance(s, URIRef):
                continue
            nid = _short(s)
            label = next((str(g.value(s, p)) for p in LABEL_PROPS if g.value(s, p)), nid)
            facts = defaultdict(list)
            for p, o in g.predicate_objects(s):
                if p == RDF.type or p in EDGE_PROPS:
                    continue
                facts[_local(p)].append(str(o) if isinstance(o, Literal) else _short(o))
            route = routes.get(nid)
            border = ROUTE_BORDER.get(route.route, style["border"]) if route else style["border"]
            nodes.append({
                "id": nid,
                "label": label if len(label) <= 28 else label[:26] + "…",
                "group": cls,
                "shape": style["shape"],
                "size": 8 if cls == "LineItem" else None,
                "color": {"background": style["color"], "border": border,
                          "highlight": {"background": style["color"], "border": border}},
                "borderWidth": 3 if route and route.route != "auto_approve" else 1,
                "facts": {k: sorted(v) for k, v in sorted(facts.items())},
                "route": route.route if route else None,
                "findings": [{"severity": f.severity, "message": f.message} for f in route.findings]
                if route else [],
            })
    # Show names, not IDs, inside finding messages ("org/umbrella" -> "Umbrella Inc").
    labels = sorted(((n["id"], n["label"]) for n in nodes), key=lambda x: -len(x[0]))
    for n in nodes:
        for f in n["findings"]:
            for nid, label in labels:
                f["message"] = f["message"].replace(nid, label)

    ids = {n["id"] for n in nodes}
    for prop, label in EDGE_PROPS.items():
        for s, o in g.subject_objects(prop):
            a, b = _short(s), _short(o)
            if a in ids and b in ids:
                edges.append({"from": a, "to": b, "label": label, "lineItem": prop == DG.hasLineItem})

    counts = defaultdict(int)
    for n in nodes:
        counts[n["group"]] += 1
    return {"nodes": nodes, "edges": edges, "counts": dict(counts), "triples": len(g)}


def render_html(data: dict) -> str:
    payload = json.dumps(data).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", payload)


def write_visualization(store: GraphStore, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(build_graph_data(store)), encoding="utf-8")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DocGraph: knowledge graph</title>
<script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  :root { --bg:#fff; --fg:#1f1e1d; --muted:#6b6a66; --line:#e4e2dc; --panel:#faf9f5; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#1f1e1d; --fg:#ecebe6; --muted:#a3a29d; --line:#3a3936; --panel:#2a2927; }
  }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
         background:var(--bg); color:var(--fg); display:flex; height:100vh; }
  #graph { flex:1; min-width:0; }
  aside { width:340px; border-left:1px solid var(--line); background:var(--panel);
          padding:16px 18px; overflow-y:auto; }
  h1 { font-size:16px; font-weight:600; margin:0 0 2px; }
  h2 { font-size:15px; font-weight:600; margin:18px 0 6px; word-break:break-word; }
  .muted { color:var(--muted); font-size:12px; }
  .controls { margin:14px 0; display:flex; flex-direction:column; gap:8px; }
  input[type=search] { width:100%; padding:6px 8px; border:1px solid var(--line); border-radius:6px;
                       background:var(--bg); color:var(--fg); font:inherit; }
  .legend { display:grid; grid-template-columns:auto 1fr; gap:4px 8px; font-size:12px; align-items:center; }
  .sw { width:14px; height:14px; border-radius:3px; border:1px solid; }
  .ring { width:14px; height:14px; border-radius:3px; background:transparent; border:3px solid; }
  table { width:100%; border-collapse:collapse; font-size:12px; margin-top:6px; }
  td { padding:4px 0; border-top:1px solid var(--line); vertical-align:top; }
  td:first-child { color:var(--muted); padding-right:10px; white-space:nowrap; }
  .finding { margin:6px 0; padding:6px 8px; border-radius:6px; font-size:12px; }
  .Violation { background:#FCEBEB; color:#791F1F; }
  .Warning { background:#FAEEDA; color:#633806; }
  .pill { display:inline-block; padding:1px 8px; border-radius:10px; font-size:11px; }
  .auto_approve { background:#EAF3DE; color:#27500A; }
  .fast_review { background:#FAEEDA; color:#633806; }
  .detailed_review { background:#FCEBEB; color:#791F1F; }
</style>
</head>
<body>
<div id="graph"></div>
<aside>
  <h1>DocGraph knowledge graph</h1>
  <div class="muted" id="summary"></div>
  <div class="controls">
    <input type="search" id="search" placeholder="Find a node (e.g. Globex, INV-1001)">
    <label class="muted"><input type="checkbox" id="lines"> Show line items</label>
  </div>
  <div class="legend">
    <div class="sw" style="background:#D3D1C7;border-color:#5F5E5A"></div><div>Invoice</div>
    <div class="sw" style="background:#9FE1CB;border-color:#0F6E56"></div><div>Contract</div>
    <div class="sw" style="background:#CECBF6;border-color:#534AB7;border-radius:50%"></div><div>Organization</div>
    <div class="ring" style="border-color:#E24B4A"></div><div>Detailed review (SHACL violation)</div>
    <div class="ring" style="border-color:#EF9F27"></div><div>Fast review (warning)</div>
  </div>
  <div id="details"><p class="muted" style="margin-top:18px">Click a node to see every fact the graph holds about it.</p></div>
</aside>
<script>
const DATA = __DATA__;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
document.getElementById("summary").textContent =
  `${DATA.triples} triples · ${DATA.counts.Invoice||0} invoices · ${DATA.counts.Contract||0} contracts · ` +
  `${DATA.counts.Organization||0} organizations`;

if (typeof vis === "undefined") {
  document.getElementById("graph").innerHTML =
    '<p style="padding:24px">Could not load the graph library. This page needs an internet connection.</p>';
} else {
  const nodes = new vis.DataSet(DATA.nodes.map(n => ({...n, hidden: n.group === "LineItem"})));
  const edges = new vis.DataSet(DATA.edges.map((e, i) => ({id: i, ...e, hidden: e.lineItem})));
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const network = new vis.Network(document.getElementById("graph"), {nodes, edges}, {
    nodes: { font: { size: 14, color: "#1f1e1d" }, margin: 10 },
    edges: { arrows: { to: { enabled: true, scaleFactor: 0.5 } }, color: { color: dark ? "#6b6a66" : "#b4b2a9" },
             font: { size: 11, color: dark ? "#a3a29d" : "#6b6a66", strokeWidth: 0, align: "middle" },
             smooth: { type: "dynamic" } },
    physics: { solver: "forceAtlas2Based", forceAtlas2Based: { gravitationalConstant: -60, springLength: 120 },
               stabilization: { iterations: 300 } },
    interaction: { hover: true },
  });

  const details = document.getElementById("details");
  function show(id) {
    const n = DATA.nodes.find(x => x.id === id);
    if (!n) return;
    const facts = Object.entries(n.facts).map(([k, v]) =>
      `<tr><td>${esc(k)}</td><td>${v.map(esc).join("<br>")}</td></tr>`).join("");
    const links = DATA.edges.filter(e => e.from === id || e.to === id).map(e => {
      const other = e.from === id ? e.to : e.from;
      const on = DATA.nodes.find(x => x.id === other);
      return `<tr><td>${esc(e.from === id ? e.label : "← " + e.label)}</td><td>${esc(on ? on.label : other)}</td></tr>`;
    }).join("");
    const route = n.route ? `<span class="pill ${n.route}">${n.route.replace("_", " ")}</span>` : "";
    const findings = n.findings.map(f => `<div class="finding ${f.severity}"><b>${f.severity}:</b> ${esc(f.message)}</div>`).join("");
    details.innerHTML = `<h2>${esc(n.label)}</h2><div class="muted">${n.group} · ${esc(n.id)}</div>
      ${route ? `<p>${route}</p>` : ""}${findings}
      <table>${facts}</table>${links ? `<h2 style="font-size:13px">Connections</h2><table>${links}</table>` : ""}`;
  }
  network.on("click", p => { if (p.nodes.length) show(p.nodes[0]); });

  document.getElementById("lines").addEventListener("change", ev => {
    nodes.update(DATA.nodes.filter(n => n.group === "LineItem").map(n => ({id: n.id, hidden: !ev.target.checked})));
    edges.update(edges.get().filter(e => e.lineItem).map(e => ({id: e.id, hidden: !ev.target.checked})));
  });
  document.getElementById("search").addEventListener("input", ev => {
    const q = ev.target.value.trim().toLowerCase();
    if (!q) return network.unselectAll();
    const hits = DATA.nodes.filter(n => !(n.group === "LineItem" && !document.getElementById("lines").checked) &&
      (n.label.toLowerCase().includes(q) || Object.values(n.facts).flat().some(v => String(v).toLowerCase().includes(q))));
    network.selectNodes(hits.map(n => n.id));
    if (hits.length === 1) { network.focus(hits[0].id, { scale: 1.2, animation: true }); show(hits[0].id); }
  });
}
</script>
</body>
</html>
"""
