"""Graph views over an existing ExtractionResult.

No graph logic is re-implemented here:

* the context graph is rebuilt with the pipeline's own ``ContextGraphBuilder`` from the
  sections and fragments stored in ``ExtractionResult`` (the builder reads only those),
  then annotated with ``add_fragment_relationships``;
* requirement nodes and their fragment edges are read from each requirement's own
  ``source_fragments`` and ``cross_section_context`` fields;
* the dependency graph is one edge per ``RequirementDependency`` in ``result.dependencies``
  (the NetworkX graph in ``dependency_graph.py`` keeps one edge per pair and so under-counts).

Layout is deterministic, so the same result always draws the same picture.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

from src.context_graph import ContextGraphBuilder
from src.models import ExtractionResult, ParsedDocument

# Edge kinds added from requirement fields (not part of the pipeline's context graph).
REQ_SOURCE_EDGE = "SOURCE_OF_REQUIREMENT"
REQ_CROSS_EDGE = "CROSS_SECTION_LINK"

NODE_COLUMNS = {"section": 0, "table": 1, "fragment": 2, "requirement": 3, "actor": 4, "entity": 4}
NODE_COLORS = {
    "section": "#4c78a8", "table": "#72b7b2", "fragment": "#9d755d",
    "requirement": "#e45756", "actor": "#b279a2", "entity": "#bab0ac",
}
LAYER_EDGES = {
    "structure": {"SUBSECTION_OF", "BELONGS_TO_SECTION", "IN_TABLE"},
    "reading_order": {"PRECEDES"},
    "references": {"REFERS_TO"},
    "fragment_links": {"SUPPORTS", "QUALIFIES", "EXCEPTION_TO", "CONTINUES", "CONFLICTS_WITH", "INDEPENDENT_OF"},
    "reconstruction": {REQ_SOURCE_EDGE},
    "cross_section": {REQ_CROSS_EDGE},
    "actors_entities": {"SPECIFIES_ACTOR", "MENTIONS_ENTITY"},
}
DEFAULT_LAYERS = ("structure", "references", "fragment_links", "reconstruction")


def _sections_for(result: ExtractionResult, document_id: Optional[str]) -> list:
    if len(result.document_results) > 1 and document_id:
        prefix = f"{document_id}:"
        return [s for s in result.sections if s.section_id.startswith(prefix)]
    return list(result.sections)


def context_graph_from_result(result: ExtractionResult) -> nx.DiGraph:
    """The pipeline's context graph, rebuilt per document, plus requirement nodes."""
    builder = ContextGraphBuilder()
    graph = nx.DiGraph()
    by_doc: Dict[Optional[str], list] = {}
    for fragment in result.fragments:
        by_doc.setdefault(fragment.document_id, []).append(fragment)
    for document_id, fragments in by_doc.items():
        name = fragments[0].document_name or result.metadata.document_name
        parsed = ParsedDocument(
            document_id=document_id,
            document_name=name,
            file_type=result.metadata.file_type,
            sections=_sections_for(result, document_id),
        )
        doc_graph = builder.build(parsed, fragments)
        builder.add_fragment_relationships(
            doc_graph,
            [r for r in result.fragment_relationships
             if r.source_document_id in (None, document_id) or len(by_doc) == 1],
        )
        graph.update(doc_graph)

    for requirement in result.requirements:
        node = f"req:{requirement.requirement_id}"
        graph.add_node(
            node,
            node_type="requirement",
            label=requirement.requirement_id,
            text=requirement.requirement_text,
            modality=requirement.modality.value,
            review_required=requirement.review_required,
        )
        for ref in requirement.source_fragments:
            if graph.has_node(ref.fragment_id):
                graph.add_edge(ref.fragment_id, node, relation=REQ_SOURCE_EDGE, attribute=ref.attribute)
        for link in requirement.cross_section_context:
            if link.fragment_id and graph.has_node(link.fragment_id) and not graph.has_edge(link.fragment_id, node):
                graph.add_edge(
                    link.fragment_id, node, relation=REQ_CROSS_EDGE, role=link.role,
                    score=link.score, basis=link.basis,
                )
    return graph


def dependency_graph_from_result(result: ExtractionResult) -> nx.MultiDiGraph:
    """Requirements as nodes, one edge per extracted dependency (parallel edges kept)."""
    graph = nx.MultiDiGraph()
    for requirement in result.requirements:
        graph.add_node(
            requirement.requirement_id,
            node_type="requirement",
            label=requirement.requirement_id,
            text=requirement.requirement_text,
            modality=requirement.modality.value,
            review_required=requirement.review_required,
        )
    for dep in result.dependencies:
        for node in (dep.source_requirement_id, dep.target_requirement_id):
            if not graph.has_node(node):
                graph.add_node(node, node_type="requirement", label=node, text="(not in requirement list)")
        graph.add_edge(
            dep.source_requirement_id,
            dep.target_requirement_id,
            relation=dep.relationship_type.value,
            confidence=dep.confidence,
            review_only=dep.review_only,
            review_required=dep.review_required,
            explanation=dep.explanation,
            evidence=dep.evidence,
        )
    return graph


def filter_layers(graph: nx.DiGraph, layers: Iterable[str]) -> nx.DiGraph:
    """Keep only edges of the chosen layers, and the nodes they or the structure need."""
    allowed: Set[str] = set()
    for layer in layers:
        allowed |= LAYER_EDGES.get(layer, set())
    keep_types = {"section", "table", "fragment", "requirement"}
    if "actors_entities" in layers:
        keep_types |= {"actor", "entity"}
    sub = nx.DiGraph()
    for node, data in graph.nodes(data=True):
        if data.get("node_type") in keep_types:
            sub.add_node(node, **data)
    for u, v, data in graph.edges(data=True):
        if data.get("relation") in allowed and sub.has_node(u) and sub.has_node(v):
            sub.add_edge(u, v, **data)
    return sub


def neighbourhood(graph, center: str, hops: int = 2):
    """Nodes within `hops` of `center`, ignoring direction."""
    if center not in graph:
        return graph.subgraph([]).copy()
    undirected = graph.to_undirected(as_view=True)
    nodes = nx.single_source_shortest_path_length(undirected, center, cutoff=hops).keys()
    return graph.subgraph(nodes).copy()


def layered_layout(graph) -> Dict[str, Tuple[float, float]]:
    """Columns by node type (sections -> tables -> fragments -> requirements -> actors),
    rows in document order, so reconstruction reads left to right."""
    columns: Dict[int, List[str]] = {}
    for node, data in graph.nodes(data=True):
        columns.setdefault(NODE_COLUMNS.get(data.get("node_type"), 5), []).append(node)

    def order(node: str):
        data = graph.nodes[node]
        return (str(data.get("number") or ""), data.get("page") or 0, str(node))

    pos: Dict[str, Tuple[float, float]] = {}
    for col, nodes in columns.items():
        nodes = sorted(nodes, key=order)
        n = len(nodes)
        for i, node in enumerate(nodes):
            pos[node] = (float(col), 1.0 - (i + 0.5) / max(n, 1))
    return pos


def circular_layout(graph) -> Dict[str, Tuple[float, float]]:
    nodes = sorted(graph.nodes, key=lambda n: (len(str(n)), str(n)))
    n = max(len(nodes), 1)
    return {node: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i, node in enumerate(nodes)}


def to_frames(graph, pos, selected: Optional[str] = None):
    """Node and edge tables for drawing; every value comes from the graph's own attributes."""
    import pandas as pd

    nodes = []
    for node, data in graph.nodes(data=True):
        x, y = pos[node]
        text = data.get("text") or data.get("title") or data.get("label") or str(node)
        nodes.append({
            "node_id": str(node),
            "label": str(data.get("label") or data.get("number") or node),
            "node_type": data.get("node_type", "unknown"),
            "text": str(text)[:220],
            "x": x, "y": y,
            "selected": str(node) == selected,
        })
    edges = []
    multi = graph.is_multigraph()
    iterator = graph.edges(keys=True, data=True) if multi else ((u, v, None, d) for u, v, d in graph.edges(data=True))
    for u, v, _, data in iterator:
        (x, y), (x2, y2) = pos[u], pos[v]
        edges.append({
            "source": str(u), "target": str(v), "relation": data.get("relation", ""),
            # Uncertain = review-only dependency, flagged for review, or a proposed (scored)
            # Stage H cross-section link. Drawn dashed.
            "uncertain": bool(
                data.get("review_only") or data.get("review_required")
                or data.get("relation") == REQ_CROSS_EDGE
            ),
            "review_only": bool(data.get("review_only", False)),
            "confidence": data.get("confidence"),
            "detail": str(data.get("explanation") or data.get("basis") or data.get("attribute") or data.get("role") or "")[:200],
            "x": x, "y": y, "x2": x2, "y2": y2,
            # arrowhead sits 85% of the way along the edge, pointing at the target
            "ax": x + 0.85 * (x2 - x), "ay": y + 0.85 * (y2 - y),
            "angle": (90 - math.degrees(math.atan2(y2 - y, x2 - x))) % 360,
        })
    # Keep the columns when a view is empty; the chart encodings reference them by name.
    node_cols = ["node_id", "label", "node_type", "text", "x", "y", "selected"]
    edge_cols = ["source", "target", "relation", "uncertain", "review_only", "confidence", "detail",
                 "x", "y", "x2", "y2", "ax", "ay", "angle"]
    return pd.DataFrame(nodes, columns=node_cols), pd.DataFrame(edges, columns=edge_cols)


def network_chart(nodes, edges, height: int = 620, arrows: bool = True):
    """Altair node-link chart: zoom and pan with the mouse, click a node to select it."""
    import altair as alt

    zoom = alt.selection_interval(bind="scales", name="zoom")
    pick = alt.selection_point(fields=["node_id"], name="node", on="click", empty=False)
    axis_off = alt.Axis(labels=False, ticks=False, grid=False, title=None, domain=False)
    x = alt.X("x:Q", axis=axis_off)
    y = alt.Y("y:Q", axis=axis_off)
    layers = []
    if len(edges):
        edge_base = alt.Chart(edges)
        layers.append(edge_base.mark_rule(opacity=0.55).encode(
            x=x, y=y, x2="x2:Q", y2="y2:Q",
            color=alt.Color("relation:N", title="Edge type"),
            strokeDash=alt.condition("datum.uncertain", alt.value([4, 3]), alt.value([1, 0])),
            tooltip=["source", "relation", "target", "confidence", "uncertain", "review_only", "detail"],
        ))
        if arrows:
            layers.append(edge_base.mark_point(shape="triangle", filled=True, size=40, opacity=0.8).encode(
                x=alt.X("ax:Q", axis=axis_off), y=alt.Y("ay:Q", axis=axis_off),
                angle=alt.Angle("angle:Q", scale=None),
                color=alt.Color("relation:N", legend=None),
            ))
    node_layer = alt.Chart(nodes).mark_circle(stroke="black").encode(
        x=x, y=y,
        size=alt.condition("datum.selected", alt.value(420), alt.value(140)),
        strokeWidth=alt.condition(pick, alt.value(3), alt.value(0.3)),
        fill=alt.Fill("node_type:N", title="Node type",
                       scale=alt.Scale(domain=list(NODE_COLORS), range=list(NODE_COLORS.values()))),
        tooltip=["label", "node_type", "text"],
    ).add_params(pick, zoom)
    text_layer = alt.Chart(nodes).mark_text(dx=8, align="left", fontSize=9, color="#8a8f98").encode(x=x, y=y, text="label:N")
    return alt.layer(*layers, node_layer, text_layer).properties(height=height).resolve_scale(color="independent")
