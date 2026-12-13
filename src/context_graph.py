from __future__ import annotations

from typing import Any, Dict, List
import networkx as nx
from .models import FragmentRelationship, ParsedDocument, RequirementFragment


class ContextGraphBuilder:
    """Stage C: Builds a NetworkX directed graph representing document structure, tables, and fragments."""

    def build(self, parsed_doc: ParsedDocument, fragments: List[RequirementFragment]) -> nx.DiGraph:
        g = nx.DiGraph()

        # Add section nodes
        for sec in parsed_doc.sections:
            g.add_node(
                sec.section_id,
                node_type="section",
                title=sec.title,
                number=sec.number,
                level=sec.level,
                page_start=sec.page_start,
            )
            if sec.parent_id:
                g.add_edge(sec.section_id, sec.parent_id, relation="SUBSECTION_OF")

        # Map section numbers to section_ids for REFERS_TO edges
        sec_num_map: Dict[str, str] = {}
        for sec in parsed_doc.sections:
            if sec.number:
                sec_num_map[sec.number.lower()] = sec.section_id

        prev_frag_id: str | None = None
        for frag in fragments:
            accepted_concepts = [
                m.taxonomy_concept_id
                for m in frag.terminology_mappings
                if m.mapping_status.value == "accepted"
            ]
            g.add_node(
                frag.fragment_id,
                node_type="fragment",
                document_id=frag.document_id,
                document_name=frag.document_name,
                text=frag.text,
                page=frag.page,
                section_id=frag.section_id,
                section_number=frag.section_number,
                table_id=frag.table_id,
                row_index=frag.row_index,
                is_anchor=frag.is_anchor,
                is_exception=frag.is_exception,
                primary_attribute=frag.primary_attribute.value,
                normalized_concepts=accepted_concepts,
            )

            if frag.section_id and g.has_node(frag.section_id):
                g.add_edge(frag.fragment_id, frag.section_id, relation="BELONGS_TO_SECTION")

            if frag.table_id:
                tbl_node = f"table:{frag.document_id or 'doc'}:{frag.table_id}"
                if not g.has_node(tbl_node):
                    g.add_node(
                        tbl_node,
                        node_type="table",
                        table_id=frag.table_id,
                        document_id=frag.document_id,
                        headers=frag.column_headers,
                    )
                g.add_edge(
                    frag.fragment_id,
                    tbl_node,
                    relation="IN_TABLE",
                    row_index=frag.row_index,
                )

            if prev_frag_id:
                g.add_edge(prev_frag_id, frag.fragment_id, relation="PRECEDES")
            prev_frag_id = frag.fragment_id

            # Explicit references
            for ref in frag.references:
                for num, target_sec_id in sec_num_map.items():
                    if num in ref.lower():
                        g.add_edge(frag.fragment_id, target_sec_id, relation="REFERS_TO", ref_text=ref)

            # Entities & actors
            for ent in frag.entities:
                ent_node = f"ent:{ent.lower()}"
                if not g.has_node(ent_node):
                    g.add_node(ent_node, node_type="entity", label=ent)
                g.add_edge(frag.fragment_id, ent_node, relation="MENTIONS_ENTITY")

            if "actor" in frag.attributes:
                actor_node = f"actor:{frag.attributes['actor'].lower()}"
                if not g.has_node(actor_node):
                    g.add_node(actor_node, node_type="actor", label=frag.attributes["actor"])
                g.add_edge(frag.fragment_id, actor_node, relation="SPECIFIES_ACTOR")

        return g

    @staticmethod
    def add_fragment_relationships(
        g: nx.DiGraph,
        relationships: List[FragmentRelationship],
    ) -> nx.DiGraph:
        """Annotate context graph with classified fragment-level relationships."""
        for rel in relationships:
            if not rel.resolved and rel.relationship_type.value != "CONFLICTS_WITH":
                continue
            if g.has_node(rel.source_fragment_id) and g.has_node(rel.target_fragment_id):
                g.add_edge(
                    rel.source_fragment_id,
                    rel.target_fragment_id,
                    relation=rel.relationship_type.value,
                    confidence=rel.confidence,
                    review_required=rel.review_required,
                )
        return g

    @staticmethod
    def get_stats(g: nx.DiGraph) -> Dict[str, Any]:
        node_types: Dict[str, int] = {}
        for _, data in g.nodes(data=True):
            nt = data.get("node_type", "unknown")
            node_types[nt] = node_types.get(nt, 0) + 1
        edge_types: Dict[str, int] = {}
        for _, _, data in g.edges(data=True):
            rt = data.get("relation", "unknown")
            edge_types[rt] = edge_types.get(rt, 0) + 1
        return {
            "total_nodes": g.number_of_nodes(),
            "total_edges": g.number_of_edges(),
            "node_types": node_types,
            "edge_types": edge_types,
        }
