from __future__ import annotations

import argparse
import asyncio
import itertools
from dataclasses import dataclass
from typing import Callable

from neo4j import AsyncGraphDatabase

from graphrag_benchmark.infrastructure.config import Settings


@dataclass(frozen=True)
class EdgeType:
    src_label: str
    rel_type: str
    dst_label: str
    frequency: int


@dataclass(frozen=True)
class PatternResult:
    name: str
    query: str
    explanation: str


def _label(label: str) -> str:
    return f"`{label}`"


def _rel(rel_type: str) -> str:
    return f"`{rel_type}`"


def _pairwise_unique_where(vars_: list[str]) -> str:
    checks: list[str] = []
    for left, right in itertools.combinations(vars_, 2):
        checks.append(f"id({left}) <> id({right})")
    return " AND ".join(checks)


def _build_indexes(
    edges: list[EdgeType],
) -> tuple[
    dict[str, list[EdgeType]],
    dict[str, list[EdgeType]],
    dict[tuple[str, str], list[EdgeType]],
    dict[tuple[str, str], list[EdgeType]],
]:
    out_by_src: dict[str, list[EdgeType]] = {}
    in_by_dst: dict[str, list[EdgeType]] = {}
    by_src_dst: dict[tuple[str, str], list[EdgeType]] = {}
    undirected_by_pair: dict[tuple[str, str], list[EdgeType]] = {}

    for edge in edges:
        out_by_src.setdefault(edge.src_label, []).append(edge)
        in_by_dst.setdefault(edge.dst_label, []).append(edge)
        by_src_dst.setdefault((edge.src_label, edge.dst_label), []).append(edge)

        pair = tuple(sorted((edge.src_label, edge.dst_label)))
        undirected_by_pair.setdefault(pair, []).append(edge)

    for edge_list in out_by_src.values():
        edge_list.sort(key=lambda item: item.frequency, reverse=True)
    for edge_list in in_by_dst.values():
        edge_list.sort(key=lambda item: item.frequency, reverse=True)
    for edge_list in by_src_dst.values():
        edge_list.sort(key=lambda item: item.frequency, reverse=True)
    for edge_list in undirected_by_pair.values():
        edge_list.sort(key=lambda item: item.frequency, reverse=True)

    return out_by_src, in_by_dst, by_src_dst, undirected_by_pair


def _best_edge(
    by_src_dst: dict[tuple[str, str], list[EdgeType]],
    src_label: str,
    dst_label: str,
) -> EdgeType | None:
    items = by_src_dst.get((src_label, dst_label), [])
    if not items:
        return None
    return items[0]


def _best_undirected_edge(
    undirected_by_pair: dict[tuple[str, str], list[EdgeType]],
    left_label: str,
    right_label: str,
) -> EdgeType | None:
    key = tuple(sorted((left_label, right_label)))
    items = undirected_by_pair.get(key, [])
    if not items:
        return None
    return items[0]


def _pick_chain(
    out_by_src: dict[str, list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType]] | None = None
    for edge1_list in out_by_src.values():
        for edge1 in edge1_list[:6]:
            for edge2 in out_by_src.get(edge1.dst_label, [])[:6]:
                for edge3 in out_by_src.get(edge2.dst_label, [])[:6]:
                    score = edge1.frequency + edge2.frequency + edge3.frequency
                    candidate = (edge1, edge2, edge3)
                    if best is None or score > best[0]:
                        best = (score, candidate)
    return None if best is None else best[1]


def _pick_star_out(
    out_by_src: dict[str, list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType]] | None = None
    for src_label, outgoing in out_by_src.items():
        usable = [edge for edge in outgoing if edge.src_label == src_label][:8]
        for edge1, edge2, edge3 in itertools.combinations(usable, 3):
            dsts = {edge1.dst_label, edge2.dst_label, edge3.dst_label}
            if len(dsts) < 2:
                continue
            score = edge1.frequency + edge2.frequency + edge3.frequency
            candidate = (edge1, edge2, edge3)
            if best is None or score > best[0]:
                best = (score, candidate)
    return None if best is None else best[1]


def _pick_star_in(
    in_by_dst: dict[str, list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType]] | None = None
    for dst_label, incoming in in_by_dst.items():
        usable = [edge for edge in incoming if edge.dst_label == dst_label][:8]
        for edge1, edge2, edge3 in itertools.combinations(usable, 3):
            srcs = {edge1.src_label, edge2.src_label, edge3.src_label}
            if len(srcs) < 2:
                continue
            score = edge1.frequency + edge2.frequency + edge3.frequency
            candidate = (edge1, edge2, edge3)
            if best is None or score > best[0]:
                best = (score, candidate)
    return None if best is None else best[1]


def _pick_rhom(
    out_by_src: dict[str, list[EdgeType]],
    by_src_dst: dict[tuple[str, str], list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType, EdgeType]] | None = None
    for src_label, outgoing in out_by_src.items():
        first_hop = [edge for edge in outgoing if edge.src_label == src_label][:8]
        for edge_ab, edge_ac in itertools.combinations(first_hop, 2):
            if edge_ab.dst_label == edge_ac.dst_label:
                continue
            b_label = edge_ab.dst_label
            c_label = edge_ac.dst_label
            all_d_labels = set(
                [label for (source, label) in by_src_dst.keys() if source == b_label]
            ) & set([label for (source, label) in by_src_dst.keys() if source == c_label])
            for d_label in all_d_labels:
                edge_bd = _best_edge(by_src_dst, b_label, d_label)
                edge_cd = _best_edge(by_src_dst, c_label, d_label)
                if edge_bd is None or edge_cd is None:
                    continue
                score = (
                    edge_ab.frequency
                    + edge_ac.frequency
                    + edge_bd.frequency
                    + edge_cd.frequency
                )
                candidate = (edge_ab, edge_ac, edge_bd, edge_cd)
                if best is None or score > best[0]:
                    best = (score, candidate)
    return None if best is None else best[1]


def _pick_hourglass(
    labels: list[str],
    by_src_dst: dict[tuple[str, str], list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType, EdgeType]] | None = None
    candidates = labels[:10] if len(labels) > 10 else labels
    for a_label, b_label, c_label, d_label in itertools.permutations(candidates, 4):
        edge_ac = _best_edge(by_src_dst, a_label, c_label)
        edge_ad = _best_edge(by_src_dst, a_label, d_label)
        edge_bc = _best_edge(by_src_dst, b_label, c_label)
        edge_bd = _best_edge(by_src_dst, b_label, d_label)
        if not all([edge_ac, edge_ad, edge_bc, edge_bd]):
            continue
        score = (
            edge_ac.frequency
            + edge_ad.frequency
            + edge_bc.frequency
            + edge_bd.frequency
        )
        candidate = (edge_ac, edge_ad, edge_bc, edge_bd)
        if best is None or score > best[0]:
            best = (score, candidate)
    return None if best is None else best[1]


def _pick_tree_out(
    out_by_src: dict[str, list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType]] | None = None
    for edge_ab_list in out_by_src.values():
        for edge_ab in edge_ab_list[:6]:
            branch = out_by_src.get(edge_ab.dst_label, [])[:8]
            for edge_bc, edge_bd in itertools.combinations(branch, 2):
                if edge_bc.dst_label == edge_bd.dst_label:
                    continue
                score = edge_ab.frequency + edge_bc.frequency + edge_bd.frequency
                candidate = (edge_ab, edge_bc, edge_bd)
                if best is None or score > best[0]:
                    best = (score, candidate)
    return None if best is None else best[1]


def _pick_tree_in(
    in_by_dst: dict[str, list[EdgeType]],
    out_by_src: dict[str, list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType]] | None = None
    for b_label, incoming in in_by_dst.items():
        incoming_top = incoming[:8]
        outgoing_top = out_by_src.get(b_label, [])[:6]
        for edge_cb, edge_db in itertools.combinations(incoming_top, 2):
            if edge_cb.src_label == edge_db.src_label:
                continue
            for edge_ba in outgoing_top:
                score = edge_cb.frequency + edge_db.frequency + edge_ba.frequency
                candidate = (edge_cb, edge_db, edge_ba)
                if best is None or score > best[0]:
                    best = (score, candidate)
    return None if best is None else best[1]


def _pick_cycle(
    out_by_src: dict[str, list[EdgeType]],
) -> tuple[EdgeType, EdgeType, EdgeType, EdgeType] | None:
    best: tuple[int, tuple[EdgeType, EdgeType, EdgeType, EdgeType]] | None = None
    for edge_ab_list in out_by_src.values():
        for edge_ab in edge_ab_list[:6]:
            for edge_bc in out_by_src.get(edge_ab.dst_label, [])[:6]:
                for edge_cd in out_by_src.get(edge_bc.dst_label, [])[:6]:
                    for edge_da in out_by_src.get(edge_cd.dst_label, [])[:6]:
                        if edge_da.dst_label != edge_ab.src_label:
                            continue
                        score = (
                            edge_ab.frequency
                            + edge_bc.frequency
                            + edge_cd.frequency
                            + edge_da.frequency
                        )
                        candidate = (edge_ab, edge_bc, edge_cd, edge_da)
                        if best is None or score > best[0]:
                            best = (score, candidate)
    return None if best is None else best[1]


def _pick_clique(
    labels: list[str],
    undirected_by_pair: dict[tuple[str, str], list[EdgeType]],
) -> tuple[str, str, str, str, list[EdgeType]] | None:
    label_pool = labels[:12] if len(labels) > 12 else labels
    best: tuple[int, tuple[str, str, str, str, list[EdgeType]]] | None = None
    for a_label, b_label, c_label, d_label in itertools.combinations(label_pool, 4):
        pair_labels = [
            (a_label, b_label),
            (a_label, c_label),
            (a_label, d_label),
            (b_label, c_label),
            (b_label, d_label),
            (c_label, d_label),
        ]
        pair_edges: list[EdgeType] = []
        for left, right in pair_labels:
            edge = _best_undirected_edge(undirected_by_pair, left, right)
            if edge is None:
                pair_edges = []
                break
            pair_edges.append(edge)
        if len(pair_edges) != 6:
            continue
        score = sum(edge.frequency for edge in pair_edges)
        candidate = (a_label, b_label, c_label, d_label, pair_edges)
        if best is None or score > best[0]:
            best = (score, candidate)
    return None if best is None else best[1]


def _fallback_edge(edges: list[EdgeType]) -> EdgeType:
    if not edges:
        raise ValueError("Ontology has no relationships; cannot build pattern queries.")
    return edges[0]


def _build_patterns(labels: list[str], edges: list[EdgeType]) -> list[PatternResult]:
    out_by_src, in_by_dst, by_src_dst, undirected_by_pair = _build_indexes(edges)
    top_edge = _fallback_edge(edges)
    unique_where = _pairwise_unique_where(["a", "b", "c", "d"])

    chain_pick = _pick_chain(out_by_src)
    if chain_pick is None:
        chain_pick = (top_edge, top_edge, top_edge)
    e1, e2, e3 = chain_pick
    chain_query = (
        f"MATCH (a:{_label(e1.src_label)})-[:{_rel(e1.rel_type)}]->(b:{_label(e1.dst_label)}), "
        f"(b)-[:{_rel(e2.rel_type)}]->(c:{_label(e2.dst_label)}), "
        f"(c)-[:{_rel(e3.rel_type)}]->(d:{_label(e3.dst_label)}) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    st_out_pick = _pick_star_out(out_by_src)
    if st_out_pick is None:
        st_out_pick = (top_edge, top_edge, top_edge)
    s1, s2, s3 = st_out_pick
    st_out_query = (
        f"MATCH (a:{_label(s1.src_label)})-[:{_rel(s1.rel_type)}]->(b:{_label(s1.dst_label)}), "
        f"(a)-[:{_rel(s2.rel_type)}]->(c:{_label(s2.dst_label)}), "
        f"(a)-[:{_rel(s3.rel_type)}]->(d:{_label(s3.dst_label)}) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    st_in_pick = _pick_star_in(in_by_dst)
    if st_in_pick is None:
        st_in_pick = (top_edge, top_edge, top_edge)
    i1, i2, i3 = st_in_pick
    st_in_query = (
        f"MATCH (b:{_label(i1.src_label)})-[:{_rel(i1.rel_type)}]->(a:{_label(i1.dst_label)}), "
        f"(c:{_label(i2.src_label)})-[:{_rel(i2.rel_type)}]->(a), "
        f"(d:{_label(i3.src_label)})-[:{_rel(i3.rel_type)}]->(a) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    rhom_pick = _pick_rhom(out_by_src, by_src_dst)
    if rhom_pick is None:
        rhom_pick = (top_edge, top_edge, top_edge, top_edge)
    r_ab, r_ac, r_bd, r_cd = rhom_pick
    rhom_query = (
        f"MATCH (a:{_label(r_ab.src_label)})-[:{_rel(r_ab.rel_type)}]->(b:{_label(r_ab.dst_label)}), "
        f"(a)-[:{_rel(r_ac.rel_type)}]->(c:{_label(r_ac.dst_label)}), "
        f"(b)-[:{_rel(r_bd.rel_type)}]->(d:{_label(r_bd.dst_label)}), "
        f"(c)-[:{_rel(r_cd.rel_type)}]->(d) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    hour_pick = _pick_hourglass(labels, by_src_dst)
    if hour_pick is None:
        hour_pick = (top_edge, top_edge, top_edge, top_edge)
    h_ac, h_ad, h_bc, h_bd = hour_pick
    hour_query = (
        f"MATCH (a:{_label(h_ac.src_label)})-[:{_rel(h_ac.rel_type)}]->(c:{_label(h_ac.dst_label)}), "
        f"(a)-[:{_rel(h_ad.rel_type)}]->(d:{_label(h_ad.dst_label)}), "
        f"(b:{_label(h_bc.src_label)})-[:{_rel(h_bc.rel_type)}]->(c), "
        f"(b)-[:{_rel(h_bd.rel_type)}]->(d) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    tr_out_pick = _pick_tree_out(out_by_src)
    if tr_out_pick is None:
        tr_out_pick = (top_edge, top_edge, top_edge)
    t_ab, t_bc, t_bd = tr_out_pick
    tr_out_query = (
        f"MATCH (a:{_label(t_ab.src_label)})-[:{_rel(t_ab.rel_type)}]->(b:{_label(t_ab.dst_label)}), "
        f"(b)-[:{_rel(t_bc.rel_type)}]->(c:{_label(t_bc.dst_label)}), "
        f"(b)-[:{_rel(t_bd.rel_type)}]->(d:{_label(t_bd.dst_label)}) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    tr_in_pick = _pick_tree_in(in_by_dst, out_by_src)
    if tr_in_pick is None:
        tr_in_pick = (top_edge, top_edge, top_edge)
    ti_cb, ti_db, ti_ba = tr_in_pick
    tr_in_query = (
        f"MATCH (c:{_label(ti_cb.src_label)})-[:{_rel(ti_cb.rel_type)}]->(b:{_label(ti_cb.dst_label)}), "
        f"(d:{_label(ti_db.src_label)})-[:{_rel(ti_db.rel_type)}]->(b), "
        f"(b)-[:{_rel(ti_ba.rel_type)}]->(a:{_label(ti_ba.dst_label)}) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    cliq_pick = _pick_clique(labels, undirected_by_pair)
    if cliq_pick is None:
        default_label = top_edge.src_label
        cliq_pick = (
            default_label,
            default_label,
            default_label,
            default_label,
            [top_edge, top_edge, top_edge, top_edge, top_edge, top_edge],
        )
    c_a, c_b, c_c, c_d, c_edges = cliq_pick
    cliq_query = (
        f"MATCH (a:{_label(c_a)})-[:{_rel(c_edges[0].rel_type)}]-(b:{_label(c_b)}), "
        f"(a)-[:{_rel(c_edges[1].rel_type)}]-(c:{_label(c_c)}), "
        f"(a)-[:{_rel(c_edges[2].rel_type)}]-(d:{_label(c_d)}), "
        f"(b)-[:{_rel(c_edges[3].rel_type)}]-(c), "
        f"(b)-[:{_rel(c_edges[4].rel_type)}]-(d), "
        f"(c)-[:{_rel(c_edges[5].rel_type)}]-(d) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    cyc_pick = _pick_cycle(out_by_src)
    if cyc_pick is None:
        cyc_pick = (top_edge, top_edge, top_edge, top_edge)
    cy_ab, cy_bc, cy_cd, cy_da = cyc_pick
    cyc_query = (
        f"MATCH (a:{_label(cy_ab.src_label)})-[:{_rel(cy_ab.rel_type)}]->(b:{_label(cy_ab.dst_label)}), "
        f"(b)-[:{_rel(cy_bc.rel_type)}]->(c:{_label(cy_bc.dst_label)}), "
        f"(c)-[:{_rel(cy_cd.rel_type)}]->(d:{_label(cy_cd.dst_label)}), "
        f"(d)-[:{_rel(cy_da.rel_type)}]->(a) "
        f"WHERE {unique_where} "
        "RETURN a, b, c, d LIMIT 10"
    )

    return [
        PatternResult(
            name="Chain",
            query=chain_query,
            explanation=(
                f"Used frequent transitions {_label(e1.src_label)}-[:{_rel(e1.rel_type)}]->"
                f"{_label(e1.dst_label)} and subsequent ontology-consistent hops."
            ),
        ),
        PatternResult(
            name="St-out",
            query=st_out_query,
            explanation=(
                f"Selected central label {_label(s1.src_label)} with the strongest outgoing "
                "relationship diversity in the ontology."
            ),
        ),
        PatternResult(
            name="St-in",
            query=st_in_query,
            explanation=(
                f"Selected central target label {_label(i1.dst_label)} that receives multiple "
                "high-frequency incoming relationship types."
            ),
        ),
        PatternResult(
            name="Rhom",
            query=rhom_query,
            explanation=(
                f"Used two branches from {_label(r_ab.src_label)} that reconverge on "
                f"{_label(r_bd.dst_label)} according to observed label-to-label ontology paths."
            ),
        ),
        PatternResult(
            name="Hour",
            query=hour_query,
            explanation=(
                "Picked two source labels and two destination labels where all four directed "
                "cross-connections exist in the ontology."
            ),
        ),
        PatternResult(
            name="Tr-out",
            query=tr_out_query,
            explanation=(
                f"Used a frequent parent-child split with {_label(t_ab.src_label)} -> "
                f"{_label(t_ab.dst_label)} and two outgoing child branches."
            ),
        ),
        PatternResult(
            name="Tr-in",
            query=tr_in_query,
            explanation=(
                f"Used converging incoming links into {_label(ti_cb.dst_label)} and one outgoing "
                "edge to a root node, matching inbound-tree topology."
            ),
        ),
        PatternResult(
            name="Cliq",
            query=cliq_query,
            explanation=(
                "Selected four labels with the densest undirected pair connectivity between each "
                "label pair in the ontology."
            ),
        ),
        PatternResult(
            name="Cyc",
            query=cyc_query,
            explanation=(
                "Selected a high-frequency 4-step directed cycle over ontology-consistent "
                "label transitions."
            ),
        ),
    ]


async def _read_ontology(
    uri: str,
    user: str,
    password: str,
    database: str,
) -> tuple[list[str], list[str], list[EdgeType]]:
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    labels_query = "CALL db.labels() YIELD label RETURN collect(label) AS labels"
    rels_query = (
        "CALL db.relationshipTypes() YIELD relationshipType "
        "RETURN collect(relationshipType) AS relationship_types"
    )
    edges_query = (
        "MATCH (src)-[r]->(dst) "
        "UNWIND labels(src) AS src_label "
        "UNWIND labels(dst) AS dst_label "
        "RETURN src_label, type(r) AS rel_type, dst_label, count(*) AS frequency "
        "ORDER BY frequency DESC"
    )
    try:
        async with driver.session(database=database) as session:
            labels_result = await session.run(labels_query)
            labels_record = await labels_result.single()
            rels_result = await session.run(rels_query)
            rels_record = await rels_result.single()
            edges_result = await session.run(edges_query)
            edge_rows = await edges_result.data()
    finally:
        await driver.close()

    labels = sorted([str(item) for item in (labels_record["labels"] if labels_record else [])])
    rel_types = sorted(
        [str(item) for item in (rels_record["relationship_types"] if rels_record else [])]
    )
    edges = [
        EdgeType(
            src_label=str(row["src_label"]),
            rel_type=str(row["rel_type"]),
            dst_label=str(row["dst_label"]),
            frequency=int(row["frequency"]),
        )
        for row in edge_rows
    ]
    return labels, rel_types, edges


def _print_report(labels: list[str], rel_types: list[str], patterns: list[PatternResult]) -> None:
    print("=== Ontology Snapshot ===")
    print(f"Node labels ({len(labels)}): {', '.join(labels)}")
    print(f"Relationship types ({len(rel_types)}): {', '.join(rel_types)}")
    print()
    print("=== 9 Pattern Queries ===")
    for index, pattern in enumerate(patterns, start=1):
        print(f"\n{index}. {pattern.name}")
        print(f"Why these entities: {pattern.explanation}")
        print("Cypher:")
        print(pattern.query)


async def run(database: str | None) -> None:
    settings = Settings()
    target_db = database or settings.neo4j_db_name
    labels, rel_types, edges = await _read_ontology(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=target_db,
    )
    if not edges:
        raise RuntimeError(
            "The database has no directed relationships. Unable to build motif queries."
        )
    patterns = _build_patterns(labels=labels, edges=edges)
    _print_report(labels=labels, rel_types=rel_types, patterns=patterns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read ontology from Neo4j and generate 9 optimized Cypher motif "
            "queries for 4-node patterns."
        )
    )
    parser.add_argument(
        "--database",
        default=None,
        help="Neo4j database name override (default comes from NEO4J_DB_NAME).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(run(database=args.database))


if __name__ == "__main__":
    main()
