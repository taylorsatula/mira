#!/usr/bin/env python3
"""
Hub Discovery Tuning Harness: sweep the parameters of the real hub-discovery
call over this install's own memory/entity graph.

Every number here comes from driving the production service, and no parameter
is patched: `discover_hub_memories()` takes all four swept parameters as
ordinary arguments, so a difference between two rows of a table is that
parameter's effect and not a copy's. No LLM call, no database write.

Driven production code:
- `lt_memory.hub_discovery.HubDiscoveryService.discover_hub_memories()` — the
  row's "returned" count and its similarity scores.
- `..._match_entities()`, `..._get_entity_linked_memories()`, and
  `..._rank_memories()` — called with the same arguments as the sweep row so
  the report can show the matched / capped / candidate / returned counts at
  each stage. `discover_hub_memories()` returns only the last of those, and the
  harness cross-checks the replayed stage list against the service's own
  return value.
- `clients.embeddings_provider.get_embeddings_provider().encode_realtime()` —
  the query embedding a turn would encode, from this install's configured
  provider.
- `harness_substrate.get_rls_connection()` — corpus statistics read straight
  from the `memory_entities` junction table, because entity links are no
  longer stored on the memory row.

Swept parameters: `entity_similarity_threshold`, `limit_per_entity`,
`max_matched_entities`, `top_n`. The test cases name entities that exist in
this install's `entities` table, so a row is never zero merely because the
harness invented a name.

Read this before trusting a row:

- The entity names are real, but they are chosen by memory-link fan-out, not
  by how extraction spells them. Only the "fuzzy" case reaches
  `similarity()`; an exact-name case is answered by the `name = ANY` fast path
  before the threshold is consulted at all, which the threshold sweep shows
  as rows that do not move.
- `_get_entity_linked_memories()` keeps the newest `limit_per_entity` memories
  per entity, and `discover_hub_memories()` caps matched entities with
  `list(set(...))[:max_matched_entities]` — an arbitrary subset, not a ranked
  one. A cap row measures "some N entities", not "the best N".
- Ranking compares the query encoder's vector against stored document vectors
  from this install's embedding provider, so scores are comparable within one
  run only. A provider or model change on the install moves every score.
- The expansion text is hand-written. It only reorders memories; it never
  decides which ones are candidates, so a poor expansion text lowers scores
  without emptying a row. The encode is this harness's only network call: the
  query embedding from the install's provider. An embedding-provider failure
  ends the run with the provider's error instead of printing empty tables.

Usage:
    python tests/protected/tuning_harnesses/hub_discovery_tuning.py [--save] [--out DIR] [--user-id ID]
"""
import sys
sys.path.insert(0, '.')

from dataclasses import dataclass, field
from typing import List

import numpy as np

from harness_substrate import (
    app_session_manager,
    add_output_args,
    get_rls_connection,
    save_output,
    setup_app_user_context,
)


# Production's own defaults, from the `HubDiscoveryService.discover_hub_memories`
# signature. The baseline row of every table runs these, so a sweep reads
# against the configuration the application actually ships.
PRODUCTION_DEFAULTS = {
    "entity_similarity_threshold": 0.3,
    "limit_per_entity": 15,
    "max_matched_entities": 5,
    "top_n": 20,
}

COLUMNS = ["thr", "limit", "maxEnt", "topN", "matched", "capped", "cands", "returned", "top", "bottom"]


@dataclass
class HubCase:
    """One query: the entity names a turn would extract, plus expansion text."""
    name: str
    entities: List[str]
    expansion: str


@dataclass
class SweepRow:
    """One configuration's outcome, per stage."""
    case: str
    entity_similarity_threshold: float
    limit_per_entity: int
    max_matched_entities: int
    top_n: int
    matched_entities: int
    capped_entities: int
    candidate_memories: int
    returned: int
    top_score: float | None
    bottom_score: float | None
    sample_texts: List[str] = field(default_factory=list)
    service_list_matches: bool = True


def load_corpus_stats(conn) -> dict:
    """Count memories, entities, and junction links as the RLS-bound user."""
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM memories WHERE is_archived = FALSE")
        memories = cur.fetchone()[0]
        cur.execute(
            "SELECT count(*) FROM memories "
            "WHERE is_archived = FALSE AND importance_score > 0 AND embedding IS NOT NULL"
        )
        embeddable = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM entities WHERE is_archived = FALSE")
        entities = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM memory_entities")
        links = cur.fetchone()[0]
    return {
        "memories": memories,
        "embeddable_memories": embeddable,
        "entities": entities,
        "memory_entity_links": links,
    }


def top_entities(conn, limit: int = 10) -> List[str]:
    """The entity names carrying the most memory links, stored spelling kept."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT e.name
            FROM entities e
            JOIN memory_entities me ON me.entity_id = e.id
            WHERE e.is_archived = FALSE
            GROUP BY e.name
            ORDER BY count(*) DESC, e.name
            LIMIT %s
        """, (limit,))
        return [row[0] for row in cur.fetchall()]


def best_trigram_similarity(conn, probe: str) -> tuple[str, float] | None:
    """The entity `similarity()` ranks highest for `probe`, or None."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT name, similarity(name, %s) AS s FROM entities "
            "WHERE is_archived = FALSE ORDER BY s DESC LIMIT 1",
            (probe,),
        )
        row = cur.fetchone()
    return (row[0], float(row[1])) if row else None


def build_cases(conn) -> tuple[List[HubCase], HubCase | None]:
    """Build the exact-name cases plus one fuzzy case the threshold can move.

    An exact spelling never reaches the trigram fallback, so a threshold sweep
    over exact names reports the same row at every value. The fuzzy case is
    built by truncating a multi-word entity that has memory links — the shape
    extraction produces when a name carries a suffix the stored entity lacks —
    and it is only kept when its measured similarity lands below 1.0.
    """
    top = top_entities(conn)
    if not top:
        raise SystemExit(
            "No entity has a memory link on this install; hub discovery has nothing "
            "to navigate and every sweep row would report zero."
        )

    cases = [
        HubCase(
            name=f"single: {top[0]}",
            entities=[top[0]],
            expansion=f"notes about {top[0]} and related work",
        ),
    ]
    if len(top) >= 3:
        cases.append(HubCase(
            name=f"triple: {top[0]}+{top[1]}+{top[2]}",
            entities=top[:3],
            expansion=f"what connects {top[0]}, {top[1]}, and {top[2]}",
        ))
    if len(top) >= 6:
        cases.append(HubCase(
            name="six entities",
            entities=top[:6],
            expansion="broad query touching every entity above",
        ))

    fuzzy = None
    for name in top:
        words = name.split()
        if len(words) < 3:
            continue
        probe = " ".join(words[:-1])
        match = best_trigram_similarity(conn, probe)
        if match is None:
            continue
        matched_name, similarity = match
        if 0.25 <= similarity < 1.0:
            fuzzy = HubCase(
                name=f"fuzzy: {probe!r} -> {matched_name!r} (similarity {similarity:.3f})",
                entities=[probe],
                expansion=f"notes about {matched_name}",
            )
            break
    return cases, fuzzy


def measure(
    hub,
    case: HubCase,
    expansion_embedding: np.ndarray,
    *,
    entity_similarity_threshold: float,
    limit_per_entity: int,
    max_matched_entities: int,
    top_n: int,
) -> SweepRow:
    """Run one configuration through the service and record every stage.

    The three stages are replayed with the same arguments to expose the counts
    `discover_hub_memories()` does not return; the service's own return value
    is the authority, and a mismatch sets `service_list_matches=False` so the
    report shows the replay went stale instead of presenting its counts.
    """
    matched = hub._match_entities(
        case.entities, similarity_threshold=entity_similarity_threshold
    )

    capped = matched
    if len(capped) > max_matched_entities:
        capped = set(list(capped)[:max_matched_entities])

    candidates = hub._get_entity_linked_memories(
        capped, limit_per_entity=limit_per_entity
    ) if capped else []
    replayed = hub._rank_memories(
        candidates, expansion_embedding, top_n=top_n
    ) if candidates else []

    returned = hub.discover_hub_memories(
        extracted_entities=case.entities,
        expansion_embedding=expansion_embedding,
        limit_per_entity=limit_per_entity,
        max_matched_entities=max_matched_entities,
        entity_similarity_threshold=entity_similarity_threshold,
        top_n=top_n,
    )

    scores = [float(getattr(m, "_hub_similarity", 0.0)) for m in returned]

    return SweepRow(
        case=case.name,
        entity_similarity_threshold=entity_similarity_threshold,
        limit_per_entity=limit_per_entity,
        max_matched_entities=max_matched_entities,
        top_n=top_n,
        matched_entities=len(matched),
        capped_entities=len(capped),
        candidate_memories=len(candidates),
        returned=len(returned),
        top_score=scores[0] if scores else None,
        bottom_score=scores[-1] if scores else None,
        sample_texts=[m.text[:70].replace("\n", " ") for m in returned[:3]],
        service_list_matches=[m.id for m in replayed] == [m.id for m in returned],
    )


def print_table(title: str, rows: List[SweepRow]) -> None:
    """Print one sweep as a fixed-width table."""
    print(f"\n{'=' * 108}")
    print(f"  {title}")
    print(f"{'=' * 108}")
    print("  " + " ".join(c.rjust(11) for c in COLUMNS))
    print("  " + "-" * (12 * len(COLUMNS)))
    for r in rows:
        values = [
            f"{r.entity_similarity_threshold:.2f}",
            str(r.limit_per_entity),
            str(r.max_matched_entities),
            str(r.top_n),
            str(r.matched_entities),
            str(r.capped_entities),
            str(r.candidate_memories),
            str(r.returned),
            f"{r.top_score:.4f}" if r.top_score is not None else "-",
            f"{r.bottom_score:.4f}" if r.bottom_score is not None else "-",
        ]
        print("  " + " ".join(v.rjust(11) for v in values))
    stale = [r for r in rows if not r.service_list_matches]
    if stale:
        print(
            f"\n  WARNING: {len(stale)} row(s) where the stage replay and "
            "discover_hub_memories() returned different memories; those rows' stage "
            "counts describe a path the service did not take."
        )


def sweep(hub, case: HubCase, expansion_embedding: np.ndarray, parameter: str, values: List) -> List[SweepRow]:
    """Run one parameter across `values`, everything else at production defaults."""
    rows = []
    for value in values:
        config = dict(PRODUCTION_DEFAULTS)
        config[parameter] = value
        rows.append(measure(hub, case, expansion_embedding, **config))
    return rows


def report_movement(rows: List[SweepRow], attribute: str, governs: str) -> None:
    """Say whether the swept values changed the count they are supposed to govern."""
    observed = [getattr(r, attribute) for r in rows]
    if len(set(observed)) > 1:
        print(f"    moves {governs}: {observed}")
    else:
        print(
            f"    CONSTANT {governs}: {observed} — the swept value does not reach this "
            "count on this case"
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Sweep hub-discovery parameters over real memory/entity data")
    parser.add_argument("--user-id", default=None, help="Read as this user instead of the single install user")
    add_output_args(parser)
    args = parser.parse_args()

    user_id = setup_app_user_context(args.user_id)
    conn, _ = get_rls_connection(args.user_id)
    stats = load_corpus_stats(conn)

    from lt_memory.db_access import LTMemoryDB
    from lt_memory.hub_discovery import HubDiscoveryService
    from clients.embeddings_provider import get_embeddings_provider

    db = LTMemoryDB(app_session_manager())
    hub = HubDiscoveryService(db=db)
    embeddings = get_embeddings_provider(cache_enabled=False)

    print("Hub Discovery Tuning Harness")
    print("=" * 108)
    print(f"User: {user_id}")
    print(
        f"Corpus: {stats['memories']} active memories "
        f"({stats['embeddable_memories']} with an embedding), "
        f"{stats['entities']} active entities, {stats['memory_entity_links']} memory-entity links"
    )
    print(f"Production defaults swept around: {PRODUCTION_DEFAULTS}")

    cases, fuzzy = build_cases(conn)
    print("\nTest cases (entity names read from this install's entities table):")
    for case in cases:
        print(f"  {case.name}: {case.entities}")
    if fuzzy:
        print(f"  {fuzzy.name}: {fuzzy.entities}")
    else:
        print("  no multi-word entity produced a partial trigram match; threshold sweep "
              "runs on exact names only and will report no movement")

    input_cases = cases + ([fuzzy] if fuzzy else [])
    embeddings_by_case = {
        case.name: embeddings.encode_realtime(case.expansion) for case in input_cases
    }

    primary = cases[0]
    multi = next((c for c in cases if c.name.startswith("triple")), primary)
    six = next((c for c in cases if c.name.startswith("six")), multi)

    all_rows: List[SweepRow] = []

    print(f"\n{'#' * 108}")
    print("  entity_similarity_threshold")
    print(f"{'#' * 108}")

    exact_rows = sweep(
        hub, primary, embeddings_by_case[primary.name],
        "entity_similarity_threshold", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    print_table(f"threshold sweep, exact name (case: {primary.name})", exact_rows)
    report_movement(exact_rows, "matched_entities", "matched")
    all_rows.extend(exact_rows)

    if fuzzy:
        fuzzy_rows = sweep(
            hub, fuzzy, embeddings_by_case[fuzzy.name],
            "entity_similarity_threshold", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        )
        print_table(f"threshold sweep, fuzzy name (case: {fuzzy.name})", fuzzy_rows)
        report_movement(fuzzy_rows, "matched_entities", "matched")
        all_rows.extend(fuzzy_rows)

    print(f"\n{'#' * 108}")
    print("  limit_per_entity")
    print(f"{'#' * 108}")
    limit_rows = sweep(hub, primary, embeddings_by_case[primary.name], "limit_per_entity", [3, 5, 10, 15, 30])
    print_table(f"limit_per_entity sweep (case: {primary.name})", limit_rows)
    report_movement(limit_rows, "candidate_memories", "candidates")
    all_rows.extend(limit_rows)

    print(f"\n{'#' * 108}")
    print("  max_matched_entities")
    print(f"{'#' * 108}")
    cap_rows = sweep(hub, six, embeddings_by_case[six.name], "max_matched_entities", [1, 2, 3, 5, 6])
    print_table(f"max_matched_entities sweep (case: {six.name})", cap_rows)
    report_movement(cap_rows, "capped_entities", "capped")
    all_rows.extend(cap_rows)

    print(f"\n{'#' * 108}")
    print("  top_n")
    print(f"{'#' * 108}")
    top_n_rows = sweep(hub, six, embeddings_by_case[six.name], "top_n", [5, 10, 15, 20, 40])
    print_table(f"top_n sweep (case: {six.name})", top_n_rows)
    report_movement(top_n_rows, "returned", "returned")
    all_rows.extend(top_n_rows)

    # The service's contract is that a miss returns [] rather than raising;
    # these two rows prove the instrument can observe the empty case instead of
    # dying on it, which would hide a wrong entity table behind a traceback.
    print(f"\n{'#' * 108}")
    print("  miss behaviour")
    print(f"{'#' * 108}")
    for entities in (["zzz_no_such_entity_zzz"], []):
        returned = hub.discover_hub_memories(
            extracted_entities=entities,
            expansion_embedding=embeddings_by_case[primary.name],
            **PRODUCTION_DEFAULTS,
        )
        print(f"  entities={entities!r} -> {len(returned)} memories, no exception raised")

    print(f"\n{'#' * 108}")
    print("  every case at production defaults")
    print(f"{'#' * 108}")
    baseline_rows = [
        measure(hub, case, embeddings_by_case[case.name], **PRODUCTION_DEFAULTS)
        for case in input_cases
    ]
    print_table("production defaults", baseline_rows)
    for row in baseline_rows:
        if row.sample_texts:
            print(f"\n  {row.case} top 3 returned:")
            for text in row.sample_texts:
                print(f"    - \"{text}\"")
    all_rows.extend(baseline_rows)

    if args.save or args.out:
        save_output(
            harness_name="hub_discovery_tuning",
            json_data={
                "user_id": user_id,
                "corpus": stats,
                "production_defaults": PRODUCTION_DEFAULTS,
                "rows": [row.__dict__ for row in all_rows],
            },
            out_dir=args.out,
        )


if __name__ == "__main__":
    main()
