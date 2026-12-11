#!/usr/bin/env python3
"""
Linking Candidate Selection Tuning Harness.

Sweeps the candidate-discovery parameters of the real
`lt_memory.linking.LinkingService` over this install's own memories, then
measures the alternative discovery axes descriptively. No LLM call, no
database write.

Production code driven — nothing here re-implements candidate selection:

- `LinkingService.find_candidate_hints(memory_id)` per source memory. It runs
  the three axes (vector neighbours, entity co-occurrence above an embedding
  floor, TF-IDF term overlap) and returns deduplicated hints tagged with the
  axis that found each one. The sweep counts those hints.
- `LinkingService._find_entity_candidates()` and `_find_tfidf_candidates()`,
  called directly at the baseline configuration only, to show how much each
  axis found before `find_candidate_hints()` deduplicated it.
- `LinkingService._ensure_tfidf()` for the TF-IDF matrix the descriptive
  analysis scores, so that matrix is the production vectorizer's and not a
  parallel copy configured here.
- `LTMemoryDB.get_all_memories()` and `LTMemoryDB.get_entity_links()` for the
  corpus. Entity links live in the `memory_entities` junction table now, so a
  `Memory` row carries no entity links and the entity index is built from that
  bulk read.

MONKEYPATCHED CONSTANTS — the reason this harness exists and the reason its
output must be read carefully. The five parameters the old sweep treated as
configurable are module-level constants in `lt_memory/linking.py`:

    SIMILARITY_THRESHOLD_FOR_LINKING, MAX_CANDIDATES_PER_MEMORY,
    ENTITY_SIMILARITY_FLOOR, TFIDF_SIMILARITY_THRESHOLD, TFIDF_MAX_CANDIDATES

No config row and no function argument carries them, so a sweep can only vary
them by assigning the module attribute for the duration of the sweep and
restoring the saved value in a `finally`. A patched value is therefore NOT a
configuration change the application can ship: a row says what the production
function would do at that value, and the only way to adopt it is to edit the
constant. The constants are also read inside the function bodies, so the patch
reaches the code the sweep claims to measure. `verify_constants_restored()`
prints the restored values at the end; a FAIL line means a later sweep in the
same process measured a value the application does not use.

Read this before trusting a row:

- The sweep runs on a fixed stride sample of the active corpus, not every
  memory: each `find_candidate_hints()` call is several DB round-trips, so the
  sample size is a runtime choice (`--sample`). Per-source statistics are
  sample estimates; the corpus counts are exact.
- A source memory contributes at most one hint per candidate memory, tagged
  with the first axis that found it (vector, then entity, then TF-IDF). Axis
  counts here are attributions, not each axis's raw yield — the baseline
  section prints both so the gap between them is visible.
- The vector axis reads the stored embedding through pgvector; the descript-
  ive quadrant analysis recomputes cosine in numpy from the same stored
  vectors. Both inherit this install's embedding provider, so scores are
  comparable within one run only.
- `_find_entity_candidates()` returns the newest memories per entity subject
  to the floor, with no per-entity cap. There is no entity-cap parameter in
  production any more; the sweep varies the floor instead.

Usage:
    python tests/protected/tuning_harnesses/linking_candidate_tuning.py [--sample N] [--save] [--out DIR] [--user-id ID]
"""
import sys
sys.path.insert(0, '.')

import logging
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List
from uuid import UUID

import numpy as np

from harness_substrate import (
    app_session_manager,
    add_output_args,
    get_rls_connection,
    save_output,
    setup_app_user_context,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# The module whose constants the sweep patches, and the five names it patches.
LINKING_MODULE = "lt_memory.linking"

SWEPT_CONSTANTS = (
    "SIMILARITY_THRESHOLD_FOR_LINKING",
    "MAX_CANDIDATES_PER_MEMORY",
    "ENTITY_SIMILARITY_FLOOR",
    "TFIDF_SIMILARITY_THRESHOLD",
    "TFIDF_MAX_CANDIDATES",
)


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class MemoryDataset:
    """The active corpus plus the indices the descriptive analyses need."""
    memories: list                          # active memories with embeddings, newest first
    embeddings: np.ndarray                  # (N, d) as stored
    sim_matrix: np.ndarray                  # (N, N) cosine similarity, diagonal zeroed
    entity_index: Dict[UUID, set]           # entity_uuid -> set of memory indices
    memory_index: Dict[UUID, int]           # memory_uuid -> index
    segment_index: Dict[UUID, set]          # source_segment_id -> set of memory indices
    tfidf_state: object = None              # production _TfidfState


@dataclass
class SweepRow:
    """One parameter configuration's outcome over the sampled source memories."""
    label: str
    constants: Dict[str, object]
    hints_total: int = 0
    vector_hints: int = 0
    entity_hints: int = 0
    tfidf_hints: int = 0
    per_source: List[int] = field(default_factory=list)
    sources_with_zero: int = 0
    distinct_candidates: int = 0


# ============================================================================
# CONSTANT PATCHING
# ============================================================================

@contextmanager
def patched(**values):
    """Assign the swept module constants for the block, restoring them after.

    The restore lives in `finally` because a raise mid-sweep must not leave a
    patched threshold behind for every later call in this process — that
    failure is silent: the numbers keep looking plausible while measuring a
    value the application never reads.
    """
    import importlib

    module = importlib.import_module(LINKING_MODULE)
    unknown = set(values) - set(SWEPT_CONSTANTS)
    if unknown:
        raise KeyError(f"{LINKING_MODULE} has no swept constant(s) {sorted(unknown)}")
    saved = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        applied = {name: getattr(module, name) for name in values}
        if applied != values:
            raise RuntimeError(
                f"{LINKING_MODULE} did not take the patch: wrote {values}, read back {applied}"
            )
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def read_current_constants() -> Dict[str, object]:
    """The values the application actually runs with, read from the module."""
    import importlib

    module = importlib.import_module(LINKING_MODULE)
    return {name: getattr(module, name) for name in SWEPT_CONSTANTS}


def verify_constants_restored(baseline: Dict[str, object]) -> bool:
    """Confirm no sweep left a patched constant in place."""
    current = read_current_constants()
    if current == baseline:
        print(f"\n  constants restored: {current}")
        return True
    print(f"\n  FAIL: constants differ from the baseline {baseline}; current {current}")
    return False


# ============================================================================
# DATA LOADING
# ============================================================================

def load_memory_data(db) -> MemoryDataset:
    """Load the active corpus, the entity index from the junction table, and both matrices."""
    all_memories = db.get_all_memories()
    active = [
        m for m in all_memories
        if m.importance_score is not None
        and m.importance_score > 0
        and m.embedding is not None
        and not m.is_archived
    ]
    logger.info("Loaded %d memories, %d active with embeddings", len(all_memories), len(active))

    embeddings = np.array([m.embedding for m in active], dtype=np.float32)
    sim_matrix = build_similarity_matrix(embeddings)

    # Entity links are junction rows: `Memory` has no entity_links field, so a
    # harness reading mem.entity_links sees an empty index and reports that the
    # entity axis finds nothing.
    links = db.get_entity_links([m.id for m in active])

    entity_index: Dict[UUID, set] = {}
    memory_index = {mem.id: idx for idx, mem in enumerate(active)}
    for memory_id, entity_links in links.items():
        idx = memory_index.get(memory_id)
        if idx is None:
            continue
        for link in entity_links:
            entity_index.setdefault(UUID(link["uuid"]), set()).add(idx)

    segment_index: Dict[UUID, set] = {}
    for idx, mem in enumerate(active):
        if mem.source_segment_id is not None:
            segment_index.setdefault(mem.source_segment_id, set()).add(idx)

    return MemoryDataset(
        memories=active,
        embeddings=embeddings,
        sim_matrix=sim_matrix,
        entity_index=entity_index,
        memory_index=memory_index,
        segment_index=segment_index,
    )


def build_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity over every stored pair, diagonal zeroed.

    Descriptive only — production's vector axis queries pgvector for one
    memory at a time. This matrix answers "what would the whole corpus look
    like at threshold t", which the service's per-memory API cannot.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normalized = embeddings / norms
    sim_matrix = normalized @ normalized.T
    np.fill_diagonal(sim_matrix, 0.0)
    return sim_matrix


def sample_sources(dataset: MemoryDataset, size: int) -> List[int]:
    """A fixed-stride sample of source memories, spread across the corpus.

    `get_all_memories()` is newest-first, so a stride walks the whole time
    range instead of measuring only the most recent memories.
    """
    n = len(dataset.memories)
    if n <= size:
        return list(range(n))
    stride = max(1, n // size)
    return list(range(0, n, stride))[:size]


# ============================================================================
# SHARED UTILITIES
# ============================================================================

def compute_stats(values: List[int]) -> dict:
    """min / max / mean / median / p90 of a list of ints."""
    if not values:
        return {"min": 0, "max": 0, "avg": 0.0, "median": 0, "p90": 0}
    arr = np.array(values)
    return {
        "min": int(arr.min()),
        "max": int(arr.max()),
        "avg": float(arr.mean()),
        "median": int(np.median(arr)),
        "p90": int(np.percentile(arr, 90)),
    }


def print_table(header: str, columns: List[str], rows: List[List], col_widths: List[int] | None = None) -> None:
    """Print a formatted table to stdout."""
    print(f"\n{'=' * 100}")
    print(f"  {header}")
    print(f"{'=' * 100}")
    if col_widths is None:
        col_widths = [
            max(len(str(c)), max((len(str(r[i])) for r in rows), default=4)) + 2
            for i, c in enumerate(columns)
        ]
    print(" ".join(str(c).rjust(w) for c, w in zip(columns, col_widths)))
    print("-" * (sum(col_widths) + len(col_widths)))
    for row in rows:
        print(" ".join(str(v).rjust(w) for v, w in zip(row, col_widths)))


# ============================================================================
# PART A: PRODUCTION SWEEP
# ============================================================================

def run_config(
    linking,
    dataset: MemoryDataset,
    source_indices: List[int],
    label: str,
    constants: Dict[str, object],
) -> SweepRow:
    """Call `find_candidate_hints()` for each sampled source under one configuration.

    The patch wraps only the calls, so every hint counted here came from
    production code reading the patched module constant.
    """
    row = SweepRow(label=label, constants=dict(constants))
    axis_counter: Counter = Counter()
    candidates = set()

    with patched(**constants):
        for idx in source_indices:
            memory_id = dataset.memories[idx].id
            hints = linking.find_candidate_hints(memory_id)
            row.per_source.append(len(hints))
            if not hints:
                row.sources_with_zero += 1
            for hint in hints:
                axis_counter[hint["discovery_signal"]] += 1
                candidates.add(hint["memory_id"])

    row.hints_total = sum(row.per_source)
    row.vector_hints = axis_counter.get("vector", 0)
    row.entity_hints = axis_counter.get("entity", 0)
    row.tfidf_hints = axis_counter.get("tfidf", 0)
    row.distinct_candidates = len(candidates)
    return row


def row_columns(row: SweepRow) -> List[str]:
    """One table row: the swept values, the hint counts, and per-source stats."""
    stats = compute_stats(row.per_source)
    swept = " ".join(f"{v}" for v in row.constants.values())
    return [
        row.label,
        swept,
        f"{row.hints_total:,}",
        f"{stats['avg']:.1f}",
        f"{stats['median']}",
        f"{stats['p90']}",
        f"{stats['max']}",
        str(row.sources_with_zero),
        f"{row.vector_hints:,}",
        f"{row.entity_hints:,}",
        f"{row.tfidf_hints:,}",
        f"{row.distinct_candidates:,}",
    ]


SWEEP_COLUMNS = ["config", "constants", "hints", "avg/src", "med", "p90", "max", "zero", "vector", "entity", "tfidf", "uniq"]


def report_movement(rows: List[SweepRow], attribute: str, governs: str) -> None:
    """Say whether the swept values moved the count they are supposed to govern."""
    observed = [getattr(r, attribute) for r in rows]
    if len(set(observed)) > 1:
        print(f"    moves {governs}: {observed}")
    else:
        print(f"    CONSTANT {governs}: {observed} — the swept value does not reach this count")


def baseline_axes(linking, dataset: MemoryDataset, source_indices: List[int], constants: Dict[str, object]) -> None:
    """Raw yield of each axis at the production baseline, before deduplication.

    `find_candidate_hints()` tags a memory with the first axis that found it,
    so its axis counts hide every duplicate. Calling the vector and private
    axes directly shows what each one actually returned.
    """
    raw_entity = 0
    raw_tfidf = 0
    raw_vector = 0
    for idx in source_indices:
        memory_id = dataset.memories[idx].id
        raw_entity += len(linking._find_entity_candidates(memory_id))
        raw_tfidf += len(linking._find_tfidf_candidates(memory_id))
        raw_vector += len(linking.vector_ops.find_similar_to_memory(
            memory_id=memory_id,
            limit=constants["MAX_CANDIDATES_PER_MEMORY"],
            similarity_threshold=constants["SIMILARITY_THRESHOLD_FOR_LINKING"],
            min_importance=0.001,
        ))
    print(
        f"\n  raw yield before dedupe at the baseline (unfiltered: "
        f"find_candidate_hints also drops global rows and the source itself): "
        f"vector={raw_vector}  entity={raw_entity}  tfidf={raw_tfidf}"
    )


# ============================================================================
# PART B: DESCRIPTIVE ANALYSES
# ============================================================================

def analyze_discovery_gap(dataset: MemoryDataset, constants: Dict[str, object]) -> None:
    """Quadrant analysis: TF-IDF term overlap against embedding similarity.

    Both thresholds are read from the module the sweep patches, so a moved
    production threshold moves this table with it. It answers where the two
    axes disagree, not what either axis returns.
    """
    from sklearn.metrics.pairwise import cosine_similarity as sparse_cosine

    state = dataset.tfidf_state
    n = len(dataset.memories)
    print(f"\n{'=' * 100}")
    print("  TF-IDF vs embedding quadrant (production vectorizer)")
    print(f"{'=' * 100}")

    if state.vectorizer is None or state.matrix is None:
        print("  TF-IDF disabled for this corpus (production logged why); quadrant skipped.")
        return

    embedding_threshold = float(constants["SIMILARITY_THRESHOLD_FOR_LINKING"])
    tfidf_threshold = float(constants["TFIDF_SIMILARITY_THRESHOLD"])

    rows_idx, cols_idx = np.triu_indices(n, k=1)
    embedding_sims = dataset.sim_matrix[rows_idx, cols_idx]
    tfidf_pairwise = sparse_cosine(state.matrix)
    tfidf_dense = tfidf_pairwise.toarray() if hasattr(tfidf_pairwise, "toarray") else np.asarray(tfidf_pairwise)
    np.fill_diagonal(tfidf_dense, 0.0)
    tfidf_sims = tfidf_dense[rows_idx, cols_idx]

    both_high = int(np.sum((embedding_sims >= embedding_threshold) & (tfidf_sims >= tfidf_threshold)))
    gap = int(np.sum((embedding_sims < embedding_threshold) & (tfidf_sims >= tfidf_threshold)))
    synonyms = int(np.sum((embedding_sims >= embedding_threshold) & (tfidf_sims < tfidf_threshold)))
    both_low = int(np.sum((embedding_sims < embedding_threshold) & (tfidf_sims < tfidf_threshold)))

    print(f"  threshold pair: embedding>={embedding_threshold}, tfidf>={tfidf_threshold}")
    rows = [
        ["embedding >= thr", f"{both_high:,}", f"{synonyms:,}"],
        ["embedding <  thr", f"{gap:,}", f"{both_low:,}"],
    ]
    print_table("pair quadrants (rows: embedding, columns: tfidf>=thr / tfidf<thr)",
                ["", "tfidf>=thr", "tfidf<thr"], rows)

    gap_mask = (embedding_sims < embedding_threshold) & (tfidf_sims >= tfidf_threshold)
    gap_indices = np.where(gap_mask)[0]
    if len(gap_indices):
        top = gap_indices[np.argsort(-tfidf_sims[gap_indices])][:5]
        print("\n  strongest discovery-gap pairs (high TF-IDF, low embedding):")
        for i in top:
            a, b = dataset.memories[int(rows_idx[i])], dataset.memories[int(cols_idx[i])]
            print(
                f"    embed={embedding_sims[i]:.4f} tfidf={tfidf_sims[i]:.4f} | "
                f"{a.text[:60]!r} <> {b.text[:60]!r}"
            )

    sweep_rows = []
    for thr in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        sweep_rows.append([
            f"{thr:.2f}",
            f"{int(np.sum((embedding_sims < embedding_threshold) & (tfidf_sims >= thr))):,}",
            f"{int(np.sum((embedding_sims >= embedding_threshold) & (tfidf_sims >= thr))):,}",
            f"{int(np.sum((embedding_sims >= embedding_threshold) & (tfidf_sims < thr))):,}",
        ])
    print_table("TF-IDF threshold vs discovery gap (embedding threshold fixed)",
                ["tfidf thr", "gap pairs", "both high", "synonyms"], sweep_rows)


def analyze_segment_colocation(dataset: MemoryDataset, constants: Dict[str, object]) -> None:
    """Pairs sharing a source segment that the vector axis would not link."""
    threshold = float(constants["SIMILARITY_THRESHOLD_FOR_LINKING"])
    print(f"\n{'=' * 100}")
    print("  segment co-location (same source_segment_id)")
    print(f"{'=' * 100}")

    pairs: List[tuple] = []
    for indices in dataset.segment_index.values():
        ordered = sorted(indices)
        for a_pos in range(len(ordered)):
            for b_pos in range(a_pos + 1, len(ordered)):
                idx_a, idx_b = ordered[a_pos], ordered[b_pos]
                pairs.append((idx_a, idx_b, float(dataset.sim_matrix[idx_a, idx_b])))

    if not pairs:
        print("  No segment holds two memories; nothing to analyse.")
        return

    below = [p for p in pairs if p[2] < threshold]
    sims = np.array([p[2] for p in pairs])
    with_segment = sum(1 for m in dataset.memories if m.source_segment_id is not None)
    print(f"  memories with a source segment: {with_segment}/{len(dataset.memories)}")
    print(f"  segments holding 2+ memories: {sum(1 for v in dataset.segment_index.values() if len(v) >= 2)}")
    print(f"  co-located pairs: {len(pairs):,}; below the vector threshold {threshold}: "
          f"{len(below):,} ({len(below) / len(pairs) * 100:.1f}%)")
    print(f"  similarity: min={sims.min():.4f}  median={np.median(sims):.4f}  max={sims.max():.4f}")

    below.sort(key=lambda p: p[2])
    print("\n  weakest co-located pairs:")
    for idx_a, idx_b, sim in below[:5]:
        a, b = dataset.memories[idx_a], dataset.memories[idx_b]
        print(f"    sim={sim:.4f} | {a.text[:60]!r} <> {b.text[:60]!r}")


def analyze_entity_fanout(dataset: MemoryDataset, entity_names: Dict[UUID, str]) -> None:
    """Per-entity pair-similarity profile for the widest entities.

    Answers whether a high-fanout entity produces related pairs or is just a
    label inflating candidate counts. `_find_entity_candidates()` filters by
    the embedding floor and has no cap, so both numbers matter.
    """
    print(f"\n{'=' * 100}")
    print("  entity fan-out profile (junction-table links)")
    print(f"{'=' * 100}")

    if not dataset.entity_index:
        print("  No entity links in the junction table for this corpus; axis is empty.")
        return

    ordered = sorted(dataset.entity_index.items(), key=lambda kv: len(kv[1]), reverse=True)
    rows = []
    for entity_id, indices in ordered[:20]:
        ordered_idx = sorted(indices)
        if len(ordered_idx) < 2:
            continue
        pair_sims = np.array([
            float(dataset.sim_matrix[ordered_idx[a], ordered_idx[b]])
            for a in range(len(ordered_idx))
            for b in range(a + 1, len(ordered_idx))
        ])
        rows.append([
            entity_names.get(entity_id, str(entity_id)[:12])[:30],
            len(ordered_idx),
            len(pair_sims),
            f"{pair_sims.mean():.3f}",
            f"{np.median(pair_sims):.3f}",
            int(np.sum(pair_sims >= 0.50)),
            int(np.sum(pair_sims >= 0.70)),
        ])
    print_table("top 20 entities by fan-out", ["entity", "mems", "pairs", "avg sim", "med sim", ">=0.50", ">=0.70"], rows)


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Sweep linking-candidate parameters over real memory embeddings")
    parser.add_argument("--sample", type=int, default=25,
                        help="Source memories to run find_candidate_hints() for per configuration")
    parser.add_argument("--user-id", default=None, help="Read as this user instead of the single install user")
    add_output_args(parser)
    args = parser.parse_args()

    user_id = setup_app_user_context(args.user_id)

    from lt_memory.db_access import LTMemoryDB
    from lt_memory.vector_ops import VectorOps
    from lt_memory.linking import LinkingService
    from clients.embeddings_provider import get_embeddings_provider

    db = LTMemoryDB(app_session_manager())
    # `find_candidate_hints()` never encodes: the vector axis searches with a
    # stored embedding. The provider is still required to construct VectorOps.
    vector_ops = VectorOps(get_embeddings_provider(cache_enabled=False), db)
    linking = LinkingService(vector_ops=vector_ops, db=db)

    baseline_constants = read_current_constants()
    print("Linking Candidate Tuning Harness")
    print("=" * 100)
    print(f"User: {user_id}")
    print(f"Production constants (module-level, not config): {baseline_constants}")

    dataset = load_memory_data(db)
    n = len(dataset.memories)
    source_indices = sample_sources(dataset, args.sample)
    conn, _ = get_rls_connection(args.user_id)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM memory_entities")
        junction_links = cur.fetchone()[0]

    print(
        f"Corpus: {n} active memories with embeddings, {len(dataset.entity_index)} entities "
        f"with links in this corpus, {junction_links} junction links total, "
        f"{len(dataset.segment_index)} source segments"
    )
    print(f"Similarity matrix: {dataset.sim_matrix.shape}, "
          f"{dataset.sim_matrix.nbytes / 1024 / 1024:.1f} MB")
    print(f"Sampled {len(source_indices)} source memories per configuration")

    dataset.tfidf_state = linking._ensure_tfidf()
    if dataset.tfidf_state.vectorizer is not None:
        print(f"TF-IDF (production vectorizer): {dataset.tfidf_state.matrix.shape}, "
              f"{len(dataset.tfidf_state.vectorizer.vocabulary_)} terms")
    else:
        print("TF-IDF: production left it disabled for this corpus (small or too sparse)")

    entity_names: Dict[UUID, str] = {}
    for memory_id, links in db.get_entity_links([m.id for m in dataset.memories]).items():
        for link in links:
            entity_names.setdefault(UUID(link["uuid"]), link["name"])

    all_rows: List[SweepRow] = []

    def run(label: str, **overrides) -> SweepRow:
        constants = dict(baseline_constants)
        constants.update(overrides)
        row = run_config(linking, dataset, source_indices, label, constants)
        all_rows.append(row)
        return row

    print(f"\n{'#' * 100}")
    print("  baseline + raw axis yield")
    print(f"{'#' * 100}")
    baseline_row = run("production baseline")
    print_table("baseline", SWEEP_COLUMNS, [row_columns(baseline_row)])
    baseline_axes(linking, dataset, source_indices, baseline_constants)

    print(f"\n{'#' * 100}")
    print("  SIMILARITY_THRESHOLD_FOR_LINKING (vector axis)")
    print(f"{'#' * 100}")
    threshold_rows = [
        run(f"thr={t}", SIMILARITY_THRESHOLD_FOR_LINKING=t)
        for t in [0.55, 0.65, 0.70, 0.75, 0.80, 0.85]
    ]
    print_table("vector similarity threshold", SWEEP_COLUMNS, [row_columns(r) for r in threshold_rows])
    report_movement(threshold_rows, "vector_hints", "vector hints")

    print(f"\n{'#' * 100}")
    print("  MAX_CANDIDATES_PER_MEMORY (vector axis)")
    print(f"{'#' * 100}")
    max_cand_rows = [
        run(f"maxCand={m}", MAX_CANDIDATES_PER_MEMORY=m)
        for m in [5, 10, 20, 40]
    ]
    print_table("vector candidate cap", SWEEP_COLUMNS, [row_columns(r) for r in max_cand_rows])
    report_movement(max_cand_rows, "vector_hints", "vector hints")

    print(f"\n{'#' * 100}")
    print("  ENTITY_SIMILARITY_FLOOR (entity axis)")
    print(f"{'#' * 100}")
    floor_rows = [
        run(f"floor={f}", ENTITY_SIMILARITY_FLOOR=f)
        for f in [0.0, 0.30, 0.45, 0.55, 0.65, 0.75]
    ]
    print_table("entity embedding floor", SWEEP_COLUMNS, [row_columns(r) for r in floor_rows])
    report_movement(floor_rows, "entity_hints", "entity hints")

    print(f"\n{'#' * 100}")
    print("  TFIDF_SIMILARITY_THRESHOLD and TFIDF_MAX_CANDIDATES")
    print(f"{'#' * 100}")
    tfidf_rows = [
        run(f"tfidfThr={t}", TFIDF_SIMILARITY_THRESHOLD=t)
        for t in [0.10, 0.15, 0.20, 0.25, 0.35]
    ] + [
        run(f"tfidfMax={m}", TFIDF_MAX_CANDIDATES=m)
        for m in [3, 5, 10, 25]
    ]
    print_table("TF-IDF floor and cap", SWEEP_COLUMNS, [row_columns(r) for r in tfidf_rows])
    report_movement(tfidf_rows[:5], "tfidf_hints", "tfidf hints (threshold)")
    report_movement(tfidf_rows[5:], "tfidf_hints", "tfidf hints (cap)")

    print(f"\n{'#' * 100}")
    print("  combined configurations")
    print(f"{'#' * 100}")
    combined_rows = [
        run("current"),
        run("tight: thr .80/floor .65", SIMILARITY_THRESHOLD_FOR_LINKING=0.80, ENTITY_SIMILARITY_FLOOR=0.65),
        run("loose: thr .65/floor .40", SIMILARITY_THRESHOLD_FOR_LINKING=0.65, ENTITY_SIMILARITY_FLOOR=0.40),
        run("wide: thr .65/floor .40/maxCand 40",
            SIMILARITY_THRESHOLD_FOR_LINKING=0.65, ENTITY_SIMILARITY_FLOOR=0.40, MAX_CANDIDATES_PER_MEMORY=40),
        run("no floor: floor 0.0", ENTITY_SIMILARITY_FLOOR=0.0),
        run("no tfidf: thr 1.01", TFIDF_SIMILARITY_THRESHOLD=1.01),
        run("entity only: thr 1.01/tfidf 1.01", SIMILARITY_THRESHOLD_FOR_LINKING=1.01, TFIDF_SIMILARITY_THRESHOLD=1.01),
    ]
    print_table("combined configurations", SWEEP_COLUMNS, [row_columns(r) for r in combined_rows])
    report_movement(combined_rows, "hints_total", "total hints")

    print(f"\n{'#' * 100}")
    print("  descriptive analyses (not swept)")
    print(f"{'#' * 100}")
    analyze_discovery_gap(dataset, baseline_constants)
    analyze_segment_colocation(dataset, baseline_constants)
    analyze_entity_fanout(dataset, entity_names)

    if args.save or args.out:
        save_output(
            harness_name="linking_candidate_tuning",
            json_data={
                "user_id": user_id,
                "corpus": {
                    "active_memories": n,
                    "entities_with_links": len(dataset.entity_index),
                    "junction_links": junction_links,
                    "segments": len(dataset.segment_index),
                },
                "production_constants": baseline_constants,
                "sample_size": len(source_indices),
                "rows": [row.__dict__ for row in all_rows],
            },
            out_dir=args.out,
        )

    if not verify_constants_restored(baseline_constants):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
