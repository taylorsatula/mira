-- store: postgres
-- notice: Memories now track how often they were actually used, and remember
-- which ones a newer memory replaced. A few links left pointing at deleted
-- memories are cleaned up. Nothing you wrote is deleted.
-- expand-contract: contract-for V0005

-- The rename replaces mention_count, whose only writer was an unprompted touch
-- call that fired on 0.3% of turns, with uptake_count, written by every path
-- that actually uses a memory. Counts carry forward because uptake is the
-- superset of mention. expand-contract names this step because the replacement
-- column and the contract land together: mira update stops the service before
-- running the chain, and the boot gate refuses to serve a tree whose last step
-- is not in the database's ledger, so no code version ever reads the other
-- shape. Guarded so a re-run after a partial apply is a no-op.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'memories'
          AND column_name = 'mention_count'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'memories'
          AND column_name = 'uptake_count'
    ) THEN
        ALTER TABLE memories RENAME COLUMN mention_count TO uptake_count;
    END IF;
END
$$;

-- Consecutive surfacings with no uptake. Bumped by exposure, cleared only by
-- uptake; divides the earned lifetime so an ignored memory leaves relevance
-- faster than one that was never surfaced at all.
ALTER TABLE memories ADD COLUMN IF NOT EXISTS ignored_streak INTEGER NOT NULL DEFAULT 0;

-- A memory a newer one replaced. Read once, inside the scoring formula, where
-- it caps the score below both the surfacing floor and the silt floor.
ALTER TABLE memories ADD COLUMN IF NOT EXISTS superseded BOOLEAN NOT NULL DEFAULT FALSE;

-- Carry legacy supersedes links onto the flag before any code stops writing
-- them. Four active rows are decisive under the old 0.3x penalty.
UPDATE memories
SET superseded = TRUE
WHERE is_archived = FALSE
  AND EXISTS (
      SELECT 1
      FROM jsonb_array_elements(COALESCE(inbound_links, '[]'::jsonb)) AS l
      WHERE l->>'type' = 'supersedes'
  );

-- Link entries whose counterparty row no longer exists (deleted memories) can
-- never be traversed and would surface as bare ids. The previous attempt to
-- clear these filtered on elem->>'link_type' while the stored key is 'type',
-- so it matched nothing; this one filters on the same key the readers use.
UPDATE memories m
SET
    outbound_links = COALESCE((
        SELECT jsonb_agg(elem)
        FROM jsonb_array_elements(COALESCE(m.outbound_links, '[]'::jsonb)) AS elem
        WHERE EXISTS (SELECT 1 FROM memories t WHERE t.id::text = elem->>'uuid')
    ), '[]'::jsonb),
    inbound_links = COALESCE((
        SELECT jsonb_agg(elem)
        FROM jsonb_array_elements(COALESCE(m.inbound_links, '[]'::jsonb)) AS elem
        WHERE EXISTS (SELECT 1 FROM memories t WHERE t.id::text = elem->>'uuid')
    ), '[]'::jsonb)
WHERE EXISTS (
    SELECT 1
    FROM jsonb_array_elements(
        COALESCE(m.outbound_links, '[]'::jsonb) || COALESCE(m.inbound_links, '[]'::jsonb)
    ) AS elem
    WHERE NOT EXISTS (SELECT 1 FROM memories t WHERE t.id::text = elem->>'uuid')
);
