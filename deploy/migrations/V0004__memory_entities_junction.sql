-- store: postgres
-- notice: Moves the links between memories and the entities they mention
-- into their own table. Each memory keeps pointing at the same entities,
-- with the timestamp of the memory it came from. Nothing is deleted.
-- expand-contract: contract-for V0004
CREATE TABLE IF NOT EXISTS memory_entities (
    memory_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    entity_id UUID NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (memory_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_memory_entities_entity ON memory_entities(entity_id, memory_id);

-- Backfill: uuid-shaped elements whose entity exists and belongs to the same
-- user. Malformed ids and links to missing entities are skipped, so a stray
-- entry in the old list cannot abort the step. Duplicate (memory, entity)
-- pairs collapse to one row. The guard keeps a second run of this step (a
-- manual repair, an adoption triage) from dying on the column this same step
-- drops.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'memories'
          AND column_name = 'entity_links'
    ) THEN
        INSERT INTO memory_entities (memory_id, entity_id, user_id, created_at)
        SELECT DISTINCT ON (m.id, (el->>'uuid')::uuid)
               m.id, (el->>'uuid')::uuid, m.user_id, m.created_at
        FROM memories m
        CROSS JOIN LATERAL jsonb_array_elements(COALESCE(m.entity_links, '[]'::jsonb)) AS el
        WHERE (el->>'uuid') ~ '^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
          AND EXISTS (
              SELECT 1 FROM entities e
              WHERE e.id = (el->>'uuid')::uuid AND e.user_id = m.user_id
          )
        ON CONFLICT DO NOTHING;
    END IF;
END
$$;

-- link_count's basis changes with this step: it was bumped +1 per JSONB add,
-- which the non-idempotent old path inflated whenever extraction re-ran on a
-- memory; from here it is the junction COUNT over non-archived memories. Resync
-- once so entities with no archive/merge traffic do not carry the inflation
-- forward. The predicate mirrors lt_memory/db_access.py:_recount_entity_link_counts;
-- the runtime twin's explicit updated_at bump is supplied here by the
-- entities_updated_at trigger, so the step itself never reads the clock.
UPDATE entities
SET link_count = (
    SELECT COUNT(*)
    FROM memory_entities me
    JOIN memories m ON m.id = me.memory_id
    WHERE me.entity_id = entities.id
      AND m.is_archived = FALSE
);

ALTER TABLE memories DROP COLUMN IF EXISTS entity_links;

ALTER TABLE memory_entities ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS memory_entities_user_policy ON memory_entities;
CREATE POLICY memory_entities_user_policy ON memory_entities
    FOR ALL TO mira_dbuser
    USING (user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid)
    WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid);

GRANT SELECT, INSERT, UPDATE, DELETE ON memory_entities TO mira_dbuser;
