-- store: postgres
-- notice: Updates working-style evaluation labels and resets prior automatic directives so Mira starts fresh without carry-over friction.

DELETE FROM persona_signals
WHERE outcome NOT IN ('resonated', 'helped', 'opportunity', 'friction', 'directive_drag', 'neutral');

ALTER TABLE persona_signals
    DROP CONSTRAINT IF EXISTS persona_signals_outcome_check;

ALTER TABLE persona_signals
    ADD CONSTRAINT persona_signals_outcome_check
    CHECK (outcome IN ('resonated', 'helped', 'opportunity', 'friction', 'directive_drag', 'neutral'));

DO $$
DECLARE
    rec RECORD;
    new_rev_id UUID;
    next_rev_num INTEGER;
BEGIN
    FOR rec IN
        SELECT ps.user_id, ps.current_revision_id
        FROM persona_state ps
        JOIN persona_revisions pr ON pr.id = ps.current_revision_id
        WHERE pr.source = 'automatic'
          AND length(trim(pr.directives)) > 0
    LOOP
        SELECT COALESCE(MAX(revision_number), 0) + 1
        INTO next_rev_num
        FROM persona_revisions
        WHERE user_id = rec.user_id;

        INSERT INTO persona_revisions (
            user_id, revision_number, directives, source, parent_revision_id
        )
        VALUES (
            rec.user_id, next_rev_num, '', 'rollback', rec.current_revision_id
        )
        RETURNING id INTO new_rev_id;

        UPDATE persona_state
        SET current_revision_id = new_rev_id
        WHERE user_id = rec.user_id;
    END LOOP;
END $$;
