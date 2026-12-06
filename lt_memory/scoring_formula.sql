-- ============================================================================
-- LT_MEMORY IMPORTANCE SCORING FORMULA
-- ============================================================================
-- One expression, interpolated by lt_memory/db_access.py:_load_scoring_formula
-- into "SET importance_score = <formula>". Aliases: m (memories), u (users),
-- joined on m.user_id = u.id. No trailing semicolon.
--
-- The score is the product of three questions, then two overrides:
--
--   STANDING   0.50 + 0.50 * ln(1+U) / (ln(1+U) + 2.5)
--              how much has this memory proven itself in real conversation.
--              U = 0.15 * access_count + 1.0 * uptake_count: being surfaced
--              counts for a little, being used counts for a lot.
--
--   VITALITY   max(D_phys, W_bond), both in (0, 1]
--              D_phys = exp(-(t / tau_eff)^2.2), a Weibull survival curve:
--              flat at t=0, steepening, and reaching true zero. t is idle
--              ACTIVITY days, tau = 25 + 125 * ln(1+U)/(ln(1+U)+3), and
--              tau_eff divides tau by (1 + 0.15 * ignored_streak) so an
--              ignored memory leaves relevance sooner than one never shown.
--              W_bond is borrowed warmth: 0.55 * the strongest D_phys among
--              this memory's non-archived, non-superseded 1-hop neighbors.
--
--   CALENDAR   1.0, raised by an upcoming happens_at and lowered as it passes;
--              multiplied by a 5-day linear trailoff after expires_at.
--
--   SUPERSEDED a flag, read here and nowhere else: the score is capped at
--              0.05 so the memory stops surfacing (floor 0.10) and enters the
--              silt floor (0.12) for the curator to fold or archive.
--
--   EXPIRED    more than 5 calendar days past expires_at: exactly 0.
--
-- W_bond reads each neighbor's OWN decay, never nb.importance_score.
-- FALSIFICATION-HOOK: reading the neighbor's stored score instead would make
-- the result depend on which rows the sweep had already rewritten, so a
-- closing chapter could never fall together in one pass.
--
-- Decay runs on activity days so a vacation does not age memory; deadlines run
-- on calendar days because the world does not pause.
-- ============================================================================

ROUND(CAST(
    CASE
        WHEN m.expires_at IS NOT NULL
             AND EXTRACT(EPOCH FROM (NOW() - m.expires_at)) / 86400.0 > 5.0 THEN 0.0
        ELSE
            (
                SELECT
                    CASE WHEN m.superseded THEN LEAST(scored.i, 0.05) ELSE scored.i END
                FROM (
                    SELECT LEAST(1.0, GREATEST(0.0,
                        -- STANDING
                        (0.50 + 0.50 * core.lu / (core.lu + 2.5))
                        -- VITALITY
                        * GREATEST(core.phys, warmth.warm)
                        -- CALENDAR: happens_at proximity
                        * (CASE
                               WHEN m.happens_at IS NULL THEN 1.0
                               WHEN m.happens_at >= NOW() THEN
                                   CASE
                                       WHEN EXTRACT(EPOCH FROM (m.happens_at - NOW())) / 86400.0 <= 1.0 THEN 2.0
                                       WHEN EXTRACT(EPOCH FROM (m.happens_at - NOW())) / 86400.0 <= 7.0 THEN 1.5
                                       WHEN EXTRACT(EPOCH FROM (m.happens_at - NOW())) / 86400.0 <= 14.0 THEN 1.2
                                       ELSE 1.0
                                   END
                               WHEN EXTRACT(EPOCH FROM (NOW() - m.happens_at)) / 86400.0 <= 45.0 THEN
                                   0.5 + 0.5 * (1.0 - EXTRACT(EPOCH FROM (NOW() - m.happens_at)) / 86400.0 / 45.0)
                               ELSE 0.5
                           END)
                        -- CALENDAR: 5-day trailoff after the deadline
                        * (CASE
                               WHEN m.expires_at IS NOT NULL AND m.expires_at < NOW() THEN
                                   GREATEST(0.0, 1.0 - EXTRACT(EPOCH FROM (NOW() - m.expires_at)) / 86400.0 / 5.0)
                               ELSE 1.0
                           END)
                    )) AS i
                    FROM (
                        SELECT
                            LN(1.0 + use.value) AS lu,
                            EXP(-POWER(
                                GREATEST(0.0,
                                    u.cumulative_activity_days
                                    - COALESCE(m.activity_days_at_last_access, m.activity_days_at_creation, 0))
                                -- t / tau_eff, where tau_eff = tau / (1 + 0.15 * ignored_streak)
                                * (1.0 + 0.15 * GREATEST(0, m.ignored_streak))
                                / (25.0 + 125.0 * LN(1.0 + use.value) / (LN(1.0 + use.value) + 3.0))
                            , 2.2)) AS phys
                        FROM (SELECT 0.15 * m.access_count + 1.0 * m.uptake_count AS value) AS use
                    ) AS core
                    CROSS JOIN LATERAL (
                        SELECT 0.55 * COALESCE(MAX(EXP(-POWER(
                            GREATEST(0.0,
                                u.cumulative_activity_days
                                - COALESCE(nb.activity_days_at_last_access, nb.activity_days_at_creation, 0))
                            * (1.0 + 0.15 * GREATEST(0, nb.ignored_streak))
                            / (25.0 + 125.0 * LN(1.0 + nb_use.value) / (LN(1.0 + nb_use.value) + 3.0))
                        , 2.2))), 0.0) AS warm
                        FROM jsonb_array_elements(
                                 COALESCE(m.inbound_links, '[]'::jsonb)
                                 || COALESCE(m.outbound_links, '[]'::jsonb)
                             ) AS link
                        JOIN memories nb
                          ON nb.id::text = link->>'uuid'
                         AND nb.user_id = m.user_id
                         AND nb.id <> m.id
                         AND nb.is_archived = FALSE
                         AND nb.superseded = FALSE
                        CROSS JOIN LATERAL (
                            SELECT 0.15 * nb.access_count + 1.0 * nb.uptake_count AS value
                        ) AS nb_use
                    ) AS warmth
                ) AS scored
            )
    END
AS NUMERIC), 3)
