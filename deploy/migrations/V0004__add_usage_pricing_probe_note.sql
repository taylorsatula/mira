-- store: postgres
-- notice: Adds one optional column to the price list so a later version can
-- record why a price changed. Nothing is deleted and no prices change.
ALTER TABLE usage_pricing ADD COLUMN qa_probe_note text;
