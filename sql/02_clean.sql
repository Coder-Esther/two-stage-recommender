-- Clean: one row per user and item, with readable timestamps.
CREATE SCHEMA clean;

CREATE TABLE clean.reviews AS
SELECT
    user_id,
    -- parent_asin groups the colours and sizes of one product. We recommend
    -- products, and the metadata file is keyed on it too.
    parent_asin AS item_id,
    asin AS variant_id,
    epoch_ms(timestamp) AS reviewed_at,  -- raw value is UTC milliseconds
    rating,
    title,
    text,
    verified_purchase,
    helpful_vote
FROM staging.reviews
-- Keep the earliest review: that is when the user first interacted with the item.
-- The columns after timestamp only break ties. Without them DuckDB could keep a
-- different row on each run.
QUALIFY row_number() OVER (
    PARTITION BY user_id, parent_asin
    ORDER BY timestamp, asin, rating, title, text, verified_purchase, helpful_vote
) = 1;
