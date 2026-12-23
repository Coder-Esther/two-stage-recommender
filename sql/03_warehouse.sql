-- Warehouse: the tables that later stages read.
CREATE SCHEMA warehouse;

-- Both dates are global, so no training row is later than any validation or test
-- row. Splitting each user separately would not guarantee that.
CREATE TABLE warehouse.split_cutoffs AS
SELECT
    quantile_disc(reviewed_at, getvariable('train_fraction')) AS val_start,
    quantile_disc(reviewed_at, getvariable('train_val_fraction')) AS test_start
FROM clean.reviews;

-- rating is an outcome: it can be a training label, never an input feature for
-- the same row. Review text has the same problem, so it stays in clean.reviews.
CREATE TABLE warehouse.fact_interactions AS
SELECT
    user_id,
    item_id,
    reviewed_at,
    rating,
    verified_purchase,
    -- "<" puts rows that share a timestamp on the same side of a cut-off.
    CASE
        WHEN reviewed_at < val_start THEN 'train'
        WHEN reviewed_at < test_start THEN 'val'
        ELSE 'test'
    END AS split
FROM clean.reviews
CROSS JOIN warehouse.split_cutoffs;

-- first_split = 'train' means a user or item is known to a model fitted on train.
-- No review counts here: a count over all dates would include the future.
CREATE TABLE warehouse.dim_users AS
SELECT
    user_id,
    min(reviewed_at) AS first_seen_at,
    arg_min(split, reviewed_at) AS first_split
FROM warehouse.fact_interactions
GROUP BY user_id;

CREATE TABLE warehouse.dim_items AS
WITH first_seen AS (
    SELECT
        item_id,
        min(reviewed_at) AS first_seen_at,
        arg_min(split, reviewed_at) AS first_split
    FROM warehouse.fact_interactions
    GROUP BY item_id
)
SELECT
    items.parent_asin AS item_id,
    items.main_category,
    items.title,
    items.store,
    items.features,
    items.description,
    items.categories,
    -- Merging a null removes the key. These fields describe the item on the day
    -- the data was collected, so they reveal the future to a training row.
    json_merge_patch(
        items.details,
        '{"Is Discontinued By Manufacturer": null, "Best Sellers Rank": null}'
    ) AS details,
    first_seen.first_seen_at,  -- NULL for items that nobody reviewed
    first_seen.first_split
FROM staging.items AS items
LEFT JOIN first_seen ON first_seen.item_id = items.parent_asin;

-- LEAKY: values as they stood when the data was collected in 2023.
-- Fine for exploring. Never use them as model features.
CREATE TABLE warehouse.snapshot_items AS
SELECT
    parent_asin AS item_id,
    average_rating,
    rating_number,
    -- '—' means no price, and 'from 70.61' is the lowest price of several variants.
    -- Any other text still fails the CAST, so new surprises are not hidden.
    CAST(nullif(replace(price, 'from ', ''), '—') AS DOUBLE) AS price,
    details ->> '$."Is Discontinued By Manufacturer"' AS is_discontinued,
    details ->> '$."Best Sellers Rank"' AS best_sellers_rank
FROM staging.items;

-- LEAKY: votes keep arriving after a review is posted.
CREATE TABLE warehouse.snapshot_reviews AS
SELECT user_id, item_id, helpful_vote
FROM clean.reviews;
