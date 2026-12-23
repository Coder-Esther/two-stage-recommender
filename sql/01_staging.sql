-- Staging: the raw files as tables, with no cleaning.
-- The schema is written out because auto-detection could choose different types
-- for another category. A value that doesn't fit its type stops the build.
-- A key that is missing altogether becomes NULL, so the tests check for NULLs.
CREATE SCHEMA staging;

CREATE TABLE staging.reviews AS
SELECT *
FROM read_json(
    getvariable('reviews_path'),
    format = 'newline_delimited',
    columns = {
        user_id: 'VARCHAR',
        parent_asin: 'VARCHAR',
        asin: 'VARCHAR',
        timestamp: 'BIGINT',
        rating: 'DOUBLE',
        title: 'VARCHAR',
        text: 'VARCHAR',
        verified_purchase: 'BOOLEAN',
        helpful_vote: 'BIGINT'
    }
);

-- Image and video links are skipped: no planned stage uses them.
CREATE TABLE staging.items AS
SELECT *
FROM read_json(
    getvariable('items_path'),
    format = 'newline_delimited',
    columns = {
        parent_asin: 'VARCHAR',
        main_category: 'VARCHAR',
        title: 'VARCHAR',
        store: 'VARCHAR',
        features: 'VARCHAR[]',
        description: 'VARCHAR[]',
        categories: 'VARCHAR[]',
        details: 'JSON',
        price: 'VARCHAR',  -- a few prices are text, such as 'from 70.61'
        average_rating: 'DOUBLE',
        rating_number: 'BIGINT'
    }
);
