-- The same collection can have different dictionary keys across SSTs.
CREATE TABLE json2_collection_counts (
    "data" JSON2(max_auto_expanded_paths = 0, commit.collection String),
    ts TIMESTAMP TIME INDEX
) WITH ('append_mode' = 'true', 'sst_format' = 'flat');

INSERT INTO json2_collection_counts VALUES
    ('{"commit":{"collection":"post"}}', 1),
    ('{"commit":{"collection":"like"}}', 2),
    ('{}', 3);

ADMIN FLUSH_TABLE('json2_collection_counts');

INSERT INTO json2_collection_counts VALUES
    ('{"commit":{"collection":"like"}}', 4),
    ('{"commit":{"collection":"post"}}', 5),
    (NULL, 6),
    ('{"commit":{"collection":"like"}}', 7);

SELECT data.commit.collection AS event, count(*) AS n
FROM json2_collection_counts GROUP BY event ORDER BY event NULLS LAST;

ADMIN FLUSH_TABLE('json2_collection_counts');

SELECT data.commit.collection AS event, count(*) AS n
FROM json2_collection_counts GROUP BY event ORDER BY event NULLS LAST;

DROP TABLE json2_collection_counts;
