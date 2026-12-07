CREATE EXTENSION pg_liblinear;

SELECT format_version,
       feature_count,
       cardinality(coefficients) AS coefficient_count,
       bias_value,
       negative_label,
       positive_label
FROM pg_liblinear_train(
    ARRAY[0, 0, 1, 1]::smallint[],
    ARRAY[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]::double precision[]
);

SELECT pg_liblinear_train(
    ARRAY[0, 1]::smallint[],
    ARRAY[[0.0], [1.0], [2.0]]::double precision[]
);

SELECT pg_liblinear_train(
    ARRAY[0, 2]::smallint[],
    ARRAY[[0.0], [1.0]]::double precision[]
);

SELECT pg_liblinear_train(
    ARRAY[0, 1]::smallint[],
    ARRAY[0.0, 1.0]::double precision[]
);

SELECT pg_liblinear_train(
    ARRAY[0, 1]::smallint[],
    ARRAY[[0.0], [NULL::double precision]]::double precision[]
);

CREATE TEMP TABLE saved_model (
    model pg_liblinear_model NOT NULL
);

INSERT INTO saved_model
VALUES (
    pg_liblinear_train(
        ARRAY[0, 0, 1, 1]::smallint[],
        ARRAY[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]::double precision[]
    )
);

SELECT (model).feature_count AS feature_count,
       pg_liblinear_predict_probability(model, ARRAY[1.0, 1.0]) BETWEEN 0.0 AND 1.0 AS probability_in_range,
       pg_liblinear_predict_probability(model, ARRAY[1.0, 1.0]) >
           pg_liblinear_predict_probability(model, ARRAY[0.0, 0.0]) AS positive_class_ordered
FROM saved_model;

WITH sample AS MATERIALIZED (
    SELECT row_id,
           CASE WHEN row_id = 20 THEN 1 ELSE 0 END::smallint AS label,
           ARRAY[0.0]::double precision[] AS features
    FROM generate_series(1, 20) AS rows(row_id)
), arrays AS (
    SELECT array_agg(label ORDER BY row_id) AS labels,
           array_agg(features ORDER BY row_id) AS features
    FROM sample
), trained AS (
    SELECT pg_liblinear_train(labels, features) AS unweighted_model,
           pg_liblinear_train_balanced(labels, features) AS balanced_model
    FROM arrays
)
SELECT pg_liblinear_predict_probability(unweighted_model, ARRAY[0.0]) < 0.5
           AS unweighted_below_half,
       pg_liblinear_predict_probability(balanced_model, ARRAY[0.0]) >
           pg_liblinear_predict_probability(unweighted_model, ARRAY[0.0])
           AS balanced_raises_minority_score
FROM trained;

SELECT pg_liblinear_predict_probability(model, ARRAY[1.0])
FROM saved_model;

WITH sample AS MATERIALIZED (
    SELECT row_number AS row_id,
           (row_number % 2)::smallint AS label,
           ARRAY[
               (row_number % 2)::double precision,
               (row_number % 7)::double precision,
               (row_number % 11)::double precision,
               (row_number % 13)::double precision,
               (row_number % 17)::double precision,
               (row_number % 19)::double precision,
               (row_number % 23)::double precision,
               (row_number % 29)::double precision,
               (row_number % 31)::double precision,
               (row_number % 37)::double precision
           ] AS features
    FROM generate_series(1, 50000) AS sample_rows(row_number)
), arrays AS (
    SELECT array_agg(label ORDER BY row_id) AS labels,
           array_agg(features ORDER BY row_id) AS features
    FROM sample
), trained AS MATERIALIZED (
    SELECT pg_liblinear_train(labels, features) AS model
    FROM arrays
)
SELECT (model).feature_count AS feature_count,
       cardinality((model).coefficients) AS coefficient_count
FROM trained;

DROP TABLE saved_model;

DROP EXTENSION pg_liblinear;