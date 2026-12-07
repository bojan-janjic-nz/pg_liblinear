-- complain if script is sourced in psql, rather than via CREATE EXTENSION
\echo Use "CREATE EXTENSION pg_liblinear" to load this file. \quit

CREATE TYPE pg_liblinear_model AS (
    format_version  integer,
    feature_count   integer,
    coefficients    double precision[],
    intercept       double precision,
    bias_value      double precision,
    negative_label  smallint,
    positive_label  smallint
);

CREATE FUNCTION pg_liblinear_train(
    labels   smallint[],
    features double precision[]
)
RETURNS pg_liblinear_model
AS 'MODULE_PATHNAME', 'pg_liblinear_train'
LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION pg_liblinear_train_balanced(
    labels   smallint[],
    features double precision[]
)
RETURNS pg_liblinear_model
AS 'MODULE_PATHNAME', 'pg_liblinear_train_balanced'
LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION pg_liblinear_predict_probability(
    model    pg_liblinear_model,
    features double precision[]
)
RETURNS double precision
AS 'MODULE_PATHNAME', 'pg_liblinear_predict_probability'
LANGUAGE C STRICT IMMUTABLE PARALLEL SAFE;