CREATE FUNCTION pg_liblinear_train_balanced(
    labels   smallint[],
    features double precision[]
)
RETURNS pg_liblinear_model
AS 'MODULE_PATHNAME', 'pg_liblinear_train_balanced'
LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;