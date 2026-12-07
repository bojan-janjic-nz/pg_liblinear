#include "postgres.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "access/htup_details.h"
#include "catalog/pg_type.h"
#include "fmgr.h"
#include "funcapi.h"
#include "utils/array.h"
#include "utils/lsyscache.h"

#include <linear.h>

PG_MODULE_MAGIC_EXT(
    .name = "pg_liblinear",
    .version = "1.1"
);

PG_FUNCTION_INFO_V1(pg_liblinear_train);
PG_FUNCTION_INFO_V1(pg_liblinear_train_balanced);
PG_FUNCTION_INFO_V1(pg_liblinear_predict_probability);

static void
pg_liblinear_silent_print(const char *message)
{
    (void) message;
}

static Datum
pg_liblinear_train_internal(FunctionCallInfo fcinfo, bool balanced)
{
    ArrayType *labels_array = PG_GETARG_ARRAYTYPE_P(0);
    ArrayType *features_array = PG_GETARG_ARRAYTYPE_P(1);
    Datum *label_datums;
    Datum *feature_datums;
    bool *label_nulls;
    bool *feature_nulls;
    int16 label_typlen;
    bool label_typbyval;
    char label_typalign;
    int16 feature_typlen;
    bool feature_typbyval;
    char feature_typalign;
    int label_count;
    int feature_value_count;
    int row_count;
    int feature_count;
    int *feature_dimensions;
    int row;
    int column;
    int negative_count = 0;
    int positive_count = 0;
    int16 label;
    bool saw_negative = false;
    bool saw_positive = false;
    struct problem problem;
    struct parameter parameter;
    struct feature_node **problem_rows;
    struct feature_node *problem_nodes;
    Size node_stride;
    struct model **model_holder;
    Datum *result_holder;
    TupleDesc tuple_desc;
    Datum values[7];
    bool nulls[7] = {false, false, false, false, false, false, false};
    int model_label_0;
    int model_label_1;

    if (ARR_NDIM(labels_array) != 1)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("labels must be a one-dimensional array")));

    if (ARR_NDIM(features_array) != 2)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("features must be a two-dimensional array")));

    row_count = ARR_DIMS(features_array)[0];
    feature_count = ARR_DIMS(features_array)[1];
    if (row_count < 2 || feature_count < 1)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("training data must contain at least two rows and one feature")));

    if (feature_count > PG_INT32_MAX - 2)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("feature count is too large")));

    if (ARR_DIMS(labels_array)[0] != row_count)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("labels row count (%d) does not match feature matrix row count (%d)",
                        ARR_DIMS(labels_array)[0], row_count)));

    feature_dimensions = ARR_DIMS(features_array);
    feature_value_count = ArrayGetNItems(ARR_NDIM(features_array), feature_dimensions);
    get_typlenbyvalalign(INT2OID,
                         &label_typlen,
                         &label_typbyval,
                         &label_typalign);
    get_typlenbyvalalign(FLOAT8OID,
                         &feature_typlen,
                         &feature_typbyval,
                         &feature_typalign);

    deconstruct_array(labels_array,
                      INT2OID,
                      label_typlen,
                      label_typbyval,
                      label_typalign,
                      &label_datums,
                      &label_nulls,
                      &label_count);
    deconstruct_array(features_array,
                      FLOAT8OID,
                      feature_typlen,
                      feature_typbyval,
                      feature_typalign,
                      &feature_datums,
                      &feature_nulls,
                      &feature_value_count);

    if (label_count != row_count)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("labels row count does not match feature matrix row count")));

    for (row = 0; row < row_count; row++)
    {
        if (label_nulls != NULL && label_nulls[row])
            ereport(ERROR,
                    (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                     errmsg("labels must not contain NULL values")));

        label = DatumGetInt16(label_datums[row]);
        if (label == 0)
        {
            saw_negative = true;
            negative_count++;
        }
        else if (label == 1)
        {
            saw_positive = true;
            positive_count++;
        }
        else
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                     errmsg("labels must contain only 0 and 1")));
    }

    if (!saw_negative || !saw_positive)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("training labels must contain both 0 and 1")));

    for (row = 0; row < feature_value_count; row++)
    {
        double value;

        if (feature_nulls != NULL && feature_nulls[row])
            ereport(ERROR,
                    (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                     errmsg("features must not contain NULL values")));

        value = DatumGetFloat8(feature_datums[row]);
        if (!isfinite(value))
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                     errmsg("features must contain only finite values")));
    }

    node_stride = (Size) feature_count + 2;
    if ((Size) row_count > MaxAllocSize / node_stride / sizeof(*problem_nodes) ||
        (Size) row_count > MaxAllocSize / sizeof(*problem_rows))
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("training matrix is too large for an in-memory LIBLINEAR problem")));

    problem_rows = palloc(sizeof(*problem_rows) * row_count);
    problem_nodes = palloc(sizeof(*problem_nodes) * node_stride * row_count);
    problem.y = palloc(sizeof(*problem.y) * row_count);

    for (row = 0; row < row_count; row++)
    {
        problem_rows[row] = &problem_nodes[(Size) row * node_stride];
        problem.y[row] = (double) DatumGetInt16(label_datums[row]);

        for (column = 0; column < feature_count; column++)
        {
            struct feature_node *node = &problem_rows[row][column];

            node->index = column + 1;
            node->value = DatumGetFloat8(feature_datums[row * feature_count + column]);
        }

        problem_rows[row][feature_count].index = feature_count + 1;
        problem_rows[row][feature_count].value = 1.0;
        problem_rows[row][feature_count + 1].index = -1;
        problem_rows[row][feature_count + 1].value = 0.0;
    }

    problem.l = row_count;
    problem.n = feature_count + 1;
    problem.x = problem_rows;
    problem.bias = 1.0;

    memset(&parameter, 0, sizeof(parameter));
    parameter.solver_type = L2R_LR;
    parameter.eps = 0.01;
    parameter.C = 1.0;

    if (get_call_result_type(fcinfo, NULL, &tuple_desc) != TYPEFUNC_COMPOSITE)
        ereport(ERROR,
                (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
                 errmsg("pg_liblinear_train must return a composite model type")));
    tuple_desc = BlessTupleDesc(tuple_desc);

    model_holder = palloc0(sizeof(*model_holder));
    result_holder = palloc(sizeof(*result_holder));
    set_print_string_function(pg_liblinear_silent_print);

    PG_TRY();
    {
        const char *parameter_error;
        struct model *model;
        Datum *coefficient_datums;
        ArrayType *coefficients;
        HeapTuple tuple;

        if (balanced)
        {
            parameter.nr_weight = 2;
            parameter.weight_label = malloc(sizeof(*parameter.weight_label) * 2);
            parameter.weight = malloc(sizeof(*parameter.weight) * 2);
            if (parameter.weight_label == NULL || parameter.weight == NULL)
                ereport(ERROR,
                        (errcode(ERRCODE_OUT_OF_MEMORY),
                         errmsg("could not allocate LIBLINEAR class weights")));

            parameter.weight_label[0] = 0;
            parameter.weight_label[1] = 1;
            parameter.weight[0] = (double) row_count / (2.0 * negative_count);
            parameter.weight[1] = (double) row_count / (2.0 * positive_count);
        }

        parameter_error = check_parameter(&problem, &parameter);
        if (parameter_error != NULL)
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                     errmsg("LIBLINEAR rejected training parameters: %s", parameter_error)));

        *model_holder = train(&problem, &parameter);
        if (*model_holder == NULL)
            ereport(ERROR,
                    (errcode(ERRCODE_INTERNAL_ERROR),
                     errmsg("LIBLINEAR failed to produce a model")));

        model = *model_holder;
        if (model->nr_class != 2 || model->nr_feature != feature_count ||
            model->bias != 1.0)
            ereport(ERROR,
                    (errcode(ERRCODE_INTERNAL_ERROR),
                     errmsg("LIBLINEAR returned an incompatible binary model")));

        model_label_0 = model->label[0];
        model_label_1 = model->label[1];
        if (!((model_label_0 == 1 && model_label_1 == 0) ||
              (model_label_0 == 0 && model_label_1 == 1)))
            ereport(ERROR,
                    (errcode(ERRCODE_INTERNAL_ERROR),
                     errmsg("LIBLINEAR returned an unexpected class mapping")));

        coefficient_datums = palloc(sizeof(*coefficient_datums) * feature_count);
        for (column = 0; column < feature_count; column++)
        {
            double coefficient = model->w[column];

            if (model_label_0 == 0)
                coefficient = -coefficient;
            coefficient_datums[column] = Float8GetDatum(coefficient);
        }

        coefficients = construct_array(coefficient_datums,
                                       feature_count,
                                       FLOAT8OID,
                                       feature_typlen,
                                       feature_typbyval,
                                       feature_typalign);

        values[0] = Int32GetDatum(1);
        values[1] = Int32GetDatum(feature_count);
        values[2] = PointerGetDatum(coefficients);
        values[3] = Float8GetDatum(model->w[feature_count] *
                                   (model_label_0 == 0 ? -1.0 : 1.0));
        values[4] = Float8GetDatum(model->bias);
        values[5] = Int16GetDatum(0);
        values[6] = Int16GetDatum(1);

        tuple = heap_form_tuple(tuple_desc, values, nulls);
        *result_holder = HeapTupleGetDatum(tuple);
        free_and_destroy_model(model_holder);
    }
    PG_CATCH();
    {
        if (*model_holder != NULL)
            free_and_destroy_model(model_holder);
        destroy_param(&parameter);
        PG_RE_THROW();
    }
    PG_END_TRY();

    destroy_param(&parameter);
    return *result_holder;
}

Datum
pg_liblinear_train(PG_FUNCTION_ARGS)
{
    PG_RETURN_DATUM(pg_liblinear_train_internal(fcinfo, false));
}

Datum
pg_liblinear_train_balanced(PG_FUNCTION_ARGS)
{
    PG_RETURN_DATUM(pg_liblinear_train_internal(fcinfo, true));
}

Datum
pg_liblinear_predict_probability(PG_FUNCTION_ARGS)
{
    HeapTupleHeader model_header = PG_GETARG_HEAPTUPLEHEADER(0);
    ArrayType *features_array = PG_GETARG_ARRAYTYPE_P(1);
    Datum model_value;
    bool is_null;
    int model_format;
    int feature_count;
    ArrayType *coefficients_array;
    double intercept;
    double bias_value;
    int negative_label;
    int positive_label;
    int16 feature_typlen;
    bool feature_typbyval;
    char feature_typalign;
    Datum *coefficient_datums;
    bool *coefficient_nulls;
    int coefficient_count;
    Datum *feature_datums;
    bool *feature_nulls;
    int feature_value_count;
    int row;
    double score;
    double probability;

    model_value = GetAttributeByNum(model_header, 1, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model format version must not be NULL")));
    model_format = DatumGetInt32(model_value);

    model_value = GetAttributeByNum(model_header, 2, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model feature count must not be NULL")));
    feature_count = DatumGetInt32(model_value);

    model_value = GetAttributeByNum(model_header, 3, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model coefficients must not be NULL")));
    coefficients_array = DatumGetArrayTypeP(model_value);

    model_value = GetAttributeByNum(model_header, 4, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model intercept must not be NULL")));
    intercept = DatumGetFloat8(model_value);

    model_value = GetAttributeByNum(model_header, 5, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model bias value must not be NULL")));
    bias_value = DatumGetFloat8(model_value);

    model_value = GetAttributeByNum(model_header, 6, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model negative label must not be NULL")));
    negative_label = DatumGetInt16(model_value);

    model_value = GetAttributeByNum(model_header, 7, &is_null);
    if (is_null)
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("model positive label must not be NULL")));
    positive_label = DatumGetInt16(model_value);

    if (model_format != 1)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("unsupported pg_liblinear model format version: %d", model_format)));

    if (feature_count < 1 || negative_label != 0 || positive_label != 1 ||
        bias_value != 1.0 || !isfinite(intercept))
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("model metadata is invalid or unsupported")));

    if (ARR_NDIM(coefficients_array) != 1 ||
        ARR_DIMS(coefficients_array)[0] != feature_count)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("model coefficient count does not match model feature count")));

    if (ARR_NDIM(features_array) != 1)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("prediction features must be a one-dimensional array")));

    if (ARR_DIMS(features_array)[0] != feature_count)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("prediction feature width (%d) does not match model feature count (%d)",
                        ARR_DIMS(features_array)[0], feature_count)));

    get_typlenbyvalalign(FLOAT8OID,
                         &feature_typlen,
                         &feature_typbyval,
                         &feature_typalign);
    deconstruct_array(coefficients_array,
                      FLOAT8OID,
                      feature_typlen,
                      feature_typbyval,
                      feature_typalign,
                      &coefficient_datums,
                      &coefficient_nulls,
                      &coefficient_count);
    deconstruct_array(features_array,
                      FLOAT8OID,
                      feature_typlen,
                      feature_typbyval,
                      feature_typalign,
                      &feature_datums,
                      &feature_nulls,
                      &feature_value_count);

    if (coefficient_count != feature_count || feature_value_count != feature_count)
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("model coefficients and prediction features must match model width")));

    score = intercept;
    for (row = 0; row < feature_count; row++)
    {
        double coefficient;
        double feature;

        if ((coefficient_nulls != NULL && coefficient_nulls[row]) ||
            (feature_nulls != NULL && feature_nulls[row]))
            ereport(ERROR,
                    (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                     errmsg("model coefficients and prediction features must not contain NULL values")));

        coefficient = DatumGetFloat8(coefficient_datums[row]);
        feature = DatumGetFloat8(feature_datums[row]);
        if (!isfinite(coefficient) || !isfinite(feature))
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                     errmsg("model coefficients and prediction features must be finite")));

        score += coefficient * feature;
    }

    if (!isfinite(score))
        ereport(ERROR,
                (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
                 errmsg("model score is not finite")));

    if (score >= 0.0)
        probability = 1.0 / (1.0 + exp(-score));
    else
    {
        double exp_score = exp(score);

        probability = exp_score / (1.0 + exp_score);
    }

    PG_RETURN_FLOAT8(probability);
}