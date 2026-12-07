
--Training
CREATE EXTENSION IF NOT EXISTS pg_liblinear;


CREATE TABLE IF NOT EXISTS public.pg_liblinear_models (
    model_name     text PRIMARY KEY,
    model          public.pg_liblinear_model NOT NULL,
    feature_names  text[] NOT NULL,
    training_split text NOT NULL CHECK (training_split = 'train'),
    trained_at     timestamptz NOT NULL DEFAULT current_timestamp,
    CHECK ((model).feature_count = cardinality(feature_names))
);

WITH training_arrays AS MATERIALIZED (
    SELECT array_agg(bankrupt ORDER BY row_id) AS labels,
           array_agg(
               ARRAY[
                   net_income_to_total_assets::double precision,
                   roa_a::double precision,
                   liability_to_equity::double precision,
                   equity_to_liability::double precision,
                   fixed_assets_to_assets::double precision,
                   cash_flow_to_total_assets::double precision,
                   cash_flow_to_equity::double precision,
                   total_expense_to_assets::double precision,
                   equity_to_long_term_liability::double precision,
                   long_term_liability_to_current_assets::double precision
               ] ORDER BY row_id
           ) AS features
    FROM public.input_variables
    WHERE split = 'train'
      AND NOT has_extreme_model_value
)
INSERT INTO public.pg_liblinear_models (
    model_name,
    model,
    feature_names,
    training_split
)
SELECT 'taiwan_bankruptcy_l2r_lr',
       public.pg_liblinear_train(labels, features),
       ARRAY[
           'net_income_to_total_assets',
           'roa_a',
           'liability_to_equity',
           'equity_to_liability',
           'fixed_assets_to_assets',
           'cash_flow_to_total_assets',
           'cash_flow_to_equity',
           'total_expense_to_assets',
           'equity_to_long_term_liability',
           'long_term_liability_to_current_assets'
       ]::text[],
       'train'
FROM training_arrays
ON CONFLICT (model_name) DO UPDATE
SET model = EXCLUDED.model,
    feature_names = EXCLUDED.feature_names,
    training_split = EXCLUDED.training_split,
    trained_at = current_timestamp;






















CREATE OR REPLACE VIEW public.pg_liblinear_taiwan_test_predictions AS
SELECT input.row_id,
       stored_model.model_name,
       input.bankrupt AS actual_label,
       public.pg_liblinear_predict_probability(
           stored_model.model,
           CASE
               -- The zero vector yields sigmoid(intercept) for quarantined rows.
               WHEN input.has_extreme_model_value THEN ARRAY[
                   0.0, 0.0, 0.0, 0.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 0.0
               ]::double precision[]
               ELSE ARRAY[
                   input.net_income_to_total_assets::double precision,
                   input.roa_a::double precision,
                   input.liability_to_equity::double precision,
                   input.equity_to_liability::double precision,
                   input.fixed_assets_to_assets::double precision,
                   input.cash_flow_to_total_assets::double precision,
                   input.cash_flow_to_equity::double precision,
                   input.total_expense_to_assets::double precision,
                   input.equity_to_long_term_liability::double precision,
                   input.long_term_liability_to_current_assets::double precision
               ]::double precision[]
           END
       ) AS bankruptcy_probability,
       input.has_extreme_source_value,
       input.has_extreme_model_value
FROM public.input_variables AS input
JOIN public.pg_liblinear_models AS stored_model
    ON stored_model.model_name = 'taiwan_bankruptcy_l2r_lr'
WHERE input.split = 'test';

SELECT row_id,
       actual_label,
       has_extreme_source_value,
       has_extreme_model_value,
       bankruptcy_probability
FROM public.pg_liblinear_taiwan_test_predictions
WHERE model_name = 'taiwan_bankruptcy_l2r_lr'
ORDER BY row_id;

-- Classification metrics use a 0.5 probability threshold and the model's positive label.
CREATE OR REPLACE VIEW public.pg_liblinear_taiwan_test_confusion AS
SELECT stored_model.model_name,
       COUNT(prediction.row_id) AS test_rows,
       COUNT(prediction.row_id) FILTER (
           WHERE prediction.actual_label = (stored_model.model).positive_label
             AND prediction.bankruptcy_probability >= 0.5
       ) AS true_positives,
       COUNT(prediction.row_id) FILTER (
           WHERE prediction.actual_label = (stored_model.model).negative_label
             AND prediction.bankruptcy_probability < 0.5
       ) AS true_negatives,
       COUNT(prediction.row_id) FILTER (
           WHERE prediction.actual_label = (stored_model.model).negative_label
             AND prediction.bankruptcy_probability >= 0.5
       ) AS false_positives,
       COUNT(prediction.row_id) FILTER (
           WHERE prediction.actual_label = (stored_model.model).positive_label
             AND prediction.bankruptcy_probability < 0.5
       ) AS false_negatives
FROM public.pg_liblinear_models AS stored_model
LEFT JOIN public.pg_liblinear_taiwan_test_predictions AS prediction
    ON prediction.model_name = stored_model.model_name
GROUP BY stored_model.model_name,
         (stored_model.model).negative_label,
         (stored_model.model).positive_label;

-- ROC AUC uses average ranks so tied prediction probabilities are handled correctly.
CREATE OR REPLACE VIEW public.pg_liblinear_taiwan_test_auc AS
WITH ranked_predictions AS (
    SELECT prediction.model_name,
           prediction.actual_label,
           (stored_model.model).positive_label AS positive_label,
           (stored_model.model).negative_label AS negative_label,
           RANK() OVER (
               PARTITION BY prediction.model_name
               ORDER BY prediction.bankruptcy_probability
           ) + (
               COUNT(*) OVER (
                   PARTITION BY prediction.model_name,
                                prediction.bankruptcy_probability
               ) - 1
           ) / 2.0 AS average_rank
    FROM public.pg_liblinear_taiwan_test_predictions AS prediction
    JOIN public.pg_liblinear_models AS stored_model
        ON stored_model.model_name = prediction.model_name
),
rank_totals AS (
    SELECT model_name,
           COUNT(*) FILTER (
               WHERE actual_label = positive_label
           ) AS positive_count,
           COUNT(*) FILTER (
               WHERE actual_label = negative_label
           ) AS negative_count,
           SUM(average_rank) FILTER (
               WHERE actual_label = positive_label
           ) AS positive_rank_sum
    FROM ranked_predictions
    GROUP BY model_name
)
SELECT model_name,
       ROUND(
           (positive_rank_sum - positive_count * (positive_count + 1) / 2.0)
               / NULLIF(positive_count * negative_count, 0),
           4
       ) AS roc_auc
FROM rank_totals;

CREATE OR REPLACE VIEW public.pg_liblinear_taiwan_test_summary AS
SELECT stored_model.model_name,
       stored_model.training_split,
       stored_model.trained_at,
       (stored_model.model).format_version AS model_format_version,
       (stored_model.model).feature_count AS feature_count,
       stored_model.feature_names,
       (stored_model.model).coefficients AS coefficients,
       (stored_model.model).intercept AS intercept,
       (stored_model.model).bias_value AS bias_value,
       (stored_model.model).negative_label AS negative_label,
       (stored_model.model).positive_label AS positive_label,
       confusion.test_rows,
       confusion.true_positives,
       confusion.true_negatives,
       confusion.false_positives,
       confusion.false_negatives,
       ROUND(
           100.0 * (confusion.true_positives + confusion.true_negatives)
               / NULLIF(confusion.test_rows, 0),
           2
       ) AS accuracy_pct,
       ROUND(
           100.0 * confusion.true_positives
               / NULLIF(confusion.true_positives + confusion.false_positives, 0),
           2
       ) AS precision_pct,
       ROUND(
           100.0 * confusion.true_positives
               / NULLIF(confusion.true_positives + confusion.false_negatives, 0),
           2
       ) AS recall_pct,
       ROUND(
           100.0 * confusion.true_negatives
               / NULLIF(confusion.true_negatives + confusion.false_positives, 0),
           2
       ) AS specificity_pct,
       ROUND(
           200.0 * confusion.true_positives
               / NULLIF(
                   2 * confusion.true_positives
                       + confusion.false_positives
                       + confusion.false_negatives,
                   0
               ),
           2
       ) AS f1_pct,
       auc.roc_auc
FROM public.pg_liblinear_models AS stored_model
JOIN public.pg_liblinear_taiwan_test_confusion AS confusion
    ON confusion.model_name = stored_model.model_name
JOIN public.pg_liblinear_taiwan_test_auc AS auc
    ON auc.model_name = stored_model.model_name
WHERE stored_model.model_name = 'taiwan_bankruptcy_l2r_lr';

SELECT summary.model_name,
       metrics.statistic,
       metrics.value
FROM public.pg_liblinear_taiwan_test_summary AS summary
CROSS JOIN LATERAL jsonb_each(to_jsonb(summary) - 'model_name')
    AS metrics(statistic, value)
ORDER BY summary.model_name,
         metrics.statistic;