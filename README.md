# pg_liblinear

`pg_liblinear` is a standalone PostgreSQL extension for in-memory binary logistic-regression training with LIBLINEAR's `L2R_LR` solver. It does not modify `pg_la` or the governed feature-engineering workflow.

## Build and install

Install the PostgreSQL server development files, LIBLINEAR development and runtime libraries, and the C++ runtime. On Debian/Ubuntu, the LIBLINEAR packages are `liblinear-dev` and `liblinear4`.

```sh
make
sudo make install
```

Then create the extension in the target database:

```sql
CREATE EXTENSION pg_liblinear;
```

For an existing 1.0 installation, upgrade the extension after installing 1.1:

```sql
ALTER EXTENSION pg_liblinear UPDATE TO '1.1';
```

The PGXS build links the LIBLINEAR shared library, `libstdc++`, and `libm`. The matching LIBLINEAR runtime library must be available to the PostgreSQL server at runtime.

## API

`pg_liblinear_train(labels smallint[], features double precision[])` takes a one-dimensional array of binary labels and a dense two-dimensional feature array. It requires equal row counts, non-null finite values, and both labels `0` and `1`; it trains with `L2R_LR`, `C = 1`, and `eps = 0.01` without class weighting. `pg_liblinear_train_balanced(labels, features)` uses the same solver settings and balanced class weights `n / (2 * class_count)` for labels `0` and `1`, matching the usual `class_weight = 'balanced'` convention. Both functions return a `pg_liblinear_model` composite containing format version, feature count, coefficients oriented toward class `1`, intercept, bias value, and class labels.

`pg_liblinear_predict_probability(model, features)` returns the probability of class `1`. The prediction vector must use the training feature order and match the stored model width. Store that order alongside the model, as shown in `examples/taiwan_bankruptcy_train_test.sql`.

Training arrays and LIBLINEAR's problem representation are held in backend memory. This is a batch MVP for datasets that fit comfortably in memory; it is not streaming and makes no guaranteed millions-of-rows claim. The example uses `split = 'train'` for fitting and `split = 'test'` only for holdout scoring. The API itself accepts arrays built from caller-owned custom splits.