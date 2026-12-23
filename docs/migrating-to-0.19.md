> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6 and Claude Code/Claude Opus 5.6).

<!-- cspell:words centered dateutil dtype fetchone HSGP isoparse jaxlib LKJ noncentered onehot prob timedelta -->

# Upgrade to 0.19.8

These notes cover changes from 0.18.0 to 0.19.8. Python 3.14 remains the minimum. Review the changes that affect your project's models, data and figures.

## Changes in 0.19.8

The `io` and `all` extras drop `orjson` because [the affected releases can corrupt memory when writing JSON](https://github.com/advisories/GHSA-x24x-6cph-g679). Both extras still install `tabulate` for pandas' `to_markdown()`.

After updating your lockfile and syncing, check whether another dependency still installs `orjson`. Restart running Jupyter servers and kernels so they can use Python's standard `json` module. If your own code imports `orjson`, review those calls before upgrading. For example, `json.dumps()` returns text where `orjson.dumps()` returns bytes.

## Changes in 0.19.7

The base requirements move to ArviZ 1.4.0, including arviz-base, arviz-plots and arviz-stats, and PyArrow 27.0.0. The `jax` extra moves to JAX 0.12.2 and NumPyro 0.23.0, `boosting` and `boosting-cpu` to XGBoost 3.5.0, and `columnar` to pyreadstat 1.3.9. The library's own code is unchanged from 0.19.6.

ArviZ 1.4 corrects the quantiles behind `ess_tail`, the effective sample size in the tails of a distribution. With the default interval probability of 0.89, ArviZ 1.3 used the 11% and 89% quantiles. ArviZ 1.4 uses 5.5% and 94.5%, the ends of the interval. `write_diagnostics_summary` and `sampling_quality` read this value, so a fit near the threshold of 400 can pass where it failed before, or fail where it passed. Recalculate the diagnostics for stored fits before comparing them with new ones, and apply your project's fit-acceptance rules to the result.

`ess_tail` in `az.summary` now also follows the `ci_prob` argument. `get_summary_diagnostics` passes its `hdi_prob` argument to ArviZ, so changing that interval changes the reported `ess_tail`. The two gate helpers use `rcParams["stats.ci_prob"]`. Keep that setting the same across fits you compare. [arviz-stats 1.4.0 release notes](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.4.0)

XGBoost 3.5 uses one-hot splits by default for categorical features. Set `max_cat_to_onehot=4` to restore the previous behaviour. It also changes how several objectives estimate the intercept and curvature, removes the Poisson default for `max_delta_step`, and applies `scale_pos_weight` only to logistic objectives. Compare predictions and review tuned parameters for affected models. [XGBoost 3.5.0 release notes](https://xgboost.readthedocs.io/en/latest/changes/v3.5.0.html)

PyArrow 27 writes Parquet files with version 2 data pages by default. If other software reads your exports, check that it supports them, or pass `data_page_version="1.0"` when writing. [Arrow 27.0.0 release notes](https://arrow.apache.org/release/27.0.0.html)

JAX 0.12.2 changes the values that some random functions draw for a fixed key. It also always deletes input buffers marked for donation after execution. [JAX 0.12.2 release notes](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.2)

pyreadstat 1.3.9 gives each duplicated column name its own name and corrects the order of some labelled categories. Check imports that depend on either. [pyreadstat 1.3.9 release notes](https://github.com/Roche/pyreadstat/releases/tag/v1.3.9)

## Changes in 0.19.6

The base requirements move to PyMC 6.5.1 and h5netcdf 1.9.0.

PyMC 6.5.1 removes `drop_first` from `pm.gp.HSGP`. The shared `create_hsgp` factory still accepts it and preserves the retained basis and coefficient names for both centered and noncentered coefficients. Review direct PyMC calls that pass `drop_first` before upgrading. The patch also fixes internal constants that promoted some distribution and GP calculations from `float32` to `float64`. Check affected models using your project's stored-fit rules. [PyMC 6.5.1 release notes](https://github.com/pymc-devs/pymc/releases/tag/v6.5.1)

h5netcdf 1.9.0 caches variable and dimension metadata and fixes handling of nested groups in its legacy API. Check representative trace exports and reads as part of your project's upgrade. [h5netcdf 1.9.0 release notes](https://github.com/h5netcdf/h5netcdf/releases/tag/v1.9.0)

## Changes in 0.19.5

PyMC 6.5 uses PyTensor 3.4. The new rules for combining numeric types can turn a calculation that mixes integers and 32-bit floats into a 64-bit calculation. If your model uses `float32`, check the types of constants and arrays. PyMC also changes how it scales coefficients and interprets the length scale in `HSGPPeriodic`. The shared `build_hsgp_1d` helper uses `HSGP`. Check models that use `HSGPPeriodic` directly before reusing stored fits. See the [PyMC 6.5 release notes](https://github.com/pymc-devs/pymc/releases/tag/v6.5.0).

Scikit-learn 1.10 changes how its histogram gradient boosting models choose features at each split when `max_features < 1.0`. The same random seed can produce different trees. It also changes how `QuantileTransformer` estimates quantiles. Compare predictions and transformed inputs for affected pipelines. See the [scikit-learn 1.10 release notes](https://scikit-learn.org/stable/whats_new/v1.10.html#changed-models).

For projects using `columnar`, Polars 2.2 changes the string search functions `str.find` and `str.find_many` to return character positions. Check code that uses those positions as byte offsets. For example, in the UTF-8 string `£5`, the digit `5` has position 1 but byte offset 2. SQL `DELETE` now changes the table registered in the SQL context. See the [Polars 2.2 release notes](https://github.com/pola-rs/polars/releases/tag/py-2.2.0).

The design-token pin moves to `tokens/2026.3.8`. The colour file is unchanged from 0.19.4.

## Changes in 0.19.4

The base requirements move to PyMC 6.4.0, PyTensor 3.3.7 and pandas 3.1.1. The table below includes the other dependency changes. The build requirement moves from Hatchling 1.32.4 to 1.33.0.

PyMC 6.4 fixes forward sampling for LKJ correlation and covariance distributions with more than two dimensions, and their log-density normalization. Projects that use these distributions should review the fixes before comparing, resuming or reusing stored fits. PyMC also changes `find_MAP` and adds boundary-condition options to its Gaussian-process approximation. See the [PyMC 6.4 release notes](https://github.com/pymc-devs/pymc/releases/tag/v6.4.0). Library tests do not establish compatibility of a consuming project's saved models.

Pandas 3.1.1 fixes missing datetime values becoming Unix-epoch timestamps during conversion to Arrow timestamp types. It also fixes Arrow-backed forward and backward fill sharing data with the source, and compatibility with dateutil time zones. Review affected data conversions against the [pandas 3.1.1 release notes](https://pandas.pydata.org/docs/whatsnew/v3.1.1.html).

The design-token pin advances from `tokens/2026.3.4` to `tokens/2026.3.7`. The research colour file is unchanged between these tags, so this update introduces no further colour changes after 0.19.3.

## Changes in 0.19.3

Version 0.19.3 raised the base pandas minimum from 3.0.6 to 3.1.0 and the `columnar` Polars minimum from 2.0.0 to 2.1.0. Projects upgrading from 0.19.2 or earlier should also review the pandas 3.1 and Polars 2.1 behaviour changes below.

## Dependency minimums

The table lists the minimums that rose between 0.18.0 and 0.19.5. The `all` extra includes these requirements.

| Requirement        | Applies to                 | 0.18.0 minimum | 0.19.4 minimum | 0.19.5 minimum |
| ------------------ | -------------------------- | -------------- | -------------- | -------------- |
| azure-identity     | Base                       | 1.26.0         | 1.27.0         | 1.27.1         |
| azure-storage-blob | Base                       | 12.31.0        | 12.31.1        | 12.31.1        |
| h5netcdf           | Base                       | 1.8.1          | 1.8.2          | 1.8.3          |
| numba              | Base                       | 0.67.0         | 0.68.0         | 0.68.1         |
| numpy              | Base                       | 2.5.3          | 2.5.4          | 2.5.5          |
| pandas             | Base                       | 3.0.6          | 3.1.1          | 3.1.2          |
| pyarrow            | Base                       | 25.0.1         | 26.0.1         | 26.0.1         |
| pymc               | Base                       | 6.3.2          | 6.4.0          | 6.5.0          |
| pytensor           | Base                       | 3.3.3          | 3.3.7          | 3.4.1          |
| scikit-learn       | Base                       | 1.9.1          | 1.9.1          | 1.10.0         |
| xarray             | Base                       | 2026.9.0       | 2026.9.0       | 2026.12.0      |
| jupytext           | `notebook`                 | 1.19.6         | 1.19.6         | 1.19.8         |
| optuna             | `tuning`                   | 5.0.0          | 5.0.0          | 5.1.0          |
| optuna-integration | `tuning`                   | 5.0.0          | 5.0.0          | 5.1.0          |
| orjson             | `io`                       | 3.12.0         | 3.13.0         | 3.13.0         |
| jax                | `jax`                      | 0.11.2         | 0.12.0.1       | 0.12.1         |
| shap               | `boosting`, `boosting-cpu` | 0.52.0         | 0.54.1         | 0.54.1         |
| duckdb             | `columnar`                 | 1.5.6          | 2.0.0          | 2.0.1          |
| polars             | `columnar`                 | 1.44.2         | 2.1.0          | 2.2.0          |
| pyreadstat         | `columnar`                 | 1.3.6          | 1.3.7          | 1.3.8          |
| zarr               | `storage`                  | 3.4.0          | 3.4.2          | 3.4.2          |

PyMC 6.5 requires PyTensor below 3.5. PyTensor 3.4.1 limits Numba to 0.68.1, which requires NumPy below 2.6. [PyMC requirements](https://pypi.org/pypi/pymc/6.5.0/json) · [PyTensor requirements](https://pypi.org/pypi/pytensor/3.4.1/json) · [Numba requirements](https://pypi.org/pypi/numba/0.68.1/json)

## Changes to review in consuming projects

### Databases and data imports

Pandas 3.1 changes categorical inference in text and Excel readers: numeric and boolean values read with `dtype="category"` now produce numeric and boolean categories across engines. Read identifier columns as strings before converting to categories to preserve leading zeros. Numeric datetime and timedelta construction now defaults to microsecond resolution, or nanoseconds when the input precision requires it, rather than retaining the input unit. Review schemas, category labels and time calculations against the [pandas 3.1 release notes](https://pandas.pydata.org/docs/whatsnew/v3.1.0.html).

DuckDB 2.0 creates database files that DuckDB 1.x cannot read. Check shared database files and extensions before upgrading. Its Python relation API removes methods such as `rel.fetchone()`; connection methods have different rules. Review the [DuckDB migration guide](https://duckdb.org/docs/2.0/operations_manual/migration) and [Python migration guide](https://duckdb.org/docs/2.0/clients/python/migration).

Polars 2.0 changes SQL evaluation and numeric types, and reads Parquet enum columns as strings. Check the [Polars release notes](https://github.com/pola-rs/polars/releases/tag/py-2.0.0) against the project's queries, schemas and data exports.

Polars 2.1 also rejects mixed string and numeric arithmetic in eager operations. Cast operands explicitly where the project's intended conversion is clear. See the [Polars 2.1 release notes](https://github.com/pola-rs/polars/releases/tag/py-2.1.0).

Pyreadstat 1.3.7 fixes parallel Polars reads of chunks that contain only missing values. It also reports the declared SPSS string width in `variable_storage_width`, which can differ from the internal segment size returned before. Check metadata comparisons and code that relies on those widths. See the [pyreadstat release notes](https://github.com/Roche/pyreadstat/releases/tag/v1.3.7).

### JAX sampling

In 0.19.5, the `jax` and `all` extras require JAX 0.12.1 or later. JAX 0.12 requires AVX2 and FMA instructions on x86-64 CPUs and changes some array and random-number APIs. The 0.12.0.1 patch fixes Windows CPU intrinsics. The `v0.19.4` lockfile pins JAX and jaxlib to that patch. [JAX 0.12.0 changes](https://docs.jax.dev/en/latest/changelog.html#jax-0-12-0-october-19-2026) · [0.12.0.1 patch](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.0.1)

### Figure colours

The design tokens advance from `tokens/2026.3.0` to `tokens/2026.3.8`. The default categorical order is now blue, orange, green, purple, teal and pink. In 0.18.0, green preceded orange. As a result, `CHART_COLOURS[1]` and `"C1"` become orange, while `CHART_COLOURS[2]` and `"C2"` become green. The default `categorical_palette` follows the same order. The deprecated `COLOUR_GREEN` and `COLOUR_ORANGE` names retain their named hues. These colour changes were already present in 0.19.3.

Regenerate representative figures and check series meanings, legends and labels. Committed figures change only when rendered again. The [0.18.0 notes](migrating-to-0.18.md) still apply to projects upgrading from an earlier release.

## Repository environment

The contributor lockfile updates direct and indirect dependencies. In 0.19.4, the lockfile moved python-dateutil from 3.0.0 to 4.0.0. Version 4.0 requires exact ASCII digit counts in the numeric fields accepted by `isoparse` and related parsers. Some malformed dates and offsets that it previously accepted now raise `ValueError`. It also fixes calculations for the 366th day of a leap year. See the [dateutil 4.0 release notes](https://github.com/dateutil/dateutil/releases/tag/4.0.0). Projects upgrading from 0.18.0 should also review the [dateutil 3.0 time-zone changes](https://github.com/dateutil/dateutil/releases/tag/3.0.0), including UTC offsets in daylight-saving clock-change gaps.

Contributors now use ty to check Python types. See the [repository setup and checks](../README.md#develop-in-this-repository). Each consuming project resolves dependencies from the package requirements and its own constraints.

## Upgrade

Use `v0.19.8` as the target tag. Compare data schemas, date handling, representative model diagnostics and rendered figures as part of the project's checks. [Shared upgrade procedure](README.md#upgrade-a-consuming-project)
