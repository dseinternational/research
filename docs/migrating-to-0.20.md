> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Claude Opus 5.6).

<!-- cspell:words fittedvalues prob resid rsquared statsmodels -->

# Upgrade to 0.20.0

Version 0.20.0 removes five public helpers that no known consuming project uses. If your project does not use them, the upgrade needs no code changes.

Python 3.14, the base dependency requirements and all extras are unchanged from `v0.19.8`. The remaining helpers calculate, plot and store results as before.

## Removed helpers

Find any uses in your project with the command below.

```bash
git grep -nE "print_rule|run_header_panel|artefact_summary|get_summary_diagnostics|linear_regression_ols|statistics\.regression"
```

| Removed                                                | Replace with                                                                       |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| `console.console.print_rule`                           | `console.sections.section_header`, which also prints a blank line first            |
| `console.summary.run_header_panel`                     | `console.sections.banner`, then `console.tables.print_key_value_table` for details |
| `console.summary.artefact_summary`                     | No replacement                                                                     |
| `statistics.models.pymc_utils.get_summary_diagnostics` | `az.summary`, or `statistics.sampling_quality.sampling_quality`                    |
| `statistics.regression.linear_regression_ols`          | `statsmodels`, as shown below                                                      |

`run_header_panel` returned a panel for the caller to print. `banner` and `print_key_value_table` print directly, and the details appear in a table below the banner.

### Diagnostic summaries

`get_summary_diagnostics` selected the model's unobserved variables with at most two elements. Choose the variables explicitly instead. `az.summary(trace, var_names=names, round_to=3, ci_prob=0.89, ci_kind="hdi")` returns the same table for the same variables.

Use `sampling_quality(trace, var_names=names)` to compare diagnostics with thresholds. It reads unrounded values, because rounding can hide a result just outside a threshold.

### Linear regression

Fit the model with `statsmodels`, which remains a base requirement.

```python
import numpy as np
import statsmodels.api as sm

x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.1, 3.9, 6.2, 7.8])
results = sm.OLS(y, sm.add_constant(x)).fit()

intercept, slope = results.params
fitted, residuals = results.fittedvalues, results.resid
r_squared = results.rsquared
residual_standard_error = np.sqrt(results.mse_resid)
```

The helper raised `ValueError` for non-finite values and for an `x` that did not vary. Check for both before fitting. By default, `sm.add_constant` adds no intercept column when `x` is already constant.

## Error messages for missing extras

Helpers that need an optional package no longer suggest `pip install dse-research-utils[...]`, because the package is not on PyPI. The errors now name the extra to add to your project's Git dependency. Update any test that matches the old text.

## Names that remain deprecated

The `COLOUR_*` names deprecated in 0.18.0 still work and emit `DeprecationWarning`. See the [0.18.0 notes](migrating-to-0.18.md#deprecated-named-hues) for their replacements.

## Upgrade

Follow the [shared upgrade procedure](README.md#upgrade-a-consuming-project), with `v0.20.0` as the target tag. Projects upgrading from before 0.19.8 should also read the [0.19.8 notes](migrating-to-0.19.md).
