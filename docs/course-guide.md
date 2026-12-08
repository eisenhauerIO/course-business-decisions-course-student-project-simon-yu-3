# Course project guide

**Junhui (Simon) Yu · ECON 481A · Autumn 2026**

Start with [project.ipynb](../project.ipynb), the executed final research report, or open [report.html](../report.html) locally for the reading copy with code cells hidden. The [README](../README.md) gives the main results; the [reproduction guide](reproduction.md) distinguishes report execution, generated-data checks, and complete refitting.

## Published requirements and project evidence

The [course project page](https://eisenhauerio.github.io/courses-business-decisions/projects/index.html) and [GitHub workflow](https://eisenhauerio.github.io/courses-business-decisions/projects/github-workflow.html) define the requirements below. The [Autumn 2026 instructions](https://eisenhauerio.github.io/courses-business-decisions/iterations/index.html) make the project the entire course grade and emphasize effort and creativity. These pages do not publish a weighted marking rubric or a Kaggle score threshold.

| Published requirement | Evidence in this project |
| --- | --- |
| Use the standard repository template | `project.ipynb`, `auxiliary/`, `data/`, `files/`, `environment.yml`, tests, and GitHub Actions preserve the template's research structure. |
| Explain the Kaggle context and evaluation metric | The report defines the retailer, daily store–family target, 16-day horizon, competition data, and RMSLE; MAE and WAPE provide additional decision context. |
| Develop a solution through experimentation and parameter tuning | The main study compares seven configurations, tunes three HGB settings on six development origins, and holds the chosen settings fixed for the promotion ablation. Separate records document calendar checks, LightGBM screening, and ensemble weights. |
| Explain the analysis and reasoning | The notebook links descriptive patterns to the forecasting design, compares conventional and pretrained methods, diagnoses errors, and connects forecasts to replenishment decisions. |
| Execute the notebook top to bottom and keep results reproducible | The report verifies archived artifact hashes. CI executes it using both a generated fixture and the official-data aggregates. Full refitting commands and the checkpoint revision are recorded. |
| Explain precomputed results | The report describes the repeated fits and pretrained inference, why routine report execution uses aggregates, and how to regenerate them. |
| Declare dependencies and run checks | The course environment declares the report/test packages, including native LightGBM. The separate competition environment preserves V3's Python 3.12 fitting stack. Workflow files define linting, tests, native fits, and notebook execution. |

The project records the instructor's topic approval and recommendation to compare conventional and foundation-model methods in the [experiment plan](../files/experiment-plan.md#question-and-decision). This is a paraphrase of project-specific guidance, not an additional public rubric.

## How to interpret the evidence

| Study | Selection and evaluation | Supported conclusion |
| --- | --- | --- |
| Main model and promotion study | Six earlier development origins select HGB settings and the forecasting candidate; three later origins evaluate the selected configurations. | Compare methods and the incremental predictive value of scheduled promotions on these historical dates. |
| Origin sensitivity | Recalculate comparisons after omitting each main evaluation origin; no parameters are retuned. | Check whether a single date block drives the recorded rankings. This is a sensitivity check, not a confidence interval. |
| Calendar follow-up | Reuse the main study's dates after viewing the results. | Describe sensitivity to holidays and payday features. |
| V2 and V3 competition iterations | Select blends on May–June dates and check fixed recipes on previously examined June–August dates; observe successive public Kaggle scores. | Document an adaptive improvement on the same public test period, with retrospective historical checks. |

The comparison distinguishes predictive information from causal effects. The data do not reveal unconstrained demand, realized ordering policies, inventory, waste, or profit. The origin-level checks preserve common date blocks rather than counting 85,536 correlated evaluation rows as independent experimental replications. Future-period performance remains to be evaluated.

## Main contribution

The project connects disciplined forecasting to a business decision: models are evaluated at the information boundary of a 16-day order cycle; the promotion ablation changes only the available promotion information; log-scale and unit-scale metrics expose different model rankings; and hypothetical shortage/excess costs show why a smaller Kaggle error need not select the same ordering input. Versioned result manifests, leakage checks, calendar alignment, and keyed forecast export make those comparisons auditable.
