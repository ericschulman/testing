# Bootstrap Model Selection

Research code for comparing potentially overlapping parametric models using likelihood-based tests.

The repository provides a statsmodels-friendly implementation of the Vuong, Shi, and Schennach–Wilhelm model selection tests, together with bootstrap procedures and Monte Carlo experiments examining their finite-sample performance.

## Test implementations

- [vuong_test_base.py](vuong_test_base.py): classical Vuong and Shi tests and shared helpers.
- [vuong_tests12_one_step_parallel.py](vuong_tests12_one_step_parallel.py): Schennach–Wilhelm test, singleton bootstrap with and without parameter re-estimation, and parallel Monte Carlo simulations.

## Quickstart (statsmodels)

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

All tests use the same inputs from two fitted likelihood-based models:

- `ll`: per-observation log-likelihood contributions, shape `(n,)`
- `grad`: per-observation score vectors, shape `(n, p)`
- `hess`: full-sample Hessian, shape `(p, p)`
- `params`: fitted parameters, shape `(p,)`

Given two fitted statsmodels models, `fit1` and `fit2`:

```python
from vuong_test_base import regular_test, two_step_test, ndVuong
from vuong_tests12_one_step_parallel import (
    sw_test,
    sw_bs_test,
    normal_one_step_factory,
    compute_optimal_epsilon,
)

def inputs(fit):
    model = fit.model
    params = fit.params
    return (
        model.loglikeobs(params),
        model.score_obs(params),
        model.hessian(params),
        params,
    )

args = (*inputs(fit1), *inputs(fit2))

# Classical Vuong (1989)
regular_test(*args, alpha=.05)

# Two-step Vuong
two_step_test(*args, alpha=.05)

# Shi (2015)
ndVuong(*args, alpha=.05, nsims=1000)

# Schennach–Wilhelm (2017)
sw_test(*args, epsilon=.5, alpha=.05)

# Singleton bootstrap without re-estimation
sw_bs_test(
    *args, epsilon=.5, alpha=.05,
    trials=1000, seed=123
)

# Singleton bootstrap with a one-step quadratic update
update = normal_one_step_factory(args)

sw_bs_test(
    *args, epsilon=.5, alpha=.05,
    trials=1000, seed=123,
    one_step_update=update
)
```

Return value convention:

- `0`: no selection
- `1`: select model 1
- `2`: select model 2

### Data-driven regularization

```python
epsilon = compute_optimal_epsilon(*args, alpha=.05)

sw_test(*args, epsilon=epsilon, alpha=.05)

sw_bs_test(
    *args, epsilon=epsilon, alpha=.05,
    trials=1000
)
```

The singleton bootstrap requires an even sample size and holds the regularization parameter fixed across resamples. The one-step quadratic update is exact for quadratic likelihoods with constant Hessians and approximate for more general likelihoods.

## Simulation notebooks

| Research question | Notebook | Figures in the draft |
| --- | --- | --- |
| Size and power benchmarks | [sw_table_abc_updated-v2.ipynb](simulations/sw_table_abc_updated-v2.ipynb) | 1(a–c), C.1 |
| Directional rejection in the location example | [sw_tail_comparison.ipynb](simulations/sw_tail_comparison.ipynb) | 2 |
| Directional rejection in regression models | [sw_ej_parallel_compat.ipynb](simulations/sw_ej_parallel_compat.ipynb) | 3 |
| Regression benchmarks, local power and distributional accuracy | [sw_missing_singleton_results.ipynb](simulations/sw_missing_singleton_results.ipynb) | 1(d), 4, C.2–C.3 |
| Approximation to full re-estimation | [sw_andrews_original_bootstrap.ipynb](simulations/sw_andrews_original_bootstrap.ipynb) | C.4–C.8 |
| S–W tuning near overlap | [sw_tuning_near_overlap.ipynb](simulations/sw_tuning_near_overlap.ipynb) | Standalone tuning diagnostic |

The notebooks contain simulation code, exploratory calculations, numerical results, and the corresponding figures from the draft. Stored manuscript figures are distinguished from earlier simulation outputs.

## Running the notebooks

Run notebooks from the `simulations/` directory. The tuning notebook is self-contained; the larger Monte Carlo experiments are computationally intensive.

## References

- Vuong (1989), [Likelihood Ratio Tests for Model Selection and Non-Nested Hypotheses](https://www.jstor.org/stable/1912557).
- Shi (2015), [A Nondegenerate Vuong Test](https://doi.org/10.3982/QE382).
- Schennach and Wilhelm (2017), [A Simple Parametric Model Selection Test](https://doi.org/10.1080/01621459.2016.1224716).