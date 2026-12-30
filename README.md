# Vuong-Style Model Selection Tests in Python

This repository provides a **statsmodels-friendly Python implementation** of three major families of Vuong-style model selection tests:

1. **[Vuong (1989)](https://www.jstor.org/stable/1912557)**: classical likelihood-ratio-based model selection tests.
2. **[Shi (2015)](https://onlinelibrary.wiley.com/doi/abs/10.3982/QE382)**: non-degenerate modified Vuong test with simulation-based calibration and optional adaptive tuning.
3. **[Schennach–Wilhelm (2017)](https://www.tandfonline.com/doi/full/10.1080/01621459.2016.1224716)**: split-sample regularized test with normal or bootstrap critical values.

The repository also contains Monte Carlo experiments examining finite-sample size, power, directional rejection probabilities, data-driven regularization, and the distributional accuracy of bootstrap procedures with and without parameter re-estimation.

This branch contains ongoing research, development, and exploratory calculations.

## Quickstart (statsmodels / `GenericLikelihoodModel`)

The tests take the same core objects, in the same order:

`(ll1, grad1, hess1, params1, ll2, grad2, hess2, params2, ...)`

- `ll*`: per-observation log-likelihood contributions, shape `(n,)`
- `grad*`: per-observation score vectors, shape `(n, p)`
- `hess*`: full-sample Hessian, shape `(p, p)`
- `params*`: fitted parameters, shape `(p,)`

```python
from vuong_test_base import regular_test, two_step_test, ndVuong

from vuong_tests12_one_step_parallel import (
    sw_test,
    sw_bs_test,
    normal_one_step_factory,
    compute_optimal_epsilon,
)

# Fit model 1
m1 = your_model_1(y, X)
fit1 = m1.fit()

# Fit model 2
m2 = your_model_2(y, X)
fit2 = m2.fit()

def model_inputs(model, fit):
    return (
        model.loglikeobs(fit.params),
        model.score_obs(fit.params),
        model.hessian(fit.params),
        fit.params,
    )

args = (*model_inputs(m1, fit1), *model_inputs(m2, fit2))

# Classical Vuong
decision = regular_test(*args, alpha=.05)

# Two-step Vuong
decision = two_step_test(*args, alpha=.05)

# Shi (2015)
decision = ndVuong(*args, alpha=.05, nsims=1000)

# Schennach–Wilhelm (2017)
decision = sw_test(*args, epsilon=.5, alpha=.05)

# Singleton bootstrap without re-estimation
decision = sw_bs_test(
    *args, epsilon=.5, alpha=.05,
    trials=1000, seed=123
)

# Singleton bootstrap with a one-step quadratic update
update = normal_one_step_factory(args)

decision = sw_bs_test(
    *args, epsilon=.5, alpha=.05,
    trials=1000, seed=123,
    one_step_update=update
)

# Data-driven regularization
epsilon_hat = compute_optimal_epsilon(*args, alpha=.05)

decision = sw_test(*args, epsilon=epsilon_hat, alpha=.