
################################################################################

# MLE Kriging
# The model is still just normal ordinary/universal kriging
# the main difference is that the model is estimated using Maximum Likelihood
# Estimation (MLE) rather than minimising least squares from a variogram.

# If the dataset is too large this will be slow,
# but it should be fine for < 2k observations

################################################################################

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import gamma, kv
from scipy.stats import norm

_COVARIANCE_DEFAULTS = {
    "Exp": ([1.5, 0.5, 50], [0.001, 0, 1], [np.inf, 400, np.inf]),
    "Gau": ([1.5, 0.5, 50], [0.001, 0, 1], [np.inf, 400, np.inf]),
    "Sph": ([1.5, 0.5, 50], [0.001, 0, 1], [np.inf, 400, np.inf]),
    "Mat": (
        [1.5, 0.5, 50, 1.5],
        [0.001, 0, 1, 0.3],
        [np.inf, np.inf, 400, 2.5],
    ),
}


def _distance_matrices(coords, new_coords=None):
    coords = np.asarray(coords, dtype=float)

    # Distances and covariance ranges use kilometres.
    if new_coords is None:
        return cdist(coords, coords) / 1000.0

    new_coords = np.asarray(new_coords, dtype=float)
    return cdist(coords, new_coords) / 1000.0


def MLE_kriging(
    df,
    new_df=None,
    coords=None,
    new_coords=None,
    init_pars=None,
    lower=None,
    upper=None,
    response="y",
    predictors=(),
    cov_function="Mat",
    maxit=1000,
    return_model=False,
    return_model_only=False,
    return_CI=False,
    CI_level=0.95,
):
    ds = _distance_matrices(coords)

    # Set default covariance parameters and bounds
    default_pars, default_lower, default_upper = _COVARIANCE_DEFAULTS[
        cov_function
    ]
    pars = np.asarray(
        default_pars if init_pars is None else init_pars,
        dtype=float,
    )
    lower = np.asarray(default_lower if lower is None else lower, dtype=float)
    upper = np.asarray(default_upper if upper is None else upper, dtype=float)

    # Get response vector and covariate matrix
    y = df[response].to_numpy(dtype=float)
    predictor_columns = list(predictors)
    X_predictors = df.loc[:, predictor_columns].copy()

    for coordinate in ("east", "north"):
        if coordinate in predictor_columns:
            X_predictors[coordinate] = X_predictors[coordinate] / 1000.0

    X = np.column_stack(
        (np.ones(len(df)), X_predictors.to_numpy(dtype=float))
    )

    # Maximume Likelihood Estimation (MLE) get parameters that
    # minimize negative log-likelihood
    soln = minimize(
        spatial_likelihood,
        x0=pars,
        args=(ds, y, X, cov_function),
        method="L-BFGS-B",
        bounds=list(zip(lower, upper)),
        options={"maxiter": maxit},
    )
    pars = soln.x

    # Get betahat using Generalised Least Squares (GLS)
    covariance_function = _COVARIANCE_FUNCTIONS[cov_function]
    V = covariance_function(pars, ds)
    Vinv = np.linalg.inv(V)

    betahat = np.linalg.solve(
        X.T @ Vinv @ X,
        X.T @ (Vinv @ y),
    )

    if return_model_only:
        return {"pars": pars, "betahat": betahat}

    cross_ds = _distance_matrices(coords, new_coords)
    cross_V = covariance_function(pars, cross_ds)

    new_X_predictors = new_df.loc[:, predictor_columns].copy()
    for coordinate in ("east", "north"):
        if coordinate in predictor_columns:
            new_X_predictors[coordinate] = (
                new_X_predictors[coordinate] / 1000.0
            )
    new_X = np.column_stack(
        (np.ones(len(new_df)), new_X_predictors.to_numpy(dtype=float))
    )

    # Get predicted values
    new_df = new_df.copy()
    new_df["pred"] = new_X @ betahat + cross_V.T @ (
        Vinv @ (y - X @ betahat)
    )

    if return_CI:
        M = np.linalg.solve(X.T @ Vinv @ X, np.eye(X.shape[1]))
        VinvX = Vinv @ X
        variance = np.empty(len(new_df))

        for start in range(0, len(new_df), 2000):
            end = min(start + 2000, len(new_df))
            cross_V_batch = cross_V[:, start:end]
            Vinv_cross_V_batch = Vinv @ cross_V_batch
            vVv = np.sum(cross_V_batch * Vinv_cross_V_batch, axis=0)

            d = new_X[start:end] - cross_V_batch.T @ VinvX
            dMd = np.sum((d @ M) * d, axis=1)
            variance[start:end] = pars[0] - vVv + dMd + pars[1]

        standard_error = np.sqrt(np.maximum(variance, 0))
        z = norm.ppf(1 - (1 - CI_level) / 2)
        new_df["CI_lower"] = new_df["pred"] - z * standard_error
        new_df["CI_upper"] = new_df["pred"] + z * standard_error
        new_df["variance"] = variance

    if return_model:
        return {"result": new_df, "pars": pars, "betahat": betahat}
    return new_df




# Calculate negative log-likelihood (for solver)
def spatial_likelihood(pars, ds, y, X, cov_function, beta=None):

    # Get covariance function
    V = _COVARIANCE_FUNCTIONS[cov_function](pars, ds)
    Vchol = np.linalg.cholesky(V)
    logdetV = 2 * np.log(np.diag(Vchol)).sum()
    y = np.asarray(y, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)

    # Calculate betahat
    if beta is None:
        Vinvy = solve_triangular(
            Vchol.T,
            solve_triangular(Vchol, y, lower=True),
            lower=False,
        )
        VinvX = solve_triangular(
            Vchol.T,
            solve_triangular(Vchol, X, lower=True),
            lower=False,
        )
        betahat = np.linalg.solve(
            X.T @ VinvX,
            X.T @ Vinvy,
        )
    else:
        betahat = np.asarray(beta, dtype=float)

    # residuals
    res = y - X @ betahat

    # Get negative log-likelihood
    Vinvres = solve_triangular(
        Vchol.T,
        solve_triangular(Vchol, res, lower=True),
        lower=False,
    )
    negloglik = 0.5 * (logdetV + res @ Vinvres)

    return float(negloglik)


def cov_Exp(pars, ds):
    sig2, nugget, phi = pars[:3]
    ds = np.asarray(ds, dtype=float)
    V = sig2 * np.exp(-ds / phi)
    V[ds == 0] += nugget
    return V


def cov_Sph(pars, ds):
    sig2, nugget, phi = pars[:3]
    ds = np.asarray(ds, dtype=float)
    h = ds / phi
    V = np.zeros_like(ds)
    within_range = h <= 1
    V[within_range] = sig2 * (
        1 - 1.5 * h[within_range] + 0.5 * h[within_range] ** 3
    )
    V[ds == 0] = sig2 + nugget
    return V


def cov_Gau(pars, ds):
    sig2, nugget, phi = pars[:3]
    ds = np.asarray(ds, dtype=float)
    V = sig2 * np.exp(-(ds / phi) ** 2)
    V[ds == 0] += nugget
    return V


def cov_Mat(pars, ds):
    sig2, nugget, phi, kappa = pars[:4]
    ds = np.asarray(ds, dtype=float)
    h = ds / phi
    positive_distance = h > 0
    V = np.zeros_like(ds)
    V[positive_distance] = (
        sig2
        / (2 ** (kappa - 1) * gamma(kappa))
        * h[positive_distance] ** kappa
        * kv(kappa, h[positive_distance])
    )
    V[ds == 0] = sig2 + nugget
    return V


_COVARIANCE_FUNCTIONS = {
    "Exp": cov_Exp,
    "Gau": cov_Gau,
    "Sph": cov_Sph,
    "Mat": cov_Mat,
}