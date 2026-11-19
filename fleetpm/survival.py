"""Survival analysis: Kaplan-Meier, Weibull AFT (right-censored MLE), concordance index."""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def kaplan_meier(time, event):
    time, event = np.asarray(time, float), np.asarray(event, int)
    s, out = 1.0, []
    for t in np.unique(time[event == 1]):
        at_risk = (time >= t).sum()
        d = ((time == t) & (event == 1)).sum()
        s *= 1 - d / at_risk
        out.append((t, s))
    return pd.DataFrame(out, columns=["time", "survival"])


def concordance_index(risk, time, event, strata=None):
    """Harrell's C; higher risk should mean shorter survival.

    With `strata` (e.g. the component type) only units in the same stratum are compared. That matters
    whenever strata differ in typical life: a pooled C-index rewards merely knowing that engines outlast
    final drives, which says nothing about spotting a failing part."""
    risk, time, event = map(np.asarray, (risk, time, event))
    if strata is not None:
        strata = np.asarray(strata)
        num = den = 0.0
        for s in np.unique(strata):
            m = strata == s
            n_, d_ = _conc_counts(risk[m], time[m], event[m])
            num, den = num + n_, den + d_
        return num / den if den else np.nan
    n_, d_ = _conc_counts(risk, time, event)
    return n_ / d_ if d_ else np.nan


def _conc_counts(risk, time, event):
    num = den = 0.0
    for i in np.nonzero(event == 1)[0]:
        comp = time > time[i]
        den += comp.sum()
        num += (risk[comp] < risk[i]).sum() + 0.5 * (risk[comp] == risk[i]).sum()
    return num, den


class WeibullAFT:
    """log T = b0 + X.b + sigma * eps, eps ~ standard minimum-extreme-value; ridge-penalised."""

    def __init__(self, features, penalty=1e-3):
        self.features, self.penalty = features, penalty

    def _X(self, df, impute=True):
        """Standardised design matrix. Missing features (a dead sensor) are *estimated* from the
        observed ones with the training covariance: E[x_missing | x_observed] (Gaussian conditional
        mean). Plugging in the average instead would silently erase the risk signal of a failing part
        whose sensor happened to die."""
        Z = (df[self.features].values.astype(float) - self.mu_) / self.sd_
        if not impute:
            return Z
        nan = np.isnan(Z)
        if not nan.any():
            return Z
        Z = Z.copy()
        S = getattr(self, "cov_", None)
        for pat in np.unique(nan, axis=0):
            if not pat.any():
                continue
            rows = np.nonzero((nan == pat).all(1))[0]
            o, m = ~pat, pat
            if S is None or not o.any():
                Z[np.ix_(rows, np.nonzero(m)[0])] = 0.0
                continue
            Soo = S[np.ix_(o, o)] + 1e-3 * np.eye(o.sum())             # small ridge: stable for collinear sensors
            Z[np.ix_(rows, np.nonzero(m)[0])] = Z[np.ix_(rows, np.nonzero(o)[0])] @ np.linalg.solve(Soo, S[np.ix_(o, m)])
        return Z

    def estimated(self, df):
        """Boolean matrix: which feature values were imputed rather than measured."""
        return np.isnan(df[self.features].values.astype(float))

    def fit(self, df):
        with warnings.catch_warnings():            # a sensor that never reported is all-NaN: not an error
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(df[self.features].values.astype(float), 0)
            sd = np.nanstd(df[self.features].values.astype(float), 0)
        self.mu_ = np.where(np.isfinite(mu), mu, 0.0)
        self.sd_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0) + 1e-9
        Z = self._X(df, impute=False)
        self.cov_ = np.nan_to_num(pd.DataFrame(Z).cov(min_periods=20).values, nan=0.0)   # pairwise-complete
        np.fill_diagonal(self.cov_, 1.0)
        X, y, d = self._X(df), np.log(df.time.values), df.event.values
        k = X.shape[1]

        def nll(p):
            b0, b, ls = p[0], p[1:1 + k], p[-1]
            z = (y - b0 - X @ b) / np.exp(ls)
            ll = d * (-ls - y + z) - np.exp(np.clip(z, -50, 50))
            return -ll.sum() + self.penalty * (b @ b)

        p0 = np.r_[np.log(df.time.mean()), np.zeros(k), 0.0]
        r = minimize(nll, p0, method="L-BFGS-B")
        self.b0_, self.b_, self.sigma_ = r.x[0], r.x[1:1 + k], np.exp(r.x[-1])
        self.converged_ = r.success
        return self

    def _loc(self, df):
        return self.b0_ + self._X(df) @ self.b_

    @property
    def scale(self):
        return self.sigma_

    def survival(self, df, t):
        """S(t | x), t = hours from the observation point."""
        z = (np.log(t) - self._loc(df)) / self.scale
        return np.exp(-np.exp(z))

    def prob_fail_within(self, df, h):
        return 1 - self.survival(df, h)

    def median_rul(self, df):
        return np.exp(self._loc(df)) * np.log(2) ** self.scale

    def coef_table(self):
        """Negative coef = shorter life (time ratio exp(coef) per +1 SD)."""
        return pd.DataFrame(dict(feature=self.features, coef=self.b_,
                                 time_ratio_per_sd=np.exp(self.b_))).set_index("feature")
