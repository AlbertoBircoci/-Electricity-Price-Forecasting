# one BLAS thread per process; the parallelism is over processes
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import itertools
import traceback

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# SETTINGS
# =============================================================================
SETARI = dict(
    FEREASTRA_ZILE=1461,  # 4 years (Section 5)
    LAGURI=(1, 2, 7),  # t-1, t-2, t-7 (Section 4)

    METODA_BAYES="gibbs",  # "gibbs" as in supplement S.2; "direct" draws from the conjugate posterior
    N_EXTRAGERI=6000,  # posterior draws (S.2)
    BURN_IN=1000,  # burn-in iterations (S.2), "gibbs" only
    LAMBDA=0.1,  # prior tightness
    PRIOR_PROPRIUL_LAG1=0.0,  # prior mean of the own first lag
    VAR_PRIOR_DUMMY=100.0,  # relative prior variance of the dummies
    VAR_PRIOR_EXO=1.0,  # relative prior variance of the exogenous variables (standardised)
    MN_THETA=0.5,  # Minnesota: extra shrinkage on the lags of other hours

    ORE_VARF=list(range(7, 20)),  # hours 8-20 of the article
    ORE_TABEL=[0, 3, 6, 9, 12, 15, 18, 21],  # hours 1, 4, ..., 22 (Tables 1-2)
    MCS_ALPHA=0.10,
    MCS_BOOTSTRAP=5000,
    MCS_BLOC=12,  # bootstrap block length
    CUANTILE=(0.05, 0.25, 0.50, 0.75, 0.95),

    ANALIZE_SUPLIMENTARE=True,  # Minnesota, exogenous lags, trend, fuel subsets, lambda
    ZILE_PE_SARCINA=40,  # forecast days per parallel task
    SAMANTA=2020,  # random seed
)

H = 24

# =============================================================================
# MODELS
# =============================================================================
# x = load forecast, w = wind forecast, z = solar forecast, m = CO2, g = gas, c = coal
SPECIFICATII = [
    ("", set()),
    ("FD+RES", {"x", "w", "z"}),
    ("FD+Fuels", {"x", "m", "g", "c"}),
    ("FD+RES+Fuels", {"x", "w", "z", "m", "g", "c"}),
    ("FD+FW+Fuels", {"x", "w", "m", "g", "c"}),
    ("FD+FS+Fuels", {"x", "z", "m", "g", "c"}),
]


def nume_model(familie, bayes, spec, extra=""):
    baza = {("AR", None): "AR", ("AR", "NW"): "BAR",
            ("VAR", None): "VAR", ("VAR", "NW"): "BVAR"}[(familie, bayes)]
    if spec:
        return f"{baza}X ({spec}{extra})"
    return baza + extra


def construieste_lista_modele(cu_extra):
    modele = []
    # the 24 models of Table S.1
    for familie in ("AR", "VAR"):
        for bayes in (None, "NW"):
            for spec, exo in SPECIFICATII:
                modele.append(dict(nume=nume_model(familie, bayes, spec), familie=familie,
                                   bayes=bayes, exo=sorted(exo), lag_exo=False, trend=False,
                                   lam=None, grup="principal", principal8=(spec in ("", "FD+RES+Fuels"))))
    if not cu_extra:
        return modele
    toate = ["x", "w", "z", "m", "g", "c"]
    # footnote 11: Minnesota prior
    for spec, exo in [("", set()), ("FD+RES+Fuels", set(toate))]:
        n = ("BVAR-MN" if not spec else f"BVARX-MN ({spec})")
        modele.append(dict(nume=n, familie="VAR", bayes="MN", exo=sorted(exo), lag_exo=False,
                           trend=False, lam=None, grup="Minnesota (nota 11)", principal8=False))
    # footnote 10: lags 1, 2, 7 of the exogenous variables
    for familie, bayes in (("AR", None), ("VAR", None), ("VAR", "NW")):
        modele.append(dict(nume=nume_model(familie, bayes, "FD+RES+Fuels", "+LagExo"), familie=familie,
                           bayes=bayes, exo=toate, lag_exo=True, trend=False, lam=None,
                           grup="Laguri exogene (nota 10)", principal8=False))
    # footnote 9: trend
    for familie, bayes in (("AR", None), ("VAR", None), ("VAR", "NW")):
        modele.append(dict(nume=nume_model(familie, bayes, "FD+RES+Fuels", "+Trend"), familie=familie,
                           bayes=bayes, exo=toate, lag_exo=False, trend=True, lam=None,
                           grup="Trend (nota 9)", principal8=False))
    # footnote 17: subsets of fuels (OLS only)
    numef = {"m": "CO2", "g": "Gas", "c": "Coal"}
    for k in (1, 2):
        for sub in itertools.combinations(["m", "g", "c"], k):
            et = "FD+RES+" + "+".join(numef[s] for s in sub)
            for familie in ("AR", "VAR"):
                modele.append(dict(nume=nume_model(familie, None, et), familie=familie, bayes=None,
                                   exo=sorted({"x", "w", "z"} | set(sub)), lag_exo=False, trend=False,
                                   lam=None, grup="Subseturi combustibili (nota 17)", principal8=False))
    # sensitivity to lambda
    for lam in (0.05, 0.2, 0.5):
        modele.append(dict(nume=f"BVARX (FD+RES+Fuels) lambda={lam}", familie="VAR", bayes="NW",
                           exo=toate, lag_exo=False, trend=False, lam=lam,
                           grup="Sensibilitate lambda", principal8=False))
    return modele


def benchmark_pentru(m):
    return "AR" if m["familie"] == "AR" else "VAR"


# =============================================================================
# DATA
# =============================================================================
ORAR_TOATE = ("x", "w", "z")  # hourly exogenous variables
ZILNIC_TOATE = ("m", "g", "c")  # daily exogenous variables


def citeste_date(cale_lat):
    d = pd.read_csv(cale_lat)
    d["delivery_date"] = pd.to_datetime(d["delivery_date"])
    d = d.sort_values("delivery_date").reset_index(drop=True)
    dif = d["delivery_date"].diff().dt.days.dropna()
    if not (dif == 1).all():
        raise ValueError("Days in the data file are not consecutive.")
    cols = lambda p: [f"{p}_h{h:02d}" for h in range(H)]
    D = dict(
        date=d["delivery_date"].values,
        y=d[cols("p")].to_numpy(float),
        x=d[cols("load")].to_numpy(float),
        w=d[cols("wind")].to_numpy(float),
        z=d[cols("solar")].to_numpy(float),
        m=d["co2_eur_t_d2"].to_numpy(float),
        g=d["ttf_eur_mwh_d2"].to_numpy(float),
        c=d["coal_eur_mwh_d2"].to_numpy(float),
        month=d["month"].to_numpy(int),
        sat=d["sambata"].to_numpy(float),
        sun=d["duminica"].to_numpy(float),
    )
    if np.isnan(np.column_stack([D[k] if D[k].ndim == 2 else D[k][:, None]
                                 for k in ("y", "x", "w", "z", "m", "g", "c")])).any():
        raise ValueError("Missing values in the data file.")
    return D


def construieste_design(D, model):
    T = D["y"].shape[0]
    L = max(SETARI["LAGURI"])
    dumm = np.zeros((T, 14))
    dumm[np.arange(T), D["month"] - 1] = 1.0
    dumm[:, 12] = D["sat"]
    dumm[:, 13] = D["sun"]

    def lag(a, k):
        out = np.full_like(a, np.nan)
        out[k:] = a[:-k]
        return out

    exo_orar = [k for k in ORAR_TOATE if k in model["exo"]]
    exo_zilnic = [k for k in ZILNIC_TOATE if k in model["exo"]]
    tr = np.arange(T, dtype=float)[:, None]

    def bucati(h=None):
        blocuri, tipuri, rang, chei = [], [], [], []
        for r, k in enumerate(SETARI["LAGURI"], 1):
            a = lag(D["y"], k)
            a = a[:, [h]] if h is not None else a
            blocuri.append(a)
            tipuri += ["lag"] * a.shape[1]
            rang += [r] * a.shape[1]
            chei += [f"lag{k}"] * a.shape[1]
        blocuri.append(dumm); tipuri += ["dummy"] * 14; rang += [0] * 14; chei += ["dummy"] * 14
        for k in exo_orar:
            a = D[k][:, [h]] if h is not None else D[k]
            blocuri.append(a); tipuri += ["exo"] * a.shape[1]; rang += [0] * a.shape[1]
            chei += [k] * a.shape[1]
        for k in exo_zilnic:
            blocuri.append(D[k][:, None]); tipuri += ["exo"]; rang += [0]; chei += [k]
        if model["lag_exo"]:
            for kk in SETARI["LAGURI"]:
                for k in exo_orar:
                    a = lag(D[k], kk)
                    a = a[:, [h]] if h is not None else a
                    blocuri.append(a); tipuri += ["exo"] * a.shape[1]; rang += [0] * a.shape[1]
                    chei += [k + "_lag"] * a.shape[1]
                for k in exo_zilnic:
                    blocuri.append(lag(D[k][:, None], kk)); tipuri += ["exo"]; rang += [0]; chei += [k + "_lag"]
        if model["trend"]:
            blocuri.append(tr); tipuri += ["trend"]; rang += [0]; chei += ["trend"]
        return np.hstack(blocuri), np.array(tipuri), np.array(rang), np.array(chei)

    # position of the own first lag (for the prior mean)
    if model["familie"] == "AR":
        X = [bucati(h) for h in range(H)]
        return dict(X=[b[0] for b in X], tip=X[0][1], rang=X[0][2], chei=X[0][3], own_lag1=[0] * H)
    Xm, tip, rang, chei = bucati(None)
    return dict(X=Xm, tip=tip, rang=rang, chei=chei, own_lag1=list(range(H)))


# =============================================================================
# NUMERICAL TOOLS
# =============================================================================
def scalare(Xw):
    sd = Xw.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return sd


def ols(X, Y):
    XtX = X.T @ X
    try:
        cf = np.linalg.cholesky(XtX)
        B = np.linalg.solve(cf.T, np.linalg.solve(cf, X.T @ Y))
        XtXinv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        B = np.linalg.lstsq(X, Y, rcond=None)[0]
        XtXinv = np.linalg.pinv(XtX)
    return B, XtXinv


def crps_normal(mu, sd, y):
    z = (y - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def logscore_normal(mu, sd, y):
    return stats.norm.logpdf(y, mu, sd)


def logscore_t(mu, scale, df, y):
    return stats.t.logpdf(y, df, loc=mu, scale=scale)


def crps_extrageri(S, y):
    N = S.shape[0]
    t1 = np.abs(S - y).mean(axis=0)
    Ss = np.sort(S, axis=0)
    i = np.arange(1, N + 1)[:, None]
    t2 = (2.0 / N ** 2) * ((2 * i - N - 1) * Ss).sum(axis=0)
    return t1 - 0.5 * t2


def iw_extrageri(rng, S, df, n):
    p = S.shape[0]
    Sinv = np.linalg.inv(S)
    Lw = np.linalg.cholesky((Sinv + Sinv.T) / 2)
    A = np.zeros((n, p, p))
    idx = np.tril_indices(p, -1)
    A[:, idx[0], idx[1]] = rng.standard_normal((n, len(idx[0])))
    dfs = df - np.arange(p)
    A[:, np.arange(p), np.arange(p)] = np.sqrt(rng.chisquare(dfs, size=(n, p)))
    LA = Lw @ A  # Wishart = LA LA'
    LAinv = np.linalg.inv(LA)  # Sigma = LAinv' LAinv
    return LAinv


# =============================================================================
# ESTIMATION AND FORECAST FOR ONE DAY
# =============================================================================
def prior_nw(tip, rang, lam, sd, own_idx_list, H_):
    K = len(tip)
    v = np.empty(K)
    for j in range(K):
        if tip[j] == "lag":
            v[j] = (lam / rang[j]) ** 2
        elif tip[j] == "dummy":
            v[j] = SETARI["VAR_PRIOR_DUMMY"]
        else:
            v[j] = SETARI["VAR_PRIOR_EXO"]
    A0 = np.zeros((K, H_))
    if SETARI["PRIOR_PROPRIUL_LAG1"] != 0:
        for i, j in enumerate(own_idx_list):
            A0[j, i] = SETARI["PRIOR_PROPRIUL_LAG1"] * sd[j]
    return v, A0


def varianta_ar_simplu(Yw, ylag_cols, dumm_cols):
    s2 = np.empty(Yw.shape[1])
    for i in range(Yw.shape[1]):
        Z = np.column_stack([ylag_cols[i], dumm_cols])
        b = np.linalg.lstsq(Z, Yw[:, i], rcond=None)[0]
        e = Yw[:, i] - Z @ b
        s2[i] = e @ e / max(len(e) - Z.shape[1], 1)
    return s2


def posterior_nw(Xs, Yw, v, A0, S0, nu0):
    XtX = Xs.T @ Xs
    Vinv0 = np.diag(1.0 / v)
    P = XtX + Vinv0
    cP = np.linalg.cholesky(P)
    Vbar = np.linalg.inv(P)
    Abar = np.linalg.solve(cP.T, np.linalg.solve(cP, Xs.T @ Yw + Vinv0 @ A0))
    E = Yw - Xs @ Abar
    D_ = Abar - A0
    Sbar = S0 + E.T @ E + D_.T @ Vinv0 @ D_
    Sbar = (Sbar + Sbar.T) / 2
    nubar = nu0 + Xs.shape[0]
    return Abar, Vbar, Sbar, nubar, XtX, Vinv0


def gibbs_nw(rng, Xs, Yw, xs, A0, Vinv0, Vbar, Abar, S0, nu0, n, burn):
    T_, K = Xs.shape
    H_ = Yw.shape[1]
    XtX, XtY, YtY = Xs.T @ Xs, Xs.T @ Yw, Yw.T @ Yw
    cV = np.linalg.cholesky(Vbar)
    A = Abar.copy()
    out = np.empty((n, H_))
    if H_ == 1:  # univariate case: inverse Wishart = inverse gamma
        a, xty, yty, s0 = A[:, 0], XtY[:, 0], YtY[0, 0], S0[0, 0]
        a0 = A0[:, 0]
        df = nu0 + T_ + K
        chi = rng.chisquare(df, size=burn + n)
        zs = rng.standard_normal((burn + n, K))
        ze = rng.standard_normal(burn + n)
        ab = Abar[:, 0]
        vdiag = np.diag(Vinv0)
        for it in range(burn + n):
            dlt = a - a0
            r = yty - 2 * xty @ a + a @ XtX @ a + dlt @ (vdiag * dlt) + s0
            sig = math.sqrt(r / chi[it])
            a = ab + sig * (cV @ zs[it])
            if it >= burn:
                out[it - burn, 0] = a @ xs + sig * ze[it]
        return out
    for it in range(burn + n):
        R = YtY - XtY.T @ A - A.T @ XtY + A.T @ XtX @ A + (A - A0).T @ Vinv0 @ (A - A0) + S0
        R = (R + R.T) / 2
        LAinv = iw_extrageri(rng, R, nu0 + T_ + K, 1)[0]
        Lsig = LAinv.T  # Sigma = Lsig Lsig'
        A = Abar + cV @ rng.standard_normal((K, H_)) @ Lsig.T
        if it >= burn:
            out[it - burn] = A.T @ xs + Lsig @ rng.standard_normal(H_)
    return out


def prognoza_zi(model, Dz, t, rng):
    R = SETARI["FEREASTRA_ZILE"]
    Y = Dz["y"]
    Yw, yt = Y[t - R:t], Y[t]
    tip, rang = Dz["tip"], Dz["rang"]
    nd = SETARI["N_EXTRAGERI"]
    qs = np.array(SETARI["CUANTILE"])
    lam = model["lam"] or SETARI["LAMBDA"]
    dummy = tip == "dummy"

    if model["familie"] == "VAR":
        Xw, xt = Dz["X"][t - R:t], Dz["X"][t]
        sd = scalare(Xw); sd[dummy] = 1.0
        Xs, xs = Xw / sd, xt / sd
        T_, K = Xs.shape

        if model["bayes"] is None:
            B, XtXinv = ols(Xs, Yw)
            E = Yw - Xs @ B
            Sig = E.T @ E / (T_ - K)
            mu = B.T @ xs
            sdp = np.sqrt(np.diag(Sig) * (1 + xs @ XtXinv @ xs))
            q = mu + sdp * stats.norm.ppf(qs)[:, None]
            return mu, q, crps_normal(mu, sdp, yt), logscore_normal(mu, sdp, yt)

        # s_i^2: residual variance of an AR model for each hour
        own = [np.array([i, H + i, 2 * H + i]) for i in range(H)]
        s2 = varianta_ar_simplu(Yw, [Xw[:, own[i]] for i in range(H)], Xw[:, dummy])
        # Minnesota scaling: lags of hour j divided by sigma_j
        lagpos = np.where(tip == "lag")[0]
        sd[lagpos] = np.sqrt(s2[lagpos % H])
        Xs, xs = Xw / sd, xt / sd

        if model["bayes"] == "MN":
            # Minnesota (Litterman): fixed diagonal Sigma, prior by equation
            mu = np.empty(H); var = np.empty(H)
            XtX, XtY = Xs.T @ Xs, Xs.T @ Yw
            for i in range(H):
                v = np.empty(K)
                for j in range(K):
                    if tip[j] == "lag":
                        own = (j % H) == i
                        v[j] = (lam / rang[j]) ** 2 * (1.0 if own else SETARI["MN_THETA"] ** 2)
                    elif tip[j] == "dummy":
                        v[j] = SETARI["VAR_PRIOR_DUMMY"]
                    else:
                        v[j] = SETARI["VAR_PRIOR_EXO"]
                v = v * s2[i]
                P = XtX / s2[i] + np.diag(1.0 / v)
                Vi = np.linalg.inv(P)
                bi = Vi @ (XtY[:, i] / s2[i])
                mu[i] = xs @ bi
                var[i] = s2[i] + xs @ Vi @ xs
            sdp = np.sqrt(var)
            q = mu + sdp * stats.norm.ppf(qs)[:, None]
            return mu, q, crps_normal(mu, sdp, yt), logscore_normal(mu, sdp, yt)

        # conjugate Normal-Wishart (Section 4.1.3, supplement S.2)
        v, A0 = prior_nw(tip, rang, lam, sd, list(range(H)), H)
        nu0 = H + 2
        S0 = np.diag(s2) * (nu0 - H - 1)
        Abar, Vbar, Sbar, nubar, XtX, Vinv0 = posterior_nw(Xs, Yw, v, A0, S0, nu0)
        mu = Abar.T @ xs
        cfac = 1.0 + xs @ Vbar @ xs
        if SETARI["METODA_BAYES"] == "gibbs":
            S = gibbs_nw(rng, Xs, Yw, xs, A0, Vinv0, Vbar, Abar, S0, nu0, nd, SETARI["BURN_IN"])
        else:
            LAinv = iw_extrageri(rng, Sbar, nubar, nd)
            zz = rng.standard_normal((nd, H, 1))
            S = mu + np.sqrt(cfac) * (np.transpose(LAinv, (0, 2, 1)) @ zz)[:, :, 0]
        dft = nubar - H + 1
        scale = np.sqrt(cfac * np.diag(Sbar) / dft)
        q = np.quantile(S, qs, axis=0)
        return mu, q, crps_extrageri(S, yt), logscore_t(mu, scale, dft, yt)

    # univariate: 24 regressions
    mu = np.empty(H); q = np.empty((len(qs), H)); cr = np.empty(H); ls = np.empty(H)
    dumm_w = Dz["X"][0][t - R:t][:, dummy]
    S_all = None
    if model["bayes"] == "NW":
        S_all = np.empty((nd, H))
    for h in range(H):
        Xw, xt = Dz["X"][h][t - R:t], Dz["X"][h][t]
        sd = scalare(Xw); sd[dummy] = 1.0
        Xs, xs = Xw / sd, xt / sd
        T_, K = Xs.shape
        yw = Yw[:, [h]]
        if model["bayes"] is None:
            B, XtXinv = ols(Xs, yw)
            e = yw - Xs @ B
            s2 = float((e * e).sum()) / (T_ - K)
            mu[h] = float(B[:, 0] @ xs)
            sdp = math.sqrt(s2 * (1 + xs @ XtXinv @ xs))
            q[:, h] = mu[h] + sdp * stats.norm.ppf(qs)
            cr[h] = crps_normal(mu[h], sdp, yt[h]); ls[h] = logscore_normal(mu[h], sdp, yt[h])
            continue
        s2h = varianta_ar_simplu(yw, [Xw[:, rang > 0]], dumm_w)
        sd[tip == "lag"] = math.sqrt(s2h[0])
        Xs, xs = Xw / sd, xt / sd
        v, A0 = prior_nw(tip, rang, lam, sd, [0], 1)
        nu0 = 3
        S0 = np.diag(s2h) * (nu0 - 1 - 1)
        Abar, Vbar, Sbar, nubar, XtX, Vinv0 = posterior_nw(Xs, yw, v, A0, S0, nu0)
        mu[h] = float(Abar[:, 0] @ xs)
        cfac = 1.0 + xs @ Vbar @ xs
        if SETARI["METODA_BAYES"] == "gibbs":
            Sh = gibbs_nw(rng, Xs, yw, xs, A0, Vinv0, Vbar, Abar, S0, nu0, nd, SETARI["BURN_IN"])[:, 0]
        else:
            sig2 = Sbar[0, 0] / rng.chisquare(nubar, size=nd)
            Sh = mu[h] + np.sqrt(cfac * sig2) * rng.standard_normal(nd)
        S_all[:, h] = Sh
        scale = math.sqrt(cfac * Sbar[0, 0] / nubar)
        ls[h] = logscore_t(mu[h], scale, nubar, yt[h])
    if model["bayes"] == "NW":
        q = np.quantile(S_all, qs, axis=0)
        cr = crps_extrageri(S_all, yt)
    return mu, q, cr, ls


# =============================================================================
# PARALLEL EXECUTION
# =============================================================================
_W = {}


def _init_worker(cale_lat, setari):
    SETARI.update(setari)
    _W["D"] = citeste_date(cale_lat)
    _W["cache"] = {}


def _sarcina(model, zile, idm):
    try:
        D = _W["D"]
        key = model["nume"]
        if key not in _W["cache"]:
            des = construieste_design(D, model)
            des["y"] = D["y"]
            _W["cache"] = {key: des}  # one model in memory per worker
        Dz = _W["cache"][key]
        nq = len(SETARI["CUANTILE"])
        res = dict(mu=np.empty((len(zile), H)), q=np.empty((len(zile), nq, H)),
                   crps=np.empty((len(zile), H)), logs=np.empty((len(zile), H)))
        for k, t in enumerate(zile):
            rng = np.random.default_rng([SETARI["SAMANTA"], idm, int(t)])
            mu, q, cr, ls = prognoza_zi(model, Dz, t, rng)
            res["mu"][k], res["q"][k], res["crps"][k], res["logs"][k] = mu, q, cr, ls
        return model["nume"], list(zile), res, None
    except Exception:
        return model["nume"], list(zile), None, traceback.format_exc()


def nume_fisier(nume):
    s = "".join(ch if ch.isalnum() else "_" for ch in nume)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


# =============================================================================
# TESTS: DIEBOLD-MARIANO AND MODEL CONFIDENCE SET
# =============================================================================
def lrv_qs_prewhitened(d):
    d = d - d.mean()
    T = len(d)
    rho = np.clip((d[1:] @ d[:-1]) / (d[:-1] @ d[:-1]), -0.97, 0.97)
    u = d[1:] - rho * d[:-1]
    Tu = len(u)
    a = np.clip((u[1:] @ u[:-1]) / (u[:-1] @ u[:-1]), -0.97, 0.97)
    alpha2 = 4 * a ** 2 / (1 - a) ** 4
    bw = 1.3221 * (alpha2 * Tu) ** 0.2
    n = 1 << int(np.ceil(np.log2(2 * Tu)))
    f = np.fft.rfft(u, n)
    acov = np.fft.irfft(f * np.conj(f), n)[:Tu] / Tu  # autocovariances of u
    lrv = acov[0]
    if bw > 1e-8:
        j = np.arange(1, Tu)
        xx = j / bw
        arg = 6 * np.pi * xx / 5
        k = 25 / (12 * np.pi ** 2 * xx ** 2) * (np.sin(arg) / arg - np.cos(arg))
        lrv = acov[0] + 2 * (k * acov[1:]).sum()
    return max(lrv, 1e-12) / (1 - rho) ** 2


def dm_test(loss_bench, loss_model):
    d = loss_bench - loss_model
    T = len(d)
    stat = d.mean() / math.sqrt(lrv_qs_prewhitened(d) / T)
    return stat, 1 - stats.norm.cdf(stat)


def mcs(L, alpha, B, bloc, seed):
    T, M = L.shape
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(T / bloc))
    cs = np.vstack([np.zeros((1, M)), np.cumsum(L, axis=0)])
    starts = np.arange(T - bloc + 1)
    bm = (cs[starts + bloc] - cs[starts]) / bloc  # block means
    idx = rng.integers(0, len(starts), size=(B, nb))
    Lb = bm[idx].mean(axis=1)  # (B, M) bootstrap means
    Lbar = L.mean(axis=0)
    set_ = list(range(M))
    pval = np.ones(M)
    pmax = 0.0
    while len(set_) > 1:
        s = np.array(set_)
        dbar = Lbar[s] - Lbar[s].mean()
        dstar = (Lb[:, s] - Lb[:, s].mean(axis=1, keepdims=True)) - dbar
        var = (dstar ** 2).mean(axis=0)
        var[var <= 0] = 1e-12
        tstat = dbar / np.sqrt(var)
        Tmax = tstat.max()
        Tb = (dstar / np.sqrt(var)).max(axis=1)
        p = (Tb >= Tmax).mean()
        pmax = max(pmax, p)
        out = s[int(np.argmax(tstat))]
        pval[out] = pmax
        set_.remove(out)
    pval[set_[0]] = 1.0
    return pval


# =============================================================================
# TABLES
# =============================================================================
def scrie_excel_tabel(cale, foi):
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment
    except ImportError:
        for nume, val, st, gri in foi:
            (val.round(3).astype(str) + st).to_csv(cale.replace(".xlsx", f"_{nume}.csv"))
        return
    wb = openpyxl.Workbook(); wb.remove(wb.active)
    gri_f = PatternFill("solid", fgColor="D9D9D9")
    for nume, val, st, gri in foi:
        ws = wb.create_sheet(nume[:31])
        ws.cell(1, 1, "Model").font = Font(bold=True)
        for j, c in enumerate(val.columns, 2):
            ws.cell(1, j, str(c)).font = Font(bold=True)
            ws.cell(1, j).alignment = Alignment(horizontal="center")
        for i, idx in enumerate(val.index, 2):
            ws.cell(i, 1, idx)
            for j, c in enumerate(val.columns, 2):
                v = val.loc[idx, c]
                txt = f"{v:.3f}{st.loc[idx, c] if st is not None else ''}" if pd.notna(v) else ""
                cell = ws.cell(i, j, txt); cell.alignment = Alignment(horizontal="center")
                if gri is not None and bool(gri.loc[idx, c]):
                    cell.fill = gri_f
        ws.column_dimensions["A"].width = 34
    wb.save(cale)


def stele(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# =============================================================================
# RESULTS BY YEAR
# =============================================================================
def evaluare_pe_ani(P, modele, D, se, crps, varf, F):
    ref = next(iter(P))
    dates = pd.to_datetime(P[ref]["date"])
    ani = dates.year.values
    perioade = [(str(a), ani == a) for a in np.unique(ani)] + [("Toata perioada", np.ones(len(ani), bool))]
    nume = [m["nume"] for m in modele]
    bench = {m["nume"]: benchmark_pentru(m) for m in modele}
    out = {}
    for met, loss, rad in (("RMSE", se, True), ("RMSE Avg8-20", se, True), ("CRPS", crps, False)):
        val = pd.DataFrame(index=nume, columns=[p[0] for p in perioade], dtype=float)
        pv = val.copy()
        for n in nume:
            L = loss[n] if met != "RMSE Avg8-20" else loss[n][:, varf]
            Lb = loss[bench[n]] if met != "RMSE Avg8-20" else loss[bench[n]][:, varf]
            for col, msk in perioade:
                v = L[msk].mean(axis=0)
                val.loc[n, col] = (np.sqrt(v) if rad else v).mean()
                if n != bench[n] and msk.sum() > 30:
                    pv.loc[n, col] = dm_test(Lb[msk].mean(1), L[msk].mean(1))[1]
        out[met] = (val, pv)
    idx = P[ref]["zile"]
    y = D["y"][idx]
    ctx = pd.DataFrame({
        "zile": [int(m.sum()) for _, m in perioade],
        "pret_mediu": [y[m].mean() for _, m in perioade],
        "pret_abatere_std": [y[m].std() for _, m in perioade],
        "solar_mediu_MW": [D["z"][idx][m].mean() for _, m in perioade],
        "vant_mediu_MW": [D["w"][idx][m].mean() for _, m in perioade],
        "gaz_mediu_EUR_MWh": [D["g"][idx][m].mean() for _, m in perioade],
    }, index=[p[0] for p in perioade])

    foi = []
    for met in ("RMSE", "RMSE Avg8-20", "CRPS"):
        val, pv = out[met]
        st = pv.apply(lambda col: col.map(lambda p: stele(p) if pd.notna(p) else ""))
        rap = val.copy()
        for n in nume:
            if n != bench[n]:
                rap.loc[n] = val.loc[n] / val.loc[bench[n]]
        foi.append((f"{met} valori", val, st, None))
        foi.append((f"{met} rapoarte", rap, st, None))
    ctx_v = ctx.copy()
    foi.append(("Context", ctx_v, pd.DataFrame("", index=ctx.index, columns=ctx.columns), None))
    scrie_excel_tabel(os.path.join(F["tab"], "Rezultate_pe_ani.xlsx"), foi)
    out["RMSE"][0].to_csv(os.path.join(F["tab"], "RMSE_pe_ani.csv"))
    out["CRPS"][0].to_csv(os.path.join(F["tab"], "CRPS_pe_ani.csv"))
    ctx.to_csv(os.path.join(F["tab"], "context_pe_ani.csv"))
    return {"RMSE": out["RMSE"][0], "CRPS": out["CRPS"][0], "context": ctx}
