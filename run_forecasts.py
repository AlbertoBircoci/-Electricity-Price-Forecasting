import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gc
import sys
import json
import time
import shutil
import hashlib
import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd

AICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AICI)
import models as M

H = 24

# =============================================================================
# COUNTRIES
# =============================================================================
# start = first day used; fereastra = rolling window in days (1461 or 730, as in the article)
# fara = series excluded from the models; cutie = (lat_min, lat_max, lon_min, lon_max)
TARI = {
    "RO": dict(nume="Romania",  fisier="baza_ro_completa_lat.csv", start="2018-09-01", fereastra=1461, fara=[],
               cutie=(43.6, 48.3, 20.3, 29.7)),
    "HU": dict(nume="Hungary",  start="2019-01-01", fereastra=1461, fara=[], cutie=(45.7, 48.6, 16.1, 22.9),
               nota="solar forecast starts on 2019-01-01"),
    "BG": dict(nume="Bulgaria", start="2018-09-01", fereastra=1461, fara=[], cutie=(41.2, 44.2, 22.4, 28.6)),
    "CZ": dict(nume="Czechia",  start="2018-09-01", fereastra=1461, fara=["w"], cutie=(48.5, 51.1, 12.1, 18.9),
               nota="wind forecast not available on ENTSO-E"),
    "SK": dict(nume="Slovakia", start="2018-09-01", fereastra=1461, fara=["w"], cutie=(47.7, 49.6, 16.8, 22.6),
               nota="mean wind forecast of 1.1 MW, negligible"),
    "SI": dict(nume="Slovenia", start="2018-09-01", fereastra=1461, fara=["w"], cutie=(45.4, 46.9, 13.4, 16.6),
               nota="wind forecast not available on ENTSO-E"),
    "AT": dict(nume="Austria",  start="2018-10-01", fereastra=1461, fara=[], cutie=(46.4, 49.0, 9.5, 17.2),
               nota="AT bidding zone exists since 2018-10-01"),
    "LT": dict(nume="Lithuania", start="2018-09-01", fereastra=1461, fara=[], cutie=(53.9, 56.5, 21.0, 26.9)),
    "GR": dict(nume="Greece",   start="2020-11-01", fereastra=730, fara=[], cutie=(34.8, 41.8, 19.4, 28.3),
               nota="Target Model / HEnEx since 2020-11-01"),
    "PL": dict(nume="Poland",   start="2020-04-10", fereastra=730, fara=[], cutie=(49.0, 54.9, 14.1, 24.2),
               nota="solar forecast starts on 2020-04-10"),
    "HR": dict(nume="Croatia",  start="2020-12-18", fereastra=730, fara=[], cutie=(42.4, 46.6, 13.5, 19.5),
               nota="wind and solar forecasts complete since 2020-12-18"),
    "EE": dict(nume="Estonia",  start="2020-09-02", fereastra=730, fara=[], cutie=(57.5, 59.7, 21.8, 28.2),
               nota="solar forecast starts on 2020-09-02"),
}
ORDINE_IMPLICITA = ["RO", "HU", "BG", "CZ", "SK", "SI", "AT", "LT", "GR", "PL", "HR", "EE"]

ULTIMA_ZI = "2026-08-31"
ZGOMOT_MAX = 0.01  # small uniform numbers instead of zeros, as in the article
PRAG_SOLAR_MW = 1.0  # above this, a solar value counts as generation
PRAG_ORE_RARE = 0.05  # hours above the threshold on fewer than 5% of days are treated as night hours
GOL_INTERPOLARE_H = 6  # gaps of at most 6 hours: linear interpolation
GB_PE_WORKER = 0.45  # memory per worker (GB)
GB_REZERVA = 2.0  # memory left free (GB)
CURS_BGN = 1.95583  # BGN per EUR (fixed rate)
ULTIMA_ZI_BGN = "2022-01-21"  # last delivery day with the Bulgarian price in BGN
COMB = ["ttf_eur_mwh_d2", "co2_eur_t_d2", "coal_eur_mwh_d2"]
NUME_COMB = {"ttf_eur_mwh_d2": "gas (TTF)", "co2_eur_t_d2": "CO2 (EUA)", "coal_eur_mwh_d2": "coal (API2)"}
# decimals of the quoted price; None = no grid (coal is converted from USD)
GRILA = {"ttf_eur_mwh_d2": 3, "co2_eur_t_d2": 2, "coal_eur_mwh_d2": None}
PRAG_CARBUNE = 0.005  # tolerance for a day lying on the line between its neighbours (coal)
FOLDER_REZ = "rezultate_tari"


# =============================================================================
# RESOURCES
# =============================================================================
def memorie_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / 2**30, vm.available / 2**30
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            s = MS(); s.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.ullTotalPhys / 2**30, s.ullAvailPhys / 2**30
        except Exception:
            pass
    try:
        info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return info["MemTotal"] / 2**20, info["MemAvailable"] / 2**20
    except Exception:
        return float("nan"), float("nan")


def alege_workeri(fix=None):
    cpu = os.cpu_count() or 2
    tot, liber = memorie_gb()
    if fix:
        return fix, cpu, tot, liber
    dupa_cpu = max(1, cpu - 1)
    dupa_ram = int((liber - GB_REZERVA) / GB_PE_WORKER) if np.isfinite(liber) else dupa_cpu
    return max(1, min(dupa_cpu, dupa_ram, 61)), cpu, tot, liber


def nu_dormi():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            return True
        except Exception:
            pass
    return False


# =============================================================================
# HOURS WITHOUT SUN (solar position at the corners of the country)
# =============================================================================
def elevatie_soare(lat, lon, t_utc):
    d = t_utc.dayofyear.values
    h = t_utc.hour.values + t_utc.minute.values / 60
    g = 2 * np.pi / 365 * (d - 1 + (h - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians((h * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)))


def ore_fara_soare(cutie):
    lat0, lat1, lon0, lon1 = cutie
    t = pd.date_range("2024-01-01", "2024-12-31 23:59", freq="5min", tz="Europe/Brussels")
    ora = t.hour
    intuneric = np.ones(len(t), bool)
    for la in (lat0, lat1):
        for lo in (lon0, lon1):
            intuneric &= elevatie_soare(la, lo, t.tz_convert("UTC")) < -0.83
    return [h for h in range(H) if intuneric[ora == h].all()]


def intuneric_pe_zile(cutie, zile):
    lat0, lat1, lon0, lon1 = cutie
    t = pd.date_range(zile[0], zile[-1] + pd.Timedelta(days=1), freq="10min", tz="Europe/Brussels")[:-1]
    tu = t.tz_convert("UTC")
    sus = np.zeros(len(t), bool)
    for la in (lat0, lat1):
        for lo in (lon0, lon1):
            sus |= elevatie_soare(la, lo, tu) >= -0.83
    zi = np.asarray((t.tz_localize(None).normalize() - zile[0]).days)
    ora = np.asarray(t.hour)
    ok = sus & (zi >= 0) & (zi < len(zile))
    lumina = np.zeros((len(zile), H), bool)
    lumina[zi[ok], ora[ok]] = True
    return ~lumina


def corecteaza_solar(arr, intuneric, rng):
    arr = np.array(arr, dtype=float)
    L = []
    gresite = intuneric & (arr > PRAG_SOLAR_MW)
    n1, mx1 = int(gresite.sum()), (float(arr[gresite].max()) if gresite.any() else 0.0)
    pe_ore = {h: int(gresite[:, h].sum()) for h in range(H) if gresite[:, h].any()}
    arr[intuneric] = rng.uniform(0, ZGOMOT_MAX, int(intuneric.sum()))
    L.append(f"solar, step 1 (sun below the horizon): {int(intuneric.sum())} hours replaced with noise "
             f"0-{ZGOMOT_MAX} MW; {n1} of them were > {PRAG_SOLAR_MW:g} MW (max {mx1:.1f} MW)"
             + (f"; by hour {pe_ore}" if pe_ore else ""))
    pondere = (arr > PRAG_SOLAR_MW).mean(axis=0)
    mereu = [h for h in range(H) if intuneric[:, h].all()]
    rare = [h for h in range(H) if pondere[h] < PRAG_ORE_RARE and h not in mereu]
    det = []
    for h in rare:
        m = arr[:, h] > PRAG_SOLAR_MW
        det.append(f"hour {h}: {int(m.sum())} days with > {PRAG_SOLAR_MW:g} MW (max {float(arr[:, h].max()):.1f} MW)")
        arr[:, h] = rng.uniform(0, ZGOMOT_MAX, arr.shape[0])
    L.append(f"solar, step 2 (hours above the threshold on fewer than {PRAG_ORE_RARE:.0%} of days, replaced on all days): "
             + ("; ".join(det) if det else "none"))
    zero = arr == 0
    arr[zero] = rng.uniform(0, ZGOMOT_MAX, int(zero.sum()))
    L.append(f"solar: hours dark all year {mereu}; daytime zeros replaced with noise: {int(zero.sum())}")
    L.append("solar after correction, by hour (hour: % of days above the threshold / max MW): "
             + ", ".join(f"{h}: {100 * (arr[:, h] > PRAG_SOLAR_MW).mean():.0f}%/{arr[:, h].max():.0f}" for h in range(H)))
    return arr, L


# =============================================================================
# DATA PREPARATION
# =============================================================================
def gaseste_fisier(tara, cfg):
    nume = [cfg.get("fisier")] if cfg.get("fisier") else []
    nume += [f"baza_{tara}_lat.csv", f"baza_{tara.lower()}_lat.csv"]
    for n in nume:
        for folder in (AICI, os.path.join(AICI, "date_tari")):
            c = os.path.join(folder, n)
            if os.path.exists(c):
                return c
    return None


def combustibili_ro():
    c = gaseste_fisier("RO", TARI["RO"])
    if c is None:
        raise FileNotFoundError("baza_ro_completa_lat.csv not found (source of the fuel prices).")
    d = pd.read_csv(c, parse_dates=["delivery_date"]).set_index("delivery_date")
    return d[["ttf_eur_mwh_d2", "co2_eur_t_d2", "coal_eur_mwh_d2"]]


def _sarbatoare(zi):
    from dateutil.easter import easter
    p = pd.Timestamp(easter(zi.year))
    if (zi.month, zi.day) in {(1, 1), (5, 1), (12, 24), (12, 25), (12, 26), (12, 31)}:
        return True
    return zi in (p - pd.Timedelta(days=2), p + pd.Timedelta(days=1))  # Good Friday, Easter Monday


# non-trading days (weekends, holidays) take the last closing price
def corecteaza_combustibili(ref):
    zi_pret = ref.index - pd.Timedelta(days=2)
    wd = zi_pret.dayofweek.to_numpy()
    corr = ref.copy()
    masca = pd.DataFrame(False, index=ref.index, columns=COMB)
    info = {}
    for c in COMB:
        v = ref[c].to_numpy(float)
        fara = wd >= 5  # Saturday and Sunday: no trading
        sarb, neclare = [], []
        for k in range(1, len(v) - 1):  # working days on the line between their neighbours
            if wd[k] >= 5:
                continue
            amp = abs(v[k + 1] - v[k - 1])
            if amp < 1e-9:
                continue
            d2 = abs(v[k + 1] - 2 * v[k] + v[k - 1])
            if d2 >= (PRAG_CARBUNE * amp if GRILA[c] is None else 1e-5):
                continue
            in_afara_grilei = GRILA[c] is not None and abs(v[k] - round(v[k], GRILA[c])) > 2e-5
            if _sarbatoare(zi_pret[k]) or in_afara_grilei:
                fara[k] = True
                sarb.append(zi_pret[k])
            else:  # may be a coincidence: left unchanged
                neclare.append(zi_pret[k])
        w = v.copy()
        w[fara] = np.nan
        w = pd.Series(w).ffill().to_numpy(copy=True)
        lipsa = np.isnan(w)
        w[lipsa] = v[lipsa]
        schimbat = ~np.isclose(w, v, rtol=0, atol=1e-12)
        corr[c] = w
        masca[c] = schimbat
        info[c] = dict(zile_weekend=int((wd >= 5).sum()), sarbatori=sarb, neclare=neclare,
                       schimbate=int(schimbat.sum()),
                       dif_medie=float(np.abs(w - v)[schimbat].mean()) if schimbat.any() else 0.0,
                       dif_max=float(np.abs(w - v).max()), medie=float(v.mean()))
    return corr, masca, info


_COMB = {}


def combustibili_corectati():
    if not _COMB:
        ref = combustibili_ro().reindex(pd.date_range(TARI["RO"]["start"], ULTIMA_ZI, freq="D"))
        if ref.isna().any().any():
            raise ValueError("Missing values in the fuel prices.")
        corr, masca, info = corecteaza_combustibili(ref)
        _COMB.update(serie=corr.where(masca, ref), info=info)
    return _COMB["serie"], _COMB["info"]


def pregateste(tara, cfg, folder, log):
    cols = lambda p: [f"{p}_h{h:02d}" for h in range(H)]  # noqa: E731
    cale = os.path.join(folder, f"baza_{tara}_pregatita.csv")
    zile = pd.date_range(cfg["start"], ULTIMA_ZI, freq="D")
    sursa = gaseste_fisier(tara, cfg)
    if sursa is None:
        raise FileNotFoundError(f"Data file for {tara} not found (baza_{tara}_lat.csv).")
    d = pd.read_csv(sursa, parse_dates=["delivery_date"]).set_index("delivery_date").sort_index()
    d = d.reindex(zile)
    rap = [f"Data preparation - {tara} ({cfg['nume']})", "=" * 70,
           f"Source: {os.path.basename(sursa)}",
           f"Period: {zile[0].date()} -> {zile[-1].date()} ({len(zile)} days); "
           f"rolling window: {cfg['fereastra']} days" + (f"; {cfg['nota']}" if cfg.get("nota") else "")]

    # fuel prices: the same for all countries
    fuel, info = combustibili_corectati()
    fuel = fuel.reindex(zile)
    if fuel.isna().any().any():
        raise ValueError(f"{tara}: days missing from the fuel prices.")
    for c in fuel.columns:
        d[c] = fuel[c]
        rap.append(f"{NUME_COMB[c]}: last closing price on non-trading days "
                   f"({info[c]['schimbate']} delivery days in the full sample)")

    d["month"] = zile.month
    d["sambata"] = (zile.dayofweek == 5).astype(int)
    d["duminica"] = (zile.dayofweek == 6).astype(int)
    d["dow"] = zile.dayofweek

    rng = np.random.default_rng([2020, sum(map(ord, tara)), 2])
    linii_solar = []

    for p, nume in (("p", "price"), ("load", "load"), ("wind", "wind"), ("solar", "solar")):
        k = {"p": "y", "load": "x", "wind": "w", "solar": "z"}[p]
        if k in cfg["fara"]:
            d[cols(p)] = 0.0
            rap.append(f"{nume}: excluded from the models ({cfg.get('nota', 'missing')})")
            continue
        tab = d[cols(p)].astype(float)
        n_lipsa0 = int(tab.isna().sum().sum())
        if n_lipsa0 > 0.5 * tab.size:
            raise ValueError(f"Series '{nume}' is almost entirely missing for {tara} ({n_lipsa0} of {tab.size} hours); "
                             f"add '{k}' to 'fara' in TARI to exclude it.")
        # 1) gaps of at most 6 consecutive hours: linear interpolation on the hourly series
        v = pd.Series(tab.to_numpy().ravel())
        lipsa = v.isna()
        grup = (lipsa != lipsa.shift()).cumsum()
        lung = lipsa.groupby(grup).transform("sum")
        v2 = v.interpolate(limit_area="inside")
        v2[lipsa & (lung > GOL_INTERPOLARE_H)] = np.nan
        tab = pd.DataFrame(v2.to_numpy().reshape(tab.shape), index=tab.index, columns=tab.columns)
        n_interp = n_lipsa0 - int(tab.isna().sum().sum())
        n_rest = int(tab.isna().sum().sum())
        zile_completate = int(tab.isna().any(axis=1).sum())
        gol_max = 0
        for c in tab.columns:
            m_ = tab[c].isna()
            if m_.any():
                gol_max = max(gol_max, int(m_.groupby((m_ != m_.shift()).cumsum()).sum().max()))
        # 2) longer gaps: values of the same hours on the previous day
        tab = tab.ffill()
        n_bfill = int(tab.isna().sum().sum())
        if n_bfill:  # start of the sample: first day with data
            tab = tab.bfill()
        if p == "p" and n_lipsa0:
            rap.append(f"WARNING: {n_lipsa0} missing price hours (filled as below)")
        if p == "solar":
            arr, linii_solar = corecteaza_solar(tab.to_numpy(), intuneric_pe_zile(cfg["cutie"], zile), rng)
            tab = pd.DataFrame(arr, index=tab.index, columns=tab.columns)
        d[cols(p)] = tab
        rap.append(f"{nume}: {n_lipsa0} missing hours; interpolated within the day (<= {GOL_INTERPOLARE_H} h): {n_interp}; "
                   f"filled with the same hours of the previous day: {n_rest - n_bfill} hours ({zile_completate} days, "
                   f"longest gap {gol_max} days)"
                   + (f"; at the start of the sample, copied from the first day with data: {n_bfill} hours" if n_bfill else ""))

    # Bulgarian prices are published in BGN up to ULTIMA_ZI_BGN
    if tara == "BG":
        m = zile <= pd.Timestamp(ULTIMA_ZI_BGN)
        d.loc[m, cols("p")] = d.loc[m, cols("p")] / CURS_BGN
        rap.append(f"price: {int(m.sum())} days (up to {ULTIMA_ZI_BGN}) divided by {CURS_BGN}")

    rap += linii_solar
    rest = d[[c for p in ("p", "load", "wind", "solar") for c in cols(p)] + COMB]
    if rest.isna().any().any():
        raise ValueError("Missing values remain after the preparation.")
    out = d.reset_index().rename(columns={"index": "delivery_date"})
    out["delivery_date"] = out["delivery_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(cale, index=False)
    with open(cale, "rb") as f_:
        amprenta = hashlib.md5(f_.read()).hexdigest()
    with open(os.path.join(folder, "raport_pregatire.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rap))
    for l in rap[2:]:
        log("   " + l)
    return cale, amprenta


# =============================================================================
# MODELS FOR ONE COUNTRY
# =============================================================================
def modele_pentru(cfg):
    lipsa = set(cfg["fara"])
    modele = []
    for m in M.construieste_lista_modele(M.SETARI["ANALIZE_SUPLIMENTARE"]):
        # without wind (or solar), FD+FW and FD+FS coincide with other specifications and are dropped,
        # as for Denmark in the article
        if lipsa and m["grup"] == "principal" and any(s in m["nume"] for s in ("(FD+FW+Fuels)", "(FD+FS+Fuels)")):
            continue
        exo = set(m["exo"])
        if lipsa & exo:
            m = dict(m, exo=sorted(exo - lipsa))
        modele.append(m)
    return modele


# =============================================================================
# IN-SAMPLE ANALYSIS
# =============================================================================
def analize_in_esantion(D, folder, t0, cfg):
    R = M.SETARI["FEREASTRA_ZILE"]
    toate = [k for k in ("x", "w", "z", "m", "g", "c") if k not in cfg["fara"]]
    orar = [k for k in ("x", "w", "z") if k in toate]
    et = {"x": "cerere", "w": "vant", "z": "solar", "m": "CO2", "g": "gaz", "c": "carbune"}
    des = M.construieste_design(D, dict(nume="ARX", familie="AR", bayes=None, exo=toate, lag_exo=False, trend=False))
    rows, rez = [], np.empty((R, H))
    k0 = 3 + 14
    for h in range(H):
        X = des["X"][h][t0 - R:t0]; y = D["y"][t0 - R:t0, h]
        B, XtXinv = M.ols(X, y[:, None]); e = y - X @ B[:, 0]
        s2 = e @ e / (len(y) - X.shape[1]); se = np.sqrt(np.diag(XtXinv) * s2)
        noapte = D["z"][t0 - R:t0, h].std() < 1.0
        for j, k in enumerate(orar + [k for k in ("m", "g", "c") if k in toate]):
            rows.append(dict(model="ARX (FD+RES+Fuels)", ora=h + 1, variabila=et[k], coeficient=B[k0 + j, 0],
                             t_stat=B[k0 + j, 0] / se[k0 + j], ora_fara_soare=bool(noapte and k == "z")))
        alte = np.delete(D["y"], h, axis=1)
        lag1 = np.full_like(alte, np.nan); lag1[1:] = alte[:-1]
        Xa = np.column_stack([X, lag1[t0 - R:t0]])
        Ba, _ = M.ols(Xa, y[:, None]); rez[:, h] = y - Xa @ Ba[:, 0]
    dv = M.construieste_design(D, dict(nume="VARX", familie="VAR", bayes=None, exo=toate, lag_exo=False, trend=False))
    X = dv["X"][t0 - R:t0]; Y = D["y"][t0 - R:t0]
    B, XtXinv = M.ols(X, Y); E = Y - X @ B; s2 = (E ** 2).sum(0) / (R - X.shape[1])
    off = 3 * H + 14
    for h in range(H):
        for i, k in enumerate(orar):
            j = off + i * H + h
            se = np.sqrt(XtXinv[j, j] * s2[h])
            rows.append(dict(model="VARX (FD+RES+Fuels), aceeasi ora", ora=h + 1, variabila=et[k],
                             coeficient=B[j, h], t_stat=B[j, h] / se,
                             ora_fara_soare=bool(k == "z" and D["z"][t0 - R:t0, h].std() < 1.0)))
    coef = pd.DataFrame(rows)
    coef.to_csv(os.path.join(folder, "coeficienti_in_esantion.csv"), index=False)
    corr = pd.DataFrame(np.corrcoef(rez.T), index=range(1, 25), columns=range(1, 25))
    corr.to_csv(os.path.join(folder, "corelatii_reziduuri_model_auxiliar.csv"))
    sub = coef[coef["model"].str.startswith("ARX") & ~coef["ora_fara_soare"]]
    rz = sub.groupby("variabila").agg(coef_mediu=("coeficient", "mean"),
                                      ore_semnif_neg=("t_stat", lambda s: int((s < -1.96).sum())),
                                      ore_semnif_poz=("t_stat", lambda s: int((s > 1.96).sum())))
    off_diag = corr.values[~np.eye(24, dtype=bool)]
    return rz, float(np.mean(off_diag)), float(np.min(off_diag))


# =============================================================================
# FORECASTS (parallel, saved in chunks)
# =============================================================================
def cale_bucata(F, nume, z0):
    return os.path.join(F["prog"], "_bucati", f"{M.nume_fisier(nume)}__{int(z0)}.npz")


def prognoze(modele, zile_eval, D, cale_lat, F, workeri_fix, log):
    os.makedirs(os.path.join(F["prog"], "_bucati"), exist_ok=True)
    pas = M.SETARI["ZILE_PE_SARCINA"]

    def model_gata(m):
        cf = os.path.join(F["prog"], M.nume_fisier(m["nume"]) + ".npz")
        if not os.path.exists(cf):
            return False
        try:
            with np.load(cf) as z:
                return len(z["zile"]) == len(zile_eval) and bool((z["zile"] == zile_eval).all())
        except Exception:
            return False

    def asambleaza(m):
        parti = []
        for i in range(0, len(zile_eval), pas):
            with np.load(cale_bucata(F, m["nume"], zile_eval[i])) as z:
                parti.append({k: z[k].copy() for k in ("zile", "mu", "q", "crps", "logs")})
        zz = np.concatenate([p["zile"] for p in parti])
        out = {k: np.concatenate([p[k] for p in parti]) for k in ("mu", "q", "crps", "logs")}
        np.savez_compressed(os.path.join(F["prog"], M.nume_fisier(m["nume"]) + ".npz"),
                            zile=zz, date=D["date"][zz], y=D["y"][zz], **out)
        for i in range(0, len(zile_eval), pas):
            try:
                os.remove(cale_bucata(F, m["nume"], zile_eval[i]))
            except OSError:
                pass

    def bucata_ok(m, zb):
        c = cale_bucata(F, m["nume"], zb[0])
        if not os.path.exists(c):
            return False
        try:
            with np.load(c) as z:
                return len(z["zile"]) == len(zb) and bool((z["zile"] == zb).all())
        except Exception:
            return False  # incomplete chunk: recomputed

    ordine = {"VAR_NW": 0, "AR_NW": 1, "VAR_MN": 2, "VAR_None": 3, "AR_None": 4}
    for incercare in range(1, 4):
        de_facut = [(idm, m) for idm, m in enumerate(modele) if not model_gata(m)]
        if not de_facut:
            break
        sarcini, complete = [], []
        for idm, m in de_facut:
            lipsa = [zile_eval[i:i + pas] for i in range(0, len(zile_eval), pas)
                     if not bucata_ok(m, zile_eval[i:i + pas])]
            if lipsa:
                sarcini += [(m, zb, idm) for zb in lipsa]
            else:
                complete.append(m)
        for m in complete:
            asambleaza(m); log(f"   saved (from existing chunks): {m['nume']}")
        if not sarcini:
            continue
        sarcini.sort(key=lambda s: ordine.get(f"{s[0]['familie']}_{s[0]['bayes']}", 9))
        rest = {}
        for m, _, _ in sarcini:
            rest[m["nume"]] = rest.get(m["nume"], 0) + 1
        dupa_model = {m["nume"]: m for _, m in de_facut}
        nw, cpu, tot, liber = alege_workeri(workeri_fix)
        nw = max(1, min(nw, len(sarcini)) // (2 ** (incercare - 1)))
        log(f"   {cpu} cores, RAM {tot:.1f} GB ({liber:.1f} GB free) -> {nw} processes; "
            f"{len(de_facut)} models, {len(sarcini)} chunks of {pas} days")
        t_p, gata, erori = time.time(), 0, 0
        try:
            with ProcessPoolExecutor(max_workers=nw, initializer=M._init_worker,
                                     initargs=(cale_lat, dict(M.SETARI))) as ex:
                fut = [ex.submit(M._sarcina, *s) for s in sarcini]
                for f in as_completed(fut):
                    nume, zile, res, err = f.result()
                    gata += 1
                    if err:
                        erori += 1
                        log(f"   ERROR in {nume} (days {zile[0]}-{zile[-1]}):\n{err}")
                        continue
                    np.savez(cale_bucata(F, nume, zile[0]), zile=np.array(zile), **res)
                    rest[nume] -= 1
                    if rest[nume] == 0:
                        asambleaza(dupa_model[nume]); log(f"   saved: {nume}")
                    if gata % max(1, len(sarcini) // 50) == 0 or gata == len(sarcini):
                        el = time.time() - t_p
                        log(f"   progress: {gata}/{len(sarcini)} chunks, {el / 60:.0f} min, "
                            f"~{el / gata * (len(sarcini) - gata) / 60:.0f} min left")
                    del res
            if erori == 0:
                break
            log(f"   {erori} chunks failed: retrying ({incercare}/3)")
        except BrokenProcessPool:
            log(f"   A worker process died (usually out of memory); retrying with fewer processes ({incercare}/3)")
        gc.collect()
    neterminate = [m["nume"] for m in modele if not model_gata(m)]
    return neterminate


# =============================================================================
# EVALUATION
# =============================================================================
def evalueaza(modele, D, F, radacina, tara, cfg, zile_eval, rez_coef, corr_med, t_start, log):
    S = M.SETARI
    P = {}
    for m in modele:
        cf = os.path.join(F["prog"], M.nume_fisier(m["nume"]) + ".npz")
        if os.path.exists(cf):
            with np.load(cf, allow_pickle=True) as z:
                P[m["nume"]] = {k: z[k].copy() for k in z.files}
    modele = [m for m in modele if m["nume"] in P]
    if not {"AR", "VAR"} <= set(P):
        raise RuntimeError("AR/VAR benchmark forecasts are missing.")
    ref = "AR"
    y = P[ref]["y"]
    se = {n: (P[n]["mu"] - y) ** 2 for n in P}
    crps = {n: P[n]["crps"] for n in P}
    logs = {n: P[n]["logs"] for n in P}
    ore = list(range(H)); varf = S["ORE_VARF"]

    def tabel_metrica(loss, rad):
        rows = {}
        for m in modele:
            v = loss[m["nume"]].mean(axis=0)
            v = np.sqrt(v) if rad else v
            rows[m["nume"]] = list(v) + [v.mean(), v[varf].mean()]
        return pd.DataFrame(rows, index=[str(h + 1) for h in ore] + ["Avg", "Avg8-20"]).T

    RM, CR, LS = tabel_metrica(se, True), tabel_metrica(crps, False), tabel_metrica(logs, False)
    dmp = {"RMSE": {}, "CRPS": {}}
    for met, loss in (("RMSE", se), ("CRPS", crps)):
        for m in modele:
            b = M.benchmark_pentru(m)
            if m["nume"] == b:
                dmp[met][m["nume"]] = [np.nan] * (H + 2); continue
            pv = [M.dm_test(loss[b][:, h], loss[m["nume"]][:, h])[1] for h in ore]
            pv.append(M.dm_test(loss[b].mean(1), loss[m["nume"]].mean(1))[1])
            pv.append(M.dm_test(loss[b][:, varf].mean(1), loss[m["nume"]][:, varf].mean(1))[1])
            dmp[met][m["nume"]] = pv
    DMP = {k: pd.DataFrame(v, index=RM.columns).T for k, v in dmp.items()}

    def mcs_tabel(loss, nume_modele, seed):
        g = pd.DataFrame(False, index=nume_modele, columns=RM.columns)
        pv = pd.DataFrame(np.nan, index=nume_modele, columns=RM.columns)
        for j, col in enumerate(RM.columns):
            if col == "Avg":
                Lm = np.column_stack([loss[n].mean(1) for n in nume_modele])
            elif col == "Avg8-20":
                Lm = np.column_stack([loss[n][:, varf].mean(1) for n in nume_modele])
            else:
                Lm = np.column_stack([loss[n][:, j] for n in nume_modele])
            bloc = max(1, min(S["MCS_BLOC"], Lm.shape[0] // 3))
            p = M.mcs(Lm, S["MCS_ALPHA"], S["MCS_BOOTSTRAP"], bloc, seed + j)
            pv[col] = p; g[col] = p >= S["MCS_ALPHA"]
        return g, pv

    m8 = [m["nume"] for m in modele if m["principal8"]]
    mP = [m["nume"] for m in modele if m["grup"] == "principal"]
    log(f"   Model Confidence Set ({len(m8)} and {len(mP)} models)")
    G8 = {met: mcs_tabel(l, m8, 11) for met, l in (("RMSE", se), ("CRPS", crps))}
    GP = {met: mcs_tabel(l, mP, 23) for met, l in (("RMSE", se), ("CRPS", crps))}

    cols_tab = [str(h + 1) for h in S["ORE_TABEL"]] + ["Avg", "Avg8-20"]

    def foi_pentru(met, TAB, nume_m, G, cols):
        val = TAB.loc[nume_m, cols]
        rap = val.copy()
        for n in nume_m:
            b = "AR" if n.startswith(("AR", "BAR")) else "VAR"
            if n != b:
                rap.loc[n] = val.loc[n] / TAB.loc[b, cols]
        st = DMP[met].loc[nume_m, cols]
        fmap = st.map if hasattr(pd.DataFrame, "map") else st.applymap
        st = fmap(lambda p: M.stele(p) if pd.notna(p) else "")
        st[["Avg", "Avg8-20"]] = ""
        gri = G[0].loc[nume_m, cols]
        return [(f"{met} valori", val, st, gri), (f"{met} rapoarte", rap, st, gri)]

    M.scrie_excel_tabel(os.path.join(F["tab"], "Tabel1_RMSE.xlsx"), foi_pentru("RMSE", RM, m8, G8["RMSE"], cols_tab))
    M.scrie_excel_tabel(os.path.join(F["tab"], "Tabel2_CRPS.xlsx"), foi_pentru("CRPS", CR, m8, G8["CRPS"], cols_tab))
    cols_all = list(RM.columns)
    M.scrie_excel_tabel(os.path.join(F["tab"], "Tabele_S_toate_orele.xlsx"),
                         foi_pentru("RMSE", RM, mP, GP["RMSE"], cols_all) + foi_pentru("CRPS", CR, mP, GP["CRPS"], cols_all))
    RM.to_csv(os.path.join(F["tab"], "RMSE_toate_modelele.csv"))
    CR.to_csv(os.path.join(F["tab"], "CRPS_toate_modelele.csv"))
    LS.to_csv(os.path.join(F["tab"], "LogScore_toate_modelele.csv"))
    DMP["RMSE"].to_csv(os.path.join(F["tab"], "DM_pvalori_RMSE.csv"))
    DMP["CRPS"].to_csv(os.path.join(F["tab"], "DM_pvalori_CRPS.csv"))
    GP["RMSE"][1].to_csv(os.path.join(F["tab"], f"MCS_pvalori_RMSE_{len(mP)}modele.csv"))
    GP["CRPS"][1].to_csv(os.path.join(F["tab"], f"MCS_pvalori_CRPS_{len(mP)}modele.csv"))
    rows = []
    for n in P:
        df = pd.DataFrame(P[n]["mu"], columns=[f"h{h + 1:02d}" for h in ore])
        df.insert(0, "data", pd.to_datetime(P[n]["date"])); df.insert(0, "model", n)
        rows.append(df)
    real = pd.DataFrame(y, columns=[f"h{h + 1:02d}" for h in ore])
    real.insert(0, "data", pd.to_datetime(P[ref]["date"])); real.insert(0, "model", "REAL")
    pd.concat([real] + rows).to_csv(os.path.join(F["tab"], "prognoze_punctuale_toate.csv.gz"), index=False)
    del rows, real

    log("   Results by year")
    pe_ani = M.evaluare_pe_ani(P, modele, D, se, crps, varf, F)

    if S["ANALIZE_SUPLIMENTARE"]:
        rows = []
        for m in modele:
            n = m["nume"]; b = M.benchmark_pentru(m)
            rows.append(dict(grup=m["grup"], model=n, RMSE_Avg=RM.loc[n, "Avg"], RMSE_Avg8_20=RM.loc[n, "Avg8-20"],
                             CRPS_Avg=CR.loc[n, "Avg"], LogScore_Avg=LS.loc[n, "Avg"],
                             DM_p_RMSE_vs_benchmark=DMP["RMSE"].loc[n, "Avg"],
                             DM_p_CRPS_vs_benchmark=DMP["CRPS"].loc[n, "Avg"], benchmark=b))
        sup = pd.DataFrame(rows)
        sup.to_csv(os.path.join(F["sup"], "rezumat_toate_modelele.csv"), index=False)
        try:
            with pd.ExcelWriter(os.path.join(F["sup"], "analize_suplimentare.xlsx")) as xw:
                refm = sup[sup["model"].isin(["ARX (FD+RES+Fuels)", "VARX (FD+RES+Fuels)",
                                               "BVARX (FD+RES+Fuels)", "BVAR", "VAR", "AR"])]
                for gname, gdf in sup.groupby("grup", sort=False):
                    pd.concat([gdf, refm]).drop_duplicates("model").round(4).to_excel(xw, sheet_name=gname[:31], index=False)
        except Exception as e:
            log(f"   (could not write the Excel file: {e})")


    def g(TAB, n, c="Avg"):
        return TAB.loc[n, c] if n in TAB.index else float("nan")

    def pct(a, b):
        return 100 * (a - b) / a

    d0, d1 = pd.Timestamp(D["date"][zile_eval[0]]).date(), pd.Timestamp(D["date"][zile_eval[-1]]).date()
    R = S["FEREASTRA_ZILE"]
    L = [f"SUMMARY - {cfg['nume']} ({tara})", "=" * 72,
         f"Evaluation period: {d0} - {d1} ({len(zile_eval)} days); rolling window: {R} days.",
         f"Bayesian estimation: {S['METODA_BAYES']}, {S['N_EXTRAGERI']} draws, lambda = {S['LAMBDA']}."]
    if cfg["fara"]:
        L.append("Excluded series: " + ", ".join({"w": "wind", "z": "solar"}[k] for k in cfg["fara"])
                 + (f" ({cfg['nota']})" if cfg.get("nota") else "") + f"; {len(mP)} main models.")
    L += ["", "1. Univariate vs multivariate (seasonality only):",
          f"   average RMSE: AR {g(RM,'AR'):.3f} -> VAR {g(RM,'VAR'):.3f} ({pct(g(RM,'AR'), g(RM,'VAR')):+.1f}%)",
          f"   average CRPS: AR {g(CR,'AR'):.3f} -> VAR {g(CR,'VAR'):.3f} ({pct(g(CR,'AR'), g(CR,'VAR')):+.1f}%)",
          "2. Full model (FD+RES+Fuels):"]
    for n in ("ARX (FD+RES+Fuels)", "BARX (FD+RES+Fuels)", "VARX (FD+RES+Fuels)", "BVARX (FD+RES+Fuels)"):
        b = "AR" if n.startswith(("AR", "BAR")) else "VAR"
        L.append(f"   {n:24s} RMSE {g(RM,n):.3f} (vs {b}: {pct(g(RM,b), g(RM,n)):+.1f}%), "
                 f"Avg8-20 {g(RM,n,'Avg8-20'):.3f}, CRPS {g(CR,n):.3f} (vs {b}: {pct(g(CR,b), g(CR,n)):+.1f}%)")
    best = RM.loc[mP, "Avg"].idxmin(); bestc = CR.loc[mP, "Avg"].idxmin()
    L.append(f"3. Best model (of {len(mP)}): RMSE -> {best} ({RM.loc[best,'Avg']:.3f}); "
             f"CRPS -> {bestc} ({CR.loc[bestc,'Avg']:.3f})")
    L.append("4. Wind vs solar (BVARX):")
    if cfg["fara"]:
        L.append("   not applicable (one series is missing).")
    else:
        for et_, n in (("wind only  (FD+FW+Fuels)", "BVARX (FD+FW+Fuels)"), ("solar only (FD+FS+Fuels)", "BVARX (FD+FS+Fuels)"),
                       ("both       (FD+RES+Fuels)", "BVARX (FD+RES+Fuels)")):
            L.append(f"   {et_}: RMSE {g(RM,n):.3f}, Avg8-20 {g(RM,n,'Avg8-20'):.3f}")
    L.append(f"5. Model Confidence Set ({len(m8)} models, 10%): times each model is included (26 columns):")
    for met in ("RMSE", "CRPS"):
        cnt = G8[met][0].sum(axis=1).sort_values(ascending=False)
        L.append(f"   {met}: " + ", ".join(f"{k} {v}" for k, v in cnt.items()))
    L.append("6. In sample (first window, full ARX): hours with |t| > 1.96 (night hours excluded for solar):")
    for var_, r in rez_coef.iterrows():
        L.append(f"   {var_:8s}: mean coefficient {r['coef_mediu']:+.4f}; negative {int(r['ore_semnif_neg'])}, "
                 f"positive {int(r['ore_semnif_poz'])}")
    L.append(f"   Mean correlation between hourly residuals (auxiliary model): {corr_med:.2f}")
    L += ["", "7. By year (average RMSE over 24 hours):"]
    ani_cols = [c for c in pe_ani["RMSE"].columns if c != "Toata perioada"]
    L.append("   " + " " * 26 + "".join(f"{c:>11s}" for c in ani_cols))
    for n in ("AR", "VAR", "VARX (FD+RES+Fuels)", "BVARX (FD+RES+Fuels)", "BVARX (FD+FW+Fuels)", "BVARX (FD+FS+Fuels)"):
        if n in pe_ani["RMSE"].index:
            L.append(f"   {n:26s}" + "".join(f"{pe_ani['RMSE'].loc[n, c]:11.2f}" for c in ani_cols))
    ctx = pe_ani["context"]
    L.append(f"   {'(mean price, EUR/MWh)':26s}" + "".join(f"{ctx.loc[c, 'pret_mediu']:11.1f}" for c in ani_cols))
    L.append(f"   {'(price std. dev.)':26s}" + "".join(f"{ctx.loc[c, 'pret_abatere_std']:11.1f}" for c in ani_cols))
    L += ["", f"Total time: {(time.time() - t_start) / 60:.1f} min."]
    txt = "\n".join(L)
    with open(os.path.join(radacina, "00_REZUMAT.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    log("\n" + txt)
    sumar = dict(tara=tara, nume=cfg["nume"], evaluare_de_la=str(d0), evaluare_pana_la=str(d1),
                 zile_evaluare=len(zile_eval), fereastra=R, serii_excluse=",".join(cfg["fara"]),
                 modele=len(modele),
                 RMSE_AR=g(RM, "AR"), RMSE_VAR=g(RM, "VAR"), RMSE_BVARX_full=g(RM, "BVARX (FD+RES+Fuels)"),
                 CRPS_AR=g(CR, "AR"), CRPS_VAR=g(CR, "VAR"), CRPS_BVARX_full=g(CR, "BVARX (FD+RES+Fuels)"),
                 cel_mai_bun_RMSE=best, cel_mai_bun_CRPS=bestc)
    del P, se, crps, logs
    return sumar


# =============================================================================
# ONE COUNTRY
# =============================================================================
def ruleaza_tara(tara, cfg, args, logg):
    t_start = time.time()
    radacina = os.path.join(AICI, args.folder, tara)
    F = {k: os.path.join(radacina, v) for k, v in dict(
        prep="00_date_pregatite", ins="02_in_esantion", prog="03_prognoze",
        tab="04_tabele", sup="06_analize_suplimentare").items()}
    for p in F.values():
        os.makedirs(p, exist_ok=True)
    flog = open(os.path.join(radacina, "jurnal.txt"), "a", encoding="utf-8")

    def log(msg):
        logg(msg); flog.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"); flog.flush()

    try:
        M.SETARI.update(json.loads(args.setari_baza))
        M.SETARI.update(FEREASTRA_ZILE=cfg["fereastra"])
        log(f"Settings: {json.dumps({k: v for k, v in M.SETARI.items() if k not in ('ORE_VARF', 'ORE_TABEL')}, ensure_ascii=False)}")
        log("1) Data preparation")
        cale_lat, amprenta = pregateste(tara, cfg, F["prep"], log)
        # if the prepared data changed, the old forecasts are no longer valid
        c_amp = os.path.join(F["prep"], "amprenta_date.txt")
        veche = open(c_amp).read().strip() if os.path.exists(c_amp) else None
        if veche != amprenta and os.listdir(F["prog"]):
            log("   Prepared data changed since the previous run: old forecasts of this country are removed.")
            shutil.rmtree(F["prog"], ignore_errors=True); os.makedirs(F["prog"], exist_ok=True)
            for f_ in ("GATA.txt", "GATA_PRINCIPAL.txt", "00_REZUMAT.txt"):
                if os.path.exists(os.path.join(radacina, f_)):
                    os.remove(os.path.join(radacina, f_))
        with open(c_amp, "w") as f_:
            f_.write(amprenta)
        if args.fara_suplimentare:
            for f_ in ("rezumat_toate_modelele.csv", "analize_suplimentare.xlsx"):
                if os.path.exists(os.path.join(F["sup"], f_)):
                    os.remove(os.path.join(F["sup"], f_))
        D = M.citeste_date(cale_lat)
        T = len(D["date"]); R = M.SETARI["FEREASTRA_ZILE"]
        t0 = max(M.SETARI["LAGURI"]) + R
        zile_eval = np.arange(t0, T)
        if args.test:
            zile_eval = zile_eval[:args.zile_test]
        log(f"   {T} days; window {R}; evaluation {len(zile_eval)} days "
            f"({pd.Timestamp(D['date'][zile_eval[0]]).date()} - {pd.Timestamp(D['date'][zile_eval[-1]]).date()})")
        log("2) In-sample analysis (first window)")
        rez_coef, corr_med, corr_min = analize_in_esantion(D, F["ins"], t0, cfg)
        modele = modele_pentru(cfg)
        with open(os.path.join(radacina, "lista_modele.json"), "w", encoding="utf-8") as f:
            json.dump(modele, f, ensure_ascii=False, indent=1)
        log(f"3) Forecasts: {len(modele)} models")
        neterminate = prognoze(modele, zile_eval, D, cale_lat, F, args.workeri, log)
        if neterminate:
            log(f"   WARNING: models not finished after 3 attempts: {neterminate}")
        log("4) Evaluation")
        sumar = evalueaza(modele, D, F, radacina, tara, cfg, zile_eval, rez_coef, corr_med, t_start, log)
        sumar["stare"] = (("DONE" if not args.fara_suplimentare else "DONE (main models only)")
                          if not neterminate else f"PARTIAL ({len(neterminate)} models missing)")
        if not neterminate:
            for f_ in (["GATA_PRINCIPAL.txt"] if args.fara_suplimentare else ["GATA_PRINCIPAL.txt", "GATA.txt"]):
                with open(os.path.join(radacina, f_), "w", encoding="utf-8") as f:
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
        return sumar
    finally:
        flog.close()
        gc.collect()


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tari", nargs="+", default=ORDINE_IMPLICITA)
    ap.add_argument("--workeri", type=int, default=None, help="number of processes (default: automatic)")
    ap.add_argument("--test", action="store_true", help="quick check run")
    ap.add_argument("--zile-test", type=int, default=20)
    ap.add_argument("--refa", nargs="*", default=[], help="countries to rerun even if finished")
    ap.add_argument("--fara-suplimentare", action="store_true",
                    help="main models only, without the robustness variants")
    args = ap.parse_args()
    if args.fara_suplimentare:
        M.SETARI["ANALIZE_SUPLIMENTARE"] = False
    args.folder = FOLDER_REZ
    if args.test:
        M.SETARI.update(N_EXTRAGERI=300, BURN_IN=50, MCS_BOOTSTRAP=300, ZILE_PE_SARCINA=5)
        args.folder = FOLDER_REZ + "_TEST"
    args.setari_baza = json.dumps(M.SETARI)
    rad = os.path.join(AICI, args.folder)
    os.makedirs(rad, exist_ok=True)
    fgen = open(os.path.join(rad, "jurnal_general.txt"), "a", encoding="utf-8")

    def logg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); fgen.write(line + "\n"); fgen.flush()

    logg("=" * 70)
    logg(f"Countries ({len(args.tari)}): {' '.join(args.tari)}")
    nu_dormi()
    cale_sum = os.path.join(rad, "00_REZUMAT_TOATE_TARILE.csv")
    sumare = pd.read_csv(cale_sum).set_index("tara").to_dict("index") if os.path.exists(cale_sum) else {}
    refa = [t.upper() for t in args.refa]
    for tara in [t.upper() for t in args.tari]:
        if tara not in TARI:
            logg(f"{tara}: not in TARI, skipped"); continue
        gata = os.path.join(rad, tara, "GATA.txt")
        amp = os.path.join(rad, tara, "00_date_pregatite", "amprenta_date.txt")
        gata_p = os.path.join(rad, tara, "GATA_PRINCIPAL.txt")
        terminat = os.path.exists(gata) or (args.fara_suplimentare and os.path.exists(gata_p))
        if terminat and os.path.exists(amp) and tara not in refa:
            logg(f"=== {tara}: already done, skipped"); continue
        if tara in refa:
            for f_ in (gata, gata_p):
                if os.path.exists(f_):
                    os.remove(f_)
        logg(f"=== {tara} ({TARI[tara]['nume']}) ===")
        try:
            s = ruleaza_tara(tara, TARI[tara], args, logg)
        except KeyboardInterrupt:
            logg("Interrupted. Finished work is saved; rerun to continue.")
            break
        except Exception:
            err = traceback.format_exc()
            logg(f"   ERROR for {tara}:\n{err}")
            s = dict(tara=tara, nume=TARI[tara]["nume"], stare="ERROR")
        gc.collect()
        sumare[s["tara"]] = {k: v for k, v in s.items() if k != "tara"}
        df = pd.DataFrame.from_dict(sumare, orient="index"); df.index.name = "tara"
        df.to_csv(cale_sum)
        tot, liber = memorie_gb()
        logg(f"   memory after {tara}: {liber:.1f} of {tot:.1f} GB free")
    if sumare:
        df = pd.DataFrame.from_dict(sumare, orient="index"); df.index.name = "tara"
        cols = [c for c in ["nume", "stare", "evaluare_de_la", "evaluare_pana_la", "fereastra", "serii_excluse",
                            "RMSE_AR", "RMSE_VAR", "RMSE_BVARX_full", "CRPS_AR", "CRPS_VAR", "CRPS_BVARX_full",
                            "cel_mai_bun_RMSE"] if c in df.columns]
        txt = df[cols].round(3).to_string()
        with open(os.path.join(rad, "00_REZUMAT_TOATE_TARILE.txt"), "w", encoding="utf-8") as f:
            f.write(txt)
        logg("\nSUMMARY\n" + txt)
    fgen.close()


if __name__ == "__main__":
    main()