import io
import os
import sys
import time
import zipfile
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# SETTINGS
# =============================================================================
TARI_IMPLICIT = ["HU", "BG", "CZ", "SK", "SI", "AT", "LT", "GR", "PL", "HR", "EE", "LV", "RS"]
NUME_TARA = {"HU": "Hungary", "BG": "Bulgaria", "GR": "Greece", "RO": "Romania", "CZ": "Czechia",
             "SK": "Slovakia", "PL": "Poland", "SI": "Slovenia", "HR": "Croatia", "AT": "Austria",
             "EE": "Estonia", "LV": "Latvia", "LT": "Lithuania", "RS": "Serbia"}
PRIMA_ZI = pd.Timestamp("2018-09-01")
ULTIMA_ZI = pd.Timestamp("2026-08-31")
ZILE_REZERVA = 14
ORA_PIETEI = "Europe/Brussels"
ORE_NOAPTE = [0, 1, 2, 3, 21, 22, 23]
ZGOMOT_MAX = 0.01
GOL_MAX_PRET_H = 2
GOL_MAX_EXO_H = 6
SAMANTA = 2020
FOLDER = Path(__file__).resolve().parent / "date_tari"
COMBUSTIBILI = ["ttf_eur_mwh_d2", "co2_eur_t_d2", "coal_eur_mwh_d2"]
H = 24


# =============================================================================
# DOWNLOAD (cached by year)
# =============================================================================
def _cale_cache(tara, serie, an):
    return FOLDER / "raw" / f"{tara}_{serie}_{an}.csv"


def _citeste_cache(cale):
    d = pd.read_csv(cale, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def _descarca_an(client, tara, serie, s, e):
    from entsoe.exceptions import NoMatchingDataError
    try:
        if serie == "pret":
            x = client.query_day_ahead_prices(tara, start=s, end=e).to_frame("pret")
        elif serie == "consum":
            x = client.query_load_forecast(tara, start=s, end=e)
            x = x.iloc[:, [0]].set_axis(["consum"], axis=1) if isinstance(x, pd.DataFrame) else x.to_frame("consum")
        else:  # wind and solar come together
            x = client.query_wind_and_solar_forecast(tara, start=s, end=e)
            col = {c: str(c).lower() for c in x.columns}
            solar = [c for c, n in col.items() if "solar" in n]
            vant = [c for c, n in col.items() if "wind" in n]
            x = pd.DataFrame({"solar": x[solar].sum(axis=1, min_count=1) if solar else np.nan,
                              "vant": x[vant].sum(axis=1, min_count=1) if vant else np.nan}, index=x.index)
    except NoMatchingDataError:
        return pd.DataFrame()
    x.index = pd.DatetimeIndex(x.index).tz_convert("UTC")
    return x[~x.index.duplicated(keep="last")].sort_index()


def descarca(client, tara, log):
    (FOLDER / "raw").mkdir(parents=True, exist_ok=True)
    tz = ORA_PIETEI
    start = (PRIMA_ZI - pd.Timedelta(days=ZILE_REZERVA)).tz_localize(tz)
    end = (ULTIMA_ZI + pd.Timedelta(days=2)).tz_localize(tz)
    out, esuate = {}, []
    for serie in ("pret", "consum", "vant_solar"):
        bucati = []
        for an in range(start.year, end.year + 1):
            cale = _cale_cache(tara, serie, an)
            if cale.exists():
                bucati.append(_citeste_cache(cale))
                continue
            s = max(start, pd.Timestamp(f"{an}-01-01", tz=tz))
            e = min(end, pd.Timestamp(f"{an + 1}-01-01", tz=tz))
            for incercare in range(1, 4):
                try:
                    log(f"   downloading {tara} {serie} {an}")
                    x = _descarca_an(client, tara, serie, s, e)
                    break
                except Exception as ex:
                    log(f"      {type(ex).__name__}: {str(ex)[:150]} (attempt {incercare}/3)")
                    time.sleep(10 * incercare)
            else:
                log(f"      FAILED: {tara} {serie} {an}")
                esuate.append(f"{serie} {an}")
                continue
            if len(x) == 0:
                log(f"      no data on ENTSO-E for {tara} {serie} {an}")
            x.to_csv(cale)
            bucati.append(x)
            time.sleep(1)
        out[serie] = pd.concat(bucati) if bucati else pd.DataFrame()
    return out, esuate


def citeste_doar_cache(tara):
    out = {}
    for serie in ("pret", "consum", "vant_solar"):
        fis = sorted((FOLDER / "raw").glob(f"{tara}_{serie}_*.csv"))
        out[serie] = pd.concat([_citeste_cache(f) for f in fis]) if fis else pd.DataFrame()
    return out


# =============================================================================
# PROCESSING: from UTC to a day x hour table (market time)
# =============================================================================
def in_ora_pietei(s):
    zile = pd.date_range(PRIMA_ZI, ULTIMA_ZI, freq="D")
    if s is None or len(s.dropna()) == 0:
        return pd.DataFrame(np.nan, index=zile, columns=range(H)), pd.DataFrame(False, index=zile, columns=range(H))
    s = s[~s.index.duplicated(keep="last")].sort_index().resample("1h").mean()
    loc = s.index.tz_convert(ORA_PIETEI)
    d = pd.DataFrame({"zi": loc.tz_localize(None).normalize(), "ora": loc.hour, "v": s.values})
    d = d.drop_duplicates(["zi", "ora"], keep="first")
    tab = d.pivot(index="zi", columns="ora", values="v").reindex(index=zile, columns=range(H))
    # missing hour at the spring clock change (last Sunday of March, hour 2)
    vara = [z for z in zile if z.month == 3 and z.dayofweek == 6 and z.day > 24]
    interp = pd.DataFrame(False, index=zile, columns=range(H))
    for z in vara:
        if pd.isna(tab.at[z, 2]) and pd.notna(tab.at[z, 1]) and pd.notna(tab.at[z, 3]):
            tab.at[z, 2] = (tab.at[z, 1] + tab.at[z, 3]) / 2
            interp.at[z, 2] = True
    return tab, interp


def umple_goluri(tab, max_h):
    v = pd.Series(tab.to_numpy().ravel())
    lipsa = v.isna()
    grup = (lipsa != lipsa.shift()).cumsum()
    lung = lipsa.groupby(grup).transform("sum")
    v2 = v.interpolate(limit_area="inside")
    v2[lipsa & (lung > max_h)] = np.nan
    umplut = (lipsa & v2.notna()).to_numpy().reshape(tab.shape)
    return pd.DataFrame(v2.to_numpy().reshape(tab.shape), index=tab.index, columns=tab.columns), umplut


def zgomot_solar(tab, rng):
    noapte = tab[ORE_NOAPTE].to_numpy()
    n_mari = int(np.nansum(noapte > 1))
    max_noapte = float(np.nanmax(noapte)) if np.isfinite(noapte).any() else np.nan
    n_neg = int(np.nansum(tab.to_numpy() < 0))
    arr = tab.to_numpy().copy()
    zero = arr == 0
    arr[zero] = rng.uniform(0, ZGOMOT_MAX, zero.sum())
    return pd.DataFrame(arr, index=tab.index, columns=tab.columns), n_mari, max_noapte, n_neg


def calendar(zile, tara):
    try:
        import holidays
        sarb = holidays.country_holidays(tara, years=range(zile[0].year, zile[-1].year + 1))
    except Exception:
        sarb = {}
    return pd.DataFrame({
        "dow": zile.dayofweek.astype(float), "month": zile.month.astype(float),
        "sambata": (zile.dayofweek == 5).astype(int), "duminica": (zile.dayofweek == 6).astype(int),
        "is_holiday": [float(z.date() in sarb) for z in zile]}, index=zile)


def combustibili():
    for c in (Path(__file__).resolve().parent / "baza_ro_completa_lat.csv",
              Path(__file__).resolve().parent.parent / "baza_ro_completa_lat.csv"):
        if c.exists():
            d = pd.read_csv(c, parse_dates=["delivery_date"]).set_index("delivery_date")
            return d[COMBUSTIBILI]
    sys.exit("baza_ro_completa_lat.csv not found (source of the gas, CO2 and coal prices).")


def construieste(tara, raw, log):
    rng = np.random.default_rng(SAMANTA)
    zile = pd.date_range(PRIMA_ZI, ULTIMA_ZI, freq="D")
    rap = [f"{tara} ({NUME_TARA.get(tara, tara)}) - {PRIMA_ZI.date()} -> {ULTIMA_ZI.date()} ({len(zile)} days)",
           "=" * 78]
    col = lambda df, c: df[c] if (len(df) and c in df) else None  # noqa: E731
    serii = {"p": col(raw["pret"], "pret"), "load": col(raw["consum"], "consum"),
             "wind": col(raw["vant_solar"], "vant"), "solar": col(raw["vant_solar"], "solar")}
    nume = {"p": "price", "load": "load forecast", "wind": "wind forecast", "solar": "solar forecast"}
    tabele, note = {}, []
    for k, s in serii.items():
        tab, interp_dst = in_ora_pietei(s)
        lipsa_brut = tab.isna()
        tab, umplut = umple_goluri(tab, GOL_MAX_PRET_H if k == "p" else GOL_MAX_EXO_H)
        if k == "solar":
            tab, n_noapte, max_noapte, n_neg = zgomot_solar(tab, rng)
            note.append(f"solar forecast at hours {ORE_NOAPTE}: {n_noapte} values > 1 MW, max {max_noapte:.1f} MW; "
                        f"negative values: {n_neg} (not modified)")
        tabele[k] = tab
        rap.append("")
        rap.append(f"{nume[k]}:")
        if s is None or len(s.dropna()) == 0:
            rap.append("   not available on ENTSO-E")
            continue
        rap.append(f"   missing hours in the raw data: {int(lipsa_brut.sum().sum())}; interpolated (short gaps): "
                   f"{int(umplut.sum())}; clock-change hour interpolated: {int(interp_dst.sum().sum())}; "
                   f"still missing: {int(tab.isna().sum().sum())}")
        acop = (tab.notna().all(axis=1)).groupby(zile.year).mean() * 100
        rap.append("   complete days by year (%): " + ", ".join(f"{a}: {v:.0f}" for a, v in acop.items()))
        v = tab.to_numpy()
        rap.append(f"   min {np.nanmin(v):.1f} | mean {np.nanmean(v):.1f} | max {np.nanmax(v):.1f}")
        if k == "p":
            rap.append(f"   hours with negative price: {int((v < 0).sum())}")
    rap += [""] + note

    # wide table: one row per day
    parti = [tabele[k].set_axis([f"{k}_h{h:02d}" for h in range(H)], axis=1) for k in ("p", "load", "wind", "solar")]
    lat = pd.concat(parti + [calendar(zile, tara)], axis=1)
    lat = lat.join(combustibili(), how="left")
    lat.index.name = "delivery_date"

    goale = [k for k in ("p", "load", "wind", "solar") if tabele[k].isna().all().all()]
    verif = lat.drop(columns=["is_holiday"] + [f"{k}_h{h:02d}" for k in goale for h in range(H)])
    lipsa_zi = verif.isna().any(axis=1)
    rap.append("")
    if goale:
        rap.append("series not available: " + ", ".join(nume[k] for k in goale))
    rap.append(f"days with at least one missing value: {int(lipsa_zi.sum())} of {len(lat)}")
    if lipsa_zi.any():
        bloc = (lipsa_zi != lipsa_zi.shift()).cumsum()
        perioade = [(g.index[0].date(), g.index[-1].date(), len(g)) for _, g in lat[lipsa_zi].groupby(bloc[lipsa_zi])]
        rap.append("   incomplete periods: " + "; ".join(f"{a} -> {b} ({n} days)" for a, b, n in perioade[:10])
                   + (f" ... and {len(perioade) - 10} more" if len(perioade) > 10 else ""))
    return lat, "\n".join(rap)


def lung_din_lat(lat):
    zile = lat.index
    lung = pd.DataFrame({"delivery_date": np.repeat(zile.strftime("%Y-%m-%d"), H),
                         "hour_cet": np.tile(np.arange(H), len(zile))})
    for k, nume in (("p", "price_eur_mwh"), ("load", "load_forecast"), ("wind", "wind_forecast"),
                    ("solar", "solar_forecast")):
        lung[nume] = lat[[f"{k}_h{h:02d}" for h in range(H)]].to_numpy().ravel()
    for c in ["dow", "month", "sambata", "duminica", "is_holiday"] + COMBUSTIBILI:
        lung[c] = np.repeat(lat[c].to_numpy(), H)
    return lung


def rand_rezumat(tara, lat):
    goale = [k for k in ("p", "load", "wind", "solar") if lat[[f"{k}_h{h:02d}" for h in range(H)]].isna().all().all()]
    rest = lat.drop(columns=["is_holiday"] + [f"{k}_h{h:02d}" for k in goale for h in range(H)])
    n_lipsa = int(rest.isna().any(axis=1).sum())
    rand = {"tara": tara, "nume": NUME_TARA.get(tara, tara)}
    for k, et in (("p", "pret"), ("load", "consum"), ("wind", "vant"), ("solar", "solar")):
        t = lat[[f"{k}_h{h:02d}" for h in range(H)]]
        ok = t.notna().all(axis=1)
        rand[f"{et}_%_zile_complete"] = round(100 * ok.mean(), 1)
        rand[f"{et}_prima_zi"] = str(ok.idxmax().date()) if ok.any() else "missing"
    rand["zile_incomplete"] = n_lipsa
    ok_tot = ~rest.isna().any(axis=1)
    # longest run of consecutive complete days
    bloc = (ok_tot != ok_tot.shift()).cumsum()
    lungimi = ok_tot[ok_tot].groupby(bloc[ok_tot]).size()
    if len(lungimi):
        b = lungimi.idxmax(); zile_b = ok_tot[ok_tot][bloc[ok_tot] == b].index
        rand["cel_mai_lung_interval_complet"] = f"{zile_b[0].date()} -> {zile_b[-1].date()} ({len(zile_b)} days)"
    else:
        rand["cel_mai_lung_interval_complet"] = "none"
    sol = lat[[f"solar_h{h:02d}" for h in ORE_NOAPTE]].to_numpy()
    rand["solar_noapte_max_MW"] = round(float(np.nanmax(sol)), 1) if np.isfinite(sol).any() else np.nan
    rand["solar_mediu_MW"] = round(float(np.nanmean(lat[[f"solar_h{h:02d}" for h in range(H)]].to_numpy())), 1) \
        if lat[[f"solar_h{h:02d}" for h in range(H)]].notna().any().any() else np.nan
    rand["vant_mediu_MW"] = round(float(np.nanmean(lat[[f"wind_h{h:02d}" for h in range(H)]].to_numpy())), 1) \
        if lat[[f"wind_h{h:02d}" for h in range(H)]].notna().any().any() else np.nan
    return rand, goale, n_lipsa


# =============================================================================
# EUR/USD REFERENCE RATE (European Central Bank), used to convert the coal price
# =============================================================================
def descarca_eurusd():
    import requests
    r = requests.get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip", timeout=60)
    r.raise_for_status()
    arhiva = zipfile.ZipFile(io.BytesIO(r.content))
    with arhiva.open(arhiva.namelist()[0]) as f:
        d = pd.read_csv(f, na_values=["N/A"])
    d["Date"] = pd.to_datetime(d["Date"])
    d = d[["Date", "USD"]].dropna()
    d = d[(d["Date"] >= "2017-01-01")].sort_values("Date", ascending=False)
    iesire = pd.DataFrame({"Date": d["Date"].dt.strftime("%m/%d/%Y"), "Price": d["USD"].round(4)})
    cale = Path(__file__).resolve().parent / "EUR_USD_Historical_Data.csv"
    iesire.to_csv(cale, index=False)
    print(f"{len(iesire)} days, {d['Date'].min().date()} to {d['Date'].max().date()}: {cale}")


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tari", nargs="+", default=TARI_IMPLICIT)
    ap.add_argument("--token", default=None)
    ap.add_argument("--doar-cache", action="store_true", help="no download; use the files in date_tari/raw/")
    ap.add_argument("--refa", nargs="*", default=[], help="countries to rebuild even if their file exists")
    ap.add_argument("--eurusd", action="store_true", help="download only the ECB EUR/USD rate")
    a = ap.parse_args()
    if a.eurusd:
        descarca_eurusd()
        return
    FOLDER.mkdir(exist_ok=True)

    def log(m):
        print(m, flush=True)

    client = None
    if not a.doar_cache:
        # an ENTSO-E API token is needed: --token or the environment variable ENTSOE_API_KEY
        token = a.token or os.environ.get("ENTSOE_API_KEY")
        if not token:
            sys.exit("ENTSO-E API token missing: set ENTSOE_API_KEY or use --token.")
        from entsoe import EntsoePandasClient
        client = EntsoePandasClient(api_key=token)

    rezumat, tabel = [], []
    cale_rez = FOLDER / "rezumat_tari.csv"
    for tara in a.tari:
        tara = tara.upper()
        cale_lat = FOLDER / f"baza_{tara}_lat.csv"
        log(f"\n=== {tara} ({NUME_TARA.get(tara, tara)}) ===")
        try:
            if cale_lat.exists() and tara not in [t.upper() for t in a.refa]:
                log(f"   {cale_lat.name} exists, skipped")
                lat = pd.read_csv(cale_lat, parse_dates=["delivery_date"]).set_index("delivery_date")
            else:
                if a.doar_cache:
                    raw, esuate = citeste_doar_cache(tara), []
                else:
                    raw, esuate = descarca(client, tara, log)
                if esuate:
                    log(f"   INCOMPLETE: could not download {', '.join(esuate)}; rerun to continue.")
                    rezumat.append(f"{tara}: INCOMPLETE")
                    continue
                lat, rap = construieste(tara, raw, log)
                lat.reset_index().to_csv(cale_lat, index=False)
                lung_din_lat(lat).to_csv(FOLDER / f"baza_{tara}_lung.csv", index=False)
                (FOLDER / f"raport_{tara}.txt").write_text(rap, encoding="utf-8")
                log(rap)
            rand, goale, n_lipsa = rand_rezumat(tara, lat)
            stare = "COMPLETE" if n_lipsa == 0 else f"{n_lipsa} incomplete days"
            if goale:
                stare += f"; not available: {', '.join(goale)}"
            rezumat.append(f"{tara}: {stare}  -> date_tari/baza_{tara}_lat.csv")
            tabel.append(rand)
            vechi = pd.read_csv(cale_rez) if cale_rez.exists() else pd.DataFrame()
            nou = pd.DataFrame(tabel)
            if len(vechi):
                vechi = vechi[~vechi["tara"].isin(nou["tara"])]
            pd.concat([vechi, nou]).to_csv(cale_rez, index=False)
        except KeyboardInterrupt:
            log("Interrupted; rerun to continue.")
            break
        except Exception as ex:
            log(f"   ERROR for {tara}: {type(ex).__name__}: {str(ex)[:300]}")
            rezumat.append(f"{tara}: ERROR ({type(ex).__name__})")
    log("\nSUMMARY\n" + "\n".join(rezumat))
    log(f"Summary table: {FOLDER / 'rezumat_tari.csv'}")


if __name__ == "__main__":
    main()