import os
import re
import sys
import glob
import json
import math
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

AICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AICI)
import models as M  # noqa: E402
import run_forecasts as RF  # noqa: E402

H = 24
FISIER_MIX = "mix_energie_ue_2003_2025.xlsx"  # generation shares by source and year
FOLDER_MIX = "_mix"
FARA_VANT = ["CZ", "SK", "SI"]  # no wind forecast
ANI = ["2022", "2023", "2024", "2025", "2026"]
ANI_MIX = (2022, 2025)  # years over which the generation shares are averaged


# =============================================================================
# =============================================================================
# PART 1: DATA DESCRIPTION, FIGURES
# =============================================================================
# =============================================================================
FOLDER_DESC = "_descriptive_date"
EXCLUSE = ["LV", "RS"]
SERII = (("p", "pret"), ("load", "consum"), ("wind", "vant"), ("solar", "solar"))
CHEIE = {"p": "y", "load": "x", "wind": "w", "solar": "z"}
NUME_EN = {"RO": "Romania", "HU": "Hungary", "BG": "Bulgaria", "CZ": "Czechia", "SK": "Slovakia",
           "SI": "Slovenia", "AT": "Austria", "LT": "Lithuania", "GR": "Greece", "PL": "Poland",
           "HR": "Croatia", "EE": "Estonia", "LV": "Latvia", "RS": "Serbia"}
ORA_PIETEI = "Europe/Brussels"
FUEL = {"ttf_eur_mwh_d2": "gaz_TTF_EUR_MWh", "co2_eur_t_d2": "CO2_EUA_EUR_t", "coal_eur_mwh_d2": "carbune_EUR_MWh"}


def cols(p):
    return [f"{p}_h{h:02d}" for h in range(H)]


def citeste(cale):
    d = pd.read_csv(cale, parse_dates=["delivery_date"]).set_index("delivery_date").sort_index()
    return d


def gaseste_raw():
    for c in (os.path.join(AICI, "raw"), os.path.join(AICI, "date_tari", "raw"),
              os.path.join(os.path.dirname(AICI), "date_tari", "raw"), os.path.join(os.path.dirname(AICI), "raw")):
        if os.path.isdir(c):
            return c
    return None


def gaseste_baza(tara):
    cfg = RF.TARI.get(tara, {})
    c = RF.gaseste_fisier(tara, cfg)
    if c is None:
        for folder in (os.path.dirname(AICI), os.path.join(os.path.dirname(AICI), "date_tari")):
            for n in (f"baza_{tara}_lat.csv", f"baza_{tara.lower()}_lat.csv"):
                if os.path.exists(os.path.join(folder, n)):
                    return os.path.join(folder, n)
    return c


def cel_mai_lung_sir(m):
    m = np.asarray(m, bool)
    if not m.any():
        return 0
    s = pd.Series(m)
    return int(s.groupby((s != s.shift()).cumsum()).sum().max())


# =============================================================================
# 1. ZONES
# =============================================================================
def info_zona(tara, cfg, P):
    R = cfg["fereastra"]
    t0 = 7 + R
    ev = P.iloc[t0:]
    r = dict(zona=tara, nume=NUME_EN.get(tara, tara), prima_zi=str(P.index[0].date()), ultima_zi=str(P.index[-1].date()),
             zile=len(P), fereastra=R, evaluare_de_la=str(ev.index[0].date()), evaluare_pana_la=str(ev.index[-1].date()),
             zile_evaluare=len(ev), serii_excluse=",".join(cfg["fara"]) or "-")
    for et, d in (("esantion", P), ("evaluare", ev)):
        load = d[cols("load")].to_numpy(float).mean()
        r[f"consum_mediu_MW_{et}"] = load
        r[f"pondere_vant_%_{et}"] = np.nan if "w" in cfg["fara"] else 100 * d[cols("wind")].to_numpy(float).mean() / load
        r[f"pondere_solar_%_{et}"] = 100 * d[cols("solar")].to_numpy(float).mean() / load
    return r, t0


# =============================================================================
# 2. PREPARATION: GAPS, CLOCK CHANGES, RESOLUTION, SOLAR
# =============================================================================
def goluri(tara, cfg, brut, P, inlocuit):
    randuri = []
    for p, nume in SERII:
        if CHEIE[p] in cfg["fara"]:
            randuri.append(dict(zona=tara, serie=nume, nota="series not used in the models"))
            continue
        A = brut[cols(p)].to_numpy(float)
        B = P[cols(p)].to_numpy(float)
        lipsa_tot = np.isnan(A)
        pastrat = np.ones_like(lipsa_tot) if p != "solar" else ~inlocuit
        if p == "solar":
            pastrat = pastrat & ~((A <= RF.ZGOMOT_MAX) & ~lipsa_tot)
        lipsa = lipsa_tot & pastrat
        r = dict(zona=tara, serie=nume, ore_lipsa=int(lipsa_tot.sum()),
                 zile_cu_ore_lipsa=int(lipsa_tot.any(axis=1).sum()),
                 cel_mai_lung_gol_zile=cel_mai_lung_sir(lipsa_tot.any(axis=1)))
        if p == "solar":
            r["ore_lipsa_in_ore_inlocuite_de_corectia_solara"] = int((lipsa_tot & ~lipsa).sum())
        ok = ~lipsa_tot & pastrat
        r["restul_valorilor_neschimbate"] = bool(np.allclose(A[ok], B[ok], rtol=1e-9, atol=1e-9)) if ok.any() else True
        if lipsa.any():
            # (a) interpolation within the day, gaps of at most 6 hours
            v = pd.Series(A.ravel())
            l1 = v.isna()
            lung = l1.groupby((l1 != l1.shift()).cumsum()).transform("sum")
            v2 = v.interpolate(limit_area="inside")
            v2[l1 & (lung > RF.GOL_INTERPOLARE_H)] = np.nan
            W = v2.to_numpy().reshape(A.shape)
            # (b) same hour of the previous day
            Z = np.vstack([np.full((1, H), np.nan), B[:-1]])
            aproape = lambda X: np.isclose(B, X, rtol=1e-7, atol=1e-7) & ~np.isnan(X)  # noqa: E731
            in_zi = lipsa & ~np.isnan(W) & aproape(W)
            ieri = lipsa & ~in_zi & aproape(Z)
            r.update(completate_interpolare_in_zi=int(in_zi.sum()), completate_ziua_anterioara=int(ieri.sum()),
                     completate_altfel=int((lipsa & ~in_zi & ~ieri).sum()))
        randuri.append(r)
    return randuri


def schimbarea_orei(zile):
    dum = zile[(zile.dayofweek == 6)]
    vara = [z for z in dum if z.month == 3 and z.day > 24]
    iarna = [z for z in dum if z.month == 10 and z.day > 24]
    return len(vara), len(iarna)


def rezolutie(tara, raw, start, sfarsit):
    out = []
    for serie in ("pret", "consum", "vant_solar"):
        fis = sorted(glob.glob(os.path.join(raw, f"{tara}_{serie}_*.csv")))
        if not fis:
            out.append(dict(zona=tara, serie=serie, nota="raw downloads not found"))
            continue
        pe_zi = []
        for f in fis:
            try:
                d = pd.read_csv(f, index_col=0)
            except Exception:
                continue
            if len(d) == 0:
                continue
            idx = pd.to_datetime(d.index, utc=True).tz_convert(ORA_PIETEI)
            are = d.notna().any(axis=1).to_numpy()
            zi = idx.tz_localize(None).normalize()[are]
            pe_zi.append(pd.Series(1, index=zi).groupby(level=0).sum())
        if not pe_zi:
            out.append(dict(zona=tara, serie=serie, nota="raw downloads are empty"))
            continue
        n = pd.concat(pe_zi).groupby(level=0).sum()
        n = n[(n.index >= start) & (n.index <= sfarsit)]
        dese = n[n > 25]
        out.append(dict(zona=tara, serie=serie, zile_in_descarcari=int(len(n)),
                        zile_sub_o_ora=int(len(dese)),
                        prima_zi_sub_o_ora=str(dese.index[0].date()) if len(dese) else "-",
                        valori_pe_zi_tipic=int(dese.mode().iloc[0]) if len(dese) else 24))
    return out


def solar(tara, cfg, P, brut, zile):
    prag = RF.PRAG_SOLAR_MW
    D = P[cols("solar")].to_numpy(float)
    intuneric = RF.intuneric_pe_zile(cfg["cutie"], zile)
    noapte = RF.ore_fara_soare(cfg["cutie"])
    mereu = [h for h in range(H) if intuneric[:, h].all()]
    r = dict(zona=tara, ore_noapte_tot_anul=" ".join(map(str, noapte)))
    pe_ore = pd.DataFrame({"zona": tara, "ora": range(H),
                           "intuneric_%_zile": 100 * intuneric.mean(axis=0),
                           "dupa_%_zile_peste_prag": 100 * (D > prag).mean(axis=0), "dupa_maxim_MW": D.max(axis=0)})
    if brut is None:
        r["nota"] = "raw data not found: no values before the correction"
        tot = np.array([bool((D[:, h] <= RF.ZGOMOT_MAX).all()) for h in range(H)])
        pe_ore["inlocuita_cu_totul"] = tot
        return r, pe_ore, intuneric | tot[None, :]
    B = brut[cols("solar")].to_numpy(float)
    B = np.where(np.isnan(B), D, B)
    nb = B[:, noapte]
    r.update(noapte_valori_peste_prag=int((nb > prag).sum()), noapte_maxim_MW=float(nb.max()) if nb.size else 0.0)
    gresite = intuneric & (B > prag)
    r.update(pas1_ore_sub_orizont=int(intuneric.sum()), pas1_din_care_peste_prag=int(gresite.sum()),
             pas1_maxim_MW=float(B[gresite].max()) if gresite.any() else 0.0)
    B1 = B.copy(); B1[intuneric] = 0.0
    pondere = (B1 > prag).mean(axis=0)
    rare = [h for h in range(H) if pondere[h] < RF.PRAG_ORE_RARE and h not in mereu]
    r.update(pas2_ore_rare=" ".join(map(str, rare)) or "-",
             pas2_zile_peste_prag=int(sum((B1[:, h] > prag).sum() for h in rare)),
             pas2_maxim_MW=float(max([B1[:, h].max() for h in rare], default=0.0)))
    B2 = B1.copy(); B2[:, rare] = 0.0
    r["dupa_corectie_identic_cu_baza_folosita"] = bool(((B2 > prag) == (D > prag)).all()
                                                       and np.allclose(B2[B2 > prag], D[B2 > prag]))
    r["valori_peste_prag_inainte"] = int((B > prag).sum())
    r["valori_peste_prag_dupa"] = int((D > prag).sum())
    pe_ore["inainte_%_zile_peste_prag"] = 100 * (B > prag).mean(axis=0)
    pe_ore["inainte_maxim_MW"] = B.max(axis=0)
    tot = np.array([h in mereu or h in rare for h in range(H)])
    pe_ore["inlocuita_cu_totul"] = tot
    return r, pe_ore, intuneric | tot[None, :]


# =============================================================================
# 3. STATISTICS
# =============================================================================
def stat_pret(v):
    v = np.asarray(v, float).ravel()
    return dict(medie=v.mean(), abatere_std=v.std(ddof=1), minim=v.min(), q05=np.quantile(v, 0.05),
                mediana=np.median(v), q95=np.quantile(v, 0.95), maxim=v.max(), asimetrie=stats.skew(v),
                boltire=stats.kurtosis(v, fisher=False), negative_pct=100 * (v < 0).mean(),
                peste_500_pct=100 * (v > 500).mean())


# =============================================================================
# 4. EXCLUDED COUNTRIES
# =============================================================================
def tara_exclusa(tara):
    c = gaseste_baza(tara)
    if c is None:
        return dict(zona=tara, nota=f"baza_{tara}_lat.csv not found")
    d = citeste(c)
    r = dict(zona=tara, nume=NUME_EN.get(tara, tara), fisier=os.path.basename(c),
             perioada=f"{d.index[0].date()} -> {d.index[-1].date()}", zile=len(d))
    complete = {}
    for p, nume in SERII:
        t = d[cols(p)]
        ok = t.notna().all(axis=1)
        complete[p] = ok
        r[f"{nume}_prima_zi_completa"] = str(ok.idxmax().date()) if ok.any() else "missing"
        r[f"{nume}_zile_complete_%"] = round(100 * ok.mean(), 1)
        r[f"{nume}_medie"] = float(np.nanmean(t.to_numpy(float))) if t.notna().any().any() else np.nan
    for et, ser in (("toate_seriile", ("p", "load", "wind", "solar")), ("fara_vant", ("p", "load", "solar")),
                    ("fara_solar", ("p", "load", "wind"))):
        ok = np.logical_and.reduce([complete[p].to_numpy() for p in ser])
        # last unbroken run of complete days up to the end of the sample
        n = 0
        for x in ok[::-1]:
            if not x:
                break
            n += 1
        r[f"{et}_zile_complete_la_final"] = n
        r[f"{et}_de_la"] = str(d.index[len(d) - n].date()) if n else "-"
        r[f"{et}_zile_evaluare_fereastra_730"] = max(n - 737, 0)
    return r


# =============================================================================
# 5. FIGURES
# =============================================================================
ALBASTRU, PORTOCALIU, VERDE = "#2a78d6", "#eb6834", "#1baf7a"
CERNEALA, GRI = "#0b0b0b", "#8a8984"


def figuri(Z, fuel, pe_ore, pond_ani, folder, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        log("   matplotlib not installed: figures skipped"); return
    os.makedirs(folder, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GRI, "axes.linewidth": 0.6,
                         "xtick.color": GRI, "ytick.color": GRI, "xtick.labelcolor": CERNEALA,
                         "ytick.labelcolor": CERNEALA, "text.color": CERNEALA, "axes.labelcolor": CERNEALA,
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.axisbelow": True,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "figure.dpi": 100})
    zone = list(Z)
    nr = int(np.ceil(len(zone) / 3))

    def salveaza(fig, nume):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(folder, f"{nume}.{ext}"), dpi=200)
        plt.close(fig)
        log(f"   figure: {nume}")

    def grila(sharey):
        fig, axs = plt.subplots(nr, 3, figsize=(7.2, 1.75 * nr + 0.5), sharex=True, sharey=sharey, squeeze=False,
                                layout="constrained")
        for ax in axs.ravel()[len(zone):]:
            ax.set_visible(False)
        return fig, axs.ravel()

    # daily prices
    fig, axs = grila(True)
    for i, (ax, z) in enumerate(zip(axs, zone)):
        P, t0 = Z[z]["P"], Z[z]["t0"]
        zi = P[cols("p")].mean(axis=1)
        ax.plot(zi.index, zi.to_numpy(), color=ALBASTRU, lw=0.6)
        ax.axvline(P.index[t0], color=GRI, lw=0.8, ls="--")
        ax.set_title(f"{z} - {NUME_EN[z]}", loc="left")
        ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i % 3 == 0:
            ax.set_ylabel("EUR/MWh")
    salveaza(fig, "fig_preturi_zilnice")

    # hourly price profile (evaluation period)
    fig, axs = grila(True)
    ore = np.arange(1, H + 1)
    for i, (ax, z) in enumerate(zip(axs, zone)):
        ev = Z[z]["P"].iloc[Z[z]["t0"]:]
        ax.plot(ore, ev[cols("p")].mean(axis=0).to_numpy(), color=ALBASTRU, lw=1.2)
        ax.set_title(f"{z} - {NUME_EN[z]}", loc="left"); ax.set_xticks([1, 6, 12, 18, 24])
        if i % 3 == 0:
            ax.set_ylabel("EUR/MWh")
        if i >= len(zone) - 3:
            ax.set_xlabel("Hour")
    salveaza(fig, "fig_profil_orar_pret")

    # hourly profile of the forecasts, % of mean load (evaluation period)
    fig, axs = grila(True)
    for i, (ax, z) in enumerate(zip(axs, zone)):
        ev = Z[z]["P"].iloc[Z[z]["t0"]:]
        baza = ev[cols("load")].to_numpy(float).mean()
        ax.plot(ore, 100 * ev[cols("load")].mean(axis=0).to_numpy() / baza, color=ALBASTRU, lw=1.2, label="Load")
        if "w" not in Z[z]["cfg"]["fara"]:
            ax.plot(ore, 100 * ev[cols("wind")].mean(axis=0).to_numpy() / baza, color=PORTOCALIU, lw=1.2, ls="--",
                    label="Wind")
        ax.plot(ore, 100 * ev[cols("solar")].mean(axis=0).to_numpy() / baza, color=VERDE, lw=1.2, ls=":", label="Solar")
        ax.set_title(f"{z} - {NUME_EN[z]}", loc="left"); ax.set_xticks([1, 6, 12, 18, 24])
        if i % 3 == 0:
            ax.set_ylabel("% of mean load")
        if i >= len(zone) - 3:
            ax.set_xlabel("Hour")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=ALBASTRU, lw=1.2, label="Load forecast"),
                        Line2D([], [], color=PORTOCALIU, lw=1.2, ls="--", label="Wind forecast"),
                        Line2D([], [], color=VERDE, lw=1.2, ls=":", label="Solar forecast")],
               loc="outside upper center", ncol=3, frameon=False)
    salveaza(fig, "fig_profil_orar_prognoze")

    # fuel prices
    if fuel is not None:
        fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True, layout="constrained")
        for ax, (c, et) in zip(axs, (("ttf_eur_mwh_d2", "Natural gas (TTF), EUR/MWh"),
                                     ("co2_eur_t_d2", "Emission allowances (EUA), EUR/t"),
                                     ("coal_eur_mwh_d2", "Coal (API2), EUR/MWh"))):
            ax.plot(fuel.index, fuel[c].to_numpy(), color=ALBASTRU, lw=0.9)
            ax.set_title(et, loc="left")
        axs[-1].xaxis.set_major_locator(mdates.YearLocator()); axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        salveaza(fig, "fig_combustibili")

    # solar by hour: share of days above 1 MW before the correction
    if pe_ore is not None and len(pe_ore):
        col = "inainte_%_zile_peste_prag" if "inainte_%_zile_peste_prag" in pe_ore else "dupa_%_zile_peste_prag"
        M = pe_ore.pivot(index="zona", columns="ora", values=col).reindex(zone)
        X = pe_ore.pivot(index="zona", columns="ora", values="inlocuita_cu_totul").reindex(zone).fillna(False).to_numpy(bool)
        fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(zone) + 1.2), layout="constrained")
        ax.grid(False)
        im = ax.imshow(M.to_numpy(float), aspect="auto", cmap="Blues", vmin=0, vmax=100)
        yy, xx = np.where(X)
        ax.scatter(xx, yy, marker="x", s=14, color=CERNEALA, lw=0.7, label="Hour replaced on all days")
        ax.set_xticks(range(H)); ax.set_xticklabels(range(H)); ax.set_yticks(range(len(zone))); ax.set_yticklabels(zone)
        ax.set_xlabel("Hour beginning (CET/CEST)")
        cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("% of days above 1 MW"); cb.outline.set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.2)
        salveaza(fig, "fig_solar_pe_ore")

    # wind and solar as a share of load, by year
    if pond_ani is not None and len(pond_ani):
        fig, axs = grila(True)
        for i, (ax, z) in enumerate(zip(axs, zone)):
            d = pond_ani[pond_ani.zona == z]
            if d["pondere_vant_%"].notna().any():
                ax.plot(d.an, d["pondere_vant_%"], color=PORTOCALIU, lw=1.2, ls="--", marker="o", ms=2.5)
            ax.plot(d.an, d["pondere_solar_%"], color=VERDE, lw=1.2, ls=":", marker="s", ms=2.5)
            ax.set_title(f"{z} - {NUME_EN[z]}", loc="left")
            ax.set_xticks(sorted(pond_ani.an.unique())[::2])
            if i % 3 == 0:
                ax.set_ylabel("% of load")
        fig.legend(handles=[Line2D([], [], color=PORTOCALIU, lw=1.2, ls="--", marker="o", ms=2.5, label="Wind forecast"),
                            Line2D([], [], color=VERDE, lw=1.2, ls=":", marker="s", ms=2.5, label="Solar forecast")],
                   loc="outside upper center", ncol=2, frameon=False)
        salveaza(fig, "fig_ponderi_pe_ani")


def descriere_date(rad, args):
    ies = os.path.join(rad, FOLDER_DESC)
    os.makedirs(ies, exist_ok=True)
    linii = []

    def log(m):
        print(m, flush=True); linii.append(m)

    log(f"Data description - {time.strftime('%Y-%m-%d %H:%M')}")
    log(f"Results folder: {rad}")
    raw = gaseste_raw()
    log(f"Raw downloads: {raw or 'not found (resolution table skipped)'}")

    Z, R_zone, R_gol, R_rez, R_sol, R_ore, R_desc, R_ani, R_pond, R_dst, rapoarte = {}, [], [], [], [], [], [], [], [], [], []
    for tara in [t.upper() for t in args.tari]:
        if tara not in RF.TARI:
            log(f"{tara}: unknown zone, skipped"); continue
        cfg = RF.TARI[tara]
        prep = os.path.join(rad, tara, "00_date_pregatite")
        c_p = os.path.join(prep, f"baza_{tara}_pregatita.csv")
        if not os.path.exists(c_p):
            log(f"{tara}: {c_p} not found, skipped"); continue
        log(f"=== {tara} ===")
        try:
            P = citeste(c_p)
            zile = pd.date_range(cfg["start"], RF.ULTIMA_ZI, freq="D")
            if len(P) != len(zile) or not (P.index == zile).all():
                log(f"   WARNING: prepared data has {len(P)} days, expected {len(zile)} ({zile[0].date()} -> {zile[-1].date()})")
                zile = P.index
            c_b = gaseste_baza(tara)
            brut = citeste(c_b).reindex(zile) if c_b else None

            r, t0 = info_zona(tara, cfg, P)
            R_zone.append(r)
            Z[tara] = dict(P=P, t0=t0, cfg=cfg)
            v, i = schimbarea_orei(zile)
            R_dst.append(dict(zona=tara, zile_ora_de_vara_ora_interpolata=v, zile_ora_de_iarna_ora_eliminata=i))
            rs, po, inlocuit = solar(tara, cfg, P, brut, zile)
            R_sol.append(rs); R_ore.append(po)
            if brut is not None:
                R_gol += goluri(tara, cfg, brut, P, inlocuit)
            else:
                log("   raw data (baza_XX_lat.csv) not found: gap table skipped")
            if raw:
                R_rez += rezolutie(tara, raw, zile[0], zile[-1])

            ev = P.iloc[t0:]
            for et, d in (("esantion intreg", P), ("perioada de evaluare", ev)):
                R_desc.append(dict(zona=tara, perioada=et, zile=len(d), **stat_pret(d[cols("p")].to_numpy(float))))
            for an, d in P.groupby(P.index.year):
                pr = d[cols("p")].to_numpy(float)
                R_ani.append(dict(zona=tara, an=an, zile=len(d), in_evaluare=bool(d.index[-1] >= P.index[t0]),
                                  medie=pr.mean(), abatere_std=pr.std(ddof=1), minim=pr.min(), maxim=pr.max(),
                                  negative_pct=100 * (pr < 0).mean()))
                load = d[cols("load")].to_numpy(float).mean()
                R_pond.append(dict(zona=tara, an=an, zile=len(d), consum_mediu_MW=load,
                                   **{"pondere_vant_%": np.nan if "w" in cfg["fara"] else
                                      100 * d[cols("wind")].to_numpy(float).mean() / load,
                                      "pondere_solar_%": 100 * d[cols("solar")].to_numpy(float).mean() / load,
                                      "solar_mediu_MW": d[cols("solar")].to_numpy(float).mean()}))
            for f in ("raport_pregatire.txt", "raport_pregatire_initial.txt"):
                if os.path.exists(os.path.join(prep, f)):
                    with open(os.path.join(prep, f), encoding="utf-8", errors="replace") as fh:
                        rapoarte.append(f"--- {tara}: {f} ---\n" + fh.read().strip())
        except Exception as e:
            import traceback
            log(f"   ERROR for {tara}: {e}\n{traceback.format_exc()}")

    if not Z:
        log("No zone with prepared data found."); return

    # fuel prices are the same for all zones; taken from the zone with the longest sample
    zl = max(Z, key=lambda z: len(Z[z]["P"]))
    fuel = Z[zl]["P"][list(FUEL)]
    R_fuel = []
    for an, d in fuel.groupby(fuel.index.year):
        r = dict(an=an, zile=len(d))
        for c, et in FUEL.items():
            r.update({f"{et}_medie": d[c].mean(), f"{et}_minim": d[c].min(), f"{et}_maxim": d[c].max()})
        R_fuel.append(r)
    schimb = fuel.diff().abs().sum(axis=1) > 0
    pe_zi = schimb.groupby(fuel.index.dayofweek).mean() * 100
    nota_fuel = ("Share of delivery days on which the value differs from the previous day, by weekday (0 = Monday): "
                 + ", ".join(f"{int(k)}: {v:.0f}%" for k, v in pe_zi.items()))
    nota_fuel += "\nShare of days on which the value equals the mean of the two neighbouring days, by weekday:"
    for c, et in FUEL.items():
        v = fuel[c].to_numpy(float)
        mij = np.isclose(v[1:-1], (v[:-2] + v[2:]) / 2, rtol=1e-4) & ~np.isclose(v[:-2], v[2:], rtol=1e-12)
        pz = pd.Series(mij, index=fuel.index[1:-1]).groupby(fuel.index[1:-1].dayofweek).mean() * 100
        nota_fuel += f"\n   {et}: " + ", ".join(f"{int(k)}: {x:.0f}%" for k, x in pz.items())

    R_exc = [tara_exclusa(t) for t in EXCLUSE]

    T = {"zone": pd.DataFrame(R_zone), "pregatire_schimbarea_orei": pd.DataFrame(R_dst),
         "pregatire_goluri": pd.DataFrame(R_gol), "pregatire_rezolutie": pd.DataFrame(R_rez),
         "pregatire_solar": pd.DataFrame(R_sol), "solar_pe_ore": pd.concat(R_ore) if R_ore else pd.DataFrame(),
         "preturi_descriptive": pd.DataFrame(R_desc), "preturi_pe_ani": pd.DataFrame(R_ani),
         "ponderi_pe_ani": pd.DataFrame(R_pond), "combustibili_pe_ani": pd.DataFrame(R_fuel),
         "tari_excluse": pd.DataFrame(R_exc)}
    for nume, d in T.items():
        if len(d):
            d.to_csv(os.path.join(ies, nume + ".csv"), index=False)

    if not args.fara_figuri:
        log("Figures")
        try:
            figuri(Z, fuel, T["solar_pe_ore"], T["ponderi_pe_ani"], os.path.join(ies, "figuri"), log)
        except Exception as e:
            import traceback
            log(f"   ERROR in figures: {e}\n{traceback.format_exc()}")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500)
    txt = ["", "=" * 78, "SUMMARY", "=" * 78]
    titluri = {"zone": "1. ZONES (shares = mean forecast generation / mean forecast load)",
               "pregatire_schimbarea_orei": "2a. CLOCK CHANGES (days in the sample)",
               "pregatire_goluri": "2b. MISSING HOURS IN THE RAW DATA AND HOW THEY WERE FILLED",
               "pregatire_rezolutie": "2c. RESOLUTION OF THE RAW DOWNLOADS (days with more than one value per hour)",
               "pregatire_solar": f"2d. SOLAR CORRECTION (threshold {RF.PRAG_SOLAR_MW:g} MW, rare hours below {RF.PRAG_ORE_RARE:.0%} of days)",
               "preturi_descriptive": "3a. HOURLY PRICES, EUR/MWh", "preturi_pe_ani": "3b. PRICES BY YEAR",
               "ponderi_pe_ani": "3c. SHARES BY YEAR", "combustibili_pe_ani": "3d. FUEL PRICES BY YEAR",
               "tari_excluse": "4. EXCLUDED COUNTRIES"}
    for nume, titlu in titluri.items():
        d = T[nume]
        txt += ["", titlu, "-" * len(titlu)]
        if not len(d):
            txt.append("(none)"); continue
        if nume in ("pregatire_solar", "tari_excluse", "zone"):
            txt.append(d.set_index("zona").T.round(2).to_string())
        else:
            txt.append(d.round(2).to_string(index=False))
        if nume == "combustibili_pe_ani":
            txt += ["", nota_fuel]
    txt += ["", "5. PREPARATION REPORTS WRITTEN BY run_forecasts.py", "-" * 50] + rapoarte
    with open(os.path.join(ies, "rezumat.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linii + txt) + "\n")
    log(f"\nOutput: {ies}")


# =============================================================================
# =============================================================================
# PART 2: CONVERGENCE DIAGNOSTICS
# =============================================================================
# =============================================================================
MODEL = "BVARX (FD+RES+Fuels)"
FOLDER_DIAG = "_diagnostice_convergenta"


# =============================================================================
# ONE FORECAST DAY (same steps as M.prognoza_zi, Normal-Wishart branch)
# =============================================================================
def pregateste_zi(model, Dz, t):
    R = M.SETARI["FEREASTRA_ZILE"]
    Y = Dz["y"]
    Yw = Y[t - R:t]
    tip, rang = Dz["tip"], Dz["rang"]
    lam = model["lam"] or M.SETARI["LAMBDA"]
    dummy = tip == "dummy"
    Xw, xt = Dz["X"][t - R:t], Dz["X"][t]
    sd = M.scalare(Xw); sd[dummy] = 1.0
    own = [np.array([i, H + i, 2 * H + i]) for i in range(H)]
    s2 = M.varianta_ar_simplu(Yw, [Xw[:, own[i]] for i in range(H)], Xw[:, dummy])
    lagpos = np.where(tip == "lag")[0]
    sd[lagpos] = np.sqrt(s2[lagpos % H])
    Xs, xs = Xw / sd, xt / sd
    v, A0 = M.prior_nw(tip, rang, lam, sd, list(range(H)), H)
    nu0 = H + 2
    S0 = np.diag(s2) * (nu0 - H - 1)
    Abar, Vbar, Sbar, nubar, XtX, Vinv0 = M.posterior_nw(Xs, Yw, v, A0, S0, nu0)
    return dict(Xs=Xs, Yw=Yw, xs=xs, A0=A0, Vinv0=Vinv0, Vbar=Vbar, Abar=Abar, S0=S0, nu0=nu0)


# =============================================================================
# GIBBS SAMPLER, KEEPING THE DRAWS
# =============================================================================
def gibbs_urmarit(rng, P, n, burn, A_start=None):
    Xs, Yw, xs, A0 = P["Xs"], P["Yw"], P["xs"], P["A0"]
    Vinv0, Vbar, Abar, S0, nu0 = P["Vinv0"], P["Vbar"], P["Abar"], P["S0"], P["nu0"]
    T_, K = Xs.shape
    XtX, XtY, YtY = Xs.T @ Xs, Xs.T @ Yw, Yw.T @ Yw
    cV = np.linalg.cholesky(Vbar)
    A = Abar.copy() if A_start is None else A_start.copy()
    pret = np.empty((n, H)); vari = np.empty((n, H)); coef = np.empty((n, H))
    diag = np.arange(H)
    for it in range(burn + n):
        Rm = YtY - XtY.T @ A - A.T @ XtY + A.T @ XtX @ A + (A - A0).T @ Vinv0 @ (A - A0) + S0
        Rm = (Rm + Rm.T) / 2
        LAinv = M.iw_extrageri(rng, Rm, nu0 + T_ + K, 1)[0]
        Lsig = LAinv.T  # Sigma = Lsig Lsig'
        A = Abar + cV @ rng.standard_normal((K, H)) @ Lsig.T
        if it >= burn:
            k = it - burn
            pret[k] = A.T @ xs + Lsig @ rng.standard_normal(H)
            vari[k] = (Lsig * Lsig).sum(axis=1)  # diagonal of Sigma
            coef[k] = A[diag, diag]  # coefficient of the own first lag
    return pret, vari, coef


def puncte_de_pornire(P, n_lanturi, rng):
    Abar, Xs, Yw = P["Abar"], P["Xs"], P["Yw"]
    starturi = [None]
    alte = []
    alte.append(np.zeros_like(Abar))  # prior mean
    try:
        alte.append(M.ols(Xs, Yw)[0])  # OLS estimate
    except Exception:
        pass
    cV = np.linalg.cholesky(P["Vbar"])
    Ls = np.sqrt(np.diag(P["S0"]))
    while len(alte) < n_lanturi - 1:  # posterior mean plus a large deviation
        alte.append(Abar + 10.0 * (cV @ rng.standard_normal(Abar.shape)) * Ls)
    return starturi + alte[:n_lanturi - 1]


# =============================================================================
# CONVERGENCE MEASURES
# =============================================================================
def _imparte(x):
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, n:2 * n]], axis=0)


def _rang_normal(x):
    r = stats.rankdata(x, method="average").reshape(x.shape)
    return stats.norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat(x):
    n = x.shape[1]
    W = x.var(axis=1, ddof=1).mean()
    B_n = x.mean(axis=1).var(ddof=1)
    if W <= 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * W + B_n) / W))


def rhat(x):
    s = _imparte(x)
    return max(_rhat(_rang_normal(s)), _rhat(_rang_normal(np.abs(s - np.median(s)))))


def _autocov(x):
    n = x.shape[1]
    m = 1 << int(np.ceil(np.log2(2 * n)))
    xc = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(xc, m, axis=1)
    return np.fft.irfft(f * np.conj(f), m, axis=1)[:, :n] / n


def _ess(x):
    m, n = x.shape
    acov = _autocov(x)
    mean_var = acov[:, 0].mean() * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += x.mean(axis=1).var(ddof=1)
    if var_plus <= 0:
        return np.nan
    rho = np.zeros(n)
    r_par = 1.0
    rho[0] = r_par
    r_impar = 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[1] = r_impar
    t = 1
    while t < (n - 3) and (r_par + r_impar) > 0.0:
        r_par = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        r_impar = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if (r_par + r_impar) >= 0:
            rho[t + 1] = r_par
            rho[t + 2] = r_impar
        t += 2
    max_t = t - 2
    if r_par > 0:
        rho[max_t + 1] = r_par
    t = 1
    while t <= max_t - 2:
        if (rho[t + 1] + rho[t + 2]) > (rho[t - 1] + rho[t]):
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * rho[:max_t + 1].sum() + rho[max_t + 1:max_t + 2].sum()
    tau = max(tau, 1.0 / np.log10(total))
    return float(total / tau)


def ess(x):
    return _ess(_rang_normal(_imparte(x)))


def geweke(x, prima=0.10, ultima=0.50):
    n = len(x)
    a, b = x[:int(prima * n)], x[n - int(ultima * n):]
    va = M.lrv_qs_prewhitened(a.copy()) / len(a)
    vb = M.lrv_qs_prewhitened(b.copy()) / len(b)
    return float((a.mean() - b.mean()) / np.sqrt(va + vb))


# =============================================================================
# ONE ZONE
# =============================================================================
def zile_alese(zile_eval, k):
    idx = np.unique(np.round(np.linspace(0, len(zile_eval) - 1, k)).astype(int))
    return zile_eval[idx]


def ruleaza_zona(tara, cfg, cale, args, log):
    M.SETARI.update(FEREASTRA_ZILE=cfg["fereastra"])
    n, burn = M.SETARI["N_EXTRAGERI"], M.SETARI["BURN_IN"]
    D = M.citeste_date(cale)
    model = [m for m in RF.modele_pentru(cfg) if m["nume"] == MODEL][0]
    Dz = M.construieste_design(D, model)
    Dz["y"] = D["y"]
    T = len(D["date"]); R = M.SETARI["FEREASTRA_ZILE"]
    zile_eval = np.arange(max(M.SETARI["LAGURI"]) + R, T)
    zile = zile_alese(zile_eval, args.zile)
    K = Dz["X"].shape[1]
    log(f"   {T} days, window {R}, {K} regressors per equation; {len(zile)} days x {args.lanturi} chains, "
        f"{n} draws after {burn} burn-in iterations")

    # check: same results as models.py with the same random numbers
    t = int(zile[0])
    P = pregateste_zi(model, Dz, t)
    mu_m, q_m, _, _ = M.prognoza_zi(model, Dz, t, np.random.default_rng([args.samanta, 0, t]))
    pret, _, _ = gibbs_urmarit(np.random.default_rng([args.samanta, 0, t]), P, n, burn)
    q_a = np.quantile(pret, np.array(M.SETARI["CUANTILE"]), axis=0)
    identic = np.allclose(P["Abar"].T @ P["xs"], mu_m) and np.allclose(q_a, q_m)
    log("   check against models.py (same forecast and quantiles): " + ("identical" if identic else "DIFFERENT"))

    randuri = []
    for iz, t in enumerate(zile):
        t = int(t)
        P = pregateste_zi(model, Dz, t)
        starturi = puncte_de_pornire(P, args.lanturi, np.random.default_rng([args.samanta, 999, t]))
        lant = [gibbs_urmarit(np.random.default_rng([args.samanta, c, t]), P, n, burn, s)
                for c, s in enumerate(starturi)]
        for g, nume_g in enumerate(("pret", "varianta", "coeficient")):
            X = np.stack([l[g] for l in lant])  # (chains, draws, 24)
            for h in range(H):
                x = X[:, :, h]
                randuri.append(dict(tara=tara, data=str(pd.Timestamp(D["date"][t]).date()), grup=nume_g,
                                    ora=h + 1, rhat=rhat(x), ess=ess(x[:1]), geweke_z=geweke(x[0])))
        log(f"   day {iz + 1}/{len(zile)} ({pd.Timestamp(D['date'][t]).date()})")
    return randuri, identic


def rezumat_zona(df):
    pr = df[df.grup == "pret"]; pa = df[df.grup != "pret"]
    return dict(serii=len(df), rhat_max=df.rhat.max(), rhat_sub_1_01=100 * (df.rhat < 1.01).mean(),
                ess_pret_min=pr.ess.min(), ess_pret_median=pr.ess.median(),
                ess_param_min=pa.ess.min(), ess_param_median=pa.ess.median(),
                geweke_peste_1_96=100 * (df.geweke_z.abs() > 1.96).mean())


def scrie_latex_convergenta(S, cale):
    L = [r"\begin{table}[H]",
         r"\caption{Convergence diagnostics for the Gibbs sampler, BVARX model with FD+RES+Fuels.}",
         r"\label{tab:convergence}", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{\textbf{ESS, simulated prices}} & \multicolumn{2}{c}{\textbf{ESS, parameters}} & \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"\textbf{Zone} & \textbf{Max.\ $\hat{R}$} & \textbf{Min.} & \textbf{Median} & \textbf{Min.} & "
         r"\textbf{Median} & \textbf{Geweke (\%)} \\", r"\midrule"]
    for tara, r in S.iterrows():
        L.append(f"{tara} & {r.rhat_max:.3f} & {r.ess_pret_min:,.0f} & {r.ess_pret_median:,.0f} & "
                 f"{r.ess_param_min:,.0f} & {r.ess_param_median:,.0f} & {r.geweke_peste_1_96:.1f} \\\\".replace(",", r"\,"))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(cale, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def diagnostice(rad, args):
    if args.test:
        args.zile = 2
        M.SETARI.update(N_EXTRAGERI=300, BURN_IN=100)
    lam = M.SETARI["LAMBDA"]
    ies = os.path.join(rad, FOLDER_DIAG + ("_TEST" if args.test else ""))
    if os.path.exists(os.path.join(ies, "rezumat.txt")):
        print(f"Convergence diagnostics already done ({ies}), skipped.")
        return
    os.makedirs(ies, exist_ok=True)
    fj = open(os.path.join(ies, "jurnal.txt"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); fj.write(line + "\n"); fj.flush()

    log("=" * 70)
    log(f"Convergence diagnostics, {MODEL}, lambda = {lam}; output: {ies}")
    toate, verif = [], {}
    t0 = time.time()
    for tara in [x.upper() for x in args.tari]:
        if tara not in RF.TARI:
            log(f"{tara}: unknown zone, skipped"); continue
        cale = os.path.join(rad, tara, "00_date_pregatite", f"baza_{tara}_pregatita.csv")
        if not os.path.exists(cale):
            log(f"{tara}: {cale} not found, skipped"); continue
        log(f"=== {tara} ===")
        try:
            randuri, identic = ruleaza_zona(tara, RF.TARI[tara], cale, args, log)
        except Exception as e:
            import traceback
            log(f"   ERROR for {tara}: {e}\n{traceback.format_exc()}"); continue
        toate += randuri; verif[tara] = identic
        pd.DataFrame(toate).to_csv(os.path.join(ies, "diagnostice_detaliat.csv"), index=False)
    if not toate:
        log("No zone with prepared data found."); fj.close(); return

    df = pd.DataFrame(toate)
    ordine = [x for x in RF.TARI if x in set(df.tara)]
    S = pd.DataFrame({tara: rezumat_zona(df[df.tara == tara]) for tara in ordine}).T
    S.index.name = "zona"
    S.to_csv(os.path.join(ies, "diagnostice_pe_zone.csv"))
    n = M.SETARI["N_EXTRAGERI"]
    scrie_latex_convergenta(S, os.path.join(ies, "tabel_convergenta.tex"))
    txt = ["CONVERGENCE DIAGNOSTICS - " + MODEL + f", lambda = {lam}",
           f"{args.zile} days per zone, {args.lanturi} chains per day, {n} draws per chain" +
           ("   (test run)" if args.test else ""),
           "", S.round(3).to_string(), "",
           "Check against models.py: " +
           ", ".join(f"{k}: {'identical' if v else 'DIFFERENT'}" for k, v in verif.items()),
           f"Runtime: {(time.time() - t0) / 60:.1f} min"]
    with open(os.path.join(ies, "rezumat.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
    log("\n" + "\n".join(txt))
    fj.close()


# =============================================================================
# =============================================================================
# PART 3: TABLES ACROSS COUNTRIES
# =============================================================================
# =============================================================================
ORDINE_TARI = ["RO", "HU", "BG", "CZ", "SK", "SI", "AT", "LT", "GR", "PL", "HR", "EE"]
FAMILII = ["AR", "BAR", "VAR", "BVAR"]
SPECIFICATII = ["", "FD+RES", "FD+Fuels", "FD+RES+Fuels", "FD+FW+Fuels", "FD+FS+Fuels"]

MODELE_CHEIE = ["AR", "BAR", "VAR", "BVAR", "ARX (FD+RES+Fuels)", "VARX (FD+RES+Fuels)",
                "BVARX (FD+RES+Fuels)", "BVARX (FD+FW+Fuels)", "BVARX (FD+FS+Fuels)"]

ORE_VARF = [str(h) for h in range(8, 21)]
ORE_RESTUL = [str(h) for h in range(1, 25) if str(h) not in ORE_VARF]

MCS_ALPHA = 0.10


def nume_model(familie, spec):
    if spec == "":
        return familie
    return f"{familie}X ({spec})"


MODELE_PRINCIPALE = [nume_model(f, s) for f in FAMILII for s in SPECIFICATII]


# AR for the univariate models, VAR for the multivariate ones
def benchmark(model):
    return "VAR" if model.startswith(("VAR", "BVAR")) else "AR"


def stele(p):
    if p is None or pd.isna(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# baseline of a robustness variant
def baza_suplimentara(model):
    fam = model.split(" ")[0].replace("-MN", "")
    if "(" not in model and fam in ("BVAR", "VAR", "AR", "BAR"):
        return fam
    return f"{fam} (FD+RES+Fuels)"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def citeste_csv(cale, **kw):
    if not os.path.exists(cale):
        return None
    try:
        return pd.read_csv(cale, **kw)
    except Exception:
        return None


# Markdown table
def md_tabel(df, fmt="{:.2f}", index=True, nume_index=""):
    if df is None or len(df) == 0:
        return "_(no data)_\n"
    d = df.copy()

    def f(x):
        if isinstance(x, str):
            return x
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "–"
        if isinstance(x, (int, np.integer)):
            return str(x)
        try:
            return fmt.format(x)
        except Exception:
            return str(x)

    cols = [str(c) for c in d.columns]
    rand = []
    if index:
        rand.append("| " + " | ".join([nume_index] + cols) + " |")
        rand.append("|" + "---|" * (len(cols) + 1))
        for i, r in d.iterrows():
            rand.append("| " + " | ".join([str(i)] + [f(v) for v in r.values]) + " |")
    else:
        rand.append("| " + " | ".join(cols) + " |")
        rand.append("|" + "---|" * len(cols))
        for _, r in d.iterrows():
            rand.append("| " + " | ".join(f(v) for v in r.values) + " |")
    return "\n".join(rand) + "\n"


# ---------------------------------------------------------------------------
# Loading the results of one country
# ---------------------------------------------------------------------------
def incarca_tara(folder, cod):
    d = {"cod": cod, "folder": os.path.join(folder, cod), "probleme": []}
    f = d["folder"]
    t = os.path.join(f, "04_tabele")

    d["gata"] = os.path.exists(os.path.join(f, "GATA.txt"))
    for cheie, fis in [("rmse", "RMSE_toate_modelele.csv"), ("crps", "CRPS_toate_modelele.csv"),
                       ("ls", "LogScore_toate_modelele.csv"), ("dm_rmse", "DM_pvalori_RMSE.csv"),
                       ("dm_crps", "DM_pvalori_CRPS.csv"), ("rmse_ani", "RMSE_pe_ani.csv"),
                       ("crps_ani", "CRPS_pe_ani.csv"), ("context", "context_pe_ani.csv")]:
        d[cheie] = citeste_csv(os.path.join(t, fis), index_col=0)
        if d[cheie] is None:
            d["probleme"].append(f"missing 04_tabele/{fis}")

    mcs = {}
    for metrica in ("RMSE", "CRPS"):
        g = sorted(glob.glob(os.path.join(t, f"MCS_pvalori_{metrica}_*modele.csv")))
        mcs[metrica] = citeste_csv(g[-1], index_col=0) if g else None
    d["mcs"] = mcs

    d["rezumat_modele"] = citeste_csv(os.path.join(f, "06_analize_suplimentare",
                                                   "rezumat_toate_modelele.csv"))
    d["coef"] = citeste_csv(os.path.join(f, "02_in_esantion", "coeficienti_in_esantion.csv"))
    d["corel"] = citeste_csv(os.path.join(f, "02_in_esantion",
                                          "corelatii_reziduuri_model_auxiliar.csv"), index_col=0)

    for cheie, fis in [("rezumat_txt", "00_REZUMAT.txt"),
                       ("pregatire_txt", os.path.join("00_date_pregatite", "raport_pregatire.txt")),
                       ("jurnal_txt", "jurnal.txt")]:
        p = os.path.join(f, fis)
        d[cheie] = open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else None

    baze = glob.glob(os.path.join(f, "00_date_pregatite", "baza_*_pregatita.csv"))
    d["baza_cale"] = baze[0] if baze else None

    p = os.path.join(f, "lista_modele.json")
    try:
        d["lista_modele"] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    except Exception:
        d["lista_modele"] = None
    return d


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------
# descriptive statistics from the prepared data: full sample and evaluation period
def descriptive(d, start_eval, end_eval):
    if d["baza_cale"] is None:
        return None
    b = pd.read_csv(d["baza_cale"])
    datecol = [c for c in b.columns if "date" in c.lower() or c.lower() in ("data", "zi")][0]
    b[datecol] = pd.to_datetime(b[datecol])

    def bloc(prefix):
        cols = [c for c in b.columns if c.startswith(prefix + "_h")]
        return cols

    rez = {}
    for eticheta, masca in [("intreg", np.ones(len(b), bool)),
                            ("evaluare", (b[datecol] >= start_eval) & (b[datecol] <= end_eval)
                             if start_eval is not None else np.zeros(len(b), bool))]:
        s = b.loc[masca]
        if len(s) == 0:
            continue
        p = s[bloc("p")].values.ravel()
        r = {"zile": len(s), "de_la": s[datecol].min().date(), "pana_la": s[datecol].max().date(),
             "pret_mediu": np.mean(p), "pret_median": np.median(p), "pret_sd": np.std(p, ddof=1),
             "pret_min": np.min(p), "pret_max": np.max(p),
             "pret_skew": pd.Series(p).skew(), "pret_kurt": pd.Series(p).kurt(),
             "ore_pret_negativ_%": 100 * np.mean(p < 0)}
        for v, eti in [("load", "consum"), ("wind", "vant"), ("solar", "solar")]:
            c = bloc(v)
            r[f"{eti}_mediu_MW"] = s[c].values.mean() if c else np.nan
        if c and r["consum_mediu_MW"] > 0:
            r["pondere_vant_%"] = 100 * r["vant_mediu_MW"] / r["consum_mediu_MW"]
            r["pondere_solar_%"] = 100 * r["solar_mediu_MW"] / r["consum_mediu_MW"]
        rez[eticheta] = r
    return rez


# models with an MCS p-value of at least MCS_ALPHA
def mcs_incluse(tabel, coloana="Avg"):
    if tabel is None or coloana not in tabel.columns:
        return None
    return [m for m in tabel.index if pd.notna(tabel.loc[m, coloana]) and tabel.loc[m, coloana] >= MCS_ALPHA]


def mcs_frecvente(tabel):
    if tabel is None:
        return None
    return (tabel >= MCS_ALPHA).sum(axis=1).sort_values(ascending=False)


def rezumat_coeficienti(coef):
    if coef is None or len(coef) == 0:
        return None
    c = coef.copy()
    if "ora_fara_soare" in c.columns:
        c = c[~((c["variabila"] == "solar") & (c["ora_fara_soare"].astype(str) == "True"))]
    rand = []
    for (model, var), g in c.groupby(["model", "variabila"]):
        sig = g["t_stat"].abs() > 1.96
        rand.append({"model": model, "variabila": var, "ore": len(g),
                     "coef_mediu": g["coeficient"].mean(),
                     "semnif_pozitiv": int(((g["coeficient"] > 0) & sig).sum()),
                     "semnif_negativ": int(((g["coeficient"] < 0) & sig).sum())})
    return pd.DataFrame(rand)


def corelatie_medie(corel):
    if corel is None:
        return np.nan
    a = corel.values.astype(float)
    return a[~np.eye(a.shape[0], dtype=bool)].mean()


def tabele(folder, iesire):
    os.makedirs(os.path.join(iesire, "tabele_csv"), exist_ok=True)
    print(f"Reading from: {folder}")

    rez_glob = citeste_csv(os.path.join(folder, "00_REZUMAT_TOATE_TARILE.csv"), index_col=0)
    tari = [c for c in ORDINE_TARI if os.path.isdir(os.path.join(folder, c))]
    tari += sorted(c for c in os.listdir(folder)
                   if os.path.isdir(os.path.join(folder, c)) and c not in tari and len(c) == 2)

    D = {}
    for c in tari:
        try:
            D[c] = incarca_tara(folder, c)
        except Exception as e:
            print(f"  {c}: cannot read ({e})")
    gata = [c for c in tari if c in D and D[c]["rmse"] is not None]

    S = []
    csv_out = {}

    def sec(titlu, text):
        S.append(f"\n## {titlu}\n\n{text}\n")

    S.append("# Results\n")
    S.append(f"Generated: {datetime.now():%Y-%m-%d %H:%M} | folder: `{folder}`\n")

    txt = ""
    if rez_glob is not None:
        cols = [c for c in ["nume", "stare", "evaluare_de_la", "evaluare_pana_la", "zile_evaluare",
                            "fereastra", "serii_excluse", "modele"] if c in rez_glob.columns]
        txt += md_tabel(rez_glob[cols], fmt="{:.0f}", nume_index="tara")
    lipsa = [c for c in ORDINE_TARI if c not in gata]
    if lipsa:
        txt += f"\n**Countries without complete results:** {', '.join(lipsa)}\n"
    for c in tari:
        if c in D and (not D[c]["gata"] or D[c]["probleme"]):
            txt += f"\n- {c}: GATA.txt {'yes' if D[c]['gata'] else 'NO'}; " + "; ".join(D[c]["probleme"])
            if D[c]["jurnal_txt"] and not D[c]["gata"]:
                coada = "\n".join(D[c]["jurnal_txt"].strip().splitlines()[-15:])
                txt += f"\n\n```\n{coada}\n```\n"
    jg = os.path.join(folder, "jurnal_general.txt")
    if os.path.exists(jg):
        linii = [l for l in open(jg, encoding="utf-8", errors="replace").read().splitlines()
                 if re.search(r"ERROR|Traceback|Error", l)]
        if linii:
            txt += "\n**Error lines in jurnal_general.txt (last 20):**\n\n```\n" + \
                   "\n".join(linii[-20:]) + "\n```\n"
    sec("1. Run status", txt)

    rows_int, rows_ev = [], []
    for c in gata:
        try:
            st, en = None, None
            if rez_glob is not None and c in rez_glob.index:
                st = pd.to_datetime(rez_glob.loc[c, "evaluare_de_la"])
                en = pd.to_datetime(rez_glob.loc[c, "evaluare_pana_la"])
                st = None if pd.isna(st) else st
            ds = descriptive(D[c], st, en)
            if ds:
                excl = str(rez_glob.loc[c, "serii_excluse"]) if rez_glob is not None and c in rez_glob.index else ""
                for k, lista in (("intreg", rows_int), ("evaluare", rows_ev)):
                    if k in ds:
                        r = dict(ds[k]); r["tara"] = c
                        if "w" in excl:
                            r["vant_mediu_MW"] = np.nan; r["pondere_vant_%"] = np.nan
                        lista.append(r)
        except Exception as e:
            D[c]["probleme"].append(f"descriptive: {e}")
    txt = ""
    for titlu, lista, nume in (("Full sample", rows_int, "descriptive_intreg"),
                               ("Evaluation period", rows_ev, "descriptive_evaluare")):
        if lista:
            t = pd.DataFrame(lista).set_index("tara")
            csv_out[nume] = t
            txt += f"### {titlu}\n\n" + md_tabel(t.drop(columns=["de_la", "pana_la"], errors="ignore").T,
                                                 nume_index="") + "\n"
            txt += "Periods: " + "; ".join(f"{i}: {r.de_la} → {r.pana_la}" for i, r in t.iterrows()) + "\n\n"
    sec("2. Data: descriptive statistics", txt)

    txt = ""
    for c in gata:
        if D[c]["pregatire_txt"]:
            txt += f"### {c}\n\n```\n{D[c]['pregatire_txt'].strip()}\n```\n\n"
    sec("3. Data preparation (raport_pregatire.txt by country)", txt or "_(none)_")

    # ratios to the benchmark with Diebold-Mariano stars; AR and VAR rows in levels
    def tabel_principal(metrica):
        val, txtab = {}, {}
        for c in gata:
            T = D[c][metrica]
            dm = D[c]["dm_rmse" if metrica == "rmse" else "dm_crps"] if metrica != "ls" else None
            col_v, col_t = {}, {}
            for m in MODELE_PRINCIPALE:
                if T is None or m not in T.index:
                    col_v[m] = np.nan; col_t[m] = "–"; continue
                v = T.loc[m, "Avg"]; b = benchmark(m)
                if m in ("AR", "VAR"):
                    col_v[m] = v; col_t[m] = f"{v:.2f}"
                    continue
                if b not in T.index:
                    col_v[m] = np.nan; col_t[m] = "–"; continue
                if metrica == "ls":
                    r = v - T.loc[b, "Avg"]; col_v[m] = r; col_t[m] = f"{r:+.3f}"
                else:
                    r = v / T.loc[b, "Avg"]
                    p = dm.loc[m, "Avg"] if (dm is not None and m in dm.index and "Avg" in dm.columns) else None
                    col_v[m] = r; col_t[m] = f"{r:.3f}{stele(p)}"
            val[c] = pd.Series(col_v); txtab[c] = pd.Series(col_t)
        return pd.DataFrame(val), pd.DataFrame(txtab)

    def absolut(metrica, col="Avg"):
        out = {}
        for c in gata:
            T = D[c][metrica]
            if T is not None and col in T.columns:
                out[c] = T[col].reindex(MODELE_PRINCIPALE)
        return pd.DataFrame(out)

    txt = ""
    tab_tex = {}
    for metrica, eti in (("rmse", "RMSE"), ("crps", "CRPS"), ("ls", "LogScore")):
        v, t = tabel_principal(metrica)
        A = absolut(metrica)
        csv_out[f"{eti}_{'diferenta' if metrica == 'ls' else 'raport'}_vs_benchmark"] = v
        csv_out[f"{eti}_absolut_Avg"] = A
        tab_tex[metrica] = (t, A)
        nota = "difference to the benchmark" if metrica == "ls" else "ratio to the benchmark; AR and VAR rows in levels"
        txt += f"### {eti}, Avg (24 hours), {nota}\n\n" + md_tabel(t, nume_index="model") + "\n"
        txt += f"**{eti} in levels (Avg), all models:**\n\n" + md_tabel(A, nume_index="model") + "\n"
        if metrica == "rmse":
            A8 = absolut("rmse", "Avg8-20")
            csv_out["RMSE_absolut_Avg8_20"] = A8
            txt += "**RMSE in levels, hours 8-20 (Avg8-20):**\n\n" + md_tabel(A8, nume_index="model") + "\n"
            rAR = A.div(A.loc["AR"])
            csv_out["RMSE_raport_vs_AR_toate"] = rAR
            txt += "**RMSE ratio to AR, all models:**\n\n" + \
                   md_tabel(rAR, fmt="{:.3f}", nume_index="model") + "\n"
        if metrica == "crps":
            rAR = A.div(A.loc["AR"])
            csv_out["CRPS_raport_vs_AR_toate"] = rAR
            txt += "**CRPS ratio to AR, all models:**\n\n" + \
                   md_tabel(rAR, fmt="{:.3f}", nume_index="model") + "\n"
    sec("4. Main tables", txt)

    rand = []
    for c in gata:
        r = {"tara": c}
        for metrica, eti, sens in (("rmse", "RMSE", 1), ("crps", "CRPS", 1), ("ls", "LogScore", -1)):
            T = D[c][metrica]
            if T is None:
                continue
            s = T["Avg"].reindex([m for m in MODELE_PRINCIPALE if m in T.index]).dropna()
            if len(s):
                best = s.idxmin() if sens == 1 else s.idxmax()
                r[f"best_{eti}"] = best
                r[f"{eti}_best"] = round(float(s[best]), 3)
                if "AR" in s.index and sens == 1:
                    r[f"{eti}_castig_vs_AR_%"] = round(100 * (1 - s[best] / s["AR"]), 1)
        T = D[c]["rmse"]
        if T is not None and "Avg8-20" in T.columns:
            s = T["Avg8-20"].reindex([m for m in MODELE_PRINCIPALE if m in T.index]).dropna()
            r["best_RMSE_8_20"] = s.idxmin()
        rand.append(r)
    best = pd.DataFrame(rand).set_index("tara") if rand else None
    csv_out["cel_mai_bun_model"] = best
    txt = md_tabel(best, nume_index="tara")
    if best is not None:
        for col in [c for c in best.columns if c.startswith("best_")]:
            txt += f"\n**{col}**, counts: " + ", ".join(f"{k} ({v})" for k, v in best[col].value_counts().items())
    sec("5. Best model by country (24 main models)", txt + "\n")

    # pairs (A, B): number of countries where B is more accurate than A
    perechi = [("AR", "BAR", "Bayes vs OLS, univariate"),
               ("VAR", "BVAR", "Bayes vs OLS, multivariate"),
               ("ARX (FD+RES+Fuels)", "BARX (FD+RES+Fuels)", "Bayes vs OLS with exogenous, univariate"),
               ("VARX (FD+RES+Fuels)", "BVARX (FD+RES+Fuels)", "Bayes vs OLS with exogenous, multivariate"),
               ("AR", "VAR", "univariate vs multivariate (OLS)"),
               ("BAR", "BVAR", "univariate vs multivariate (Bayes)"),
               ("ARX (FD+RES+Fuels)", "VARX (FD+RES+Fuels)", "univariate vs multivariate with exogenous (OLS)"),
               ("BARX (FD+RES+Fuels)", "BVARX (FD+RES+Fuels)", "univariate vs multivariate with exogenous (Bayes)"),
               ("AR", "ARX (FD+RES+Fuels)", "exogenous, AR"),
               ("BAR", "BARX (FD+RES+Fuels)", "exogenous, BAR"),
               ("VAR", "VARX (FD+RES+Fuels)", "exogenous, VAR"),
               ("BVAR", "BVARX (FD+RES+Fuels)", "exogenous, BVAR"),
               ("BVARX (FD+Fuels)", "BVARX (FD+RES+Fuels)", "RES added to FD+Fuels"),
               ("BVARX (FD+RES)", "BVARX (FD+RES+Fuels)", "fuels added to FD+RES"),
               ("BVARX (FD+FW+Fuels)", "BVARX (FD+FS+Fuels)", "solar (B) vs wind (A)")]
    rand = []
    for a, bm, eti in perechi:
        r = {"A": a, "B": bm, "intrebare": eti}
        for metrica, nume, sens in (("rmse", "RMSE", 1), ("crps", "CRPS", 1), ("ls", "LS", -1)):
            castiga, n, sig, rap = 0, 0, 0, []
            for c in gata:
                T = D[c][metrica]
                if T is None or a not in T.index or bm not in T.index:
                    continue
                va, vb = T.loc[a, "Avg"], T.loc[bm, "Avg"]
                n += 1
                castiga += int((vb < va) if sens == 1 else (vb > va))
                if sens == 1:
                    rap.append(vb / va)
                if metrica != "ls" and benchmark(bm) == a:
                    dm = D[c]["dm_rmse" if metrica == "rmse" else "dm_crps"]
                    if dm is not None and bm in dm.index and pd.notna(dm.loc[bm, "Avg"]) and dm.loc[bm, "Avg"] < 0.05:
                        sig += 1
            r[f"{nume}: B mai bun (din n)"] = f"{castiga}/{n}"
            if sens == 1:
                r[f"{nume}: raport median B/A"] = round(float(np.median(rap)), 3) if rap else np.nan
                if benchmark(bm) == a:
                    r[f"{nume}: DM 5% semnif."] = f"{sig}/{n}"
        rand.append(r)
    pp = pd.DataFrame(rand)
    csv_out["comparatii_perechi"] = pp
    sec("6. Pairwise comparisons (number of countries where B beats A)", md_tabel(pp, fmt="{:.3f}", index=False))

    txt = ""
    for c in gata:
        T = D[c]["rmse"]
        if T is None:
            continue
        m = [x for x in MODELE_CHEIE if x in T.index]
        txt += f"### {c}, RMSE by hour\n\n" + md_tabel(T.loc[m], fmt="{:.1f}", nume_index="model") + "\n"
    sec("7. RMSE by hour, selected models", txt)

    rand = []
    for c in gata:
        T = D[c]["rmse"]; C = D[c]["crps"]
        if T is None:
            continue
        for m in ["BVARX (FD+RES+Fuels)", "BVARX (FD+FW+Fuels)", "BVARX (FD+FS+Fuels)",
                  "ARX (FD+FW+Fuels)", "ARX (FD+FS+Fuels)"]:
            if m not in T.index:
                continue
            rand.append({"tara": c, "model": m,
                         "RMSE_Avg": T.loc[m, "Avg"],
                         "RMSE_ore_8_20": T.loc[m, ORE_VARF].mean(),
                         "RMSE_alte_ore": T.loc[m, ORE_RESTUL].mean(),
                         "CRPS_Avg": C.loc[m, "Avg"] if C is not None and m in C.index else np.nan})
    vs = pd.DataFrame(rand)
    csv_out["vant_vs_solar"] = vs
    sec("8. Wind vs solar", md_tabel(vs, index=False))

    rand, txt_det = [], ""
    for c in gata:
        r = {"tara": c}
        for metrica in ("RMSE", "CRPS"):
            tab = D[c]["mcs"][metrica]
            inc = mcs_incluse(tab)
            r[f"{metrica}: modele in MCS (Avg)"] = (f"{len(inc)}/{len(tab)}" if inc is not None else "–")
            r[f"{metrica}: incluse"] = ", ".join(inc) if inc else "–"
            fr = mcs_frecvente(tab)
            if fr is not None:
                txt_det += f"- {c} {metrica}: " + ", ".join(f"{k} {v}" for k, v in fr.items()) + \
                           f" (of {tab.shape[1]} columns)\n"
        rand.append(r)
    mc = pd.DataFrame(rand).set_index("tara") if rand else None
    csv_out["MCS"] = mc
    sec("9. Model Confidence Set (10%)",
        md_tabel(mc, nume_index="tara") +
        "\n**Times each model is included (24 hours, Avg, Avg8-20):**\n\n" + txt_det)

    txt = ""
    best_ani = {}
    for c in gata:
        for metrica, eti in (("rmse_ani", "RMSE"), ("crps_ani", "CRPS")):
            T = D[c][metrica]
            if T is None:
                continue
            m = [x for x in MODELE_CHEIE if x in T.index]
            txt += f"### {c}, {eti} by year\n\n" + md_tabel(T.loc[m], nume_index="model") + "\n"
            if eti == "CRPS":
                sub = T.loc[[x for x in MODELE_PRINCIPALE if x in T.index]]
                best_ani[c] = sub.idxmin()
        if D[c]["context"] is not None:
            txt += f"**{c}, context by year:**\n\n" + md_tabel(D[c]["context"], nume_index="an") + "\n"
    if best_ani:
        ba = pd.DataFrame(best_ani).T
        csv_out["cel_mai_bun_pe_ani_CRPS"] = ba
        txt = "### Best model (CRPS) by country and year\n\n" + md_tabel(ba, nume_index="tara") + "\n" + txt
    sec("10. Results by year", txt)

    txt, rand_c = "", []
    for c in gata:
        rc = rezumat_coeficienti(D[c]["coef"])
        cm = corelatie_medie(D[c]["corel"])
        if rc is not None:
            rc.insert(0, "tara", c)
            rand_c.append(rc)
        txt += f"- {c}: mean correlation between hourly residuals = {cm:.3f}\n"
    if rand_c:
        rc = pd.concat(rand_c)
        csv_out["coeficienti_in_esantion_rezumat"] = rc
        txt = md_tabel(rc, fmt="{:.4f}", index=False) + "\n" + txt
    sec("11. In-sample estimates (first window)", txt)

    rand = []
    for c in gata:
        R = D[c]["rezumat_modele"]
        if R is None:
            continue
        R = R.set_index("model")
        for m, r in R[R["grup"] != "principal"].iterrows():
            b = baza_suplimentara(m)
            if b not in R.index:
                continue
            rand.append({"tara": c, "grup": r["grup"], "model": m, "fata_de": b,
                         "RMSE_raport": r["RMSE_Avg"] / R.loc[b, "RMSE_Avg"],
                         "CRPS_raport": r["CRPS_Avg"] / R.loc[b, "CRPS_Avg"],
                         "LS_diferenta": r["LogScore_Avg"] - R.loc[b, "LogScore_Avg"]})
    sup = pd.DataFrame(rand)
    txt = ""
    if len(sup):
        csv_out["robustete_lung"] = sup
        piv = sup.pivot_table(index="model", columns="tara", values="CRPS_raport")
        piv = piv[[c for c in ORDINE_TARI if c in piv.columns]]
        csv_out["robustete_CRPS_raport"] = piv
        txt += "### CRPS ratio to the base model\n\n" + \
               md_tabel(piv, fmt="{:.3f}", nume_index="varianta") + "\n"
        piv2 = sup.pivot_table(index="model", columns="tara", values="RMSE_raport")
        piv2 = piv2[[c for c in ORDINE_TARI if c in piv2.columns]]
        csv_out["robustete_RMSE_raport"] = piv2
        txt += "### RMSE ratio to the base model\n\n" + md_tabel(piv2, fmt="{:.3f}", nume_index="varianta")
    sec("12. Robustness", txt or "_(none)_")

    txt = ""
    for c in gata:
        if D[c]["rezumat_txt"]:
            txt += f"### {c}\n\n```\n{D[c]['rezumat_txt'].strip()}\n```\n\n"
    sec("13. Appendix: 00_REZUMAT.txt by country", txt)

    txt = ""
    for c in gata:
        fig = sorted(glob.glob(os.path.join(D[c]["folder"], "0[1-5]_*", "*.png")))
        if fig:
            txt += f"- {c}: " + ", ".join(os.path.relpath(p, D[c]["folder"]).replace("\\", "/") for p in fig) + "\n"
    sec("14. Figures", txt)

    cale_md = os.path.join(iesire, "RAPORT_PENTRU_ARTICOL.md")
    with open(cale_md, "w", encoding="utf-8") as f:
        f.write("\n".join(S))

    for nume, t in csv_out.items():
        if t is not None and len(t):
            t.to_csv(os.path.join(iesire, "tabele_csv", f"{nume}.csv"), encoding="utf-8-sig")

    scrie_latex(os.path.join(iesire, "tabele_latex.tex"), tab_tex, gata, csv_out, mc)

    print(f"\nReport: {cale_md}")
    print(f"Countries: {', '.join(gata)}")
    if lipsa:
        print(f"WARNING: no results for: {', '.join(lipsa)}")


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------
def scrie_latex(cale, tab_tex, gata, csv_out, mc):
    def esc(s):
        return str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")

    def parti(m):
        if "(" in m:
            fam, spec = m.split(" (", 1)
            return fam, spec.rstrip(")")
        return m, "--"

    L = []
    hdr = " & ".join(gata)
    for metrica, titlu, lab in (("rmse", "Average RMSE", "tab:rmse"),
                                ("crps", "Average CRPS", "tab:crps")):
        if metrica not in tab_tex:
            continue
        t, A = tab_tex[metrica]
        L += [r"\begin{sidewaystable}",
              rf"\caption{{{titlu} relative to the benchmark, 24 hours.}}",
              rf"\label{{{lab}}}", r"\centering", r"\scriptsize",
              rf"\begin{{tabular}}{{@{{}}ll*{{{len(gata)}}}{{r}}@{{}}}}", r"\toprule",
              rf"\textbf{{Model}} & \textbf{{Exogenous}} & {hdr} \\", r"\midrule"]
        for i, m in enumerate(MODELE_PRINCIPALE):
            if i > 0 and i % len(SPECIFICATII) == 0:
                L.append(r"\midrule")
            fam, spec = parti(m)
            cel = []
            for c in gata:
                v = t.loc[m, c] if (m in t.index and c in t.columns) else "–"
                v = "--" if v in ("–", "nan") else v
                try:
                    if pd.notna(A.loc[m, c]) and A.loc[m, c] == A[c].min():
                        v = rf"\textbf{{{v}}}"
                except Exception:
                    pass
                cel.append(re.sub(r"(\*+)", r"$^{\1}$", v))
            L.append(f"{fam} & {esc(spec)} & " + " & ".join(cel) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{sidewaystable}", ""]

    if mc is not None and len(mc):
        L += [r"\begin{table}[H]", r"\caption{Models in the 90\% Model Confidence Set, by zone.}",
              r"\label{tab:mcs}", r"\centering", r"\footnotesize",
              r"\begin{tabularx}{\textwidth}{@{}lrrY@{}}", r"\toprule",
              r"\textbf{Zone} & \textbf{RMSE} & \textbf{CRPS} & \textbf{Models retained (CRPS)} \\",
              r"\midrule"]
        for c, r in mc.iterrows():
            L.append(f"{c} & {r.get('RMSE: modele in MCS (Avg)', '--')} & "
                     f"{r.get('CRPS: modele in MCS (Avg)', '--')} & {esc(r.get('CRPS: incluse', '--'))} \\\\")
        L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]

    t = csv_out.get("descriptive_evaluare")
    if t is not None and len(t):
        L += [r"\begin{table}[H]", r"\caption{Descriptive statistics of day-ahead prices, evaluation period.}",
              r"\label{tab:desc}", r"\centering", r"\footnotesize",
              r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
              r"\textbf{Zone} & \textbf{Mean} & \textbf{Median} & \textbf{SD} & \textbf{Min} & "
              r"\textbf{Max} & \textbf{Skew.} & \textbf{\% neg.} \\", r"\midrule"]
        for c, r in t.iterrows():
            L.append(f"{c} & {r.pret_mediu:.2f} & {r.pret_median:.2f} & {r.pret_sd:.2f} & {r.pret_min:.2f} & "
                     f"{r.pret_max:.2f} & {r.pret_skew:.2f} & {r['ore_pret_negativ_%']:.2f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    with open(cale, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# =============================================================================
# =============================================================================
# PART 4: RESULTS BY YEAR, GENERATION MIX
# =============================================================================
# =============================================================================
# =============================================================================
# RELATIVE ACCURACY BY YEAR AND GENERATION MIX
# =============================================================================
def citeste_rezultate(folder):
    rm, cr, rob_c = {}, {}, {}
    V = {"ani": {"RMSE": {}, "CRPS": {}}, "ctx": {}}
    for c in ORDINE_TARI:
        t = os.path.join(folder, c, "04_tabele")
        rm[c] = pd.read_csv(os.path.join(t, "RMSE_toate_modelele.csv"), index_col=0)["Avg"]
        cr[c] = pd.read_csv(os.path.join(t, "CRPS_toate_modelele.csv"), index_col=0)["Avg"]
        for met in ("RMSE", "CRPS"):
            A = pd.read_csv(os.path.join(t, f"{met}_pe_ani.csv"), index_col=0)
            A.columns = [str(x) for x in A.columns]
            V["ani"][met][c] = A
        X = pd.read_csv(os.path.join(t, "context_pe_ani.csv"), index_col=0)
        X.index = [str(x) for x in X.index]
        V["ctx"][c] = X
        # robustness variants: CRPS relative to the same model with FD+RES+Fuels
        S = pd.read_csv(os.path.join(folder, c, "06_analize_suplimentare", "rezumat_toate_modelele.csv"))
        S = S.set_index("model")
        for m, r in S[S["grup"] != "principal"].iterrows():
            b = baza_suplimentara(m)
            if b in S.index:
                rob_c.setdefault(m, {})[c] = r["CRPS_Avg"] / S.loc[b, "CRPS_Avg"]
    V["RM"] = pd.DataFrame(rm).reindex(index=MODELE_PRINCIPALE, columns=ORDINE_TARI)
    V["CR"] = pd.DataFrame(cr).reindex(index=MODELE_PRINCIPALE, columns=ORDINE_TARI)
    V["rob_crps"] = pd.DataFrame(rob_c).T.reindex(columns=ORDINE_TARI)
    pd_ = pd.read_csv(os.path.join(folder, "_descriptive_date", "preturi_descriptive.csv"))
    V["pd_ev"] = pd_[pd_["perioada"] == "perioada de evaluare"].set_index("zona")
    return V


# =============================================================================
# RELATIVE ACCURACY BY YEAR
# =============================================================================
def rapoarte_ani(V, met):
    R = {"BVAR / VAR": {}, "VAR / AR": {}, "BVARX / AR": {}, "AR": {}}
    for c in ORDINE_TARI:
        t = V["ani"][met][c]
        # BVARX with the wind forecast; with FD+RES where there is no wind series
        bx = "BVARX (FD+RES+Fuels)" if c in FARA_VANT else "BVARX (FD+FW+Fuels)"
        col = [a for a in ANI if a in t.columns]
        R["BVAR / VAR"][c] = t.loc["BVAR", col] / t.loc["VAR", col]
        R["VAR / AR"][c] = t.loc["VAR", col] / t.loc["AR", col]
        R["BVARX / AR"][c] = t.loc[bx, col] / t.loc["AR", col]
        R["AR"][c] = t.loc["AR", col]
    return {k: pd.DataFrame(v).T.reindex(columns=ANI) for k, v in R.items()}


def tabel_ani(V):
    rand = []
    for met in ("RMSE", "CRPS"):
        R = rapoarte_ani(V, met)
        for k in ("BVAR / VAR", "VAR / AR", "BVARX / AR"):
            d = R[k]
            for a in ANI:
                rand.append(dict(masura=met, raport=k, an=a, mediana=d[a].median(), minim=d[a].min(), maxim=d[a].max()))
    ar = rapoarte_ani(V, "RMSE")["AR"]
    pr = pd.DataFrame({c: V["ctx"][c]["pret_mediu"].reindex(ANI) for c in ORDINE_TARI}).T
    for a in ANI:
        rand.append(dict(masura="Context", raport="AR RMSE (EUR/MWh)", an=a, mediana=ar[a].median()))
        rand.append(dict(masura="Context", raport="Mean price (EUR/MWh)", an=a, mediana=pr[a].median()))
    return pd.DataFrame(rand)


# =============================================================================
# GENERATION MIX
# =============================================================================
def spearman(x, y):
    x, y = pd.Series(list(x), dtype=float), pd.Series(list(y), dtype=float)
    r = float(np.corrcoef(x.rank(), y.rank())[0, 1])
    n = len(x)
    t = r * math.sqrt((n - 2) / max(1e-300, (1 - r) * (1 + r)))
    return r, float(2 * stats.t.sf(abs(t), n - 2))


def citeste_mix(cale):
    m = pd.read_excel(cale, sheet_name="mix_electricitate")
    m["tara"] = m["tara"].replace({"EL": "GR"})
    m = m[m["tara"].isin(ORDINE_TARI) & m["an"].between(*ANI_MIX)]
    mix = m.groupby("tara")[["carbune", "gaz", "hidro", "eolian", "solar", "fosil"]].mean().reindex(ORDINE_TARI)
    mix["ws"] = mix["eolian"] + mix["solar"]
    return mix


def marimi_mix(V):
    AR, AC, p, C = V["RM"], V["CR"], V["pd_ev"], V["rob_crps"]
    Y = pd.DataFrame(index=ORDINE_TARI)
    # RMSE of the best model relative to the standard deviation and to the mean of the price (%)
    Y["rel_sd"] = 100 * AR.min() / p["abatere_std"].reindex(ORDINE_TARI)
    Y["rel_medie"] = 100 * AR.min() / p["medie"].reindex(ORDINE_TARI)
    # gains (%)
    Y["castig_bvar"] = 100 * (1 - AC.loc[[x for x in MODELE_PRINCIPALE if x.startswith("BVAR")]].min() / AC.loc["AR"])
    Y["castig_shr"] = 100 * (1 - AR.loc["BVAR"] / AR.loc["VAR"])
    Y["comb_arx"] = 100 * (1 - AR.loc["ARX (FD+RES+Fuels)"] / AR.loc["ARX (FD+RES)"])
    Y["comb_bvarx"] = 100 * (1 - AC.loc["BVARX (FD+RES+Fuels)"] / AC.loc["BVARX (FD+RES)"])
    Y["co2_gaz"] = C.loc["ARX (FD+RES+CO2)", ORDINE_TARI] / C.loc["ARX (FD+RES+Gas)", ORDINE_TARI]
    Y["vant"] = 100 * (1 - AR.loc["BVARX (FD+FW+Fuels)"] / AR.loc["BVARX (FD+Fuels)"])
    Y["solar"] = 100 * (1 - AR.loc["BVARX (FD+FS+Fuels)"] / AR.loc["BVARX (FD+Fuels)"])
    Y.loc[FARA_VANT, ["vant", "solar"]] = np.nan
    return Y


# (result, column of marimi_mix, share, column of the mix)
LEGATURI = [("RMSE of the best model / SD of the price", "rel_sd", "Wind and solar", "ws"),
            ("RMSE of the best model / mean price", "rel_medie", "Wind and solar", "ws"),
            ("RMSE of the best model / mean price", "rel_medie", "Hydro", "hidro"),
            ("RMSE of the best model / mean price", "rel_medie", "Fossil fuels", "fosil"),
            ("Gain of the best Bayesian VAR over the AR (CRPS)", "castig_bvar", "Wind and solar", "ws"),
            ("Gain of the best Bayesian VAR over the AR (CRPS)", "castig_bvar", "Fossil fuels", "fosil"),
            ("Gain of the BVAR over the VAR (RMSE)", "castig_shr", "Wind and solar", "ws"),
            ("Gain from the fuel prices in the ARX (RMSE)", "comb_arx", "Gas", "gaz"),
            ("Gain from the fuel prices in the ARX (RMSE)", "comb_arx", "Fossil fuels", "fosil"),
            ("Gain from the fuel prices in the BVARX (CRPS)", "comb_bvarx", "Gas", "gaz"),
            ("Gain from the fuel prices in the BVARX (CRPS)", "comb_bvarx", "Fossil fuels", "fosil"),
            ("CO2 only / gas only in the ARX (CRPS)", "co2_gaz", "Gas", "gaz"),
            ("CO2 only / gas only in the ARX (CRPS)", "co2_gaz", "Coal", "carbune"),
            ("Gain from the wind forecast in the BVARX (RMSE)", "vant", "Wind", "eolian"),
            ("Gain from the solar forecast in the BVARX (RMSE)", "solar", "Solar", "solar")]


def legaturi_mix(Y, mix):
    rand = []
    for et, y, etx, x in LEGATURI:
        ok = Y[y].notna() & mix[x].notna()
        r, p = spearman(Y.loc[ok, y], mix.loc[ok, x])
        rand.append(dict(rezultat=et, pondere=etx, rho=r, p=p, n=int(ok.sum())))
    return pd.DataFrame(rand)


def tabele_mix(folder, cale_mix):
    lipsa = [c for c in ORDINE_TARI if not os.path.exists(os.path.join(folder, c, "04_tabele", "RMSE_toate_modelele.csv"))]
    if lipsa:
        print("Mix tables skipped, no results for: " + ", ".join(lipsa))
        return
    ies = os.path.join(folder, FOLDER_MIX)
    os.makedirs(ies, exist_ok=True)
    V = citeste_rezultate(folder)
    tabel_ani(V).to_csv(os.path.join(ies, "rezultate_pe_ani_mediana.csv"), index=False)
    mix = citeste_mix(cale_mix)
    Y = marimi_mix(V)
    mix.add_prefix("mix_").join(Y).to_csv(os.path.join(ies, "mix_si_acuratete.csv"), index_label="zona")
    L = legaturi_mix(Y, mix)
    L.to_csv(os.path.join(ies, "mix_corelatii.csv"), index=False)
    print(L.round(3).to_string(index=False))
    print(f"\nOutput: {ies}")


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tari", nargs="*", default=list(RF.TARI))
    ap.add_argument("--test", action="store_true", help="use the results of run_forecasts.py --test")
    ap.add_argument("--zile", type=int, default=10, help="convergence diagnostics: forecast days per zone")
    ap.add_argument("--lanturi", type=int, default=4, help="convergence diagnostics: chains per day")
    ap.add_argument("--samanta", type=int, default=2020)
    ap.add_argument("--fara-figuri", action="store_true")
    ap.add_argument("--mix", default=os.path.join(AICI, FISIER_MIX))
    args = ap.parse_args()
    if args.lanturi < 2:
        sys.exit("At least 2 chains are needed.")
    suf = "_TEST" if args.test else ""
    rad = os.path.join(AICI, RF.FOLDER_REZ + suf)
    if not os.path.isdir(rad):
        sys.exit(f"{rad} not found: run run_forecasts.py first.")

    descriere_date(rad, args)
    diagnostice(rad, args)
    tabele(rad, os.path.join(AICI, "RAPORT_ARTICOL" + suf))
    if os.path.exists(args.mix):
        tabele_mix(rad, args.mix)
    else:
        print(f"Generation mix file not found ({args.mix}): mix tables skipped.")


if __name__ == "__main__":
    main()
