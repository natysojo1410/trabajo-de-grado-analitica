# -*- coding: utf-8 -*-
"""
OE4 (preliminar) - De los pronosticos a los portafolios.

Rebalanceo mensual, 2010-2025. En cada fin de mes se estima la matriz de
covarianzas solo con informacion disponible hasta ese dia y se arma el
portafolio de minima varianza. Se mide lo que pasa el mes siguiente.
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import cvxpy as cp
from sklearn.covariance import LedoitWolf

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, 'datos')
SEMILLA = 2026
VENTANA = 252
COSTOS_PB = [0, 5, 10, 25]

pr = pd.read_parquet(f'{D}/pronosticos.parquet')
ret = pr.pivot(index='date', columns='ticker', values='ret')
rs = np.exp(ret) - 1                                  # retornos simples
f_har = pr.pivot(index='date', columns='ticker', values='f_harlog_21')
f_gb = pr.pivot(index='date', columns='ticker', values='f_gb13_21')
tick = list(ret.columns); N = len(tick)

fechas = ret.index
fin_mes = pd.Series(fechas, index=fechas).groupby([fechas.year, fechas.month]).max().values
fin_mes = [pd.Timestamp(x) for x in fin_mes if pd.Timestamp(x) >= pd.Timestamp('2010-01-01')]


def mv_libre(S):
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def mv_largos(S):
    w = cp.Variable(len(S))
    S = (S + S.T) / 2
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(S))),
                      [cp.sum(w) == 1, w >= 0])
    prob.solve(solver=cp.CLARABEL)
    x = np.clip(np.asarray(w.value).ravel(), 0, None)
    return x / x.sum()


def corr_de(S):
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s)


PORT = ['igual', 'muestral_libre', 'muestral_largos', 'lw_libre', 'lw_largos',
        'har_lw_largos', 'gb_lw_largos']
NOMBRE = {
    'igual': 'Partes iguales (1/N)',
    'muestral_libre': 'Mínima varianza, matriz muestral, sin restricción',
    'muestral_largos': 'Mínima varianza, matriz muestral, sin ventas en corto',
    'lw_libre': 'Mínima varianza, contracción Ledoit-Wolf, sin restricción',
    'lw_largos': 'Mínima varianza, contracción Ledoit-Wolf, sin ventas en corto',
    'har_lw_largos': 'Mínima varianza, volatilidad HAR + correlación contraída',
    'gb_lw_largos': 'Mínima varianza, volatilidad gradient boosting + correlación contraída',
}

pesos = {p: {} for p in PORT}
intens = []
for t in fin_mes[:-1]:
    i = fechas.get_loc(t)
    X = ret.iloc[i - VENTANA + 1:i + 1].values
    S = np.cov(X, rowvar=False)
    lw = LedoitWolf().fit(X)
    Slw = lw.covariance_; intens.append(lw.shrinkage_)
    Rlw = corr_de(Slw)
    pesos['igual'][t] = np.ones(N) / N
    pesos['muestral_libre'][t] = mv_libre(S)
    pesos['muestral_largos'][t] = mv_largos(S)
    pesos['lw_libre'][t] = mv_libre(Slw)
    pesos['lw_largos'][t] = mv_largos(Slw)
    for nom, f in (('har_lw_largos', f_har), ('gb_lw_largos', f_gb)):
        s = np.sqrt(f.loc[t].values)
        pesos[nom][t] = mv_largos(Rlw * np.outer(s, s))

# ----------------------------------------------------------- simulacion con deriva de pesos
serie = {p: [] for p in PORT}
rot = {p: [] for p in PORT}
apal = {p: [] for p in PORT}
pmax = {p: [] for p in PORT}
idx = []
reb = fin_mes[:-1]
for j, t in enumerate(reb):
    i0 = fechas.get_loc(t) + 1
    i1 = fechas.get_loc(fin_mes[j + 1]) + 1
    Rm = rs.iloc[i0:i1].values
    if j == 0:
        prev = {p: None for p in PORT}
    for p in PORT:
        w = pesos[p][t].copy()
        rot[p].append(np.nan if prev[p] is None else np.abs(w - prev[p]).sum())
        apal[p].append(np.abs(w).sum()); pmax[p].append(np.abs(w).max())
        for k in range(len(Rm)):
            rp = float(w @ Rm[k])
            serie[p].append(rp)
            w = w * (1 + Rm[k]) / (1 + rp)
        prev[p] = w
    idx.extend(fechas[i0:i1])

bruto = pd.DataFrame(serie, index=pd.DatetimeIndex(idx))
rotdf = pd.DataFrame(rot, index=reb)
primer_dia = [fechas[fechas.get_loc(t) + 1] for t in reb]


def neto(pb):
    x = bruto.copy()
    for p in PORT:
        c = rotdf[p].fillna(0).values * pb / 1e4
        x.loc[primer_dia, p] = x.loc[primer_dia, p].values - c
    return x


def caida_max(r):
    v = (1 + r).cumprod()
    return float((v / v.cummax() - 1).min())


R = {'nombres': NOMBRE, 'desde': str(bruto.index.min().date()),
     'hasta': str(bruto.index.max().date()), 'dias': int(len(bruto)),
     'rebalanceos': int(len(reb)), 'N': N, 'ventana': VENTANA,
     'intensidad_contraccion_media': round(float(np.mean(intens)), 3)}

tab = {}
for p in PORT:
    r = bruto[p]
    tab[p] = {
        'vol_anual_pct': round(float(r.std() * np.sqrt(252) * 100), 2),
        'ret_anual_pct': round(float(r.mean() * 252 * 100), 2),
        'sharpe': round(float(r.mean() / r.std() * np.sqrt(252)), 2),
        'caida_max_pct': round(caida_max(r) * 100, 1),
        'rotacion_mensual_pct': round(float(rotdf[p].mean() * 100), 1),
        'apalancamiento_bruto': round(float(np.mean(apal[p])), 2),
        'peso_max_pct': round(float(np.mean(pmax[p]) * 100), 1),
    }
    for pb in COSTOS_PB[1:]:
        rn = neto(pb)[p]
        tab[p][f'ret_neto_{pb}pb_pct'] = round(float(rn.mean() * 252 * 100), 2)
        tab[p][f'sharpe_neto_{pb}pb'] = round(float(rn.mean() / rn.std() * np.sqrt(252)), 2)
R['tabla'] = tab

# volatilidad por regimen
CRISIS = [('2020-02-15', '2020-04-30'), ('2022-01-01', '2022-10-31')]
mask = pd.Series(False, index=bruto.index)
for a, b in CRISIS:
    mask |= (bruto.index >= a) & (bruto.index <= b)
R['vol_crisis_pct'] = {p: round(float(bruto.loc[mask, p].std() * np.sqrt(252) * 100), 2) for p in PORT}
R['vol_calma_pct'] = {p: round(float(bruto.loc[~mask, p].std() * np.sqrt(252) * 100), 2) for p in PORT}

# ----------------------------------------------------------- remuestreo por bloques
rng = np.random.default_rng(SEMILLA)


def boot(a, b, B=5000, bloque=21):
    x = bruto[[a, b]].values; T = len(x)
    obs = np.log(x[:, 0].var(ddof=1) / x[:, 1].var(ddof=1))
    nb = int(np.ceil(T / bloque)); out = np.empty(B)
    for i in range(B):
        ini = rng.integers(0, T, nb)
        ix = ((ini[:, None] + np.arange(bloque)[None, :]) % T).ravel()[:T]
        s = x[ix]
        out[i] = np.log(s[:, 0].var(ddof=1) / s[:, 1].var(ddof=1))
    lo, hi = np.quantile(out, [0.025, 0.975])
    p = 2 * min((out <= 0).mean(), (out >= 0).mean())
    return {'dif_vol_pct': round(float((np.exp(obs / 2) - 1) * 100), 2),
            'ic95_pct': [round(float((np.exp(lo / 2) - 1) * 100), 2),
                         round(float((np.exp(hi / 2) - 1) * 100), 2)],
            'p': round(float(min(p, 1.0)), 3)}


R['comparaciones'] = {
    'gb_lw_largos vs har_lw_largos': boot('gb_lw_largos', 'har_lw_largos'),
    'har_lw_largos vs lw_largos': boot('har_lw_largos', 'lw_largos'),
    'gb_lw_largos vs lw_largos': boot('gb_lw_largos', 'lw_largos'),
    'lw_largos vs muestral_largos': boot('lw_largos', 'muestral_largos'),
    'lw_libre vs muestral_libre': boot('lw_libre', 'muestral_libre'),
    'muestral_largos vs muestral_libre': boot('muestral_largos', 'muestral_libre'),
    'lw_largos vs igual': boot('lw_largos', 'igual'),
}

bruto.to_parquet(f'{D}/retornos_portafolios.parquet')
rotdf.to_parquet(f'{D}/rotacion_portafolios.parquet')
with open(os.path.join(BASE, 'resultados_portafolios.json'), 'w') as fh:
    json.dump(R, fh, indent=2, ensure_ascii=False)
print(json.dumps(R, indent=2, ensure_ascii=False))
