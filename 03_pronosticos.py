# -*- coding: utf-8 -*-
"""
OE2 y OE3 (preliminar) - Pronostico de varianza con validacion que avanza en el tiempo.

Horizontes : 1 dia y 21 dias (promedio de la varianza diaria futura)
Esquema    : ventana expansiva, reentrenamiento anual, evaluacion 2010-2025.
             Una observacion solo entra al entrenamiento si su objetivo ya
             se conocia antes de la fecha de corte (sin filtracion).
Perdidas   : MSE y QLIKE (Patton, 2011)
"""
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, 'datos')
SEMILLA = 2026
EPS = 1e-8
t0 = time.time()

df = pd.read_parquet(f'{D}/panel_limpio.parquet').sort_values(['ticker', 'date']).reset_index(drop=True)
df['rv'] = df['rv_d'].clip(lower=EPS)
g = df.groupby('ticker')

# ----------------------------------------------------------- variables (todas conocidas en t)
df['d'] = df['rv']
df['w'] = g['rv'].transform(lambda x: x.rolling(5).mean())
df['m'] = g['rv'].transform(lambda x: x.rolling(22).mean())
df['ld'], df['lw'], df['lm'] = np.log(df['d']), np.log(df['w']), np.log(df['m'])
df['l_on5'] = np.log(g['r_on'].transform(lambda x: (x ** 2).rolling(5).mean()).clip(lower=EPS))
df['l_gk5'] = np.log(g['rv_gk'].transform(lambda x: x.rolling(5).mean()).clip(lower=EPS))
df['ret1'] = df['ret']
df['neg1'] = df['ret'].clip(upper=0)
df['ret5'] = g['ret'].transform(lambda x: x.rolling(5).sum())
df['ret22'] = g['ret'].transform(lambda x: x.rolling(22).sum())
mk = df.groupby('date')['rv'].mean()
df['l_mk_d'] = np.log(df['date'].map(mk))
df['l_mk_w'] = np.log(df['date'].map(mk.rolling(5).mean()))
df['l_mk_m'] = np.log(df['date'].map(mk.rolling(22).mean()))
vol22 = g['volume'].transform(lambda x: x.rolling(22).mean()).clip(lower=1)
df['l_volrel'] = np.log(df['volume'].clip(lower=1) / vol22)

X3 = ['ld', 'lw', 'lm']
X13 = X3 + ['l_on5', 'l_gk5', 'ret1', 'neg1', 'ret5', 'ret22',
            'l_mk_d', 'l_mk_w', 'l_mk_m', 'l_volrel']

# ----------------------------------------------------------- objetivos
df['y1'] = g['rv'].shift(-1)
df['y21'] = g['rv'].transform(lambda x: x.shift(-1).rolling(21).mean().shift(-20))
df['fy1'] = g['date'].shift(-1)       # fecha en que se conoce el objetivo
df['fy21'] = g['date'].shift(-21)

# referentes sin estimacion
df['f_media'] = df['m']
df['f_ewma'] = g['rv'].transform(lambda x: x.ewm(alpha=0.06, adjust=False).mean())

MODELOS = ['media', 'ewma', 'har', 'harlog', 'linamp', 'gb3', 'gb13']
NOMBRE = {'media': 'Promedio móvil 22 días', 'ewma': 'EWMA (0,94)',
          'har': 'HAR', 'harlog': 'HAR en logaritmos',
          'linamp': 'Lineal ampliado (13 variables)',
          'gb3': 'Gradient boosting (3 variables HAR)',
          'gb13': 'Gradient boosting (13 variables)'}


def mco(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b


def pred_mco(b, X):
    return b[0] + X @ b[1:]


def nuevo_gb():
    return HistGradientBoostingRegressor(
        loss='gamma', learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
        min_samples_leaf=200, l2_regularization=1.0, early_stopping=False,
        random_state=SEMILLA)


for h in (1, 21):
    y, fy = f'y{h}', f'fy{h}'
    for mname in ('har', 'harlog', 'linamp', 'gb3', 'gb13'):
        df[f'f_{mname}_{h}'] = np.nan
    base = df.dropna(subset=X13 + [y, fy])
    for anio in range(2010, 2026):
        corte = pd.Timestamp(f'{anio}-01-01')
        tr = base[base[fy] < corte]
        te = base[(base['date'] >= corte) & (base['date'] < pd.Timestamp(f'{anio + 1}-01-01'))]
        if te.empty:
            continue
        ytr, lytr = tr[y].values, np.log(tr[y].values)
        lo, hi = np.quantile(ytr, 0.001), ytr.max()

        b = mco(tr[['d', 'w', 'm']].values, ytr)
        p = pred_mco(b, te[['d', 'w', 'm']].values)
        df.loc[te.index, f'f_har_{h}'] = np.clip(p, lo, hi)

        for mname, cols in (('harlog', X3), ('linamp', X13)):
            b = mco(tr[cols].values, lytr)
            smear = np.exp(lytr - pred_mco(b, tr[cols].values)).mean()
            p = np.exp(pred_mco(b, te[cols].values)) * smear
            df.loc[te.index, f'f_{mname}_{h}'] = np.clip(p, lo, hi)

        for mname, cols in (('gb3', X3), ('gb13', X13)):
            gb = nuevo_gb().fit(tr[cols].values, ytr)
            df.loc[te.index, f'f_{mname}_{h}'] = np.clip(gb.predict(te[cols].values), lo, hi)
        print(f'h={h} año {anio}: entrenamiento {len(tr):,} | prueba {len(te):,} '
              f'| {time.time() - t0:.0f}s', flush=True)
    df[f'f_media_{h}'] = df['f_media']
    df[f'f_ewma_{h}'] = df['f_ewma']

cols = ['date', 'ticker', 'ret', 'rv', 'y1', 'y21'] + \
       [f'f_{m}_{h}' for h in (1, 21) for m in MODELOS]
df[cols].to_parquet(f'{D}/pronosticos.parquet', index=False)

# =========================================================== EVALUACION
from arch.bootstrap import MCS

def qlike(y, f):
    r = y / f
    return r - np.log(r) - 1

R = {'nombres': NOMBRE}
CRISIS = [('2020-02-15', '2020-04-30'), ('2022-01-01', '2022-10-31')]

for h in (1, 21):
    y = f'y{h}'
    fc = [f'f_{m}_{h}' for m in MODELOS]
    ev = df.dropna(subset=[y] + fc)
    ev = ev[ev['date'] >= '2010-01-01']
    if h == 21:   # solo fines de mes, para que los objetivos no se traslapen
        ult = ev.groupby([ev['date'].dt.year, ev['date'].dt.month])['date'].transform('max')
        ev = ev[ev['date'] == ult]
    R[f'h{h}_n_obs'] = int(len(ev)); R[f'h{h}_n_fechas'] = int(ev['date'].nunique())
    R[f'h{h}_desde'] = str(ev['date'].min().date()); R[f'h{h}_hasta'] = str(ev['date'].max().date())

    L = {}
    for m in MODELOS:
        f = ev[f'f_{m}_{h}'].values
        L[('mse', m)] = pd.Series((ev[y].values - f) ** 2, index=ev.index)
        L[('qlike', m)] = pd.Series(qlike(ev[y].values, f), index=ev.index)

    tabla = {}
    for m in MODELOS:
        tabla[m] = {
            'qlike': round(float(L[('qlike', m)].mean()), 4),
            'mse_rel_har': round(float(L[('mse', m)].mean() / L[('mse', 'har')].mean()), 3),
            'qlike_rel_har': round(float(L[('qlike', m)].mean() / L[('qlike', 'har')].mean()), 3),
        }
    # conjunto de modelos indistinguibles del mejor
    for perdida in ('qlike', 'mse'):
        S = pd.DataFrame({m: L[(perdida, m)].groupby(ev['date']).mean() for m in MODELOS})
        mcs = MCS(S, size=0.10, reps=2000, block_size=(10 if h == 1 else 3),
                  method='R', seed=SEMILLA)
        mcs.compute()
        dentro = list(mcs.included)
        pv = mcs.pvalues['Pvalue'].to_dict()
        for m in MODELOS:
            tabla[m][f'mcs_{perdida}'] = bool(m in dentro)
            tabla[m][f'mcs_{perdida}_p'] = round(float(pv[m]), 3)
    R[f'h{h}_tabla'] = tabla

    if h == 1:
        # sesgo por regimen: pronostico medio sobre realizado medio
        mask = pd.Series(False, index=ev.index)
        for a, b in CRISIS:
            mask |= (ev['date'] >= a) & (ev['date'] <= b)
        # dias mas turbulentos: 5% superior de la varianza de mercado realizada
        mkt = ev.groupby('date')[y].mean()
        alto = ev['date'].map(mkt >= mkt.quantile(0.95))
        R['h1_dias_turbulentos'] = int((mkt >= mkt.quantile(0.95)).sum())
        ses = {}
        for m in MODELOS:
            f = ev[f'f_{m}_{h}']
            ses[m] = {
                'calma': round(float(f[~mask].mean() / ev.loc[~mask, y].mean()), 3),
                'crisis': round(float(f[mask].mean() / ev.loc[mask, y].mean()), 3),
                'dias_turbulentos': round(float(f[alto].mean() / ev.loc[alto, y].mean()), 3),
                'qlike_calma': round(float(L[('qlike', m)][~mask].mean()), 4),
                'qlike_crisis': round(float(L[('qlike', m)][mask].mean()), 4),
            }
        R['h1_sesgo'] = ses

        # Diebold-Mariano con varianza de Newey-West: gb13 frente a harlog
        def dm(a, b, lags=16):
            d = (L[('qlike', a)] - L[('qlike', b)]).groupby(ev['date']).mean().values
            T = len(d); dc = d - d.mean()
            v = (dc ** 2).mean()
            for k in range(1, lags + 1):
                v += 2 * (1 - k / (lags + 1)) * (dc[k:] * dc[:-k]).mean()
            return float(d.mean() / np.sqrt(v / T))
        R['h1_dm_gb13_vs_harlog'] = round(dm('gb13', 'harlog'), 2)
        R['h1_dm_gb13_vs_linamp'] = round(dm('gb13', 'linamp'), 2)
        R['h1_dm_linamp_vs_harlog'] = round(dm('linamp', 'harlog'), 2)
        R['h1_dm_gb3_vs_harlog'] = round(dm('gb3', 'harlog'), 2)

R['segundos'] = round(time.time() - t0, 0)
with open(os.path.join(BASE, 'resultados_pronosticos.json'), 'w') as fh:
    json.dump(R, fh, indent=2, ensure_ascii=False)
print(json.dumps(R, indent=2, ensure_ascii=False))
