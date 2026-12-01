# -*- coding: utf-8 -*-
"""
OE1 - Calidad de datos, limpieza, medidas de volatilidad y analisis exploratorio.
Entrada : datos/panel_crudo.parquet
Salidas : datos/panel_limpio.parquet, figuras/*.png, resultados_eda.json
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, 'datos')
F = os.path.join(BASE, 'figuras')
os.makedirs(F, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 140, 'savefig.dpi': 140, 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
AZUL, NARANJA, GRIS, ROJO = '#2F5C8F', '#D97A34', '#8A8A8A', '#B4474E'

panel = pd.read_parquet(f'{D}/panel_crudo.parquet').sort_values(['ticker', 'date'])
R = {}

# =========================================================== 1. CALIDAD
R['tickers_solicitados'] = 127
R['tickers_descargados'] = int(panel['ticker'].nunique())
R['filas_crudas'] = int(len(panel))
R['variables_crudas'] = int(panel.shape[1])
R['fecha_min'] = str(panel['date'].min().date())
R['fecha_max'] = str(panel['date'].max().date())
R['duplicados'] = int(panel.duplicated(['ticker', 'date']).sum())
R['faltantes_por_col'] = {c: int(panel[c].isna().sum()) for c in
                          ['open', 'high', 'low', 'close', 'adj_close', 'volume']}

cal = panel['date'].drop_duplicates().sort_values()
cob = panel.groupby('ticker').agg(inicio=('date', 'min'), n=('date', 'size')).reset_index()
cob['cobertura'] = cob['n'] / len(cal)
R['dias_bursatiles'] = int(len(cal))
R['tickers_cobertura_completa'] = int((cob['cobertura'] == 1).sum())

inc = ((panel['high'] < panel['low']) | (panel['high'] < panel['open']) |
       (panel['high'] < panel['close']) | (panel['low'] > panel['open']) |
       (panel['low'] > panel['close']))
R['filas_ohlc_incoherente'] = int(inc.sum())
R['filas_volumen_cero'] = int((panel['volume'] == 0).sum())
R['filas_rango_cero'] = int((panel['high'] == panel['low']).sum())

# ------- validacion del factor de ajuste por eventos corporativos
df = panel.copy()
g = df.groupby('ticker')
df['factor'] = df['adj_close'] / df['close']
df['d_factor'] = g['factor'].transform(lambda s: np.log(s).diff())
df['ret_precio'] = g['close'].transform(lambda s: np.log(s).diff())

ev = df[df['d_factor'].abs() > 0.08].copy()
# un ajuste legitimo va acompanado de una caida del precio de tamano parecido.
ev['error_fuente'] = ev['ret_precio'] > -0.5 * ev['d_factor']
R['eventos_corporativos_grandes'] = int(len(ev))
R['eventos_legitimos'] = int((~ev['error_fuente']).sum())
R['eventos_error_fuente'] = int(ev['error_fuente'].sum())
R['detalle_eventos'] = [
    {'fecha': str(r.date.date()), 'ticker': r.ticker,
     'retorno_precio_pct': round(float((np.exp(r.ret_precio) - 1) * 100), 1),
     'retorno_ajustado_fuente_pct': round(float((np.exp(r.ret_precio + r.d_factor) - 1) * 100), 1),
     'error_fuente': bool(r.error_fuente)}
    for r in ev.itertuples()]

# =========================================================== 2. LIMPIEZA
malos = set(zip(ev.loc[ev['error_fuente'], 'ticker'], ev.loc[ev['error_fuente'], 'date']))
df['ajuste'] = df['d_factor'].fillna(0.0)
es_malo = [(t, d) in malos for t, d in zip(df['ticker'], df['date'])]
df.loc[es_malo, 'ajuste'] = 0.0

cp = g['close'].shift(1)
o, h, l, c = np.log(df['open']), np.log(df['high']), np.log(df['low']), np.log(df['close'])
df['ret'] = df['ret_precio'] + df['ajuste']          # retorno total cierre a cierre
df['r_on'] = (o - np.log(cp)) + df['ajuste']         # salto nocturno
df['r_oc'] = c - o                                   # movimiento durante la jornada
df.loc[df['ret_precio'].isna(), ['ret', 'r_on']] = np.nan

# =========================================================== 3. MEDIDAS DE VOLATILIDAD
df['rv_cc'] = df['ret'] ** 2
df['rv_oc'] = df['r_oc'] ** 2
df['rv_park'] = (h - l) ** 2 / (4 * np.log(2))
df['rv_gk'] = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
df['rv_rs'] = (h - c) * (h - o) + (l - c) * (l - o)
# medida diaria de varianza total: salto nocturno al cuadrado + Garman-Klass
df['rv_d'] = df['r_on'] ** 2 + df['rv_gk']

W = 21
g = df.groupby('ticker')
k = 0.34 / (1.34 + (W + 1) / (W - 1))
df['rv_yz'] = (g['r_on'].transform(lambda x: x.rolling(W).var())
               + k * g['r_oc'].transform(lambda x: x.rolling(W).var())
               + (1 - k) * g['rv_rs'].transform(lambda x: x.rolling(W).mean()))

df = df.dropna(subset=['ret']).copy()
R['filas_limpias'] = int(len(df))

# nivel medio de cada medida
EST = ['rv_cc', 'rv_oc', 'rv_park', 'rv_gk', 'rv_rs', 'rv_d', 'rv_yz']
R['vol_anual_media_pct'] = {e: round(float(np.sqrt(df[e].mean() * 252) * 100), 2) for e in EST}

# cuanto de la varianza ocurre con el mercado cerrado
part = df.groupby('ticker').apply(
    lambda x: (x['r_on'] ** 2).mean() / ((x['r_on'] ** 2).mean() + (x['r_oc'] ** 2).mean()),
    include_groups=False)
R['varianza_nocturna_pct_media'] = round(float(part.mean() * 100), 1)
R['varianza_nocturna_pct_min'] = round(float(part.min() * 100), 1)
R['varianza_nocturna_pct_max'] = round(float(part.max() * 100), 1)

# ruido relativo de las medidas intradia frente al retorno intradia al cuadrado.
# se divide cada medida por su propio nivel local (mediana movil centrada de GK)
nivel = g['rv_gk'].transform(lambda x: x.rolling(63, center=True, min_periods=40).mean())
ruido = {}
for e in ['rv_oc', 'rv_park', 'rv_gk', 'rv_rs']:
    esc = df[e].mean() / df['rv_gk'].mean()
    x = (df[e] / (esc * nivel)).replace([np.inf, -np.inf], np.nan).dropna()
    x = x[x < x.quantile(0.999)]
    ruido[e] = float(x.var())
R['eficiencia_intradia'] = {e: round(ruido['rv_oc'] / ruido[e], 2)
                            for e in ['rv_oc', 'rv_park', 'rv_gk', 'rv_rs']}

# =========================================================== 4. RETORNOS
r = df['ret']
s = r.std()
R['ret_media_anual_pct'] = round(float(r.mean() * 252 * 100), 2)
R['ret_vol_anual_pct'] = round(float(s * np.sqrt(252) * 100), 2)
R['ret_asimetria'] = round(float(r.skew()), 2)
R['ret_curtosis_exceso'] = round(float(r.kurtosis()), 1)
R['ret_mas_de_5_desv'] = int((r.abs() > 5 * s).sum())
R['ret_mas_de_5_desv_esperados_normal'] = round(float(len(r) * 5.733e-7), 2)
ext = df[r.abs() > 5 * s]
por_anio = ext.groupby(ext['date'].dt.year).size()
R['extremos_2008_2009_2020_pct'] = round(
    float(por_anio.reindex([2008, 2009, 2020]).sum() / por_anio.sum() * 100), 1)
R['ret_min_pct'] = round(float((np.exp(r.min()) - 1) * 100), 1)
R['ret_max_pct'] = round(float((np.exp(r.max()) - 1) * 100), 1)

# =========================================================== 5. PATRONES
mk = df.groupby('date')[EST].mean()
vm = mk['rv_d']                         # medida diaria, sin ventanas traslapadas
rm = df.groupby('date')['ret'].mean()
R['autocorr_vol'] = {str(i): round(float(vm.autocorr(i)), 3) for i in [1, 5, 21, 63, 126]}
R['autocorr_ret'] = {str(i): round(float(rm.autocorr(i)), 3) for i in [1, 5, 21]}

# efecto apalancamiento: retorno de hoy vs volatilidad de manana
lv = np.log(df['rv_d'].where(df['rv_d'] > 0))
df['lv_next'] = lv.groupby(df['ticker']).shift(-1)
neg = df[df['ret'] < -0.02]['lv_next'].mean()
pos = df[df['ret'] > 0.02]['lv_next'].mean()
R['vol_tras_caida_vs_subida_pct'] = round(float((np.exp((neg - pos) / 2) - 1) * 100), 1)

piv = df.pivot_table(index='date', columns='ticker', values='ret')
CRISIS = [('2008-09-01', '2009-03-31', 'Crisis 2008'),
          ('2020-02-15', '2020-04-30', 'COVID 2020'),
          ('2022-01-01', '2022-10-31', 'Inflación 2022')]

def tri(sub):
    cm = sub.corr().values
    return cm[np.triu_indices_from(cm, 1)]

mask = pd.Series(False, index=piv.index)
for a, b, _ in CRISIS:
    mask |= (piv.index >= a) & (piv.index <= b)
R['corr_media_calma'] = round(float(tri(piv[~mask]).mean()), 3)
R['corr_media_crisis'] = round(float(tri(piv[mask]).mean()), 3)
R['corr_por_crisis'] = {n: round(float(tri(piv[(piv.index >= a) & (piv.index <= b)]).mean()), 3)
                        for a, b, n in CRISIS}

# =========================================================== 6. RUIDO EN LA MATRIZ
VEN = 504
sub = piv.iloc[-VEN:]
N, T = sub.shape[1], sub.shape[0]
R['N_activos'] = int(N); R['T_observaciones'] = int(T)
R['parametros_matriz'] = int(N * (N + 1) / 2)
R['razon_N_T'] = round(N / T, 3)

evals = np.sort(np.linalg.eigvalsh(np.corrcoef(sub.values.T)))[::-1]
q = N / T
s2 = 1 - evals[0] / N                   # varianza que queda sin el factor de mercado
lmax = s2 * (1 + np.sqrt(q)) ** 2
R['ev_limite_ruido'] = round(float(lmax), 3)
R['ev_sobre_el_ruido'] = int((evals > lmax).sum())
R['ev_dentro_del_ruido_pct'] = round(float((evals <= lmax).mean() * 100), 1)
R['ev_mayor'] = round(float(evals[0]), 1)
R['ev_mayor_var_explicada_pct'] = round(float(evals[0] / N * 100), 1)
R['numero_condicion'] = round(float(evals[0] / evals[-1]), 0)

# guardar panel limpio
cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume',
        'ret', 'r_on', 'r_oc', 'rv_cc', 'rv_park', 'rv_gk', 'rv_rs', 'rv_d', 'rv_yz']
df[cols].to_parquet(f'{D}/panel_limpio.parquet', index=False)
R['variables_panel_limpio'] = len(cols)

# =========================================================== FIGURAS
# F1 volatilidad del mercado
fig, ax = plt.subplots(figsize=(7.4, 3.0))
v = np.sqrt(mk['rv_yz'] * 252) * 100
ax.plot(v.index, v.values, color=AZUL, lw=.8)
for (a, b, n), ha, dx in zip(CRISIS, ['left', 'right', 'left'], [1, -1, 1]):
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=NARANJA, alpha=.2)
    x0 = pd.Timestamp(b) if ha == 'left' else pd.Timestamp(a)
    ax.text(x0 + pd.Timedelta(days=45 * dx), v.max() * .93, n, fontsize=7.5,
            color='#A65A1F', ha=ha)
ax.set_ylabel('Volatilidad anualizada (%)')
fig.tight_layout(); fig.savefig(f'{F}/f1_volatilidad.png'); plt.close(fig)

# F2 colas pesadas
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.hist((r / s).values, bins=500, density=True, color=AZUL, alpha=.8,
        label='Retornos observados')
x = np.linspace(-9, 9, 500)
ax.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=ROJO, lw=1.4,
        label='Distribución normal')
ax.set_xlim(-9, 9); ax.set_yscale('log'); ax.set_ylim(1e-6, 1)
ax.set_xlabel('Retorno diario medido en desviaciones estándar')
ax.set_ylabel('Densidad (escala logarítmica)')
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{F}/f2_colas.png'); plt.close(fig)

# F3 memoria
fig, ax = plt.subplots(figsize=(6.0, 3.0))
lags = list(range(1, 127))
ax.plot(lags, [vm.autocorr(i) for i in lags], color=AZUL, lw=1.4, label='Volatilidad')
ax.plot(lags, [rm.autocorr(i) for i in lags], color=GRIS, lw=1, label='Retorno')
ax.axhline(0, color='black', lw=.6)
ax.set_xlabel('Días de distancia'); ax.set_ylabel('Autocorrelación')
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{F}/f3_memoria.png'); plt.close(fig)

# F4 correlacion calma vs crisis
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.hist(tri(piv[~mask]), bins=70, alpha=.75, density=True, color=AZUL,
        label=f'Periodos de calma (media {R["corr_media_calma"]:.2f})')
ax.hist(tri(piv[mask]), bins=70, alpha=.75, density=True, color=ROJO,
        label=f'Periodos de crisis (media {R["corr_media_crisis"]:.2f})')
ax.set_xlabel('Correlación entre pares de acciones'); ax.set_ylabel('Densidad')
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{F}/f4_correlacion.png'); plt.close(fig)

# F5 ruido en la matriz
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.hist(evals, bins=np.logspace(np.log10(evals.min() * .9), np.log10(evals.max() * 1.1), 60),
        color=AZUL, edgecolor='white', linewidth=.4)
ax.axvline(lmax, color=ROJO, ls='--', lw=1.2)
ax.set_xscale('log')
ax.text(lmax * 1.1, ax.get_ylim()[1] * .95,
        f'Límite del ruido\nSolo {R["ev_sobre_el_ruido"]} de {N} valores\nlo superan',
        fontsize=8, color=ROJO, va='top')
ax.set_xlabel('Valor propio de la matriz de correlación (escala logarítmica)')
ax.set_ylabel('Frecuencia')
fig.tight_layout(); fig.savefig(f'{F}/f5_ruido.png'); plt.close(fig)

with open(os.path.join(BASE, 'resultados_eda.json'), 'w') as fh:
    json.dump(R, fh, indent=2, ensure_ascii=False, default=str)
print(json.dumps(R, indent=2, ensure_ascii=False, default=str))
