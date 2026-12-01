# -*- coding: utf-8 -*-
"""Figuras del reporte de avance (compuestas, dos paneles cada una)."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

B = os.path.dirname(os.path.abspath(__file__))
D, F = f'{B}/datos', f'{B}/figuras'
plt.rcParams.update({
    'figure.dpi': 200, 'savefig.dpi': 200, 'font.size': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
})
AZUL, NARANJA, GRIS, ROJO, CLARO = '#1B365D', '#D97A34', '#8A8A8A', '#B4474E', '#7FA3C7'


def es(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


COMA = FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ','))


E = json.load(open(f'{B}/resultados_eda.json'))
P = json.load(open(f'{B}/resultados_pronosticos.json'))
Q = json.load(open(f'{B}/resultados_portafolios.json'))

df = pd.read_parquet(f'{D}/panel_limpio.parquet')
CRISIS = [('2008-09-01', '2009-03-31', 'Crisis 2008'),
          ('2020-02-15', '2020-04-30', 'COVID 2020'),
          ('2022-01-01', '2022-10-31', 'Inflación 2022')]

# ------------------------------------------------------------ Figura 1
mk = df.groupby('date')[['rv_yz', 'rv_d']].mean()
rm = df.groupby('date')['ret'].mean()
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={'width_ratios': [1.45, 1]})
v = np.sqrt(mk['rv_yz'] * 252) * 100
ax[0].plot(v.index, v.values, color=AZUL, lw=.7)
for (a, b, n), ha, dx in zip(CRISIS, ['left', 'right', 'left'], [1, -1, 1]):
    ax[0].axvspan(pd.Timestamp(a), pd.Timestamp(b), color=NARANJA, alpha=.22, lw=0)
    x0 = pd.Timestamp(b) if ha == 'left' else pd.Timestamp(a)
    ax[0].text(x0 + pd.Timedelta(days=50 * dx), v.max() * .93, n, fontsize=7, color='#A65A1F', ha=ha)
ax[0].set_ylabel('Volatilidad anualizada (%)')
ax[0].set_title('a. Volatilidad promedio de las 125 acciones')
lags = list(range(1, 127))
ax[1].plot(lags, [mk['rv_d'].autocorr(i) for i in lags], color=AZUL, lw=1.3, label='Volatilidad')
ax[1].plot(lags, [rm.autocorr(i) for i in lags], color=GRIS, lw=.9, label='Retorno')
ax[1].axhline(0, color='black', lw=.5)
ax[1].set_xlabel('Días de distancia'); ax[1].set_ylabel('Autocorrelación')
ax[1].legend(frameon=False, fontsize=7.5)
ax[1].yaxis.set_major_formatter(COMA)
ax[1].set_title('b. Qué tanto se parece hoy al pasado')
fig.tight_layout(w_pad=2); fig.savefig(f'{F}/fig1_eda.png'); plt.close(fig)

# ------------------------------------------------------------ Figura 2
piv = df.pivot_table(index='date', columns='ticker', values='ret')
mask = pd.Series(False, index=piv.index)
for a, b, _ in CRISIS:
    mask |= (piv.index >= a) & (piv.index <= b)


def tri(sub):
    cm = sub.corr().values
    return cm[np.triu_indices_from(cm, 1)]


fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
ax[0].hist(tri(piv[~mask]), bins=70, alpha=.8, density=True, color=CLARO,
           label=f'Calma (media {es(E["corr_media_calma"])})')
ax[0].hist(tri(piv[mask]), bins=70, alpha=.75, density=True, color=ROJO,
           label=f'Crisis (media {es(E["corr_media_crisis"])})')
ax[0].set_xlabel('Correlación entre pares de acciones'); ax[0].set_ylabel('Densidad')
ax[0].legend(frameon=False, fontsize=7.5, loc='upper left')
ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.25)
ax[0].xaxis.set_major_formatter(COMA)
ax[0].set_title('a. Correlación en calma y en crisis')

sub = piv.iloc[-504:]
ev = np.sort(np.linalg.eigvalsh(np.corrcoef(sub.values.T)))[::-1]
lim = E['ev_limite_ruido']
bins = np.logspace(np.log10(ev.min() * .9), np.log10(ev.max() * 1.1), 55)
ax[1].hist(ev[ev <= lim], bins=bins, color=GRIS, edgecolor='white', linewidth=.3, label='Dentro del ruido')
ax[1].hist(ev[ev > lim], bins=bins, color=AZUL, edgecolor='white', linewidth=.3, label='Información')
ax[1].axvline(lim, color=ROJO, ls='--', lw=1)
ax[1].set_xscale('log')
ax[1].set_xlabel('Valor propio (escala logarítmica)'); ax[1].set_ylabel('Frecuencia')
ax[1].legend(frameon=False, fontsize=7.5, loc='upper right')
ax[1].set_title(f'b. Solo {E["ev_sobre_el_ruido"]} de {E["N_activos"]} componentes superan el ruido')
fig.tight_layout(w_pad=2); fig.savefig(f'{F}/fig2_eda.png'); plt.close(fig)

# ------------------------------------------------------------ Figura 3
M = ['media', 'ewma', 'har', 'harlog', 'linamp', 'gb3', 'gb13']
ET = ['Promedio\nmóvil', 'EWMA', 'HAR', 'HAR\nlog', 'Lineal\n13 var.', 'GB\n3 var.', 'GB\n13 var.']
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={'width_ratios': [1.15, 1]})
x = np.arange(len(M)); w = .38
for k, (h, col, lab) in enumerate([(1, AZUL, 'A 1 día'), (21, NARANJA, 'A 21 días')]):
    t = P[f'h{h}_tabla']
    vals = [t[m]['qlike'] for m in M]
    bars = ax[0].bar(x + (k - .5) * w, vals, w, color=col, label=lab)
    for bb, m in zip(bars, M):
        if t[m]['mcs_qlike']:
            ax[0].text(bb.get_x() + bb.get_width() / 2, bb.get_height() + .006, '★',
                       ha='center', va='bottom', fontsize=8, color=col)
ax[0].set_xticks(x); ax[0].set_xticklabels(ET, fontsize=7)
ax[0].set_ylabel('Pérdida QLIKE (menor es mejor)')
ax[0].legend(frameon=False, fontsize=7.5, loc='upper right')
ax[0].yaxis.set_major_formatter(COMA)
ax[0].set_title('a. Error de pronóstico por modelo')
ax[0].grid(axis='x', visible=False)

PN = {'igual': 'Partes iguales', 'muestral_libre': 'Muestral\ncon cortos',
      'muestral_largos': None, 'lw_libre': 'Contracción\ncon cortos',
      'lw_largos': 'Sin ventas en corto\n(muestral y contracción)',
      'har_lw_largos': 'Volatilidad HAR log', 'gb_lw_largos': 'Volatilidad GB'}
COL = {'igual': GRIS, 'muestral_libre': ROJO, 'lw_libre': ROJO, 'muestral_largos': AZUL,
       'lw_largos': AZUL, 'har_lw_largos': NARANJA, 'gb_lw_largos': NARANJA}
OFF = {'igual': (7, 0, 'left', 'center'), 'muestral_libre': (-7, 0, 'right', 'center'),
       'lw_libre': (7, 0, 'left', 'center'), 'lw_largos': (-7, -2, 'right', 'center'),
       'har_lw_largos': (-2, 8, 'center', 'bottom'), 'gb_lw_largos': (0, -8, 'center', 'top')}
T = Q['tabla']
for p in PN:
    ax[1].scatter(T[p]['rotacion_mensual_pct'], T[p]['vol_anual_pct'], s=34, color=COL[p], zorder=3)
    if PN[p] is None:
        continue
    dx, dy, ha, va = OFF[p]
    ax[1].annotate(PN[p], (T[p]['rotacion_mensual_pct'], T[p]['vol_anual_pct']),
                   xytext=(dx, dy), textcoords='offset points', fontsize=6.8, ha=ha, va=va)
ax[1].set_xscale('log'); ax[1].set_xlim(2.5, 900); ax[1].set_ylim(11.4, 18.2)
ax[1].set_xticks([5, 20, 50, 100, 300]); ax[1].set_xticklabels(['5', '20', '50', '100', '300'])
ax[1].set_xlabel('Rotación mensual (%, escala logarítmica)')
ax[1].set_ylabel('Volatilidad anual del portafolio (%)')
ax[1].set_title('b. Riesgo y rotación de cada portafolio')
fig.tight_layout(w_pad=2); fig.savefig(f'{F}/fig3_modelos.png'); plt.close(fig)
print('figuras listas')
