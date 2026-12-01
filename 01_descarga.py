# -*- coding: utf-8 -*-
"""
OE1 - Descarga de datos.
Universo amplio: acciones de gran capitalizacion de EE.UU. con historia desde 2005.
Fuente: Yahoo Finance (publica y gratuita).
"""
import os
import pandas as pd
import numpy as np
import yfinance as yf

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'datos')
os.makedirs(OUT, exist_ok=True)

START = '2005-01-01'
END = '2025-12-31'

TICKERS = [
    # Tecnologia
    'AAPL','MSFT','ORCL','INTC','IBM','CSCO','TXN','QCOM','ADBE','AMD','MU','ADI',
    'KLAC','LRCX','AMAT','NVDA','HPQ','ACN','INTU','CRM',
    # Salud
    'JNJ','PFE','MRK','ABT','AMGN','GILD','LLY','BMY','UNH','CI','MDT','SYK',
    'BSX','BDX','BAX','TMO','DHR','ISRG','REGN','VRTX',
    # Financiero
    'JPM','BAC','WFC','C','GS','MS','AXP','USB','PNC','SCHW','BK','TRV','ALL',
    'PGR','AFL','MET','PRU','CB','AIG','BLK',
    # Consumo
    'PG','KO','PEP','WMT','MCD','NKE','HD','LOW','TGT','COST','SBUX','CL','KMB',
    'GIS','K','HSY','SYY','MO','YUM','EL',
    # Industrial
    'BA','CAT','MMM','GE','HON','UPS','FDX','LMT','NOC','GD','EMR','ETN','ITW',
    'DE','CMI','PH','ROK','CSX','UNP','NSC',
    # Energia y materiales
    'XOM','CVX','COP','SLB','EOG','OXY','VLO','HAL','APD','SHW','ECL','NEM',
    'FCX','NUE','DD',
    # Servicios publicos y telecom
    'DUK','SO','D','NEE','AEP','EXC','XEL','ED','T','VZ','DIS','CMCSA',
]

print(f'Descargando {len(TICKERS)} tickers de {START} a {END}...', flush=True)

raw = yf.download(
    TICKERS, start=START, end=END, progress=False,
    auto_adjust=False, group_by='ticker', threads=True,
)

registros = []
for t in TICKERS:
    try:
        df = raw[t].copy()
    except Exception:
        continue
    df = df.dropna(how='all')
    if df.empty:
        continue
    df = df.reset_index()
    df['ticker'] = t
    registros.append(df)

panel = pd.concat(registros, ignore_index=True)
panel.columns = [str(c).lower().replace(' ', '_') for c in panel.columns]
panel = panel.rename(columns={'adj_close': 'adj_close'})
panel['date'] = pd.to_datetime(panel['date'])
panel = panel.sort_values(['ticker', 'date']).reset_index(drop=True)

panel.to_parquet(f'{OUT}/panel_crudo.parquet', index=False)

print('LISTO')
print('filas:', len(panel))
print('tickers:', panel['ticker'].nunique())
print('rango:', panel['date'].min().date(), 'a', panel['date'].max().date())
print('columnas:', list(panel.columns))
