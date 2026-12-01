# Trabajo de grado - Maestría en Analítica de Datos, Universidad del Norte

Evaluación de modelos econométricos y de aprendizaje automático, entrenados para el
pronóstico y para la decisión, en la construcción de portafolios de inversión.

Estudiante: Natalia Sojo Jiménez. Asesor: Jorge I. Vélez.

## Cómo reproducir

Requiere Python 3.11 o superior.

    pip install yfinance pandas numpy pyarrow matplotlib scikit-learn arch cvxpy
    python 01_descarga.py       # baja los precios diarios (fuente pública)
    python 02_eda.py            # calidad, limpieza, medidas de volatilidad y exploración
    python 03_pronosticos.py    # modelos de pronóstico con validación que avanza en el tiempo
    python 04_portafolios.py    # portafolios de mínima varianza y su evaluación
    python 05_figuras.py        # figuras del reporte

Todas las semillas aleatorias están fijas (2026).

## Archivos de resultados

- resultados_eda.json, resultados_pronosticos.json, resultados_portafolios.json
- registro_configuraciones.csv: cada configuración evaluada, para la corrección por sobreajuste
- diccionario_datos.csv: descripción de las variables del panel limpio

## Nota sobre los datos

Los precios provienen de Yahoo Finance y no se redistribuyen en este repositorio.
La descarga usada en el reporte de avance se hizo el 30 de noviembre de 2026.
