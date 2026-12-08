# Modelo final de Cumira

Es el modelo de nuestra submission final en Kaggle: **0,51417 en el leaderboard público**. El producto usa el mismo modelo, con los mismos archivos de pesos y la misma corrección.

## Qué hace

Recibe el pronóstico GFS en celdas de 27 km (17 × 13) y devuelve mapas en celdas de 3 km (70 × 35) de la Cordillera Blanca con cuatro variables:
- humedad relativa (RH, %);
- temperatura (T, K);
- viento hacia el este (U, m/s);
- viento hacia el norte (V, m/s).

Está entrenado para imitar al modelo WRF, que hace ese mismo trabajo con física y mucho más cómputo.

## Cómo está armado

Son dos redes neuronales, y la predicción final es una mezcla de las dos:

| Red | Qué mira para predecir la hora t | Peso |
| --- | --- | --- |
| **CNN** | El GFS de t−2, t−1 y t, y el relieve (altura, pendientes, latitud y longitud) | 0,45 |
| **GRU** | Lo mismo que la CNN, más el GFS del día desde las 00 UTC hasta t, y el de t+1 y t+2 | 0,55 |

- **Las dos predicen la corrección sobre el GFS, no el valor completo.** Primero se lleva el GFS a la grilla de 3 km y se le suma la diferencia media WRF − GFS de esa hora. La red solo aprende lo que falta.
- **La GRU recorre el día desde las 00 UTC** porque el WRF de los datos se reinicia cada día a esa hora. Su error crece a lo largo del día, y la GRU tiene en cuenta cuánto tiempo ha pasado desde el reinicio.
- **Cada red se entrena 40 veces.** Solo cambia el número que fija su punto de partida al azar (0 a 39), y se promedian las 40 predicciones. El promedio se equivoca menos que cualquiera de ellas por separado.
- **Al final se resta el error medio de junio.** La mezcla se aplica a las horas del 1 al 30 de junio de 2024, que forman parte del train. Su error medio, calculado por separado para cada hora UTC y cada píxel, se resta de todas las predicciones. Corrige errores sistemáticos de la temporada, como una zona que sale siempre algo más fría a cierta hora.

**Entrenamiento:**
- todo el train oficial, del 18 de febrero al 30 de junio de 2024 (2.935 horas);
- 50 pasadas completas por el train, quedándose con el resultado de la última;
- solo se usó la data oficial de Kaggle.

## Resultados

| | |
| --- | --- |
| Score en el leaderboard público | **0,51417** |
| Validación propia: cuatro periodos de dos semanas entre el 1 de mayo y el 30 de junio de 2024 | Score estimado con las constantes de Kaggle: 0,488 · 0,521 · 0,495 · 0,495 |
| Error relativo por variable (RMSE / constante de Kaggle; menos es mejor) | RH 0,35 · T 0,41 · U 0,59 · V 0,69 |

- **El viento es lo más difícil:** explica cerca de dos tercios del error. Lo peor es V a las 21 UTC (16 h en Lima). A las 00 UTC el error es casi nulo, porque el WRF arranca del GFS.
- **Los valles, en la zona más baja, fallan más** que las laderas y las cumbres.
- **Probamos otras opciones y ninguna superó a esta mezcla de forma fiable:** más peso a la GRU, pesos por variable u hora, una tercera red, una GRU dedicada solo al viento y buscar días parecidos en el train.

Este repositorio no incluye el detalle de esas pruebas. Está en el repositorio de documentación del equipo.

## Reproducirlo

Notebook: [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb). Corre en Colab o Kaggle con GPU.

1. Poner los 4 archivos oficiales en `data/` (ver [`data/README.md`](data/README.md)). En Kaggle se detectan solos.
2. Elegir `MODO` en la primera celda:
   - **`"entrenar"`**, el modo por defecto: entrena las 80 redes desde cero. Tarda 7 a 8 horas en una T4. Cada red se guarda al terminar, así que si la sesión se corta basta con volver a ejecutar todo. Por la forma en que la GPU hace las cuentas, el CSV no sale idéntico al de Kaggle hasta el último decimal; el score cambia en milésimas.
   - **`"pesos"`**: descarga los pesos con los que se generó la submission (ver [`models/README.md`](models/README.md)) y escribe el CSV en unos minutos.
3. Ejecutar todo. El archivo queda en `train/submission.csv`.

Para regenerar el notebook después de cambiar el código: `python train/generar_notebook.py`.

## Usarlo en el producto

```python
from modelo import modelo_final as mf
from app.gfs_forecast import get_gfs_forecast

# El GFS desde las 00 UTC de hoy y 2 horas más allá de la última hora que se quiera mostrar
X, times = get_gfs_forecast(forecast_hours=50, past_hours=24, cache_path="gfs_cache.npz")
Y = mf.predecir(X, times, "models/modelo_final")   # (horas, 70, 35, 4): RH, T, U, V; fila 0 = sur
```

- **Si falta una hora del día o de t+1 y t+2,** se usa la hora t en su lugar, igual que en el entrenamiento. Esa hora sale algo peor, por eso conviene pedir esas horas de más.
- **Las primeras horas de la serie** (antes de tener t−2) y **las dos últimas** (sin t+1 y t+2) son las menos fiables.
- **`predecir` comprueba la huella SHA-256 de cada archivo de pesos** antes de usarlos. Así es seguro que el producto usa exactamente los de Kaggle.
- **Sin GPU funciona igual, pero más lento:** corre 80 redes por cada hora.

## Código

| Archivo | Qué es |
| --- | --- |
| [`modelo/modelo_final.py`](modelo/modelo_final.py) | La receta y las tres funciones: `entrenar`, `csv_desde_pesos` y `predecir` |
| [`modelo/pesos.py`](modelo/pesos.py) | Empaquetar los pesos en un zip y descargarlo |
| [`modelo/motor.py`](modelo/motor.py) | El código con el que se entrenó y se generó la submission, sin cambios (SHA-256 `09c605ed…ceeaa78c`). Incluye también variantes que probamos y no usamos; la receta solo usa las dos redes de arriba |
| [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb) | El notebook de la entrega |

## Trazabilidad

- **Carpeta original de la submission:** `final_mezcla_hourly_scale_huber_run_gru_lead2_sesgo30_9ca8bfed31b7210cf805`. Su `seleccion.json` lista los 80 archivos de pesos, con su peso en la mezcla (0,01125 cada CNN y 0,01375 cada GRU) y su huella SHA-256. Su SHA-256 empieza en `e3ec073b` y termina en `f32b57`; `verificar_carpeta` avisa si los pesos descargados son otros.
- **Archivo de la corrección de junio:** `sesgo_pixel_hora.npy`, con forma (24 horas UTC, 70, 35, 4 variables).
- **Entorno del entrenamiento original:** Colab con GPU Tesla T4, Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), NumPy 2.4.6 y pandas 2.2.3.
