"""Modelo final de Cumira: la mezcla que obtuvo 0,51417 en el leaderboard público de Kaggle.

Qué es, en pocas palabras:
  - Dos redes neuronales que convierten el GFS (27 km) en mapas de 3 km de RH, T, U y V:
      * CNN ("hourly_scale_huber"): mira el GFS de t-2, t-1 y t y el relieve.
      * GRU ("run_gru_lead2"): además recorre el GFS del día desde las 00 UTC y mira t+1 y t+2.
  - Cada red se entrena 40 veces, cambiando solo el punto de partida al azar (la "semilla", 0 a 39).
    La predicción de cada red es el promedio de sus 40 versiones.
  - Predicción final = 0,45 x CNN + 0,55 x GRU, menos el error medio que tenía esa mezcla en junio
    (1 al 30 de junio de 2024), calculado por separado para cada hora UTC y cada píxel.

Todo el trabajo pesado lo hace motor.py, una copia sin cambios del código con el que se generó la
submission (SHA-256 09c605ed...ceeaa78c). Este archivo solo fija la receta y ofrece tres funciones:
  - entrenar(...)                -> entrena las 80 redes desde cero y genera submission.csv;
  - csv_desde_pesos(...)         -> genera submission.csv con los pesos ya entrenados;
  - predecir(X, times, ...)      -> la misma predicción para el GFS que use el producto.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import motor

# --- Receta (no cambiar: es la de la submission de 0,51417) ---------------------------------------
CNN = {"nombre": "hourly_scale_huber", "conjunto": "escala"}
GRU = {"nombre": "run_gru_lead2", "conjunto": "corrida_lead"}
SEMILLAS = list(range(40))            # 40 versiones de cada red
EPOCAS_BASE = 25                      # el motor las duplica para estas dos redes: 50 pasadas por el train
PESO_GRU = 0.55                       # 0,45 CNN + 0,55 GRU
DIAS_SESGO = 30                       # error medio del 1 al 30 de junio de 2024
LOTE = 32

MOTOR_SHA256 = "09c605edc362c2307424c7f82aa7580485f28ab5d752c47003472872ceeaa78c"
# Manifiesto (seleccion.json) de la carpeta que generó la submission de Kaggle. Solo se conocen el
# inicio y el final del SHA-256 (así se registró en la documentación del equipo).
MANIFIESTO_KAGGLE = ("e3ec073b", "f32b57")
CARPETA_KAGGLE = "final_mezcla_hourly_scale_huber_run_gru_lead2_sesgo30_9ca8bfed31b7210cf805"

AQUI = Path(__file__).resolve().parent


def _sha256_texto(path):
    """SHA-256 del archivo con saltos de línea LF, para que una copia en Windows dé el mismo valor."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verificar_motor():
    found = _sha256_texto(AQUI / "motor.py")
    motor.require(found == MOTOR_SHA256, f"modelo/motor.py no es el de la submission: {found}")
    return found


def _dispositivo(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Verificación de una carpeta de pesos --------------------------------------------------------
def verificar_carpeta(carpeta):
    """Comprueba que la carpeta tenga exactamente la receta: 80 redes, sus pesos, el sesgo y sus SHA-256.

    Devuelve el manifiesto (seleccion.json) y un resumen. No ejecuta ninguna red."""
    carpeta = Path(carpeta).resolve()
    ruta = carpeta / "seleccion.json"
    motor.require(ruta.is_file(), f"Falta {ruta}")
    manifiesto = json.loads(ruta.read_text(encoding="utf-8"))
    motor.require(manifiesto["aggregation"] == "weighted_mean" and manifiesto["variables"] == motor.VARS,
                  "El manifiesto no es una mezcla ponderada de RH, T, U y V")
    miembros = manifiesto["members"]
    cnn = [m for m in miembros if m["checkpoint"].startswith(CNN["nombre"] + "_final_seed")]
    gru = [m for m in miembros if m["checkpoint"].startswith(GRU["nombre"] + "_final_seed")]
    motor.require(len(cnn) == len(gru) == len(SEMILLAS) and len(miembros) == 2 * len(SEMILLAS),
                  f"Se esperaban 40 + 40 redes: hay {len(cnn)} CNN, {len(gru)} GRU y {len(miembros)} en total")
    motor.require(np.allclose([m["weight"] for m in cnn], (1 - PESO_GRU) / len(SEMILLAS))
                  and np.allclose([m["weight"] for m in gru], PESO_GRU / len(SEMILLAS)),
                  "Los pesos de la mezcla no son 0,45 / 0,55")
    for miembro in miembros:
        archivo = carpeta / miembro["checkpoint"]
        motor.require(archivo.is_file(), f"Falta el archivo de pesos {archivo}")
        motor.require(motor.sha256(archivo) == miembro["sha256"], f"El archivo de pesos no coincide: {archivo}")
    sesgo = manifiesto.get("post_offset") or {}
    motor.require(sesgo.get("granularity") == "pixel_hour"
                  and sesgo.get("period_utc") == ["2024060100", motor.FINAL_CUTOFF],
                  "Falta el sesgo de junio por hora UTC y píxel")
    motor.require(motor.sha256(carpeta / sesgo["file"]) == sesgo["sha256"], "El archivo del sesgo no coincide")
    sha_manifiesto = motor.sha256(ruta)
    resumen = {"carpeta": str(carpeta), "redes": len(miembros), "manifiesto_sha256": sha_manifiesto,
               "es_el_de_kaggle": sha_manifiesto.startswith(MANIFIESTO_KAGGLE[0])
                                 and sha_manifiesto.endswith(MANIFIESTO_KAGGLE[1])}
    return manifiesto, resumen


# --- 1. Entrenar desde cero ----------------------------------------------------------------------
def entrenar(carpeta_datos, carpeta_salidas, *, semillas=SEMILLAS, device=None, csv_de_cada_red=False):
    """Entrena las 40 CNN y las 40 GRU con todo el train (18 de febrero a 30 de junio de 2024), calcula el
    sesgo de junio de la mezcla y escribe submission.csv. Necesita GPU: unas 7 a 8 horas en una T4.

    Se puede interrumpir: al volver a correr, las redes ya terminadas se reutilizan (cada una se guarda al
    terminar). Devuelve la carpeta de la mezcla, que contiene submission.csv, seleccion.json, el sesgo y
    copia de los 80 archivos de pesos; esa carpeta es la que carga el producto."""
    sha = verificar_motor()
    motor.require(device is not None or torch.cuda.is_available(),
                  "Entrenar requiere una GPU CUDA (Colab o Kaggle con GPU)")
    device = _dispositivo(device)
    carpetas = {}
    for linea in (CNN, GRU):
        resultado = motor.run_final_fit(carpeta_datos, carpeta_salidas, sha, candidate_name=linea["nombre"],
                                        candidate_set=linea["conjunto"], seeds=list(semillas), epochs=EPOCAS_BASE,
                                        batch_size=LOTE, generate_csv=csv_de_cada_red, device=str(device))
        carpetas[linea["nombre"]] = resultado["suite_dir"]
    mezcla = motor.final_line_blend(carpeta_datos, carpeta_salidas, sha, carpetas[CNN["nombre"]],
                                    carpetas[GRU["nombre"]], partner_weight=PESO_GRU, recent_days=DIAS_SESGO,
                                    device=str(device))
    return Path(mezcla["suite_dir"])


# --- 2. submission.csv con pesos ya entrenados ---------------------------------------------------
def csv_desde_pesos(carpeta_datos, carpeta_modelo, destino, *, device=None, csv_original=None):
    """Genera submission.csv con los 80 archivos de pesos de carpeta_modelo, sin entrenar.

    Si se da csv_original (por ejemplo, el submission.csv que se envió a Kaggle), compara los dos y
    devuelve la mayor diferencia por variable; debe ser del orden del redondeo (0,001)."""
    manifiesto, resumen = verificar_carpeta(carpeta_modelo)
    datos = motor.load_official_data(carpeta_datos)
    prediccion = motor.inference_from_manifest(carpeta_modelo, datos["X_test"], datos["times_test"], manifiesto,
                                               _dispositivo(device))
    estado = motor.write_submission(prediccion, datos["times_test"], datos["sample"], destino)
    resumen.update(estado)
    resumen["csv_sha256"] = motor.sha256(destino)
    if csv_original is not None:
        nuevo = pd.read_csv(destino)
        original = pd.read_csv(csv_original)
        motor.require(nuevo["id"].equals(original["id"]), "Los dos CSV no tienen los mismos IDs")
        resumen["diferencia_maxima_con_original"] = {
            v: float(np.abs(nuevo[v].to_numpy() - original[v].to_numpy()).max()) for v in motor.VARS}
    return resumen


# --- 3. Para el producto -------------------------------------------------------------------------
_cache = {}


def predecir(X, times, carpeta_modelo, *, device=None):
    """Mapas de 3 km para el GFS que se le pase, con el mismo modelo y la misma corrección que Kaggle.

    X     : (horas, 17, 13, 4) GFS en unidades físicas: RH (%), T (K), U y V (m/s). Fila 0 = norte.
    times : (horas,) texto 'YYYYMMDDHH' en UTC, en orden y sin repetir.
    Devuelve (horas, 70, 35, 4) en las mismas unidades. Fila 0 = sur, como en Kaggle.

    La GRU usa el GFS desde las 00 UTC del mismo día hasta t+2. Si una de esas horas no está en X, se usa
    la hora t en su lugar (igual que en el entrenamiento), y la predicción de esa hora pierde algo de
    calidad. Por eso conviene pedir el GFS desde las 00 UTC del primer día y 2 horas más allá de la última
    hora que se quiera mostrar (en app/gfs_forecast.py: past_hours y forecast_hours)."""
    X = np.asarray(X, dtype=np.float32)
    times = np.asarray(times).astype(str)
    motor.require(X.ndim == 4 and X.shape[1:] == (17, 13, 4) and len(X) == len(times), "X o times con forma inesperada")
    motor.require(np.isfinite(X).all(), "El GFS tiene valores no finitos")
    marcas = pd.to_datetime(times, format="%Y%m%d%H")
    motor.require(marcas.is_unique and marcas.is_monotonic_increasing, "times debe ir en orden y sin repetir")
    carpeta = str(Path(carpeta_modelo).resolve())
    if carpeta not in _cache:
        _cache[carpeta] = verificar_carpeta(carpeta)[0]
    return motor.inference_from_manifest(carpeta, X, times, _cache[carpeta], _dispositivo(device))
