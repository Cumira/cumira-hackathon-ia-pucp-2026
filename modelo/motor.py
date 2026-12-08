"""Bateria experimental de Cumira. Importar define funciones; no inicia entrenamientos."""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

VARS = ["RH", "T", "U", "V"]
OFFICIAL_RMSE = [25.360, 2.0652, 2.6776, 2.0876]
REQUIRED_FILES = ["train.npz", "test.npz", "static.npz", "sample_submission.csv"]
WINDOW_POLICY = "repeat_current_hour_if_missing"
TARGETS = ("climatology", "gfs_bias")
# Escala del residuo de gfs_bias (bateria "escala"): "global" = una desviacion por variable (como
# hasta ahora); "hourly" = una por hora UTC y variable (hourwise_scale de la campana de la PR #14);
# "pixel_hourly" = una por hora UTC, pixel de la grilla WRF y variable (bateria "escala_v2").
SCALES = ("global", "hourly", "pixel_hourly")
# "normalized_rmse" es el official_rmse de la campana de la PR #14 y "official_huber" el weighted_huber
# de la PR #18: las dos miden el error en unidades fisicas dividido por las referencias de Kaggle.
LOSSES = ("mse", "normalized_rmse", "huber", "official_huber")
# Bateria "estacional": el test (julio-agosto) cae fuera del rango del train (febrero-junio).
#   recency_days -> cada hora de entrenamiento pesa exp(-edad / recency_days) en la perdida, con la edad
#                   en dias hasta el corte; los pesos tienen media 1 en entrenamiento;
#   bias_days    -> el sesgo WRF-GFS por hora sale solo de los ultimos bias_days dias antes del corte.
# Los pesos por hora solo se definen para las perdidas que promedian por elemento.
RECENCY_LOSSES = ("mse", "huber")
# Protocolos de validacion temporal. B deja 15 dias sin usar entre entrenamiento y validacion
# para aproximar el salto de estacion del test (julio-agosto) respecto del train (febrero-junio).
PROTOCOLS = {"A_estandar": {"cutoff": "2024061600", "validation_start": "2024061600"},
             "B_brecha": {"cutoff": "2024060100", "validation_start": "2024061600"}}
# Instantaneas de pesos (bateria "epoca"): fracciones del schedule donde se guardan los pesos
# crudos y su promedio movil exponencial (EMA). Con 50 epocas: 20, 25, ..., 50. El EMA empieza
# al terminar el calentamiento de OneCycleLR (pct_start=0.3 por defecto) y su horizonte es ~10 %
# de las epocas (5 de 50). Sirve para elegir con validacion en que epoca detener el final.
SNAPSHOT_FRACTIONS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
EMA_START_FRACTION = 0.3
EMA_HORIZON_FRACTION = 0.1
SNAPSHOT_KINDS = ("raw", "ema")
# Corrida WRF del dia (bateria "corrida"). La auditoria de 00 UTC (PR #13) mostro que el WRF se
# reinicia cada dia a las 00 UTC desde GFS: a esa hora WRF ~ GFS, y su detalle local crece con las
# horas. La hora UTC es entonces la hora de pronostico de esa corrida. Con run="anchor" la entrada
# suma GFS de las 00 UTC del dia, de max(t-6, 00) y de max(t-12, 00) y la media de GFS de 00 a t;
# con run="sequence" una ConvGRU recorre GFS de 00 a t. Esas corridas no usan horas posteriores a t.
# Bateria "reloj": run="clock" y run="reset" no agregan horas de GFS; solo el reloj de la corrida.
# Bateria "corrida_bidir": run="bidir" recibe las 24 horas de GFS del dia de t. Una ConvGRU la recorre
# de 00 a t, como "sequence", y otra de 23 a t; las dos memorias entran al decoder. GFS es la frontera
# del WRF de ese dia, asi que sus horas posteriores a t existen en el test y en el producto.
RUN_KINDS = (None, "anchor", "sequence", "clock", "reset", "bidir")
RUN_EXTRA_STEPS = {None: 0, "anchor": 4, "sequence": 24, "clock": 0, "reset": 0, "bidir": 24}
RUN_MEMORY_CHANNELS = 64   # canales de cada memoria (una con "sequence", dos con "bidir")
RUN_MEMORIES = {"sequence": 1, "bidir": 2}
# Canales de reloj que cada corrida suma al seno/coseno de la hora, en este orden:
#   "ramp"  -> horas desde las 00 UTC, de 0 a 1 (discontinua entre las 23 y las 00 UTC);
#   "reset" -> indicador de 00 UTC, la hora en que el WRF parte de GFS.
RUN_CLOCKS = {None: (), "anchor": ("ramp", "reset"), "sequence": ("ramp", "reset"),
              "clock": ("ramp", "reset"), "reset": ("reset",), "bidir": ("ramp", "reset")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def hours(times):
    return np.array([int(str(value)[-2:]) for value in times], dtype=np.int64)


def load_official_data(folder):
    folder = Path(folder).resolve()
    require(all((folder / name).is_file() for name in REQUIRED_FILES), f"Faltan archivos oficiales en {folder}")
    with np.load(folder / "train.npz", allow_pickle=False) as train, \
         np.load(folder / "test.npz", allow_pickle=False) as test, \
         np.load(folder / "static.npz", allow_pickle=False) as static:
        data = {"X": train["X"], "Y": train["Y"], "times": train["times"].astype(str),
                "X_test": test["X"], "times_test": test["times"].astype(str),
                "static": {key: static[key] for key in static.files}}
    require(data["X"].shape == (2935, 17, 13, 4), "Shape de X_train inesperada")
    require(data["Y"].shape == (2935, 70, 35, 4), "Shape de Y_train inesperada")
    require(data["X_test"].shape == (792, 17, 13, 4), "Shape de X_test inesperada")
    require(data["static"]["vars"].astype(str).tolist() == VARS, "Canales incompatibles")
    require(data["static"]["dem"].shape == (70, 35), "Shape de DEM inesperada")
    for key in ["X", "Y", "X_test"]:
        require(np.isfinite(data[key]).all(), f"Valores no finitos en {key}")
    for key, size, direction in [("gfs_lats", 17, -1), ("gfs_lons", 13, 1),
                                  ("wrf_lats", 70, 1), ("wrf_lons", 35, 1)]:
        coordinate = data["static"][key]
        require(coordinate.shape == (size,) and np.isfinite(coordinate).all(), f"Coordenada invalida: {key}")
        require((np.diff(coordinate) * direction > 0).all(), f"Orientacion incorrecta: {key}")
    require(np.isfinite(data["static"]["dem"]).all(), "DEM no finito")
    for key, expected in [("times", 2935), ("times_test", 792)]:
        timestamps = pd.to_datetime(data[key], format="%Y%m%d%H")
        require(len(timestamps) == expected and timestamps.is_unique and timestamps.is_monotonic_increasing,
                f"Timestamps incompatibles: {key}")
    require(data["times"][-1] < data["times_test"][0], "Train/test se solapan")
    data["sample"] = pd.read_csv(folder / "sample_submission.csv")
    require(data["sample"].columns.tolist() == ["id", *VARS], "Columnas del sample incompatibles")
    require(len(data["sample"]) == 646800 and data["sample"]["id"].is_unique, "IDs del sample incompatibles")
    expected_ids = [f"{t}_{r:02d}_{c:02d}" for t in data["times_test"] if int(t[-2:]) % 3 == 0
                    for r in range(70) for c in range(35)]
    require(data["sample"]["id"].astype(str).tolist() == expected_ids, "IDs/orden no coinciden con test")
    data["hashes"] = {name: sha256(folder / name) for name in REQUIRED_FILES}
    return data


def make_windows(X, times, lookback, lead=0, run=None):
    """Ventana de GFS por hora t, en orden temporal: t-(lookback-1), ..., t, t+1, ..., t+lead.

    lookback cuenta las horas hasta t inclusive; lead, las horas futuras de GFS. La hora t queda
    siempre en la posicion lookback-1. Si una hora de la ventana no existe en el archivo, se
    repite la hora t (WINDOW_POLICY). Con lead=0 la ventana es identica a la del starter.

    run agrega al final horas de la corrida WRF del dia de t, que empieza a las 00 UTC:
      - "anchor": GFS de las 00 UTC, de max(t-6, 00) y de max(t-12, 00), y la media de GFS de 00 a t
        con las horas disponibles (4 pasos);
      - "sequence": 24 pasos, el k-esimo es GFS de la hora k del dia si k <= t; los posteriores a t
        son copias de la hora t (el modelo no los lee);
      - "bidir": 24 pasos, el k-esimo es GFS de la hora k del dia, tambien despues de t;
      - "clock" y "reset": ningun paso; la ventana es la misma que sin run.
    Las horas ausentes se reemplazan por la hora t, como en WINDOW_POLICY. Salvo lead y "bidir", no
    entra GFS posterior a t.
    """
    require(lookback in (3, 6), "Contexto admitido: 3 o 6 horas")
    require(lead in (0, 1, 2), "Horas futuras admitidas: 0, 1 o 2")
    require(run in RUN_KINDS, f"Corrida admitida: {RUN_KINDS}")
    timestamps = pd.to_datetime(times, format="%Y%m%d%H")
    positions = {stamp: i for i, stamp in enumerate(timestamps)}
    offsets = range(-(lookback - 1), lead + 1)
    output = np.empty((len(X), len(offsets) + RUN_EXTRA_STEPS[run], *X.shape[1:]), dtype=np.float32)
    for i, stamp in enumerate(timestamps):
        for j, offset in enumerate(offsets):
            index = positions.get(stamp + pd.Timedelta(hours=offset), i)
            output[i, j] = X[index]
    if not RUN_EXTRA_STEPS[run]:
        return output
    # Horas desde 1970-01-01 00 UTC, sin depender de la resolucion interna de pandas.
    codes = np.asarray((timestamps - pd.Timestamp(0)) // pd.Timedelta(hours=1), dtype=np.int64)
    by_code = {int(code): i for i, code in enumerate(codes)}
    first = len(offsets)
    for i, code in enumerate(codes):
        hour = int(code % 24)          # hora UTC = horas desde el reinicio de la corrida WRF del dia
        start = int(code) - hour       # 00 UTC del mismo dia
        if run == "anchor":
            for j, back in enumerate((hour, min(6, hour), min(12, hour))):
                output[i, first + j] = X[by_code.get(int(code) - back, i)]
            available = [by_code[start + k] for k in range(hour + 1) if start + k in by_code]   # incluye t
            output[i, first + 3] = X[available].mean(axis=0)
        elif run == "bidir":
            for k in range(RUN_EXTRA_STEPS["bidir"]):
                output[i, first + k] = X[by_code.get(start + k, i)]
        else:
            for k in range(RUN_EXTRA_STEPS["sequence"]):
                output[i, first + k] = X[by_code.get(start + k, i) if k <= hour else i]
    return output


def config_windows(config):
    """(lookback, lead, run) de un candidato; clave para reutilizar ventanas entre candidatos."""
    return config["lookback"], config.get("lead", 0), config.get("run")


def gfs_on_wrf(raw_gfs, grid):
    """GFS en unidades fisicas (B,17,13,4), fila 0 al norte -> grilla WRF (B,70,35,4), fila 0 al sur.

    Usa la misma grilla de grid_sample que el modelo; padding "border" por si algun punto WRF
    cae en el borde exacto de la grilla GFS.
    """
    coarse = raw_gfs.permute(0, 3, 1, 2)
    fine = F.grid_sample(coarse, grid.expand(raw_gfs.shape[0], -1, -1, -1), mode="bilinear",
                         padding_mode="border", align_corners=True)
    return fine.permute(0, 2, 3, 1)


def standardized(array):
    deviation = float(array.std())
    require(deviation > 0 and np.isfinite(array).all(), "Caracteristica estatica degenerada")
    return (array - array.mean()) / deviation


def box_mean(array, radius):
    """Promedio en una ventana cuadrada de (2*radius+1) celdas, repitiendo el borde. Solo NumPy."""
    padded = np.pad(array, radius, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * radius + 1, 2 * radius + 1))
    return windows.mean(axis=(-2, -1))


def extended_terrain_features(dem, slope_north, slope_east):
    """Rasgos estaticos extra del DEM oficial (terreno v2). No agregan datasets.

    - pendiente total: cuan empinado es el terreno, sin importar la direccion;
    - orientacion (seno y coseno): hacia donde mira la ladera, independiente de lo empinada;
    - curvatura (laplaciano): valles concavos frente a crestas convexas, donde el viento se encauza;
    - TPI a 15 y 33 km (DEM menos su promedio local): si la celda esta por encima o por debajo
      de su entorno, lo que afecta inversiones termicas, humedad y exposicion al viento.
    """
    slope_magnitude = np.hypot(slope_north, slope_east)
    aspect = np.arctan2(slope_north, slope_east)
    curvature = (np.gradient(np.gradient(dem, 3000.0, axis=0), 3000.0, axis=0)
                 + np.gradient(np.gradient(dem, 3000.0, axis=1), 3000.0, axis=1))
    tpi_small = dem - box_mean(dem, 2)   # ventana de 5x5 celdas, ~15 km
    tpi_large = dem - box_mean(dem, 5)   # ventana de 11x11 celdas, ~33 km
    return [standardized(slope_magnitude), standardized(np.sin(aspect)), standardized(np.cos(aspect)),
            standardized(curvature), standardized(tpi_small), standardized(tpi_large)]


def prepare_context(data, cutoff, validation_start=None, final=False):
    """Entrena con horas < cutoff y valida con horas >= validation_start (por defecto, el mismo corte).

    Un validation_start posterior deja una brecha sin usar, para medir generalizacion temporal.
    Con final=True se admite una validacion vacia (entrenamiento final con todo el train);
    en ese caso no hay referencia de validacion y se devuelve None.
    """
    validation_start = cutoff if validation_start is None else validation_start
    require(validation_start >= cutoff, "La validacion no puede empezar antes del corte")
    training = data["times"] < cutoff
    validation = data["times"] >= validation_start
    require(training.any() and (final or validation.any()), "Corte temporal vacio")
    train_hours = hours(data["times"][training])
    require(set(train_hours.tolist()) == set(range(24)), "Faltan horas para la climatologia")
    Y_train = data["Y"][training]
    climatology = np.stack([Y_train[train_hours == h].mean(0) for h in range(24)])
    mu_x = data["X"][training].mean((0, 1, 2))
    sd_x = data["X"][training].std((0, 1, 2))
    anomaly_scale = (Y_train - climatology[train_hours]).std((0, 1, 2))
    require((sd_x > 0).all() and (anomaly_scale > 0).all(), "Escala nula en entrenamiento")
    static = data["static"]
    lat, lon = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
    gy = (lat - static["gfs_lats"][0]) / (static["gfs_lats"][-1] - static["gfs_lats"][0]) * 2 - 1
    gx = (lon - static["gfs_lons"][0]) / (static["gfs_lons"][-1] - static["gfs_lons"][0]) * 2 - 1
    grid = np.stack([gx, gy], -1)[None]
    dem = static["dem"].astype(np.float32)
    # WRF crece de sur a norte y de oeste a este. Separacion nominal: 3 km.
    slope_north, slope_east = np.gradient(dem, 3000.0, 3000.0)
    terrain = np.stack([standardized(dem), standardized(slope_north), standardized(slope_east),
                        standardized(lat), standardized(lon)], axis=0)[None]
    # Terreno v2: los 5 canales anteriores (mismo orden) + 6 rasgos extra del DEM.
    terrain_extended = np.concatenate(
        [terrain, np.stack(extended_terrain_features(dem, slope_north, slope_east), axis=0)[None]], axis=1)
    # Objetivo alternativo: WRF = GFS(t) interpolado + sesgo medio WRF-GFS por hora + residuo.
    # Todo se calcula solo con entrenamiento.
    grid_tensor = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        gfs_train = np.concatenate([gfs_on_wrf(torch.tensor(chunk, dtype=torch.float32), grid_tensor).numpy()
                                    for chunk in np.array_split(data["X"][training], 16)])
    gfs_bias = Y_train - gfs_train
    del gfs_train
    gfs_bias_climatology = np.stack([gfs_bias[train_hours == h].mean(0) for h in range(24)])
    gfs_residual_scale = (gfs_bias - gfs_bias_climatology[train_hours]).std((0, 1, 2))
    # Escala por hora UTC: desviacion del residuo en cada hora, con piso del 10 % de la global para
    # que una hora casi sin residuo no amplifique la salida (como hourwise_scale en la PR #14).
    gfs_residual_scale_hourly = np.maximum(
        np.stack([(gfs_bias[train_hours == h] - gfs_bias_climatology[h]).std((0, 1, 2)) for h in range(24)]),
        0.1 * gfs_residual_scale[None])
    # Escala por hora UTC y pixel (24, 70, 35, 4), con el mismo piso: donde el residuo es pequeno a una
    # hora (por ejemplo, las 00 UTC en zonas donde el WRF repite al GFS), la red corrige menos.
    gfs_residual_scale_pixel_hourly = np.maximum(
        np.stack([(gfs_bias[train_hours == h] - gfs_bias_climatology[h]).std(0) for h in range(24)]),
        0.1 * gfs_residual_scale)
    del gfs_bias
    require((gfs_residual_scale > 0).all(), "Escala nula del residuo GFS")
    require(np.isfinite(gfs_residual_scale_hourly).all(), "Escala horaria no finita: falta alguna hora en train")
    require(np.isfinite(gfs_residual_scale_pixel_hourly).all(), "Escala por pixel no finita")
    context = {"mu_x": torch.tensor(mu_x, dtype=torch.float32), "sd_x": torch.tensor(sd_x, dtype=torch.float32),
               "climatology": torch.tensor(climatology, dtype=torch.float32),
               "anomaly_scale": torch.tensor(anomaly_scale, dtype=torch.float32),
               "gfs_bias_climatology": torch.tensor(gfs_bias_climatology, dtype=torch.float32),
               "gfs_residual_scale": torch.tensor(gfs_residual_scale, dtype=torch.float32),
               "gfs_residual_scale_hourly": torch.tensor(gfs_residual_scale_hourly, dtype=torch.float32),
               "gfs_residual_scale_pixel_hourly": torch.tensor(gfs_residual_scale_pixel_hourly, dtype=torch.float32),
               "grid": grid_tensor,
               "terrain": torch.tensor(terrain, dtype=torch.float32),
               "terrain_extended": torch.tensor(terrain_extended, dtype=torch.float32)}
    if final:
        return training, validation, context, None
    validation_clim = climatology[hours(data["times"][validation])]
    reference = np.sqrt(((validation_clim - data["Y"][validation]) ** 2).mean(axis=(0, 1, 2)))
    require((reference > 0).all(), "RMSE de climatologia nulo")
    return training, validation, context, reference


# === MODELOS: la CNN coincide con el starter con contexto=3 y terrain=False. ===
class ConvGRUCell(nn.Module):
    """Celda GRU convolucional (3x3) para la memoria de la corrida WRF del dia (run="sequence")."""

    def __init__(self, inputs, hidden):
        super().__init__()
        self.gates = nn.Conv2d(inputs + hidden, 2 * hidden, 3, padding=1)
        self.candidate = nn.Conv2d(inputs + hidden, hidden, 3, padding=1)

    def forward(self, x, state):
        update, reset = torch.sigmoid(self.gates(torch.cat([x, state], 1))).chunk(2, 1)
        proposal = torch.tanh(self.candidate(torch.cat([x, reset * state], 1)))
        return (1 - update) * state + update * proposal


class SpatialModel(nn.Module):
    def __init__(self, config, context):
        super().__init__()
        self.lookback = config["lookback"]
        # lead > 0 agrega horas futuras de GFS (t+1, t+2) a la entrada; la hora t queda en la
        # posicion lookback-1 de la ventana. Con lead=0 el modelo es identico al anterior.
        self.lead = int(config.get("lead", 0))
        # run (bateria "corrida") agrega pasos de la corrida WRF del dia al final de la ventana:
        #   "anchor"   -> 4 pasos que entran al encoder junto con los demas;
        #   "sequence" -> 24 pasos que recorre una ConvGRU (memoria de la corrida), no el encoder;
        #   "bidir"    -> 24 pasos que recorren dos ConvGRU, de 00 a t y de 23 a t (bateria "corrida_bidir");
        #   "clock", "reset" -> ningun paso (bateria "reloj").
        # Ademas suma los canales de reloj de RUN_CLOCKS: horas desde las 00 UTC (rampa 0-1, discontinua
        # a 00 UTC, a diferencia del seno/coseno) y/o indicador de 00 UTC. Sin run el modelo es identico
        # al anterior.
        self.run = config.get("run")
        require(self.run in RUN_KINDS, f"Corrida desconocida: {self.run}")
        self.steps = self.lookback + self.lead + RUN_EXTRA_STEPS[self.run]
        self.encoder_steps = self.steps if self.run not in RUN_MEMORIES else self.lookback + self.lead
        self.run_clock = RUN_CLOCKS[self.run]
        self.clock_channels = 2 + len(self.run_clock)
        # Canales de memoria que entran al decoder: 64 con "sequence" (como antes) y 2 x 64 con "bidir".
        self.memory_channels = RUN_MEMORY_CHANNELS * RUN_MEMORIES.get(self.run, 0)
        # "climatology": anomalia sobre la climatologia horaria (starter).
        # "gfs_bias": residuo sobre GFS(t) interpolado + sesgo horario WRF-GFS.
        self.target = config.get("target", "climatology")
        require(self.target in TARGETS, f"Objetivo desconocido: {self.target}")
        # "hourly" divide el residuo de gfs_bias por su desviacion en cada hora UTC (bateria "escala");
        # "pixel_hourly", por su desviacion en cada hora y pixel (bateria "escala_v2").
        # Con "global" (por defecto) el modelo es identico al anterior.
        self.scale = config.get("scale", "global")
        require(self.scale in SCALES, f"Escala desconocida: {self.scale}")
        self.register_buffer("grid", context["grid"].clone())
        # Relieve que entra al decoder a 3 km:
        #   terrain=False             -> solo elevacion (1 canal, como el starter);
        #   terrain=True              -> elevacion, pendientes norte/este, lat, lon (5 canales);
        #   + terrain_extended=True   -> esos 5 + pendiente total, orientacion, curvatura, TPI (11 canales).
        if config.get("terrain_extended", False):
            require(config["terrain"], "terrain_extended requiere terrain=True")
            features = context["terrain_extended"]
        else:
            features = context["terrain"] if config["terrain"] else context["terrain"][:, :1]
        self.register_buffer("terrain", features.clone())
        # flow=True agrega 3 canales dinamicos: el viento GFS de la hora t proyectado sobre las
        # pendientes (sube/baja la ladera, cruza la ladera) y su rapidez. Con flow=False el modelo
        # es identico al anterior: mismos parametros, buffers y orden de inicializacion.
        self.flow = bool(config.get("flow", False))
        self.extra_channels = 3 if self.flow else 0
        if self.flow:
            self.register_buffer("flow_slopes", context["terrain"][:, 1:3].clone())   # pendiente norte, este
            self.register_buffer("flow_mu", context["mu_x"].clone())
            self.register_buffer("flow_sd", context["sd_x"].clone())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        if self.memory_channels:
            # Entrada por paso: GFS de esa hora (4 variables normalizadas) + horas desde las 00 UTC.
            self.memory = ConvGRUCell(4 + 1, RUN_MEMORY_CHANNELS)
        if self.run == "bidir":
            # Segunda memoria, de 23 a t; se crea despues de la primera para no alterar a "sequence".
            self.memory_back = ConvGRUCell(4 + 1, RUN_MEMORY_CHANNELS)

    def input_channels(self, x, h):
        batch = x.shape[0]
        require(x.shape[1] == self.steps, "Contexto incompatible con el checkpoint")
        x = x[:, :self.encoder_steps].permute(0, 1, 4, 2, 3).reshape(batch, self.encoder_steps * 4, 17, 13)
        angle = 2 * np.pi * h / 24
        clock = [torch.sin(angle), torch.cos(angle)]
        if "ramp" in self.run_clock:
            clock.append(h / 23.0)
        if "reset" in self.run_clock:
            clock.append((h == 0).to(h.dtype))
        clock = torch.stack(clock, 1)[..., None, None].expand(batch, len(clock), 17, 13)
        return torch.cat([x, clock], 1)

    def run_memory(self, x, h):
        """Estado de la corrida WRF del dia: la ConvGRU recorre GFS de las 00 UTC hasta la hora t.

        El paso k de la secuencia es la hora k del dia. Los pasos posteriores a t no actualizan el
        estado, asi que cada muestra termina en el estado de su propia hora. (B, memoria, 17, 13).
        Con "bidir", una segunda ConvGRU recorre de 23 a t (los pasos anteriores a t no la actualizan)
        y su estado se concatena: (B, 2 x memoria, 17, 13).
        """
        sequence = x[:, self.encoder_steps:]
        batch = x.shape[0]
        state = sequence.new_zeros(batch, RUN_MEMORY_CHANNELS, *sequence.shape[2:4])
        for k in range(int(h.max().item()) + 1):
            step = sequence[:, k].permute(0, 3, 1, 2)
            lead = step.new_full((batch, 1, *step.shape[2:]), k / 23.0)
            updated = self.memory(torch.cat([step, lead], 1), state)
            active = (h >= k).to(state.dtype)[:, None, None, None]
            state = active * updated + (1 - active) * state
        if self.run != "bidir":
            return state
        back = sequence.new_zeros(batch, RUN_MEMORY_CHANNELS, *sequence.shape[2:4])
        for k in range(RUN_EXTRA_STEPS["bidir"] - 1, int(h.min().item()) - 1, -1):
            step = sequence[:, k].permute(0, 3, 1, 2)
            lead = step.new_full((batch, 1, *step.shape[2:]), k / 23.0)
            updated = self.memory_back(torch.cat([step, lead], 1), back)
            active = (h <= k).to(back.dtype)[:, None, None, None]
            back = active * updated + (1 - active) * back
        return torch.cat([state, back], 1)

    def flow_features(self, x):
        """Viento GFS(t) a 3 km proyectado sobre las pendientes del DEM: (B,3,70,35).

        x llega normalizado; se recupera el GFS fisico de la hora t, se interpola a la grilla WRF
        (fila 0 al sur) y se divide U, V por su desviacion tipica de entrenamiento, sin centrar,
        para conservar el signo de la direccion.
        """
        raw_current = x[:, self.lookback - 1] * self.flow_sd + self.flow_mu        # (B,17,13,4), hora t
        wind = gfs_on_wrf(raw_current, self.grid)[..., 2:4] / self.flow_sd[2:4]     # (B,70,35,2)
        u, v = wind[..., 0], wind[..., 1]
        slope_north, slope_east = self.flow_slopes[0, 0], self.flow_slopes[0, 1]   # (70,35)
        upslope = u * slope_east + v * slope_north    # > 0: el viento sube la ladera
        cross = u * slope_north - v * slope_east      # componente que cruza la ladera
        speed = torch.sqrt(u ** 2 + v ** 2 + 1e-6)
        return torch.stack([upslope, cross, speed], dim=1)

    def aligned_features(self, x, h):
        batch = x.shape[0]
        coarse = self.enc(self.input_channels(x, h))
        if self.memory_channels:
            coarse = torch.cat([coarse, self.run_memory(x, h)], 1)
        fine = F.grid_sample(coarse, self.grid.expand(batch, -1, -1, -1), align_corners=True)
        parts = [fine, self.terrain.expand(batch, -1, -1, -1), self.static.expand(batch, -1, -1, -1)]
        if self.flow:
            parts.append(self.flow_features(x))
        return torch.cat(parts, 1)


class BaselineCNN(SpatialModel):
    def __init__(self, config, context):
        super().__init__(config, context)
        width = config["width"]
        self.enc = nn.Sequential(nn.Conv2d(self.encoder_steps * 4 + self.clock_channels, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.dec = nn.Sequential(nn.Conv2d(width + self.memory_channels + self.terrain.shape[1] + 8 + self.extra_channels, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 4, 1))

    def forward(self, x, h):
        return self.dec(self.aligned_features(x, h)).permute(0, 2, 3, 1)


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GELU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.GELU())


class TerrainUNet(SpatialModel):
    def __init__(self, config, context):
        super().__init__(config, context)
        width = config["width"]
        self.enc = conv_block(self.encoder_steps * 4 + self.clock_channels, width)
        self.high = conv_block(width + self.memory_channels + self.terrain.shape[1] + 8 + self.extra_channels, width)
        self.middle = conv_block(width, width * 2)
        self.bottom = conv_block(width * 2, width * 4)
        self.up_middle = conv_block(width * 6, width * 2)
        self.up_high = conv_block(width * 3, width)
        self.head = nn.Conv2d(width, 4, 1)

    def forward(self, x, h):
        high = self.high(self.aligned_features(x, h))
        middle = self.middle(F.max_pool2d(high, 2))
        bottom = self.bottom(F.max_pool2d(middle, 2))
        up = F.interpolate(bottom, size=middle.shape[-2:], mode="bilinear", align_corners=False)
        up = self.up_middle(torch.cat([up, middle], dim=1))
        up = F.interpolate(up, size=high.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.up_high(torch.cat([up, high], dim=1))).permute(0, 2, 3, 1)


class DilatedCNN(SpatialModel):
    """Mismo encoder que la CNN; el decoder a 3 km usa bloques residuales con dilataciones 1, 2, 4 y 8.

    Amplia el alcance espacial en la grilla fina (~40 celdas, ~120 km) para que el viento
    pueda depender de valles y crestas mas alla de los 5x5 vecinos del decoder original.
    """

    def __init__(self, config, context):
        super().__init__(config, context)
        width = config["width"]
        self.enc = nn.Sequential(nn.Conv2d(self.encoder_steps * 4 + self.clock_channels, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.inp = nn.Sequential(nn.Conv2d(width + self.memory_channels + self.terrain.shape[1] + 8 + self.extra_channels, width, 3, padding=1), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation), nn.GELU(),
                          nn.Conv2d(width, width, 3, padding=1))
            for dilation in (1, 2, 4, 8)])
        self.head = nn.Conv2d(width, 4, 1)

    def forward(self, x, h):
        features = self.inp(self.aligned_features(x, h))
        for block in self.blocks:
            features = F.gelu(features + block(features))
        return self.head(features).permute(0, 2, 3, 1)


def make_model(config, context, device):
    require(config.get("run") is None or config["architecture"] == "cnn", "run solo esta implementado para la CNN")
    if config["architecture"] == "cnn":
        model = BaselineCNN(config, context)
    elif config["architecture"] == "dilated":
        model = DilatedCNN(config, context)
    elif config["architecture"] == "unet":
        model = TerrainUNet(config, context)
    else:
        raise ValueError("Arquitectura desconocida")
    return model.to(device)


# === EVALUACION Y ENTRENAMIENTO: solo al llamar las funciones en la sesion GPU. ===
def gpu_context(context, device):
    # Normalizamos en NumPy como el starter; esas dos estadisticas permanecen en CPU.
    return {name: tensor if name in {"mu_x", "sd_x"} else tensor.to(device)
            for name, tensor in context.items()}


def prepare_batch(windows, timestamps, context, device):
    mu, sd = context["mu_x"].detach().cpu().numpy(), context["sd_x"].detach().cpu().numpy()
    x = torch.tensor((windows - mu) / sd, dtype=torch.float32, device=device)
    h = torch.tensor(hours(timestamps), dtype=torch.long, device=device)
    return x, h


def target_base(model, x, h, context):
    """Base fisica y escala del objetivo: prediccion = base + salida_red * escala."""
    if model.target == "climatology":
        return context["climatology"][h], context["anomaly_scale"]
    mu = context["mu_x"].to(x.device)
    sd = context["sd_x"].to(x.device)
    raw_current = x[:, model.lookback - 1] * sd + mu   # GFS de la hora t (no t+1) en unidades fisicas
    # Escala por hora: (B, 1, 1, 4). A las 00 UTC el residuo es pequeno (el WRF parte de GFS), asi que
    # la red corrige poco al GFS a esa hora; las perdidas ven cada hora con su propia escala.
    # Escala por hora y pixel: (B, 70, 35, 4), la misma idea punto a punto.
    if model.scale == "hourly":
        scale = context["gfs_residual_scale_hourly"][h][:, None, None, :]
    elif model.scale == "pixel_hourly":
        scale = context["gfs_residual_scale_pixel_hourly"][h]
    else:
        scale = context["gfs_residual_scale"]
    return gfs_on_wrf(raw_current, context["grid"]) + context["gfs_bias_climatology"][h], scale


def predict(model, windows, timestamps, context, device, batch_size):
    require(len(windows) == len(timestamps), "Ventanas y horas no alineadas")
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            x, h = prepare_batch(windows[start:start + batch_size], timestamps[start:start + batch_size], context, device)
            base, scale = target_base(model, x, h, context)
            physical = base + model(x, h.float()) * scale
            result.append(physical.cpu().numpy())
    output = np.concatenate(result)
    require(output.shape == (len(timestamps), 70, 35, 4) and np.isfinite(output).all(), "Prediccion invalida")
    return output


def predict_base(model, windows, timestamps, context, device, batch_size):
    """Solo la base fisica del objetivo, sin la red: la prediccion es base + correccion de la red.
    La calibracion lambda escala esa correccion."""
    require(len(windows) == len(timestamps), "Ventanas y horas no alineadas")
    result = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            x, h = prepare_batch(windows[start:start + batch_size], timestamps[start:start + batch_size], context, device)
            base, _ = target_base(model, x, h, context)
            result.append(base.cpu().numpy())
    output = np.concatenate(result)
    require(output.shape == (len(timestamps), 70, 35, 4) and np.isfinite(output).all(), "Base invalida")
    return output


def mean_error(prediction, target):
    """Sesgo medio (prediccion - verdad) por variable en todo el dominio y las horas dadas."""
    return dict(zip(VARS, map(float, (np.asarray(prediction, dtype=np.float64) - target).mean(axis=(0, 1, 2)))))


def metric(prediction, target, reference):
    rmse = np.sqrt(((prediction - target) ** 2).mean(axis=(0, 1, 2)))
    score = float(1 - (rmse / reference).mean())
    require(np.isfinite(score) and np.isfinite(rmse).all(), "Metrica no finita")
    return {"local_score": score, "rmse": dict(zip(VARS, map(float, rmse))),
            "skill_by_variable": dict(zip(VARS, map(float, 1 - rmse / reference)))}


def recency_weights(times, training, cutoff, recency_days):
    """Peso de cada hora en la perdida (bateria "estacional"): exp(-edad / recency_days), con la edad en
    dias desde la hora hasta el corte. Media 1 en las horas de entrenamiento y 0 fuera de ellas."""
    age = np.asarray((pd.to_datetime(cutoff, format="%Y%m%d%H") - pd.to_datetime(times, format="%Y%m%d%H"))
                     / pd.Timedelta(days=1), dtype=np.float64)
    require(bool((age[training] > 0).all()), "Horas de entrenamiento posteriores al corte")
    weights = np.where(training, np.exp(-age / float(recency_days)), 0.0)
    weights[training] /= weights[training].mean()
    return weights.astype(np.float32)


def candidate_context(config, data, training, cpu_context, cutoff):
    """Contexto de un candidato. Con bias_days (bateria "estacional"), el sesgo WRF-GFS por hora sale
    solo de las horas de entrenamiento de los ultimos bias_days dias antes del corte. La normalizacion,
    la climatologia y las escalas del residuo no cambian. El contexto viaja en el checkpoint, asi que la
    inferencia del test y el producto usan el mismo sesgo. Sin bias_days devuelve el mismo contexto."""
    bias_days = config.get("bias_days")
    if not bias_days:
        return cpu_context
    start = (pd.to_datetime(cutoff, format="%Y%m%d%H") - pd.Timedelta(days=int(bias_days))).strftime("%Y%m%d%H")
    recent = training & (data["times"] >= start)
    recent_hours = hours(data["times"][recent])
    require(set(recent_hours.tolist()) == set(range(24)), "Faltan horas UTC en el periodo del sesgo reciente")
    with torch.no_grad():
        gfs = np.concatenate([gfs_on_wrf(torch.tensor(chunk, dtype=torch.float32), cpu_context["grid"]).numpy()
                              for chunk in np.array_split(data["X"][recent], max(1, int(recent.sum()) // 256))])
    bias = data["Y"][recent] - gfs
    del gfs
    recent_climatology = np.stack([bias[recent_hours == h].mean(0) for h in range(24)])
    require(np.isfinite(recent_climatology).all(), "Sesgo reciente no finito")
    return {**cpu_context, "gfs_bias_climatology": torch.tensor(recent_climatology, dtype=torch.float32)}


def training_loss(prediction_anomaly, target_anomaly, scale, kind, weights=None):
    if weights is not None:
        # Bateria "estacional": perdida de cada hora ponderada por su recencia (pesos con media 1 en
        # entrenamiento). Sin pesos, las perdidas son exactamente las de siempre.
        require(kind in RECENCY_LOSSES, f"Los pesos por hora solo aplican a {RECENCY_LOSSES}")
        if kind == "mse":
            per_element = F.mse_loss(prediction_anomaly, target_anomaly, reduction="none")
        else:
            per_element = F.smooth_l1_loss(prediction_anomaly, target_anomaly, beta=1.0, reduction="none")
        return (per_element.mean(dim=(1, 2, 3)) * weights).mean()
    if kind == "mse":
        return F.mse_loss(prediction_anomaly, target_anomaly)
    if kind == "huber":
        # Huber sobre el error normalizado, cuadratica hasta 1 desviacion (como la PR #14).
        return F.smooth_l1_loss(prediction_anomaly, target_anomaly, beta=1.0)
    require(kind in ("normalized_rmse", "official_huber"), "Perdida desconocida")
    difference = prediction_anomaly - target_anomaly
    # Error normalizado -> unidades fisicas -> cociente con referencias oficiales fijas.
    # No se usa el denominador calculado sobre validacion para entrenar. Con la escala por hora, el
    # error deja de pesarse por esa escala: la escala solo define la salida de la red.
    references = torch.tensor(OFFICIAL_RMSE, dtype=difference.dtype, device=difference.device)
    scaled = difference * (scale / references)
    if kind == "official_huber":
        # Huber cuadratica hasta media referencia oficial (12,7 puntos de RH, 1,03 K, 1,34 y 1,04 m/s),
        # igual que weighted_huber en experimentos/campana_gpu/modelos.py.
        return F.smooth_l1_loss(scaled / 0.5, torch.zeros_like(scaled), beta=1.0)
    return torch.sqrt(scaled.square().mean(dim=(0, 1, 2)) + 1e-8).mean()


def checkpoint_payload(model, context, config, epoch, score, engine_sha, data_hashes, cutoff, state=None):
    # state=None guarda los pesos actuales del modelo; una instantanea EMA pasa sus pesos promediados.
    state = model.state_dict() if state is None else state
    return {"model_state": {key: value.detach().cpu().clone() for key, value in state.items()},
            "context": {key: value.detach().cpu().clone() for key, value in context.items()},
            "config": config, "best_epoch": int(epoch), "best_local_score": float(score),
            "engine_sha256": engine_sha, "data_sha256": data_hashes, "cutoff_utc": cutoff,
            "variables": VARS, "units": ["%", "K", "m/s", "m/s"], "window_policy": WINDOW_POLICY}


def snapshot_plan(total_epochs, epochs=None):
    """Epocas con instantanea y parametros del EMA para un schedule de total_epochs epocas.

    Sin epochs usa SNAPSHOT_FRACTIONS. El EMA se actualiza a partir de la epoca ema_start_epoch + 1
    (fin del calentamiento de OneCycleLR), asi que solo admite instantaneas posteriores.
    """
    total_epochs = int(total_epochs)
    start = int(round(EMA_START_FRACTION * total_epochs))
    if epochs is None:
        epochs = [max(1, int(round(fraction * total_epochs))) for fraction in SNAPSHOT_FRACTIONS]
    epochs = sorted({int(epoch) for epoch in epochs})
    require(len(epochs) >= 1 and epochs[0] > start and epochs[-1] <= total_epochs,
            f"Epocas de instantanea admitidas: de {start + 1} a {total_epochs} (el EMA empieza tras la epoca {start})")
    return {"epochs": epochs, "schedule_epochs": total_epochs, "ema_start_epoch": start,
            "ema_horizon_epochs": max(1, int(round(EMA_HORIZON_FRACTION * total_epochs)))}


def snapshot_name(kind, epoch):
    require(kind in SNAPSHOT_KINDS, f"Pesos admitidos: {SNAPSHOT_KINDS}")
    return f"{kind}_e{int(epoch):02d}"


class ParameterEMA:
    """Promedio movil exponencial de los parametros del modelo.

    No modifica el modelo ni consume numeros aleatorios: el entrenamiento, la mejor epoca y la
    ultima epoca quedan identicos con o sin EMA. Mientras haya menos actualizaciones que el
    horizonte es una media acumulada (no arrastra los pesos iniciales); despues, EMA de horizonte fijo.
    """

    def __init__(self, model, horizon_steps):
        require(horizon_steps >= 1, "Horizonte EMA invalido")
        self.horizon, self.updates = int(horizon_steps), 0
        self.names = [name for name, _ in model.named_parameters()]
        self.values = [parameter.detach().clone() for parameter in model.parameters()]

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        weight = max(1.0 / self.horizon, 1.0 / self.updates)
        for value, parameter in zip(self.values, model.parameters()):
            value.lerp_(parameter.detach(), weight)

    def state_dict(self, model):
        """Estado completo para checkpoint: parametros promediados y buffers actuales (constantes)."""
        require(self.updates > 0, "EMA sin actualizaciones")
        averaged = dict(zip(self.names, self.values))
        return {key: averaged.get(key, value).detach().cpu().clone() for key, value in model.state_dict().items()}


def save_snapshots(folder, model, ema, cpu_context, config, epoch, score, engine_sha, data_hashes, cutoff):
    """Guarda los pesos crudos y los del EMA de una epoca. Devuelve {nombre: {checkpoint, sha256}}."""
    snapshot_dir = Path(folder) / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for kind, state in (("raw", None), ("ema", ema.state_dict(model))):
        name = snapshot_name(kind, epoch)
        path = snapshot_dir / f"{name}.pt"
        payload = checkpoint_payload(model, cpu_context, config, epoch, score if kind == "raw" else float("nan"),
                                     engine_sha, data_hashes, cutoff, state=state)
        payload["snapshot"] = {"weights": kind, "epoch": int(epoch)}
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        saved[name] = {"checkpoint": f"snapshots/{name}.pt", "sha256": sha256(path)}
    return saved


def snapshots_valid(report, plan, folder):
    """Sin plan no exige nada. Con plan, la corrida guardada debe tener las mismas instantaneas, intactas."""
    if plan is None:
        return True
    saved = report.get("snapshots") or {}
    files = saved.get("files") or {}
    expected = {snapshot_name(kind, epoch) for epoch in plan["epochs"] for kind in SNAPSHOT_KINDS}
    return (saved.get("plan") == plan and set(files) == expected
            and all((Path(folder) / entry["checkpoint"]).is_file()
                    and sha256(Path(folder) / entry["checkpoint"]) == entry["sha256"] for entry in files.values()))


def load_candidate(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved["variables"] == VARS and saved["window_policy"] == WINDOW_POLICY, "Contrato de checkpoint incompatible")
    model = make_model(saved["config"], saved["context"], device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model, gpu_context(saved["context"], device), saved


def train_candidate(config, data, masks, cpu_context, reference, windows, folder,
                    device, epochs, batch_size, inference_batch_size, cutoff, engine_sha, resume, snapshots=None):
    """snapshots: plan de snapshot_plan(epochs) o None. Con plan, ademas guarda pesos crudos y EMA en
    esas epocas; el entrenamiento, la mejor epoca y la ultima no cambian."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report_path, checkpoint_path = folder / "metricas.json", folder / "checkpoint.pt"
    training, validation = masks
    validation_times = data["times"][validation]
    require(snapshots is None or snapshots["schedule_epochs"] == epochs, "Plan de instantaneas de otro schedule")
    if resume and report_path.is_file() and checkpoint_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        valid_cache = (report.get("status") == "completed" and report.get("config") == config
                       and report.get("epochs_completed") == epochs and report.get("engine_sha256") == engine_sha
                       and report.get("data_sha256") == data["hashes"] and report.get("cutoff_utc") == cutoff
                       and report.get("batch_size") == batch_size
                       and report.get("checkpoint_sha256") == sha256(checkpoint_path)
                       and snapshots_valid(report, snapshots, folder))
        if valid_cache:
            print(f"Reutilizando candidato completo: {config['name']}", flush=True)
            model, context, _ = load_candidate(checkpoint_path, device)
            prediction = predict(model, windows[validation], validation_times, context, device, inference_batch_size)
            del model, context
            gc.collect()
            torch.cuda.empty_cache()
            return report, prediction

    # Bateria "estacional": sesgo reciente en el contexto y pesos por recencia en la perdida.
    # Sin bias_days ni recency_days, el contexto y la perdida no cambian.
    cpu_context = candidate_context(config, data, training, cpu_context, cutoff)
    sample_weights = (recency_weights(data["times"], training, cutoff, config["recency_days"])
                      if config.get("recency_days") else None)
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = make_model(config, cpu_context, device)
    context = gpu_context(cpu_context, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["max_lr"], weight_decay=config.get("weight_decay", 1e-4))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config["max_lr"],
                  total_steps=epochs * math.ceil(int(training.sum()) / batch_size))
    order = np.where(training)[0]
    ema = (ParameterEMA(model, snapshots["ema_horizon_epochs"] * math.ceil(int(training.sum()) / batch_size))
           if snapshots else None)
    snapshot_files = {}
    best_score, best_epoch = -float("inf"), None
    history, started = [], time.perf_counter()
    save_json(folder / "estado.json", {"status": "running", "config": config, "epochs_requested": epochs,
                                       "restart_policy": "restart_incomplete_candidate_from_epoch_one"})
    save_json(report_path, {"status": "running", "config": config})
    try:
        for epoch in range(epochs):
            model.train()
            np.random.shuffle(order)
            epoch_started = time.perf_counter()
            weighted_loss, seen = 0.0, 0
            for start in range(0, len(order), batch_size):
                indexes = order[start:start + batch_size]
                x, h = prepare_batch(windows[indexes], data["times"][indexes], context, device)
                base, scale = target_base(model, x, h, context)
                target = (torch.tensor(data["Y"][indexes], dtype=torch.float32, device=device) - base) / scale
                weights = (torch.tensor(sample_weights[indexes], device=device) if sample_weights is not None
                           else None)
                loss = training_loss(model(x, h.float()), target, scale, config["loss"], weights)
                require(bool(torch.isfinite(loss).item()), "Perdida no finita")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
                if ema is not None and epoch >= snapshots["ema_start_epoch"]:
                    ema.update(model)
                weighted_loss += float(loss.item()) * len(indexes)
                seen += len(indexes)
            prediction = predict(model, windows[validation], validation_times, context, device, inference_batch_size)
            values = metric(prediction, data["Y"][validation], reference)
            row = {"epoch": epoch + 1, "mean_training_loss": weighted_loss / seen, **values,
                   "epoch_seconds": time.perf_counter() - epoch_started, "elapsed_seconds": time.perf_counter() - started}
            history.append(row)
            save_json(folder / "historial.json", history)
            if values["local_score"] > best_score:
                best_score, best_epoch = values["local_score"], epoch + 1
                temporary = checkpoint_path.with_suffix(".tmp")
                torch.save(checkpoint_payload(model, cpu_context, config, best_epoch, best_score,
                                             engine_sha, data["hashes"], cutoff), temporary)
                temporary.replace(checkpoint_path)
            if snapshots and epoch + 1 in snapshots["epochs"]:
                snapshot_files.update(save_snapshots(folder, model, ema, cpu_context, config, epoch + 1,
                                                     values["local_score"], engine_sha, data["hashes"], cutoff))
            print(f"{config['name']} | epoca {epoch + 1:02d}/{epochs} | score {values['local_score']:.6f} | RMSE {values['rmse']}", flush=True)
    except BaseException as error:
        save_json(folder / "estado.json", {"status": "interrupted", "config": config,
                   "epochs_completed": len(history), "error_type": type(error).__name__,
                   "best_epoch": best_epoch, "best_local_score": best_score if best_epoch else None})
        raise

    # Estado de la ultima epoca: permite medir el ensemble que produciria un entrenamiento final
    # con epocas fijas (sin elegir la mejor epoca con validacion). No cambia la seleccion.
    last_checkpoint_path = folder / "checkpoint_last.pt"
    temporary = last_checkpoint_path.with_suffix(".tmp")
    torch.save(checkpoint_payload(model, cpu_context, config, epochs, history[-1]["local_score"],
                                  engine_sha, data["hashes"], cutoff), temporary)
    temporary.replace(last_checkpoint_path)
    del model, optimizer, schedule, context, ema
    gc.collect()
    torch.cuda.empty_cache()
    model, context, saved = load_candidate(checkpoint_path, device)
    prediction = predict(model, windows[validation], validation_times, context, device, inference_batch_size)
    values = metric(prediction, data["Y"][validation], reference)
    every_three = hours(validation_times) % 3 == 0
    validation_clim = cpu_context["climatology"].numpy()[hours(validation_times)]
    reference_three = np.sqrt(((validation_clim[every_three] - data["Y"][validation][every_three]) ** 2).mean((0, 1, 2)))
    report = {"status": "completed", "config": config, "epochs_completed": epochs,
              "batch_size": batch_size, "inference_batch_size": inference_batch_size,
              "best_epoch": saved["best_epoch"], "score_at_selection": saved["best_local_score"], **values,
              "validation_every_three_hours": {"hours": int(every_three.sum()),
                   **metric(prediction[every_three], data["Y"][validation][every_three], reference_three)},
              "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
              "engine_sha256": engine_sha, "data_sha256": data["hashes"], "cutoff_utc": cutoff,
              "checkpoint_sha256": sha256(checkpoint_path), "last_epoch_score": history[-1]["local_score"],
              "last_checkpoint_sha256": sha256(last_checkpoint_path), "elapsed_seconds": time.perf_counter() - started,
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "numpy": np.__version__, "pandas": pd.__version__,
                              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device)}}
    if snapshots:
        report["snapshots"] = {"plan": snapshots, "files": snapshot_files}
    save_json(report_path, report)
    save_json(folder / "estado.json", {"status": "completed", "epochs_completed": epochs, "best_epoch": saved["best_epoch"]})
    del model, context
    gc.collect()
    torch.cuda.empty_cache()
    return report, prediction


# === BATERIA, ENSEMBLE E INFERENCIA: definiciones compartidas para todos los candidatos. ===
def candidate(name, architecture="cnn", lookback=3, terrain=False, loss="mse", max_lr=2e-3, seed=0,
              width=None, target="climatology", weight_decay=1e-4, terrain_extended=False, flow=False,
              lead=0, run=None, scale="global", recency_days=None, bias_days=None):
    """Configuracion de un candidato. Todo lo que cambia el modelo o su entrenamiento vive aqui,
    para que quede guardado en metricas.json y en el checkpoint, y la reanudacion lo compare."""
    require(target in TARGETS, f"Objetivo desconocido: {target}")
    require(recency_days is None or recency_days > 0, "recency_days debe ser positivo")
    require(recency_days is None or loss in RECENCY_LOSSES, f"recency_days admite las perdidas {RECENCY_LOSSES}")
    require(bias_days is None or (int(bias_days) == bias_days and bias_days >= 1), "bias_days: dias enteros, al menos 1")
    require(bias_days is None or target == "gfs_bias", "bias_days solo aplica al objetivo gfs_bias")
    require(weight_decay >= 0, "weight_decay negativo")
    require(terrain or not terrain_extended, "terrain_extended requiere terrain=True")
    require(lead in (0, 1, 2), "lead admitido: 0, 1 o 2 horas futuras")
    require(run in RUN_KINDS, f"run admitido: {RUN_KINDS}")
    require(run is None or architecture == "cnn", "run solo esta implementado para la CNN")
    require(loss in LOSSES, f"Perdida admitida: {LOSSES}")
    require(scale in SCALES, f"Escala admitida: {SCALES}")
    require(scale == "global" or target == "gfs_bias", "Las escalas por hora solo aplican al objetivo gfs_bias")
    config = {"name": name, "architecture": architecture, "lookback": lookback,
              "terrain": terrain, "loss": loss, "max_lr": float(max_lr), "seed": int(seed),
              "width": int(width) if width else (32 if architecture == "unet" else 64), "target": target,
              "weight_decay": float(weight_decay)}
    # Solo se agregan si estan activas, para no alterar la configuracion de los candidatos anteriores.
    if terrain_extended:
        config["terrain_extended"] = True
    if flow:
        config["flow"] = True
    if lead:
        config["lead"] = int(lead)
    if run:
        config["run"] = run
    if scale != "global":
        config["scale"] = scale
    if recency_days is not None:
        config["recency_days"] = float(recency_days)
    if bias_days is not None:
        config["bias_days"] = int(bias_days)
    return config


def inference_from_manifest(suite_dir, X, timestamps, manifest, device, batch_size=128):
    """Misma preparacion para GFS del test o del producto; no usa Y ni reentrena."""
    suite_dir = Path(suite_dir)
    predictions, windows_cache = None, {}
    require(manifest["aggregation"] == "weighted_mean", "Agregacion incompatible")
    require(abs(sum(member["weight"] for member in manifest["members"]) - 1) < 1e-7, "Pesos de ensemble invalidos")
    for member in manifest["members"]:
        checkpoint = suite_dir / member["checkpoint"]
        require(sha256(checkpoint) == member["sha256"], "El checkpoint no coincide con el manifiesto")
        model, context, saved = load_candidate(checkpoint, device)
        key = config_windows(saved["config"])   # (lookback, lead, run): el producto debe pasar las mismas horas de GFS
        if key not in windows_cache:
            windows_cache[key] = make_windows(X, timestamps, *key)
        current = predict(model, windows_cache[key], timestamps, context, device, batch_size)
        if predictions is None:
            predictions = current * member["weight"]
        else:
            predictions += current * member["weight"]
        del model, context
        gc.collect()
        torch.cuda.empty_cache()
    require(predictions is not None and np.isfinite(predictions).all(), "No hay predicciones validas")
    correction = manifest.get("post_offset")
    if correction is not None:
        # Sesgo reciente por hora UTC y pixel (final_recent_offset): el test y el producto lo restan igual.
        path = suite_dir / correction["file"]
        require(correction["granularity"] == "pixel_hour" and sha256(path) == correction["sha256"],
                "El sesgo no coincide con el manifiesto")
        offset = np.load(path, allow_pickle=False)
        require(offset.shape == (24, 70, 35, len(VARS)) and np.isfinite(offset).all(), "Sesgo invalido")
        predictions = subtract_offset(predictions, timestamps, offset, "pixel_hour")
    return predictions


def write_submission(prediction, timestamps, sample, destination):
    require(prediction.shape == (len(timestamps), 70, 35, 4), "Predicciones incompatibles")
    positions = {str(stamp): i for i, stamp in enumerate(timestamps)}
    parts = sample["id"].str.split("_", expand=True)
    indexes = parts[0].map(positions)
    require(indexes.notna().all(), "IDs de horas desconocidas")
    rows, columns = parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()
    require(((rows >= 0) & (rows < 70) & (columns >= 0) & (columns < 35)).all(), "Pixeles fuera de grilla")
    frame = pd.DataFrame({"id": sample["id"]})
    for i, name in enumerate(VARS):
        frame[name] = prediction[indexes.to_numpy(dtype=int), rows, columns, i].round(3)
    require(len(frame) == 646800 and frame["id"].equals(sample["id"]) and frame["id"].is_unique,
            "Cantidad, IDs u orden de CSV incorrectos")
    require(np.isfinite(frame[VARS].to_numpy()).all(), "CSV no finito")
    frame.to_csv(destination, index=False)
    return {"rows": len(frame), "ids_match": True, "unique_ids": True, "finite": True}


def run_suite(data_dir, save_dir, engine_sha, *, epochs=25, seeds=(0, 1, 2),
              run_ablations=True, batch_size=32, inference_batch_size=128,
              cutoff="2024061600", resume=True, generate_csv=True):
    require(torch.cuda.is_available(), "Esta bateria requiere una GPU CUDA; no ejecutarla en CPU")
    require(epochs >= 2 and batch_size > 0 and inference_batch_size > 0, "Configuracion numerica invalida")
    require(len(seeds) >= 2 and len(set(seeds)) == len(seeds) and 0 in seeds,
            "Usar al menos dos semillas distintas, incluyendo 0")
    device = torch.device("cuda")
    data = load_official_data(data_dir)
    training, validation, cpu_context, reference = prepare_context(data, cutoff)
    specification = {"engine_sha256": engine_sha, "data_sha256": data["hashes"], "epochs": epochs,
                     "seeds": list(seeds), "run_ablations": run_ablations, "batch_size": batch_size,
                     "inference_batch_size": inference_batch_size, "cutoff_utc": cutoff,
                     "combined_lr_policy": "best_of_baseline_and_two_cnn_lr_candidates",
                     "window_policy": WINDOW_POLICY}
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = Path(save_dir).resolve() / f"suite_{signature}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    save_json(suite_dir / "estado.json", {"status": "running", "epochs_per_candidate": epochs})
    save_json(suite_dir / "datos.json", {"data_sha256": data["hashes"], "training_hours": int(training.sum()),
               "validation_hours": int(validation.sum()), "cutoff_utc": cutoff,
               "climatology_rmse_validation": dict(zip(VARS, map(float, reference))),
               "loss_references_official": dict(zip(VARS, OFFICIAL_RMSE))})
    stage_one = [candidate("baseline"), candidate("lr_1e3", max_lr=1e-3), candidate("lr_5e4", max_lr=5e-4)]
    if run_ablations:
        stage_one.extend([candidate("loss_rmse", loss="normalized_rmse"), candidate("terrain", terrain=True),
                          candidate("context6", lookback=6), candidate("unet", architecture="unet")])
    print(f"GPU: {torch.cuda.get_device_name(device)} | {len(stage_one) + len(seeds)} entrenamientos de {epochs} epocas", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    print("Se reutilizan candidatos completos; uno interrumpido se reinicia desde su primera epoca.", flush=True)
    started = time.perf_counter()
    reports, predictions, window_cache = {}, {}, {}
    history_rows = []

    def run(config):
        key = config_windows(config)
        if key not in window_cache:
            window_cache[key] = make_windows(data["X"], data["times"], *key)
        report, prediction = train_candidate(config, data, (training, validation), cpu_context, reference,
                window_cache[key], suite_dir / config["name"], device, epochs, batch_size,
                inference_batch_size, cutoff, engine_sha, resume)
        # Recalcular con el entorno actual permite comparar tambien los candidatos reutilizados.
        current_values = metric(prediction, data["Y"][validation], reference)
        reports[config["name"]], predictions[config["name"]] = report, prediction
        history_rows.append({"candidate": config["name"], **current_values, "best_epoch": report["best_epoch"],
                             "training_seconds": report["elapsed_seconds"], "config": config,
                             "members": [{"checkpoint": f"{config['name']}/checkpoint.pt", "weight": 1.0,
                                          "sha256": report["checkpoint_sha256"]}]})
        save_json(suite_dir / "comparacion_parcial.json", history_rows)

    for config in stage_one:
        run(config)
    lr_rows = [row for row in history_rows if row["candidate"] in {"baseline", "lr_1e3", "lr_5e4"}]
    best_lr = max(lr_rows, key=lambda row: row["local_score"])["config"]["max_lr"]
    save_json(suite_dir / "tasa_elegida.json", {"max_lr": best_lr, "basis": "local_validation_of_three_cnn_candidates",
                                               "note": "Es una heuristica; no garantiza la tasa optima de U-Net"})
    combined_names = []
    for seed in seeds:
        config = candidate(f"combined_seed{seed}", architecture="unet", lookback=6, terrain=True,
                           loss="normalized_rmse", max_lr=best_lr, seed=seed)
        run(config)
        combined_names.append(config["name"])
    weight = 1.0 / len(combined_names)
    ensemble = predictions[combined_names[0]] * weight
    for name in combined_names[1:]:
        ensemble += predictions[name] * weight
    ensemble_values = metric(ensemble, data["Y"][validation], reference)
    ensemble_members = [{"checkpoint": f"{name}/checkpoint.pt", "weight": 1.0 / len(combined_names),
                         "sha256": reports[name]["checkpoint_sha256"]} for name in combined_names]
    history_rows.append({"candidate": "ensemble_combined", **ensemble_values, "best_epoch": None,
                         "training_seconds": sum(reports[name]["elapsed_seconds"] for name in combined_names),
                         "config": {"aggregation": "uniform_mean", "seeds": list(seeds)}, "members": ensemble_members})
    ranked = sorted(history_rows, key=lambda row: row["local_score"], reverse=True)
    baseline_score = next(row["local_score"] for row in ranked if row["candidate"] == "baseline")
    for row in ranked:
        row["delta_vs_suite_baseline"] = row["local_score"] - baseline_score
    save_json(suite_dir / "comparacion.json", ranked)
    ranking = pd.DataFrame([{key: value for key, value in row.items() if key not in {"config", "members", "rmse", "skill_by_variable"}}
                            | {f"RMSE_{key}": value for key, value in row["rmse"].items()} for row in ranked])
    ranking.to_csv(suite_dir / "comparacion.csv", index=False)
    selected = ranked[0]
    manifest = {"version": 1, "selected_candidate": selected["candidate"], "aggregation": "weighted_mean",
                "members": selected["members"], "local_score": selected["local_score"],
                "criterion": "validation_all_hours_local_skill", "cutoff_utc": cutoff,
                "engine_sha256": engine_sha, "variables": VARS, "window_policy": WINDOW_POLICY}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status = {"generated": False}
    if generate_csv:
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
    summary = {"status": "completed", "selected_candidate": selected["candidate"], "local_score": selected["local_score"],
               "suite_baseline_score": baseline_score, "reported_reference_score": 0.3376796841621399,
               "reported_reference_status": "provided_by_Daniel_not_reverified", "delta_vs_suite_baseline": selected["delta_vs_suite_baseline"],
               "best_epoch": selected["best_epoch"], "members": selected["members"], "candidates_evaluated": len(ranked),
               "epochs_per_training": epochs, "quick_run": epochs == 2, "matches_25_epoch_reference": epochs == 25,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(device)},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    save_json(suite_dir / "estado.json", {"status": "completed", "selected_candidate": selected["candidate"]})
    print(ranking.to_string(index=False), flush=True)
    print("Seleccion:", selected["candidate"], "| Score local:", selected["local_score"], flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "ranking": ranking, "manifest": manifest}


def run_seed_ensemble(data_dir, save_dir, engine_sha, *, seeds=(0, 1, 2, 3, 4), epochs=25,
                      batch_size=32, inference_batch_size=128, cutoff="2024061600",
                      resume=True, generate_csv=True):
    """Entrena la CNN baseline con varias semillas, mide su dispersion y su promedio uniforme.

    Solo cambia la semilla; arquitectura, perdida, tasa, corte y seleccion por epoca son los del baseline.
    """
    require(torch.cuda.is_available(), "Este ensemble requiere una GPU CUDA; no ejecutarlo en CPU")
    require(epochs >= 2 and batch_size > 0 and inference_batch_size > 0, "Configuracion numerica invalida")
    require(len(seeds) >= 2 and len(set(seeds)) == len(seeds) and 0 in seeds,
            "Usar al menos dos semillas distintas, incluyendo 0")
    device = torch.device("cuda")
    data = load_official_data(data_dir)
    training, validation, cpu_context, reference = prepare_context(data, cutoff)
    specification = {"kind": "baseline_seed_ensemble", "engine_sha256": engine_sha, "data_sha256": data["hashes"],
                     "epochs": epochs, "seeds": list(seeds), "batch_size": batch_size,
                     "inference_batch_size": inference_batch_size, "cutoff_utc": cutoff,
                     "window_policy": WINDOW_POLICY}
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = Path(save_dir).resolve() / f"ensemble_baseline_{signature}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    save_json(suite_dir / "estado.json", {"status": "running", "epochs_per_candidate": epochs})
    save_json(suite_dir / "datos.json", {"data_sha256": data["hashes"], "training_hours": int(training.sum()),
               "validation_hours": int(validation.sum()), "cutoff_utc": cutoff,
               "climatology_rmse_validation": dict(zip(VARS, map(float, reference)))})
    print(f"GPU: {torch.cuda.get_device_name(device)} | baseline con {len(seeds)} semillas de {epochs} epocas", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    started = time.perf_counter()
    windows = make_windows(data["X"], data["times"], 3)
    target = data["Y"][validation]
    rows, reports, predictions = [], {}, {}
    for seed in seeds:
        config = candidate(f"baseline_seed{seed}", seed=seed)
        report, prediction = train_candidate(config, data, (training, validation), cpu_context, reference,
                windows, suite_dir / config["name"], device, epochs, batch_size,
                inference_batch_size, cutoff, engine_sha, resume)
        reports[config["name"]], predictions[config["name"]] = report, prediction
        rows.append({"candidate": config["name"], **metric(prediction, target, reference),
                     "best_epoch": report["best_epoch"], "training_seconds": report["elapsed_seconds"],
                     "config": config, "members": [{"checkpoint": f"{config['name']}/checkpoint.pt", "weight": 1.0,
                                                    "sha256": report["checkpoint_sha256"]}]})
        save_json(suite_dir / "comparacion_parcial.json", rows)

    names = [row["candidate"] for row in rows]
    individual = np.array([row["local_score"] for row in rows])
    seed_spread = {"mean": float(individual.mean()), "std": float(individual.std(ddof=1)),
                   "min": float(individual.min()), "max": float(individual.max()), "seeds": list(seeds)}
    # Ensembles acumulados (primeras k semillas en el orden indicado) para ver si la ganancia se satura.
    cumulative, running = [], np.zeros_like(predictions[names[0]])
    for count, name in enumerate(names, start=1):
        running += predictions[name]
        if count >= 2:
            cumulative.append({"members": count, "seeds": list(seeds[:count]),
                               **metric(running / count, target, reference)})
    save_json(suite_dir / "ensemble_acumulado.json", cumulative)
    weight = 1.0 / len(names)
    ensemble_values = cumulative[-1]
    rows.append({"candidate": "ensemble_baseline",
                 **{key: ensemble_values[key] for key in ["local_score", "rmse", "skill_by_variable"]},
                 "best_epoch": None, "training_seconds": sum(reports[name]["elapsed_seconds"] for name in names),
                 "config": {"aggregation": "uniform_mean", "seeds": list(seeds)},
                 "members": [{"checkpoint": f"{name}/checkpoint.pt", "weight": weight,
                              "sha256": reports[name]["checkpoint_sha256"]} for name in names]})
    seed0_score = next(row["local_score"] for row in rows if row["candidate"] == "baseline_seed0")
    ranked = sorted(rows, key=lambda row: row["local_score"], reverse=True)
    for row in ranked:
        row["delta_vs_seed0"] = row["local_score"] - seed0_score
        row["delta_vs_mean_individual"] = row["local_score"] - seed_spread["mean"]
    save_json(suite_dir / "comparacion.json", ranked)
    ranking = pd.DataFrame([{key: value for key, value in row.items() if key not in {"config", "members", "rmse", "skill_by_variable"}}
                            | {f"RMSE_{key}": value for key, value in row["rmse"].items()} for row in ranked])
    ranking.to_csv(suite_dir / "comparacion.csv", index=False)
    selected = ranked[0]
    manifest = {"version": 1, "selected_candidate": selected["candidate"], "aggregation": "weighted_mean",
                "members": selected["members"], "local_score": selected["local_score"],
                "criterion": "validation_all_hours_local_skill", "cutoff_utc": cutoff,
                "engine_sha256": engine_sha, "variables": VARS, "window_policy": WINDOW_POLICY}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status = {"generated": False}
    if generate_csv:
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
    summary = {"status": "completed", "kind": "baseline_seed_ensemble", "selected_candidate": selected["candidate"],
               "local_score": selected["local_score"], "ensemble_score": ensemble_values["local_score"],
               "seed0_score": seed0_score, "individual_seed_scores": dict(zip(names, map(float, individual))),
               "individual_seed_spread": seed_spread,
               "ensemble_gain_vs_seed0": ensemble_values["local_score"] - seed0_score,
               "ensemble_gain_vs_mean_individual": ensemble_values["local_score"] - seed_spread["mean"],
               "cumulative_ensemble_scores": {str(row["members"]): row["local_score"] for row in cumulative},
               "reported_reference_score": 0.3376796841621399, "members": selected["members"],
               "epochs_per_training": epochs, "quick_run": epochs == 2, "matches_25_epoch_reference": epochs == 25,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(device)},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    save_json(suite_dir / "estado.json", {"status": "completed", "selected_candidate": selected["candidate"]})
    print(ranking.to_string(index=False), flush=True)
    print("Dispersion por semilla:", json.dumps(seed_spread), flush=True)
    print("Seleccion:", selected["candidate"], "| Score local:", selected["local_score"], flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "ranking": ranking, "manifest": manifest,
            "cumulative": cumulative}


def kaggle_constants_estimate(rmse):
    """Formula publicada de Kaggle aplicada a RMSE de validacion. Es una estimacion, no un score de Kaggle."""
    return float(1 - np.mean([rmse[name] / reference for name, reference in zip(VARS, OFFICIAL_RMSE)]))


def generalization_candidates(epochs=25):
    """Hipotesis de la segunda bateria. Cada una se entrena con todas las semillas y se promedia."""
    long_epochs = 2 * epochs
    return [{**candidate("baseline"), "epochs": epochs},
            {**candidate("gfs_bias", target="gfs_bias"), "epochs": epochs},
            {**candidate("wide", width=128), "epochs": epochs},
            {**candidate("long"), "epochs": long_epochs},
            {**candidate("gfs_bias_wide_long", width=128, target="gfs_bias"), "epochs": long_epochs}]


def wind_candidates(epochs=25):
    """Tercera bateria: todas parten del ganador gfs_bias_wide_long y buscan mejorar el viento."""
    long_epochs = 2 * epochs
    return [{**candidate("gfs_bias_wide_long", width=128, target="gfs_bias"), "epochs": long_epochs},
            {**candidate("gfs_bias_wide_long_rmse", width=128, target="gfs_bias", loss="normalized_rmse"),
             "epochs": long_epochs},
            {**candidate("gfs_bias_dilated", architecture="dilated", width=128, target="gfs_bias"),
             "epochs": long_epochs},
            {**candidate("gfs_bias_unet", architecture="unet", width=32, target="gfs_bias"), "epochs": long_epochs}]


def regularization_candidates(epochs=25):
    """Cuarta bateria: sobreajuste en la segunda mitad de 50 epocas y pendientes para el viento.

    Busca una receta cuya ultima epoca sea buena, para el entrenamiento final sin validacion.
    """
    long_epochs = 2 * epochs
    strong_decay = 0.05
    return [{**candidate("gfs_bias_wide_long", width=128, target="gfs_bias"), "epochs": long_epochs},
            {**candidate("gfs_bias_wide", width=128, target="gfs_bias"), "epochs": epochs},
            {**candidate("gfs_bias_wide_long_wd", width=128, target="gfs_bias", weight_decay=strong_decay),
             "epochs": long_epochs},
            {**candidate("gfs_bias_wide_wd", width=128, target="gfs_bias", weight_decay=strong_decay),
             "epochs": epochs},
            {**candidate("gfs_bias_wide_long_terrain", width=128, target="gfs_bias", terrain=True),
             "epochs": long_epochs}]


def terrain_v2_candidates(epochs=25):
    """Quinta bateria (terreno v2): parte del ganador gfs_bias_wide_long_terrain.

    Las pendientes fueron lo unico que mejoro U y V; aqui se prueba si mas informacion del relieve
    (estatica) o la interaccion viento-ladera (dinamica) mejora aun mas el viento.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True}
    return [{**candidate("gfs_bias_wide_long_terrain", **common), "epochs": long_epochs},
            {**candidate("terrain_ext", terrain_extended=True, **common), "epochs": long_epochs},
            {**candidate("terrain_flow", flow=True, **common), "epochs": long_epochs},
            {**candidate("terrain_ext_flow", terrain_extended=True, flow=True, **common), "epochs": long_epochs}]


def window_candidates(epochs=25):
    """Sexta bateria (ventana): el control con GFS de horas futuras ademas de t-2, t-1 y t.

    Kaggle evalua 00, 03, ..., 21 UTC y el test trae todas las horas intermedias, asi que GFS de
    t+1 y t+2 existe para cada hora evaluada; en el producto lo aporta el pronostico GFS. Mas
    horas pasadas (contexto de 6 h) no ayudaron; las futuras dicen hacia donde evoluciona el
    tiempo. Solo cambia la entrada del encoder (4 canales mas por hora); el objetivo sigue siendo
    el residuo sobre GFS de la hora t.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True}
    return [{**candidate("gfs_bias_wide_long_terrain", **common), "epochs": long_epochs},
            {**candidate("window_lead1", lead=1, **common), "epochs": long_epochs},
            {**candidate("window_lead2", lead=2, **common), "epochs": long_epochs}]


def epoch_candidates(epochs=25):
    """Septima bateria (epoca): solo el control, con instantaneas de pesos.

    El entrenamiento final no tiene validacion y usa la ultima epoca, que en validacion pierde
    frente a la mejor (ensemble de 3 semillas del control: -0,004 en A y -0,010 en B). Aqui se
    guardan los pesos crudos y su EMA en 20, 25, ..., 50 epocas del mismo schedule de 50, para
    elegir con validacion en que epoca detener el entrenamiento final. El entrenamiento es el del
    control: la mejor y la ultima epoca deben reproducir las baterias anteriores.
    """
    return [{**candidate("gfs_bias_wide_long_terrain", width=128, target="gfs_bias", terrain=True),
             "epochs": 2 * epochs}]


def run_candidates(epochs=25):
    """Octava bateria (corrida): el WRF se reinicia cada dia a las 00 UTC desde GFS (auditoria de la PR #13).

    A las 21 UTC, el WRF es el resultado de 21 horas de simulacion desde el GFS de las 00 UTC, y el
    control solo ve GFS de t-2, t-1 y t. Hipotesis: el error que queda (que persiste de una hora a la
    siguiente) depende de como evoluciono la corrida del dia. Dos formas de darle esa historia,
    siempre con GFS de horas no posteriores a t:
      - run_anchor: GFS de las 00 UTC, de t-6 y t-12 (sin pasar de las 00) y la media de 00 a t;
      - run_gru: una ConvGRU recorre GFS de 00 a t y su estado entra al decoder.
    Ambas suman la hora desde las 00 UTC como rampa e indicador de 00 UTC.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True}
    return [{**candidate("gfs_bias_wide_long_terrain", **common), "epochs": long_epochs},
            {**candidate("run_anchor", run="anchor", **common), "epochs": long_epochs},
            {**candidate("run_gru", run="sequence", **common), "epochs": long_epochs}]


def clock_candidates(epochs=25):
    """Novena bateria (reloj): el reloj de la corrida WRF del dia, sin su historia.

    En la bateria corrida, run_anchor y run_gru solo ganaron a las 00 UTC (+0,05 a +0,09 de estimacion
    en esa hora), donde su historia es solo el GFS de t. Lo que compartian era el reloj: rampa de horas
    desde las 00 UTC e indicador de 00 UTC. A esa hora el WRF acaba de partir de GFS, y el seno/coseno
    del control la trata como vecina de las 23 UTC. Esta bateria prueba el reloj solo, con la misma
    ventana de 3 horas del control:
      - run_clock: rampa e indicador, el mismo reloj de run_anchor y run_gru;
      - run_reset: solo el indicador de 00 UTC.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True}
    return [{**candidate("gfs_bias_wide_long_terrain", **common), "epochs": long_epochs},
            {**candidate("run_clock", run="clock", **common), "epochs": long_epochs},
            {**candidate("run_reset", run="reset", **common), "epochs": long_epochs}]


def scale_candidates(epochs=25):
    """Decima bateria (escala): la escala del residuo y la perdida de la campana de la PR #14.

    En la confirmacion de esa campana (5 semillas, 4 periodos, epoca elegida en un bloque aparte):
      - hourwise_scale gano +0,0082 y +0,0115 en los dos periodos que no se usaron para elegirlo
        (el segundo valida los mismos dias que el protocolo B);
      - huber gano +0,0089 y +0,0079 en esos mismos periodos.
    La escala por hora tambien resuelve las 00 UTC: el residuo es pequeno a esa hora, asi que la red
    corrige poco al GFS sin necesidad de indicador (la bateria reloj empato). La combinacion de las
    dos no se probo con max_lr=2e-3.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True}
    return [{**candidate("gfs_bias_wide_long_terrain", **common), "epochs": long_epochs},
            {**candidate("hourly_scale", scale="hourly", **common), "epochs": long_epochs},
            {**candidate("huber", loss="huber", **common), "epochs": long_epochs},
            {**candidate("hourly_scale_huber", scale="hourly", loss="huber", **common), "epochs": long_epochs}]


def scale_v2_candidates(epochs=25):
    """Undecima bateria (escala_v2): ajustes sobre hourly_scale_huber, el ganador de la bateria escala.

    hourly_scale_huber gano en B y empato en A, y su final de 20 semillas (b20e) obtuvo 0,50160 de
    publico, +0,0026 sobre (b20). Aqui es el control, y se prueba:
      - hs_huber_w192: 192 canales. width192 de la campana de la PR #14 gano +0,0080 en F3 (mismos
        dias que B) y +0,0026 de media en sus cuatro periodos;
      - hs_huber_lr1e3: max_lr=1e-3. Los tres candidatos de la busqueda de la PR #16, todos con escala
        horaria y Huber, usan max_lr=4e-4; aqui se baja a la mitad con el schedule de 50 epocas;
      - pixel_scale_huber: la escala por hora y ademas por pixel, que extiende la palanca que gano.
        No tiene evidencia previa.
    """
    long_epochs = 2 * epochs
    common = {"target": "gfs_bias", "terrain": True, "loss": "huber"}
    return [{**candidate("hourly_scale_huber", width=128, scale="hourly", **common), "epochs": long_epochs},
            {**candidate("hs_huber_w192", width=192, scale="hourly", **common), "epochs": long_epochs},
            {**candidate("hs_huber_lr1e3", width=128, scale="hourly", max_lr=1e-3, **common), "epochs": long_epochs},
            {**candidate("pixel_scale_huber", width=128, scale="pixel_hourly", **common), "epochs": long_epochs}]


def metric_candidates(epochs=25):
    """Duodecima bateria (metrica): la perdida alineada con la metrica de Kaggle, sobre hourly_scale_huber.

    La bateria escala_v2 no tuvo ganador. De la campana de la PR #14, lo que nuestro motor no probo
    con la escala por hora es la perdida con las referencias de Kaggle:
      - hs_official_rmse: el RMSE de cada variable dividido por su referencia, como la metrica
        (official_rmse de la #14: 2.o de 35 en el cribado, +0,0050; 3.o en el contraste, +0,0029).
        Es la perdida normalized_rmse. En la bateria viento, con gfs_bias y la escala global, empato
        con su control MSE (+0,0029 en A, -0,0017 en B); con la escala por hora no se probo;
      - hs_official_huber: Huber sobre el mismo error, con umbral de media referencia (weighted_huber
        de las variantes 1 y 3 de la PR #18, que por defecto entrenan el final sin validar antes).
    Las dos dejan de pesar el error por la escala horaria, que sigue definiendo la salida de la red.
    En B se mide ademas la calibracion lambda de la PR #18 (ver lambda_calibration).
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True, "scale": "hourly"}
    return [{**candidate("hourly_scale_huber", loss="huber", **common), "epochs": long_epochs},
            {**candidate("hs_official_rmse", loss="normalized_rmse", **common), "epochs": long_epochs},
            {**candidate("hs_official_huber", loss="official_huber", **common), "epochs": long_epochs}]


def seasonal_candidates(epochs=25):
    """Decimotercera bateria (estacional): el cambio de estacion entre el train y el test.

    El diagnostico de la PR #24 mostro que el sample_submission es la climatologia de todo el train, y
    que el CSV de (b40e) predice un test 13 a 25 puntos de RH mas seco que ella y 2,5 a 7,6 mas seco que
    junio: el test cae fuera del rango del train, que se seca de marzo a junio. Las semanas recientes son
    las mas parecidas al test. Sobre hourly_scale_huber, el modelo de (b20e):
      - hs_recency_t30 y hs_recency_t60: cada hora pesa exp(-edad / 30 o 60 dias) en la perdida. Con el
        corte de A, el 18 de febrero pesa 2 % y 14 % de la ultima hora, los ultimos 30 dias reunen 64 % y
        46 % del peso, y el tamano efectivo es 49 % y 76 % del train (en el final, 44 % y 72 %);
      - hs_recency_t60_bias30: lo mismo con 60 dias y, ademas, el sesgo WRF-GFS por hora de los ultimos
        30 dias. Sin pesos, la red puede absorber un sesgo fijo; con ellos, el sesgo reciente es el punto
        de partida de la red en las horas que mas pesan.
    B (brecha de 15 a 30 dias entre el corte y la validacion) es el protocolo mas parecido al test, que
    empieza 2 dias despues del train y termina 35 dias despues.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True, "scale": "hourly", "loss": "huber"}
    return [{**candidate("hourly_scale_huber", **common), "epochs": long_epochs},
            {**candidate("hs_recency_t30", recency_days=30, **common), "epochs": long_epochs},
            {**candidate("hs_recency_t60", recency_days=60, **common), "epochs": long_epochs},
            {**candidate("hs_recency_t60_bias30", recency_days=60, bias_days=30, **common), "epochs": long_epochs}]


def run_scale_candidates(epochs=25):
    """Decimocuarta bateria (corrida_escala): run_gru con la escala horaria del residuo y la perdida Huber.

    La mezcla 0,6 x (b40e) + 0,4 x run_gru, menos el sesgo de junio, obtuvo 0,51257 de publico, y run_gru solo,
    sin restar su sesgo, 0,50636: +0,0074 sobre (b20), su control con las mismas semillas, train y epocas. La
    validacion lo estimaba en -0,0052 en A y +0,0017 en B, asi que para las variantes de run_gru decide el
    publico. En la CNN, la escala horaria y Huber sumaron +0,0026 de publico ((b20) -> (b20e)); run_gru usa
    la receta anterior:
      - run_gru: el control, con la misma configuracion que en la bateria corrida;
      - run_gru_hs_huber: run_gru con la escala por hora del residuo y la perdida Huber de hourly_scale_huber.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True, "run": "sequence"}
    return [{**candidate("run_gru", **common), "epochs": long_epochs},
            {**candidate("run_gru_hs_huber", scale="hourly", loss="huber", **common), "epochs": long_epochs}]


def run_lead_candidates(epochs=25):
    """Decimoquinta bateria (corrida_lead): run_gru con GFS de las horas siguientes a t.

    La CNN con GFS de t+1 y t+2 (bateria ventana) perdio en A y gano en B frente a su control. Aqui run_gru recibe
    esas horas en la ventana de su encoder; la ConvGRU sigue recorriendo GFS de 00 UTC a t. Su uso principal es
    third_line_analysis: una linea con informacion distinta puede sumar a la mezcla de 0,51257 aunque sola no gane.
      - run_gru: el control, con la misma configuracion que en la bateria corrida;
      - run_gru_lead1 y run_gru_lead2: run_gru con GFS hasta t+1 y t+2.
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True, "run": "sequence"}
    return [{**candidate("run_gru", **common), "epochs": long_epochs},
            {**candidate("run_gru_lead1", lead=1, **common), "epochs": long_epochs},
            {**candidate("run_gru_lead2", lead=2, **common), "epochs": long_epochs}]


def run_bidir_candidates(epochs=25):
    """Decimosexta bateria (corrida_bidir): la ConvGRU recibe el dia completo de GFS.

    run_gru_lead2 (GFS hasta t+2 en el encoder) gano a run_gru +0,0036 y +0,0062 con 20 miembros y paso la
    tercera linea; las horas futuras ayudaron sobre todo de 18 a 23 UTC. GFS es la frontera del WRF del dia,
    y el test trae todas sus horas. Aqui una segunda ConvGRU recorre GFS de 23 UTC a t, asi que la linea ve
    todo lo que queda de la corrida, no solo dos horas:
      - run_gru_lead2: el control, con la misma configuracion que en la bateria corrida_lead;
      - run_gru_bidir: las dos memorias, con la ventana del encoder de run_gru (t-2 a t);
      - run_gru_bidir_lead2: las dos memorias, con la ventana del encoder de run_gru_lead2 (t-2 a t+2).
    """
    long_epochs = 2 * epochs
    common = {"width": 128, "target": "gfs_bias", "terrain": True}
    return [{**candidate("run_gru_lead2", lead=2, run="sequence", **common), "epochs": long_epochs},
            {**candidate("run_gru_bidir", run="bidir", **common), "epochs": long_epochs},
            {**candidate("run_gru_bidir_lead2", lead=2, run="bidir", **common), "epochs": long_epochs}]


# Conjunto -> (constructor de candidatos, control contra el que se calculan las diferencias).
CANDIDATE_SETS = {"generalizacion": (generalization_candidates, "baseline"),
                  "viento": (wind_candidates, "gfs_bias_wide_long"),
                  "regularizacion": (regularization_candidates, "gfs_bias_wide_long"),
                  "terreno_v2": (terrain_v2_candidates, "gfs_bias_wide_long_terrain"),
                  "ventana": (window_candidates, "gfs_bias_wide_long_terrain"),
                  "epoca": (epoch_candidates, "gfs_bias_wide_long_terrain"),
                  "corrida": (run_candidates, "gfs_bias_wide_long_terrain"),
                  "reloj": (clock_candidates, "gfs_bias_wide_long_terrain"),
                  "escala": (scale_candidates, "gfs_bias_wide_long_terrain"),
                  "escala_v2": (scale_v2_candidates, "hourly_scale_huber"),
                  "metrica": (metric_candidates, "hourly_scale_huber"),
                  "estacional": (seasonal_candidates, "hourly_scale_huber"),
                  "corrida_escala": (run_scale_candidates, "run_gru"),
                  "corrida_lead": (run_lead_candidates, "run_gru"),
                  "corrida_bidir": (run_bidir_candidates, "run_gru_lead2")}
# Conjuntos que guardan instantaneas de pesos (crudos y EMA) y comparan ensembles por epoca.
SNAPSHOT_SETS = {"epoca"}
# Conjuntos que ademas desglosan el RMSE del ensemble por hora UTC (hora de la corrida WRF).
HOURLY_SETS = {"corrida", "reloj", "escala", "escala_v2", "metrica", "estacional", "corrida_escala", "corrida_lead",
               "corrida_bidir"}
# Conjuntos que miden la calibracion lambda en los protocolos con brecha (ver lambda_calibration).
CALIBRATION_SETS = {"metrica"}
# Como CALIBRATION_CFG de experimentos/submission_mejoras/flujo.py (PR #18): minimos cuadrados con
# una penalizacion del 10 % hacia lambda = 1, acotados a [0; 1,5], en las horas que evalua Kaggle.
LAMBDA_CALIBRATION = {"lambda_min": 0.0, "lambda_max": 1.5, "shrink_to_one": 0.1, "minimum_hours_per_regime": 7}
# Horas UTC que evalua Kaggle (DATOS_Y_KAGGLE.md); el test trae las intermedias solo como contexto.
KAGGLE_UTC_HOURS = (0, 3, 6, 9, 12, 15, 18, 21)


def rmse_by_hour(prediction, target, times):
    """RMSE por variable para cada hora UTC presente: {"00": {"RH": ..., ...}, ...}."""
    utc = hours(times)
    return {f"{hour:02d}": dict(zip(VARS, map(float, np.sqrt(((prediction[utc == hour] - target[utc == hour]) ** 2)
                                                             .mean(axis=(0, 1, 2))))))
            for hour in sorted(set(utc.tolist()))}


def hourly_errors(prediction, target, times, reference):
    """RMSE por hora UTC y RMSE agrupado de las horas que evalua Kaggle, como lo calcula Kaggle:
    un solo RMSE por variable sobre todas las filas evaluadas, no la media de los RMSE por hora."""
    evaluated = np.isin(hours(times), KAGGLE_UTC_HOURS)
    return {"ensemble_rmse_by_utc_hour": rmse_by_hour(prediction, target, times),
            "ensemble_rmse_kaggle_hours": metric(prediction[evaluated].astype(np.float32), target[evaluated],
                                                 reference)["rmse"]}


def hourly_summary(rows, control_name, protocols):
    """Por protocolo y candidato, diferencia frente al control de la estimacion con constantes de Kaggle
    (positiva = mejor): en cada hora UTC y en las horas que evalua Kaggle (00, 03, ..., 21) agrupadas.

    La diferencia agrupada es la comparable con Kaggle. La media de las diferencias por hora pesaria de
    mas las 00 UTC, cuyo RMSE es mucho menor que el de las demas horas."""
    summary = {}
    for protocol in protocols:
        control = next(row for row in rows if row["protocol"] == protocol and row["candidate"] == control_name)
        control_hours = control["ensemble_rmse_by_utc_hour"]
        summary[protocol] = {}
        for row in rows:
            if row["protocol"] != protocol or row["candidate"] == control_name:
                continue
            deltas = {hour: kaggle_constants_estimate(rmse) - kaggle_constants_estimate(control_hours[hour])
                      for hour, rmse in row["ensemble_rmse_by_utc_hour"].items()}
            estimate = kaggle_constants_estimate(row["ensemble_rmse_kaggle_hours"])
            summary[protocol][row["candidate"]] = {
                "delta_kaggle_estimate_by_utc_hour": deltas,
                "kaggle_estimate_kaggle_hours": estimate,
                "delta_kaggle_estimate_kaggle_hours":
                    estimate - kaggle_constants_estimate(control["ensemble_rmse_kaggle_hours"])}
    return summary


def fit_lambda(prediction, base, truth, times, by_regime=False):
    """Factor por variable de la correccion de la red: calibrada = base + lambda * (prediccion - base).

    Minimos cuadrados en las horas que evalua Kaggle, con penalizacion hacia 1, como fit_lambda de la
    PR #18. Con by_regime hay un factor para las 00 UTC (fila 0) y otro para el resto (fila 1)."""
    utc = hours(times)
    correction = prediction.astype(np.float64) - base
    wanted = truth.astype(np.float64) - base
    regimes = [utc == 0, utc != 0] if by_regime else [np.ones(len(utc), bool)]
    weights = np.ones((len(regimes), len(VARS)))
    for index, mask in enumerate(regimes):
        mask = mask & np.isin(utc, KAGGLE_UTC_HOURS)
        if mask.sum() < LAMBDA_CALIBRATION["minimum_hours_per_regime"]:
            continue
        denominator = (correction[mask] ** 2).sum((0, 1, 2))
        numerator = (correction[mask] * wanted[mask]).sum((0, 1, 2))
        penalty = LAMBDA_CALIBRATION["shrink_to_one"] * denominator
        fitted = np.divide(numerator + penalty, denominator + penalty, out=np.ones(len(VARS)),
                           where=denominator > 1e-12)
        weights[index] = np.clip(fitted, LAMBDA_CALIBRATION["lambda_min"], LAMBDA_CALIBRATION["lambda_max"])
    return weights


def apply_lambda(prediction, base, times, weights):
    """Aplica los factores de fit_lambda: una fila para todas las horas, o dos (00 UTC y resto)."""
    rows = (hours(times) != 0).astype(int) if len(weights) == 2 else np.zeros(len(times), int)
    factors = np.asarray(weights, dtype=np.float64)[rows][:, None, None, :]
    return (base + (prediction.astype(np.float64) - base) * factors).astype(np.float32)


def lambda_calibration(fit, evaluation, reference):
    """Ajusta lambda en la brecha del protocolo y lo evalua en su validacion.

    fit y evaluation: {"prediction", "base", "truth", "times"} del ensemble. La brecha de B (del 1 al
    15 de junio) no se usa para entrenar ni para elegir la epoca, asi que la validacion sigue limpia.
    Un entrenamiento final usaria los factores de B, ajustados con modelos que no vieron junio."""
    evaluated = np.isin(hours(evaluation["times"]), KAGGLE_UTC_HOURS)

    def scores(prediction):
        values = metric(prediction, evaluation["truth"], reference)
        kaggle_rmse = metric(prediction[evaluated], evaluation["truth"][evaluated], reference)["rmse"]
        return {"local_score": values["local_score"], "rmse": values["rmse"],
                "kaggle_estimate_kaggle_hours": kaggle_constants_estimate(kaggle_rmse)}

    raw = scores(evaluation["prediction"].astype(np.float32))
    result = {"raw": raw}
    for name, by_regime in (("lambda_global", False), ("lambda_00_resto", True)):
        weights = fit_lambda(fit["prediction"], fit["base"], fit["truth"], fit["times"], by_regime)
        calibrated = scores(apply_lambda(evaluation["prediction"], evaluation["base"], evaluation["times"], weights))
        result[name] = {"lambda": {regime: dict(zip(VARS, map(float, row))) for regime, row
                                   in zip(("00_utc", "resto") if by_regime else ("todas",), weights)},
                        **calibrated,
                        "delta_local_score": calibrated["local_score"] - raw["local_score"],
                        "delta_kaggle_estimate_kaggle_hours":
                            calibrated["kaggle_estimate_kaggle_hours"] - raw["kaggle_estimate_kaggle_hours"]}
    return result


def calibration_summary(rows):
    """Por protocolo con brecha y candidato: cuanto cambia lambda el ensemble, con mejor y ultima epoca."""
    summary = {}
    for row in rows:
        if not row.get("lambda_calibration"):
            continue
        block = summary.setdefault(row["protocol"], {})
        block[row["candidate"]] = {
            epoch: {variant: {key: values[key] for key in ("lambda", "delta_local_score", "delta_kaggle_estimate_kaggle_hours")}
                    for variant, values in row["lambda_calibration"][epoch].items() if variant != "raw"}
            for epoch in ("best_epoch", "last_epoch") if row["lambda_calibration"].get(epoch)}
    return summary


def snapshot_ensembles(sums, seed_scores, plan, seed_count, target, reference):
    """Ensemble de semillas de cada instantanea y, por tipo de pesos, el de todas sus epocas juntas."""
    variants = []

    def add(name, kind, epochs, total, count, individual):
        values = metric((total / count).astype(np.float32), target, reference)
        variants.append({"variant": name, "weights": kind, "epochs": list(epochs),
                         "ensemble_score": values["local_score"], "ensemble_rmse": values["rmse"],
                         "kaggle_constants_estimate": kaggle_constants_estimate(values["rmse"]),
                         "individual_scores": individual,
                         "mean_individual": float(np.mean(individual)) if individual else None})

    for kind in SNAPSHOT_KINDS:
        names = [snapshot_name(kind, epoch) for epoch in plan["epochs"]]
        for epoch, name in zip(plan["epochs"], names):
            add(name, kind, [epoch], sums[name], seed_count, seed_scores[name])
        if len(names) > 1:
            # Promedio de predicciones de todas las instantaneas de cada semilla (snapshot ensemble).
            add(f"{kind}_multi", kind, plan["epochs"], sum(sums[name] for name in names),
                seed_count * len(names), None)
    return variants


def snapshot_summary(rows, names, protocols):
    """Por candidato: score de cada instantanea por protocolo, su media y la diferencia frente a los
    pesos crudos de la ultima epoca, que es lo que hace hoy el entrenamiento final."""
    summary = {}
    for name in names:
        candidate_rows = [row for row in rows if row["candidate"] == name]
        by_protocol = {row["protocol"]: {variant["variant"]: variant for variant in row["snapshot_variants"]}
                       for row in candidate_rows}
        plan = candidate_rows[0]["snapshot_plan"]
        reference_name = snapshot_name("raw", plan["epochs"][-1])
        variants = {}
        for variant in by_protocol[protocols[0]]:
            scores = {protocol: by_protocol[protocol][variant]["ensemble_score"] for protocol in protocols}
            deltas = {protocol: scores[protocol] - by_protocol[protocol][reference_name]["ensemble_score"]
                      for protocol in protocols}
            variants[variant] = {"ensemble_score": scores, "mean_ensemble_score": float(np.mean(list(scores.values()))),
                                 "kaggle_constants_estimate": {protocol: by_protocol[protocol][variant]["kaggle_constants_estimate"]
                                                               for protocol in protocols},
                                 "delta_vs_reference": deltas,
                                 "better_than_reference_in_all_protocols": all(delta > 0 for delta in deltas.values())}
        # Comprobacion: los pesos crudos de la ultima epoca son los de checkpoint_last.pt.
        matches = {row["protocol"]: (abs(by_protocol[row["protocol"]][reference_name]["ensemble_score"]
                                         - row["last_epoch_ensemble_score"]) < 1e-6
                                     if row["last_epoch_ensemble_score"] is not None else None)
                   for row in candidate_rows}
        summary[name] = {"plan": plan, "reference_variant": reference_name,
                         "reference_matches_last_epoch_ensemble": matches,
                         "ranking": sorted(variants, key=lambda variant: variants[variant]["mean_ensemble_score"],
                                           reverse=True),
                         "variants": variants}
    return summary


def candidate_config(name, candidate_set="generalizacion", epochs=25):
    builder, _ = CANDIDATE_SETS[candidate_set]
    matches = [config for config in builder(epochs) if config["name"] == name]
    require(len(matches) == 1, f"Candidato {name} no existe en el conjunto {candidate_set}")
    return matches[0]


def run_generalization_suite(data_dir, save_dir, engine_sha, *, candidates=None, seeds=(0, 1, 2),
                             protocols=("A_estandar", "B_brecha"), epochs=25, batch_size=32,
                             inference_batch_size=128, resume=True, generate_csv=True, device=None,
                             candidate_set="generalizacion"):
    """Compara hipotesis como ensembles de semillas en dos protocolos temporales.

    A_estandar reproduce el corte del starter. B_brecha entrena hasta mayo y valida la segunda
    quincena de junio para medir cuanto se degrada cada hipotesis con un salto temporal.
    Se selecciona por el promedio entre protocolos del score del ensemble; el manifiesto usa los
    checkpoints del protocolo A, entrenados con la data mas cercana al test.
    """
    require(device is not None or torch.cuda.is_available(), "Esta bateria requiere una GPU CUDA; no ejecutarla en CPU")
    require(epochs >= 2 and batch_size > 0 and inference_batch_size > 0, "Configuracion numerica invalida")
    require(len(seeds) >= 2 and len(set(seeds)) == len(seeds) and 0 in seeds,
            "Usar al menos dos semillas distintas, incluyendo 0")
    protocols = list(protocols)
    require(len(set(protocols)) == len(protocols) and all(name in PROTOCOLS for name in protocols)
            and "A_estandar" in protocols, f"Protocolos validos: {list(PROTOCOLS)}; A_estandar es obligatorio")
    require(candidate_set in CANDIDATE_SETS, f"Conjuntos validos: {list(CANDIDATE_SETS)}")
    builder, control_name = CANDIDATE_SETS[candidate_set]
    configs = builder(epochs)
    if candidates is not None:
        unknown = set(candidates) - {config["name"] for config in configs}
        require(not unknown, f"Candidatos desconocidos: {sorted(unknown)}")
        configs = [config for config in configs if config["name"] in candidates]
    require(any(config["name"] == control_name for config in configs), f"Incluir {control_name} como control")
    plans = ({config["name"]: snapshot_plan(config["epochs"]) for config in configs}
             if candidate_set in SNAPSHOT_SETS else None)
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    specification = {"kind": "generalization_suite", "candidate_set": candidate_set, "control": control_name,
                     "engine_sha256": engine_sha, "data_sha256": data["hashes"],
                     "candidates": configs, "seeds": list(seeds), "protocols": {name: PROTOCOLS[name] for name in protocols},
                     "batch_size": batch_size, "inference_batch_size": inference_batch_size,
                     "selection": "mean_ensemble_local_skill_across_protocols", "window_policy": WINDOW_POLICY}
    if plans:   # solo se agrega con instantaneas, para no cambiar la firma de las baterias anteriores
        specification["snapshot_plans"] = plans
    if candidate_set in CALIBRATION_SETS:   # idem: solo en los conjuntos que miden lambda
        specification["lambda_calibration"] = LAMBDA_CALIBRATION
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = Path(save_dir).resolve() / f"{candidate_set}_{signature}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    save_json(suite_dir / "estado.json", {"status": "running"})
    total = len(configs) * len(seeds) * len(protocols)
    print(f"Dispositivo: {device} | {total} entrenamientos ({len(configs)} candidatos x {len(seeds)} semillas x {len(protocols)} protocolos)", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    started = time.perf_counter()
    window_cache = {}   # (lookback, lead) -> ventanas; cada candidato usa la suya
    rows = []
    for protocol in protocols:
        split = PROTOCOLS[protocol]
        training, validation, cpu_context, reference = prepare_context(data, split["cutoff"], split["validation_start"])
        target = data["Y"][validation]
        # Brecha: horas entre el corte y la validacion (del 1 al 15 de junio en B). No entrenan ni eligen
        # epoca; con CALIBRATION_SETS ajustan lambda, que despues se evalua en la validacion.
        gap = ~training & ~validation
        calibrate = candidate_set in CALIBRATION_SETS and bool(gap.any())
        save_json(suite_dir / protocol / "datos.json", {**split, "training_hours": int(training.sum()),
                   "validation_hours": int(validation.sum()), "unused_hours": int((~training & ~validation).sum()),
                   "climatology_rmse_validation": dict(zip(VARS, map(float, reference)))})
        for base_config in configs:
            window_key = config_windows(base_config)
            if window_key not in window_cache:
                window_cache[window_key] = make_windows(data["X"], data["times"], *window_key)
            windows = window_cache[window_key]
            seed_rows, members, ensemble = [], [], None
            cumulative = []   # ensemble con las primeras k semillas: cuanto aporta cada semilla extra
            last_ensemble, last_available = None, True
            plan = plans[base_config["name"]] if plans else None
            snapshot_sums, snapshot_seed_scores = {}, {}   # por instantanea: suma de predicciones y scores
            gap_sums, calibration_base = {"best": None, "last": None}, None   # solo con calibrate
            for seed in seeds:
                config = {**base_config, "name": f"{base_config['name']}_seed{seed}", "seed": int(seed)}
                print(f"[{protocol}] {config['name']} ({config['epochs']} epocas)", flush=True)
                report, prediction = train_candidate(config, data, (training, validation), cpu_context, reference,
                        windows, suite_dir / protocol / config["name"], device, config["epochs"], batch_size,
                        inference_batch_size, split["cutoff"], engine_sha, resume, snapshots=plan)
                values = metric(prediction, target, reference)
                # Score de la ultima epoca: indica si un entrenamiento final con epocas fijas
                # (sin validacion para elegir la mejor) perderia mucho frente a la mejor epoca.
                history = json.loads((suite_dir / protocol / config["name"] / "historial.json").read_text(encoding="utf-8"))
                seed_rows.append({"seed": int(seed), "local_score": values["local_score"], "rmse": values["rmse"],
                                  "best_epoch": report["best_epoch"], "last_epoch_score": history[-1]["local_score"],
                                  "training_seconds": report["elapsed_seconds"]})
                members.append({"checkpoint": f"{protocol}/{config['name']}/checkpoint.pt", "weight": 1.0 / len(seeds),
                                "sha256": report["checkpoint_sha256"]})
                ensemble = prediction.astype(np.float64) if ensemble is None else ensemble + prediction
                del prediction
                if len(seed_rows) >= 2:
                    partial = metric((ensemble / len(seed_rows)).astype(np.float32), target, reference)
                    cumulative.append({"seeds": [row["seed"] for row in seed_rows],
                                       "local_score": partial["local_score"],
                                       "kaggle_constants_estimate": kaggle_constants_estimate(partial["rmse"])})
                if calibrate:
                    # Prediccion de la mejor epoca en la brecha, para ajustar lambda.
                    best_model, best_context, _ = load_candidate(suite_dir / protocol / config["name"] / "checkpoint.pt",
                                                                 device)
                    if calibration_base is None:
                        calibration_base = {
                            "gap": predict_base(best_model, windows[gap], data["times"][gap], best_context,
                                                device, inference_batch_size),
                            "validation": predict_base(best_model, windows[validation], data["times"][validation],
                                                       best_context, device, inference_batch_size)}
                    gap_prediction = predict(best_model, windows[gap], data["times"][gap], best_context,
                                             device, inference_batch_size)
                    del best_model, best_context
                    gap_sums["best"] = (gap_prediction.astype(np.float64) if gap_sums["best"] is None
                                        else gap_sums["best"] + gap_prediction)
                    del gap_prediction
                # Ensemble de ultimas epocas: lo que daria un entrenamiento final con epocas fijas.
                last_path = suite_dir / protocol / config["name"] / "checkpoint_last.pt"
                if last_available and last_path.is_file():
                    last_model, last_context, _ = load_candidate(last_path, device)
                    last_prediction = predict(last_model, windows[validation], data["times"][validation],
                                              last_context, device, inference_batch_size)
                    if calibrate:
                        gap_prediction = predict(last_model, windows[gap], data["times"][gap], last_context,
                                                 device, inference_batch_size)
                        gap_sums["last"] = (gap_prediction.astype(np.float64) if gap_sums["last"] is None
                                            else gap_sums["last"] + gap_prediction)
                        del gap_prediction
                    del last_model, last_context
                    last_ensemble = (last_prediction.astype(np.float64) if last_ensemble is None
                                     else last_ensemble + last_prediction)
                    del last_prediction
                else:
                    last_available = False
                if plan is not None:
                    for name, entry in report["snapshots"]["files"].items():
                        snapshot_model, snapshot_context, _ = load_candidate(
                            suite_dir / protocol / config["name"] / entry["checkpoint"], device)
                        snapshot_prediction = predict(snapshot_model, windows[validation], data["times"][validation],
                                                      snapshot_context, device, inference_batch_size)
                        del snapshot_model, snapshot_context
                        snapshot_seed_scores.setdefault(name, []).append(
                            metric(snapshot_prediction, target, reference)["local_score"])
                        if name in snapshot_sums:
                            snapshot_sums[name] += snapshot_prediction
                        else:
                            snapshot_sums[name] = snapshot_prediction.astype(np.float64)
                        del snapshot_prediction
                    gc.collect()
                    torch.cuda.empty_cache()
            ensemble_values = metric((ensemble / len(seeds)).astype(np.float32), target, reference)
            # Sesgo medio del ensemble en la validacion: muestra si el cambio de estacion deja un error
            # sistematico (bateria "estacional"). Informativo; no cambia la seleccion.
            bias_fields = {"ensemble_mean_error": mean_error(ensemble / len(seeds), target)}
            if last_available and last_ensemble is not None:
                bias_fields["last_epoch_ensemble_mean_error"] = mean_error(last_ensemble / len(seeds), target)
            hourly = (hourly_errors(ensemble / len(seeds), target, data["times"][validation], reference)
                      if candidate_set in HOURLY_SETS else None)
            calibration = None
            if calibrate:
                fit = {"base": calibration_base["gap"], "truth": data["Y"][gap], "times": data["times"][gap]}
                evaluation = {"base": calibration_base["validation"], "truth": target, "times": data["times"][validation]}
                calibration = {"fit_period_utc": [split["cutoff"], split["validation_start"]],
                               "fit_hours": int(gap.sum()), "settings": LAMBDA_CALIBRATION,
                               "best_epoch": lambda_calibration({**fit, "prediction": gap_sums["best"] / len(seeds)},
                                   {**evaluation, "prediction": ensemble / len(seeds)}, reference),
                               "last_epoch": (lambda_calibration({**fit, "prediction": gap_sums["last"] / len(seeds)},
                                   {**evaluation, "prediction": last_ensemble / len(seeds)}, reference)
                                   if last_available and last_ensemble is not None and gap_sums["last"] is not None
                                   else None)}
                # Sin lambda debe dar exactamente el ensemble de la mejor epoca.
                require(abs(calibration["best_epoch"]["raw"]["local_score"] - ensemble_values["local_score"]) < 1e-6,
                        "La calibracion no reproduce el ensemble")
                del fit, evaluation
            del ensemble, gap_sums, calibration_base
            snapshot_variants = (snapshot_ensembles(snapshot_sums, snapshot_seed_scores, plan, len(seeds), target, reference)
                                 if plan is not None else None)
            del snapshot_sums
            last_values = (metric((last_ensemble / len(seeds)).astype(np.float32), target, reference)
                           if last_available and last_ensemble is not None else None)
            del last_ensemble
            individual = np.array([row["local_score"] for row in seed_rows])
            rows.append({"protocol": protocol, "candidate": base_config["name"],
                         "ensemble_score": ensemble_values["local_score"], "ensemble_rmse": ensemble_values["rmse"],
                         "ensemble_skill_by_variable": ensemble_values["skill_by_variable"],
                         "kaggle_constants_estimate": kaggle_constants_estimate(ensemble_values["rmse"]),
                         **bias_fields,
                         "mean_individual": float(individual.mean()), "std_individual": float(individual.std(ddof=1)),
                         "mean_last_epoch_individual": float(np.mean([row["last_epoch_score"] for row in seed_rows])),
                         "cumulative_ensemble": cumulative,
                         "last_epoch_ensemble_score": last_values["local_score"] if last_values else None,
                         "last_epoch_ensemble_rmse": last_values["rmse"] if last_values else None,
                         "last_epoch_kaggle_constants_estimate": (kaggle_constants_estimate(last_values["rmse"])
                                                                  if last_values else None),
                         "seeds": seed_rows, "training_seconds": sum(row["training_seconds"] for row in seed_rows),
                         "config": base_config, "members": members,
                         **({"snapshot_plan": plan, "snapshot_variants": snapshot_variants} if plan is not None else {}),
                         **({"lambda_calibration": calibration} if calibration else {}),
                         **(hourly or {})})
            save_json(suite_dir / "comparacion_parcial.json", rows)
        del cpu_context
        gc.collect()

    for protocol in protocols:
        control = next(row for row in rows if row["protocol"] == protocol and row["candidate"] == control_name)
        for row in rows:
            if row["protocol"] == protocol:
                row["control"] = control_name
                row["delta_ensemble_vs_control"] = row["ensemble_score"] - control["ensemble_score"]
                row["delta_mean_vs_control"] = row["mean_individual"] - control["mean_individual"]
    names = [config["name"] for config in configs]
    overall = {name: float(np.mean([row["ensemble_score"] for row in rows if row["candidate"] == name])) for name in names}
    ranking_names = sorted(names, key=overall.get, reverse=True)
    # Promedio entre protocolos del ensemble de ultimas epocas: criterio para elegir la receta del
    # entrenamiento final (sin validacion). Informativo; no cambia la seleccion por mejor epoca.
    overall_last = {name: (float(np.mean([row["last_epoch_ensemble_score"] for row in rows if row["candidate"] == name]))
                           if all(row["last_epoch_ensemble_score"] is not None for row in rows if row["candidate"] == name)
                           else None) for name in names}
    final_recipe_ranking = sorted([name for name in names if overall_last[name] is not None],
                                  key=overall_last.get, reverse=True)
    # Instantaneas: que epoca fija (cruda o EMA) daria el mejor entrenamiento final. Informativo.
    snapshot_comparison = snapshot_summary(rows, names, protocols) if plans else None
    snapshot_fields = {"snapshot_comparison": snapshot_comparison} if snapshot_comparison else {}
    # Corrida: en que horas UTC gana o pierde cada candidato frente al control. Informativo.
    if candidate_set in HOURLY_SETS:
        snapshot_fields["hourly_comparison"] = hourly_summary(rows, control_name, protocols)
    # Calibracion lambda: cuanto cambia cada ensemble al escalar la correccion de la red. Informativo.
    if candidate_set in CALIBRATION_SETS:
        snapshot_fields["calibration_comparison"] = calibration_summary(rows)
    save_json(suite_dir / "comparacion.json", {"overall_mean_ensemble_score": overall, "ranking": ranking_names,
                                                "overall_mean_last_epoch_ensemble_score": overall_last,
                                                "final_recipe_ranking": final_recipe_ranking, **snapshot_fields,
                                                "rows": rows})
    ranking = pd.DataFrame([{"protocol": row["protocol"], "candidate": row["candidate"],
                             "ensemble_score": row["ensemble_score"], "delta_ensemble_vs_control": row["delta_ensemble_vs_control"],
                             "last_epoch_ensemble_score": row["last_epoch_ensemble_score"],
                             "mean_individual": row["mean_individual"], "std_individual": row["std_individual"],
                             "mean_last_epoch_individual": row["mean_last_epoch_individual"],
                             "kaggle_constants_estimate": row["kaggle_constants_estimate"],
                             "training_seconds": row["training_seconds"],
                             **{f"RMSE_{key}": value for key, value in row["ensemble_rmse"].items()}} for row in rows])
    ranking.to_csv(suite_dir / "comparacion.csv", index=False)
    selected = ranking_names[0]
    selected_row = next(row for row in rows if row["protocol"] == "A_estandar" and row["candidate"] == selected)
    manifest = {"version": 1, "selected_candidate": f"{selected}_ensemble", "aggregation": "weighted_mean",
                "members": selected_row["members"], "local_score": selected_row["ensemble_score"],
                "criterion": "mean_ensemble_local_skill_across_protocols", "protocols": protocols,
                "cutoff_utc": PROTOCOLS["A_estandar"]["cutoff"], "engine_sha256": engine_sha,
                "variables": VARS, "window_policy": WINDOW_POLICY}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status = {"generated": False}
    if generate_csv:
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
    by_protocol = {protocol: {row["candidate"]: {"ensemble_score": row["ensemble_score"],
                                                 "delta_ensemble_vs_control": row["delta_ensemble_vs_control"],
                                                 "mean_individual": row["mean_individual"],
                                                 "std_individual": row["std_individual"],
                                                 "mean_last_epoch_individual": row["mean_last_epoch_individual"],
                                                 "last_epoch_ensemble_score": row["last_epoch_ensemble_score"],
                                                 "last_epoch_kaggle_constants_estimate": row["last_epoch_kaggle_constants_estimate"],
                                                 "cumulative_ensemble": row["cumulative_ensemble"],
                                                 "ensemble_rmse": row["ensemble_rmse"],
                                                 "last_epoch_ensemble_rmse": row["last_epoch_ensemble_rmse"],
                                                 "kaggle_constants_estimate": row["kaggle_constants_estimate"]}
                              for row in rows if row["protocol"] == protocol} for protocol in protocols}
    summary = {"status": "completed", "kind": "generalization_suite", "candidate_set": candidate_set,
               "control": control_name, "selected_candidate": manifest["selected_candidate"],
               "selected_protocol_A_score": selected_row["ensemble_score"],
               "selected_protocol_A_kaggle_constants_estimate": selected_row["kaggle_constants_estimate"],
               "overall_mean_ensemble_score": overall,
               "overall_mean_last_epoch_ensemble_score": overall_last, "final_recipe_ranking": final_recipe_ranking,
               **snapshot_fields, "by_protocol": by_protocol, "members": manifest["members"],
               "seeds": list(seeds), "epochs_base": epochs, "quick_run": epochs == 2,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    save_json(suite_dir / "estado.json", {"status": "completed", "selected_candidate": manifest["selected_candidate"]})
    print(ranking.to_string(index=False), flush=True)
    print("Promedio entre protocolos (ensemble):", json.dumps(overall), flush=True)
    print("Promedio entre protocolos (ensemble de ultimas epocas):", json.dumps(overall_last), flush=True)
    print("Seleccion:", manifest["selected_candidate"], "| Score A:", selected_row["ensemble_score"], flush=True)
    for protocol, block in snapshot_fields.get("hourly_comparison", {}).items():
        table = pd.DataFrame({name: values["delta_kaggle_estimate_by_utc_hour"] for name, values in block.items()})
        print(f"[{protocol}] Diferencia frente al control por hora UTC (estimacion Kaggle, positiva = mejor):", flush=True)
        print(table.to_string(), flush=True)
        print(f"[{protocol}] En las horas que evalua Kaggle, agrupadas:",
              {name: round(values["delta_kaggle_estimate_kaggle_hours"], 5) for name, values in block.items()}, flush=True)
    for protocol, block in snapshot_fields.get("calibration_comparison", {}).items():
        table = pd.DataFrame([{"candidato": name, "epoca": epoch, "variante": variant,
                               "delta_score_local": values["delta_local_score"],
                               "delta_horas_kaggle": values["delta_kaggle_estimate_kaggle_hours"]}
                              for name, by_epoch in block.items() for epoch, variants in by_epoch.items()
                              for variant, values in variants.items()])
        print(f"[{protocol}] Calibracion lambda ajustada en la brecha (positiva = mejor):", flush=True)
        print(table.to_string(index=False), flush=True)
    for name, block in (snapshot_comparison or {}).items():
        table = pd.DataFrame([{"variante": variant, **block["variants"][variant]["ensemble_score"],
                               "media": block["variants"][variant]["mean_ensemble_score"],
                               "mejor_que_referencia_en_todos": block["variants"][variant]["better_than_reference_in_all_protocols"]}
                              for variant in block["ranking"]])
        print(f"Instantaneas de {name} (referencia: {block['reference_variant']}, la ultima epoca):", flush=True)
        print(table.to_string(index=False), flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "ranking": ranking, "manifest": manifest, "rows": rows}


# === ENTRENAMIENTO FINAL: todo el train, epocas fijas, sin validacion. Requiere decision de Daniel (DEF-08). ===
FINAL_CUTOFF = "2024070100"   # posterior a la ultima hora de train: usa del 18 de febrero al 30 de junio


def train_final_candidate(config, data, training, cpu_context, windows, folder, device, epochs,
                          batch_size, cutoff, engine_sha, resume, snapshots=None):
    """Igual optimizador, scheduler, perdida y orden de lotes que train_candidate, pero sin validacion:
    entrena las epocas indicadas y conserva el estado de la ultima epoca.

    Con snapshots (plan de snapshot_plan), el schedule sigue siendo el de `epochs`, pero se detiene
    en la ultima epoca del plan y guarda pesos crudos y EMA en cada epoca del plan, como la bateria
    "epoca". Las epocas previas a la detencion son identicas a las de un final completo.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report_path, checkpoint_path = folder / "metricas.json", folder / "checkpoint.pt"
    require(snapshots is None or snapshots["schedule_epochs"] == epochs, "Plan de instantaneas de otro schedule")
    completed = epochs if snapshots is None else snapshots["epochs"][-1]
    if resume and report_path.is_file() and checkpoint_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("status") == "completed" and report.get("config") == config
                and report.get("epochs_completed") == completed and report.get("engine_sha256") == engine_sha
                and report.get("data_sha256") == data["hashes"] and report.get("cutoff_utc") == cutoff
                and report.get("batch_size") == batch_size and report.get("checkpoint_sha256") == sha256(checkpoint_path)
                and snapshots_valid(report, snapshots, folder)):
            print(f"Reutilizando entrenamiento final completo: {config['name']}", flush=True)
            return report
    # Bateria "estacional": como en train_candidate, con el corte del final.
    cpu_context = candidate_context(config, data, training, cpu_context, cutoff)
    sample_weights = (recency_weights(data["times"], training, cutoff, config["recency_days"])
                      if config.get("recency_days") else None)
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = make_model(config, cpu_context, device)
    context = gpu_context(cpu_context, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["max_lr"], weight_decay=config.get("weight_decay", 1e-4))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config["max_lr"],
                  total_steps=epochs * math.ceil(int(training.sum()) / batch_size))
    order = np.where(training)[0]
    ema = (ParameterEMA(model, snapshots["ema_horizon_epochs"] * math.ceil(int(training.sum()) / batch_size))
           if snapshots else None)
    snapshot_files = {}
    history, started = [], time.perf_counter()
    save_json(report_path, {"status": "running", "config": config})
    for epoch in range(completed):
        model.train()
        np.random.shuffle(order)
        weighted_loss, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            indexes = order[start:start + batch_size]
            x, h = prepare_batch(windows[indexes], data["times"][indexes], context, device)
            base, scale = target_base(model, x, h, context)
            target = (torch.tensor(data["Y"][indexes], dtype=torch.float32, device=device) - base) / scale
            weights = (torch.tensor(sample_weights[indexes], device=device) if sample_weights is not None
                       else None)
            loss = training_loss(model(x, h.float()), target, scale, config["loss"], weights)
            require(bool(torch.isfinite(loss).item()), "Perdida no finita")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            if ema is not None and epoch >= snapshots["ema_start_epoch"]:
                ema.update(model)
            weighted_loss += float(loss.item()) * len(indexes)
            seen += len(indexes)
        history.append({"epoch": epoch + 1, "mean_training_loss": weighted_loss / seen,
                        "elapsed_seconds": time.perf_counter() - started})
        save_json(folder / "historial.json", history)
        if snapshots and epoch + 1 in snapshots["epochs"]:
            snapshot_files.update(save_snapshots(folder, model, ema, cpu_context, config, epoch + 1, float("nan"),
                                                 engine_sha, data["hashes"], cutoff))
        print(f"{config['name']} | final | epoca {epoch + 1:02d}/{epochs} | perdida {weighted_loss / seen:.4f}", flush=True)
    temporary = checkpoint_path.with_suffix(".tmp")
    torch.save(checkpoint_payload(model, cpu_context, config, completed, float("nan"), engine_sha, data["hashes"], cutoff),
               temporary)
    temporary.replace(checkpoint_path)
    report = {"status": "completed", "config": config, "epochs_completed": completed, "batch_size": batch_size,
              "selection": "last_epoch_fixed" if snapshots is None else "fixed_epoch_snapshots",
              "training_hours": int(training.sum()),
              "final_training_loss": history[-1]["mean_training_loss"],
              "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
              "engine_sha256": engine_sha, "data_sha256": data["hashes"], "cutoff_utc": cutoff,
              "checkpoint_sha256": sha256(checkpoint_path), "elapsed_seconds": time.perf_counter() - started}
    if snapshots:
        report["snapshots"] = {"plan": snapshots, "files": snapshot_files}
    save_json(report_path, report)
    del model, optimizer, schedule, context, ema
    gc.collect()
    torch.cuda.empty_cache()
    return report


def run_final_fit(data_dir, save_dir, engine_sha, *, candidate_name="gfs_bias_wide_long",
                  candidate_set="generalizacion", seeds=(0, 1, 2), epochs=25, batch_size=32,
                  inference_batch_size=128, resume=True, generate_csv=True, device=None,
                  snapshot_epochs=None, snapshot_weights="raw"):
    """Reentrena un candidato con todo el train (hasta el 30 de junio) y epocas fijas, y genera su CSV.

    No hay validacion: el numero de epocas es el del candidato (por ejemplo 50 para gfs_bias_wide_long)
    y se conserva la ultima epoca. Usar mean_last_epoch_individual de las baterias para comprobar
    que la ultima epoca no pierde mucho frente a la mejor. No reemplaza la evidencia de validacion.

    snapshot_epochs (por ejemplo [30]) detiene cada semilla en esas epocas del mismo schedule y arma
    el ensemble con sus instantaneas: semillas x epocas, con pesos crudos (snapshot_weights="raw") o
    EMA ("ema"). Las epocas se eligen antes con la bateria "epoca". None conserva la ultima epoca.
    """
    require(device is not None or torch.cuda.is_available(), "El entrenamiento final requiere una GPU CUDA")
    require(len(seeds) >= 1 and len(set(seeds)) == len(seeds), "Semillas invalidas")
    require(snapshot_weights in SNAPSHOT_KINDS, f"snapshot_weights admitidos: {SNAPSHOT_KINDS}")
    require(snapshot_epochs is not None or snapshot_weights == "raw", "snapshot_weights='ema' requiere snapshot_epochs")
    config_base = candidate_config(candidate_name, candidate_set, epochs)
    plan = snapshot_plan(config_base["epochs"], snapshot_epochs) if snapshot_epochs is not None else None
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    training, _, cpu_context, _ = prepare_context(data, FINAL_CUTOFF, final=True)
    require(bool(training.all()), "El entrenamiento final debe usar todas las horas de train")
    specification = {"kind": "final_fit", "candidate": config_base, "candidate_set": candidate_set,
                     "seeds": list(seeds), "cutoff_utc": FINAL_CUTOFF, "engine_sha256": engine_sha,
                     "data_sha256": data["hashes"], "batch_size": batch_size, "window_policy": WINDOW_POLICY}
    if plan is not None:   # solo se agrega con instantaneas, para no cambiar la firma de los finales anteriores
        specification["selection"] = {"weights": snapshot_weights, "plan": plan}
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = Path(save_dir).resolve() / f"final_{candidate_name}_{signature}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    print(f"Entrenamiento final: {candidate_name} | {len(seeds)} semillas x {config_base['epochs']} epocas | "
          f"{int(training.sum())} horas de train", flush=True)
    if plan is not None:
        print(f"Instantaneas {snapshot_weights} en las epocas {plan['epochs']}; cada semilla se detiene en la "
              f"epoca {plan['epochs'][-1]} del schedule de {config_base['epochs']}", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    started = time.perf_counter()
    windows = make_windows(data["X"], data["times"], *config_windows(config_base))
    members, reports = [], []
    for seed in seeds:
        config = {**config_base, "name": f"{candidate_name}_final_seed{seed}", "seed": int(seed)}
        report = train_final_candidate(config, data, training, cpu_context, windows, suite_dir / config["name"],
                                       device, config["epochs"], batch_size, FINAL_CUTOFF, engine_sha, resume,
                                       snapshots=plan)
        reports.append(report)
        if plan is None:
            members.append({"checkpoint": f"{config['name']}/checkpoint.pt", "weight": 1.0 / len(seeds),
                            "sha256": report["checkpoint_sha256"]})
        else:
            for snapshot_epoch in plan["epochs"]:
                entry = report["snapshots"]["files"][snapshot_name(snapshot_weights, snapshot_epoch)]
                members.append({"checkpoint": f"{config['name']}/{entry['checkpoint']}",
                                "weight": 1.0 / (len(seeds) * len(plan["epochs"])), "sha256": entry["sha256"]})
    manifest = {"version": 1, "selected_candidate": f"{candidate_name}_final_ensemble", "aggregation": "weighted_mean",
                "members": members, "local_score": None,
                "criterion": ("final_fit_fixed_epochs_no_validation" if plan is None
                              else f"final_fit_snapshot_{snapshot_weights}_no_validation"),
                "cutoff_utc": FINAL_CUTOFF, "engine_sha256": engine_sha, "variables": VARS,
                "window_policy": WINDOW_POLICY}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status = {"generated": False}
    if generate_csv:
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
    summary = {"status": "completed", "kind": "final_fit", "candidate": candidate_name, "candidate_set": candidate_set,
               "seeds": list(seeds), "epochs": config_base["epochs"], "training_hours": int(training.sum()),
               **({"selection": specification["selection"], "epochs_trained": plan["epochs"][-1]}
                  if plan is not None else {}),
               "cutoff_utc": FINAL_CUTOFF, "validation": None,
               "final_training_loss": {report["config"]["name"]: report["final_training_loss"] for report in reports},
               "members": members, "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "manifest": manifest}


# Campos que deben coincidir para unir finales: mismo candidato, datos, corte, lote y ventanas.
COMBINE_KEYS = ("candidate", "candidate_set", "cutoff_utc", "data_sha256", "batch_size", "window_policy")


def find_final_fit(save_dir, candidate_name, candidate_set, seeds, epochs=25):
    """Carpeta del final de ultima epoca de candidate_name con exactamente esas semillas, en save_dir.

    Exige la misma configuracion que candidate_config(candidate_name, candidate_set, epochs), asi que
    no confunde un final completo con uno de QUICK_RUN."""
    expected = candidate_config(candidate_name, candidate_set, epochs)
    matches = []
    for configuration in sorted(Path(save_dir).resolve().glob(f"final_{candidate_name}_*/configuracion.json")):
        specification = json.loads(configuration.read_text(encoding="utf-8"))
        if (specification.get("kind") == "final_fit" and "selection" not in specification
                and specification.get("candidate") == expected
                and specification.get("candidate_set") == candidate_set
                and specification.get("seeds") == list(seeds) and (configuration.parent / "seleccion.json").is_file()):
            matches.append(configuration.parent)
    require(len(matches) == 1, f"Se esperaba un final de {candidate_name} ({candidate_set}) con las semillas "
                               f"{list(seeds)} y hay {len(matches)}: {[str(path) for path in matches]}. "
                               "Indicar las carpetas con COMBINE_FINAL_DIRS")
    return matches[0]


def compare_submissions(combined_csv, sources, total_members):
    """Contrasta el CSV unido con la media ponderada de los CSV de cada final (deben coincidir hasta el
    redondeo a 3 decimales) y mide cuanto cambia frente a cada uno, en unidades y en constantes de Kaggle."""
    combined = pd.read_csv(combined_csv)[VARS].to_numpy(np.float64)
    available = [source for source in sources if (source["folder"] / "submission.csv").is_file()]
    result = {"sources_with_csv": [source["folder"].name for source in available]}
    if len(available) != len(sources):
        return result
    frames = {source["folder"].name: pd.read_csv(source["folder"] / "submission.csv")[VARS].to_numpy(np.float64)
              for source in available}
    blend = sum(frames[source["folder"].name] * len(source["manifest"]["members"]) / total_members for source in available)
    result["max_abs_difference_vs_weighted_csv_mean"] = dict(zip(VARS, map(float, np.abs(combined - blend).max(0))))
    result["rms_change_vs_source"] = {}
    for name, frame in frames.items():
        rms = np.sqrt(((combined - frame) ** 2).mean(0))
        result["rms_change_vs_source"][name] = {"rmse": dict(zip(VARS, map(float, rms))),
                                                "relative_to_kaggle_constants": dict(zip(VARS, map(float, rms / np.array(OFFICIAL_RMSE))))}
    return result


def combine_final_fits(data_dir, save_dir, engine_sha, suite_dirs, *, inference_batch_size=128,
                       generate_csv=True, device=None):
    """Une finales del mismo candidato con semillas distintas en un ensemble de pesos iguales por semilla.

    Equivale a un final con todas las semillas: cada semilla se entrena sola, con la misma
    configuracion, datos y corte. Copia los checkpoints a una carpeta nueva para que el manifiesto
    sea autocontenido (el producto carga esa carpeta) y genera el CSV con inference_from_manifest.
    Los finales pueden venir de motores distintos si sus checkpoints cargan con este; los hashes de
    origen quedan en la configuracion."""
    require(len(suite_dirs) >= 2, "Se necesitan al menos dos finales para unir")
    sources = []
    for folder in (Path(path).resolve() for path in suite_dirs):
        specification = json.loads((folder / "configuracion.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "seleccion.json").read_text(encoding="utf-8"))
        require(specification.get("kind") == "final_fit" and "selection" not in specification,
                f"Solo se unen finales de ultima epoca: {folder}")
        require(manifest["aggregation"] == "weighted_mean" and manifest["variables"] == VARS
                and manifest["window_policy"] == WINDOW_POLICY, f"Manifiesto incompatible: {folder}")
        require(len(manifest["members"]) == len(specification["seeds"]), f"Miembros y semillas no coinciden: {folder}")
        sources.append({"folder": folder, "specification": specification, "manifest": manifest})
    first = sources[0]["specification"]
    for source in sources[1:]:
        for key in COMBINE_KEYS:
            require(source["specification"].get(key) == first.get(key), f"Los finales difieren en {key}: {source['folder']}")
    seeds = [seed for source in sources for seed in source["specification"]["seeds"]]
    require(len(set(seeds)) == len(seeds), "Hay semillas repetidas entre los finales")
    data = load_official_data(data_dir)
    require(data["hashes"] == first["data_sha256"], "La data no coincide con la de los finales")
    candidate_name = first["candidate"]["name"]
    specification = {"kind": "final_combination", **{key: first[key] for key in COMBINE_KEYS}, "seeds": seeds,
                     "engine_sha256": engine_sha,
                     "sources": [{"suite": source["folder"].name, "seeds": source["specification"]["seeds"],
                                  "engine_sha256": source["specification"]["engine_sha256"]} for source in sources]}
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = Path(save_dir).resolve() / f"final_{candidate_name}_combinado_{signature}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    print(f"Uniendo {len(sources)} finales de {candidate_name}: {len(seeds)} semillas", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    started = time.perf_counter()
    total = sum(len(source["manifest"]["members"]) for source in sources)
    members = []
    for source in sources:
        for member in source["manifest"]["members"]:
            require(all(other["checkpoint"] != member["checkpoint"] for other in members), "Checkpoints con el mismo nombre")
            origin, destination = source["folder"] / member["checkpoint"], suite_dir / member["checkpoint"]
            require(sha256(origin) == member["sha256"], f"El checkpoint no coincide con su manifiesto: {origin}")
            if not (destination.is_file() and sha256(destination) == member["sha256"]):
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".tmp")
                shutil.copyfile(origin, temporary)
                temporary.replace(destination)
                require(sha256(destination) == member["sha256"], f"La copia no coincide: {destination}")
            for extra in ("metricas.json", "historial.json"):
                if (origin.parent / extra).is_file():
                    shutil.copyfile(origin.parent / extra, destination.parent / extra)
            members.append({"checkpoint": member["checkpoint"], "weight": 1.0 / total, "sha256": member["sha256"]})
    manifest = {"version": 1, "selected_candidate": f"{candidate_name}_final_ensemble", "aggregation": "weighted_mean",
                "members": members, "local_score": None, "criterion": "final_fit_fixed_epochs_no_validation",
                "cutoff_utc": first["cutoff_utc"], "engine_sha256": engine_sha, "variables": VARS,
                "window_policy": WINDOW_POLICY, "combined_from": specification["sources"]}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status, comparison = {"generated": False}, None
    if generate_csv:
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
        comparison = compare_submissions(suite_dir / "submission.csv", sources, total)
        if "max_abs_difference_vs_weighted_csv_mean" in comparison:
            require(max(comparison["max_abs_difference_vs_weighted_csv_mean"].values()) < 0.01,
                    "El CSV unido no coincide con la media de los CSV de cada final")
    summary = {"status": "completed", "kind": "final_combination", "candidate": candidate_name,
               "candidate_set": first["candidate_set"], "seeds": seeds, "members": members,
               "sources": specification["sources"], "cutoff_utc": first["cutoff_utc"], "validation": None,
               "comparison_with_sources": comparison, "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    print(json.dumps({key: summary[key] for key in ("seeds", "sources", "comparison_with_sources", "submission")},
                     indent=2), flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "manifest": manifest}


def submission_array(frame, evaluated_times):
    """CSV oficial -> (horas evaluadas, 70, 35, 4). load_official_data ya verifico el orden de los IDs."""
    expected = [f"{t}_{r:02d}_{c:02d}" for t in evaluated_times for r in range(70) for c in range(35)]
    require(frame["id"].astype(str).tolist() == expected, "IDs u orden distintos de sample_submission")
    return frame[VARS].to_numpy(np.float64).reshape(len(evaluated_times), 70, 35, len(VARS))


def climatology_diagnostic(data_dir, save_dir, submission_csv):
    """De que periodo sale la climatologia de sample_submission.csv. No entrena ni usa el Y del test.

    La pagina de datos dice que el sample esta lleno con la climatologia y que vale 0 en el test
    completo, asi que las constantes de la metrica son su RMSE. Se compara, por hora evaluada:
    - su variacion entre dias para cada pixel (una climatologia horaria no deberia variar);
    - su media con la climatologia de train (18 feb-30 jun), con la de junio y con la de marzo;
    - su media con la de submission_csv en los dias del test. A las 00 UTC el WRF parte de GFS y el
      modelo casi no se equivoca, asi que si el sample sale del periodo de test debe quedar mucho mas
      cerca de nuestra media que de la de train.
    Si el sample fuera la media del test por pixel y hora, el MSE de una prediccion se separa en el de
    su anomalia mas el cuadrado de su sesgo frente al sample: `rms_mean_difference_vs_submission` es
    ese sesgo. Usarlo en una submission es otra decision (DEF-08, de Daniel)."""
    data = load_official_data(data_dir)
    evaluated = [t for t in data["times_test"] if int(t[-2:]) in KAGGLE_UTC_HOURS]
    sample = submission_array(data["sample"], evaluated)
    ours = submission_array(pd.read_csv(submission_csv), evaluated)
    evaluated_hours, train_hours = hours(np.array(evaluated)), hours(data["times"])
    Y = data["Y"].astype(np.float64)
    periods = {"train": np.ones(len(train_hours), bool),
               "train_junio": data["times"] >= "2024060100",
               "train_marzo": (data["times"] >= "2024030100") & (data["times"] < "2024040100")}
    references = np.array(OFFICIAL_RMSE)

    def compare(a, b):
        difference = a - b
        rms = np.sqrt((difference ** 2).mean((0, 1)))
        return {"mean": dict(zip(VARS, map(float, difference.mean((0, 1))))),
                "rms": dict(zip(VARS, map(float, rms))),
                "rms_relative_to_kaggle_constants": dict(zip(VARS, map(float, rms / references)))}

    by_hour, squared = {}, {name: [] for name in ("submission", *periods)}
    for hour in KAGGLE_UTC_HOURS:
        days = evaluated_hours == hour
        sample_hour, ours_hour = sample[days], ours[days]
        sample_mean = sample_hour.mean(0)
        entry = {"days": int(days.sum()),
                 "sample_max_std_across_days": dict(zip(VARS, map(float, sample_hour.std(0).max((0, 1))))),
                 "sample_minus_submission_mean": compare(sample_mean, ours_hour.mean(0))}
        squared["submission"].append((sample_mean - ours_hour.mean(0)) ** 2)
        for name, mask in periods.items():
            climatology = Y[mask & (train_hours == hour)].mean(0)
            entry[f"sample_minus_{name}_climatology"] = compare(sample_mean, climatology)
            squared[name].append((sample_mean - climatology) ** 2)
        by_hour[f"{hour:02d}"] = entry
    overall = {name: dict(zip(VARS, map(float, np.sqrt(np.mean(values, axis=(0, 1, 2))))))
               for name, values in squared.items()}
    result = {"kind": "climatology_diagnostic", "submission_csv": str(submission_csv),
              "submission_sha256": sha256(submission_csv), "data_sha256": data["hashes"],
              "evaluated_hours": len(evaluated), "kaggle_constants": dict(zip(VARS, OFFICIAL_RMSE)),
              "rms_mean_difference_vs_submission": overall["submission"],
              "rms_mean_difference_vs_train_climatologies": {name: overall[name] for name in periods},
              "by_utc_hour": by_hour}
    folder = Path(save_dir).resolve() / "diagnostico_climatologia"
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "resumen.json", result)
    table = pd.DataFrame({"submission": overall["submission"], **{name: overall[name] for name in periods}}).T
    print("RMS de (media del sample por pixel y hora) - (media de cada referencia):")
    print(table.round(4).to_string())
    print("Resumen:", folder / "resumen.json", flush=True)
    return result


# === SESGO MEDIO: correccion aditiva del ensemble con checkpoints ya entrenados, sin reentrenar. ===
# En la bateria "estacional", el ensemble de hourly_scale_huber valido la segunda quincena de junio con un
# sesgo estable: RH -1,6 a -2,2 puntos y T +0,04 a +0,11 K, en A y en B, con la mejor y con la ultima
# epoca. Restar ese sesgo exacto valdria hasta +0,0038, pero usa la propia validacion. Aqui se resta el
# sesgo del ensemble medido en otro periodo:
#   train_all    -> todas las horas de entrenamiento (en muestra). Si el sesgo aparece aqui, viene de la
#                   perdida (Huber se acerca a la mediana) y un final lo puede medir en su propio train;
#   train_last30 -> los ultimos BIAS_RECENT_DAYS dias de entrenamiento (en muestra);
#   gap          -> la brecha de B, del 1 al 15 de junio (fuera de muestra): mide si el sesgo se arrastra
#                   15 dias. Un final no tiene brecha, asi que solo es diagnostico;
#   oracle       -> la propia validacion: cota superior, no aplicable.
# Cada periodo da un desplazamiento por variable ("global"), por hora UTC ("hour") o por hora y pixel
# ("pixel_hour"). La brecha tiene 15 dias, pocos para estimar un sesgo por pixel.
BIAS_RECENT_DAYS = 30
BIAS_VARIANTS = {"train_all": ("global", "hour", "pixel_hour"), "train_last30": ("global", "hour", "pixel_hour"),
                 "gap": ("global", "hour"), "oracle": ("global",)}
# Periodos que un entrenamiento final puede medir en su propio train, y ganancia minima para proponer una
# variante: el ruido del publico, en la estimacion con constantes de Kaggle sobre las horas de Kaggle.
BIAS_APPLICABLE = ("train_all", "train_last30")
BIAS_MIN_GAIN = 0.001


class ResidualSums:
    """Suma de (prediccion - verdad) por hora UTC, pixel y variable, y horas sumadas por hora UTC.

    El sesgo es lineal en la prediccion: sumar aqui las semillas de un ensemble y dividir por todas las
    horas sumadas da el sesgo del ensemble."""

    def __init__(self):
        self.total = np.zeros((24, 70, 35, len(VARS)))
        self.count = np.zeros(24, dtype=np.int64)

    def add(self, prediction, truth, times):
        utc = hours(times)
        for hour in np.unique(utc):
            selected = utc == hour
            self.total[hour] += (prediction[selected].astype(np.float64) - truth[selected]).sum(0)
        self.count += np.bincount(utc, minlength=24)

    def offset(self, granularity):
        """Sesgo medio: (4,) con "global", (24, 4) con "hour" y (24, 70, 35, 4) con "pixel_hour"."""
        require(self.count.sum() > 0, "Periodo sin horas")
        if granularity == "global":
            return self.total.sum((0, 1, 2)) / (self.count.sum() * 70 * 35)
        require((self.count > 0).all(), "Faltan horas UTC para un desplazamiento por hora")
        if granularity == "hour":
            return self.total.sum((1, 2)) / (self.count[:, None] * 70 * 35)
        require(granularity == "pixel_hour", f"Granularidad desconocida: {granularity}")
        return self.total / self.count[:, None, None, None]

    def mean_error(self):
        return dict(zip(VARS, map(float, self.offset("global"))))

    def mean_error_by_hour(self):
        present = np.where(self.count > 0)[0]
        by_hour = self.total[present].sum((1, 2)) / (self.count[present, None] * 70 * 35)
        return {f"{hour:02d}": dict(zip(VARS, map(float, row))) for hour, row in zip(present, by_hour)}


def subtract_offset(prediction, times, offset, granularity):
    """prediccion - sesgo; con "hour" y "pixel_hour", el sesgo de la hora UTC de cada instante."""
    if granularity == "global":
        return (prediction - offset).astype(np.float32)
    utc = hours(times)
    shift = offset[utc][:, None, None, :] if granularity == "hour" else offset[utc]
    return (prediction - shift).astype(np.float32)


def offset_scores(prediction, truth, times, reference):
    """Score local, estimaciones con constantes de Kaggle (24 horas y horas de Kaggle) y sesgo medio."""
    evaluated = np.isin(hours(times), KAGGLE_UTC_HOURS)
    values = metric(prediction, truth, reference)
    return {"local_score": values["local_score"], "rmse": values["rmse"],
            "kaggle_constants_estimate": kaggle_constants_estimate(values["rmse"]),
            "kaggle_estimate_kaggle_hours": kaggle_constants_estimate(
                metric(prediction[evaluated], truth[evaluated], reference)["rmse"]),
            "mean_error": mean_error(prediction, truth)}


def find_generalization_suite(save_dir, candidate_set, seeds, epochs=25):
    """Carpeta de la bateria candidate_set completa con exactamente esas semillas, en save_dir.

    Exige los candidatos de candidate_set con esas epocas, asi que no confunde la corrida completa con
    una de QUICK_RUN."""
    builder, _ = CANDIDATE_SETS[candidate_set]
    expected = builder(epochs)
    matches = []
    for configuration in sorted(Path(save_dir).resolve().glob(f"{candidate_set}_*/configuracion.json")):
        specification = json.loads(configuration.read_text(encoding="utf-8"))
        summary = configuration.parent / "resumen.json"
        if (specification.get("kind") == "generalization_suite" and specification.get("candidate_set") == candidate_set
                and specification.get("candidates") == expected and specification.get("seeds") == list(seeds)
                and (configuration.parent / "comparacion.json").is_file() and summary.is_file()
                and json.loads(summary.read_text(encoding="utf-8")).get("status") == "completed"):
            matches.append(configuration.parent)
    require(len(matches) == 1, f"Se esperaba una bateria {candidate_set} completa con las semillas {list(seeds)} "
                               f"y hay {len(matches)}: {[str(path) for path in matches]}. Indicarla con BIAS_SUITE_DIR")
    return matches[0]


def bias_offset_analysis(data_dir, save_dir, engine_sha, suite_dir, *, candidates=None, inference_batch_size=128,
                         device=None):
    """Sesgo medio del ensemble de cada candidato de una bateria ya corrida, sin reentrenar.

    Carga checkpoint.pt (mejor epoca) y checkpoint_last.pt (ultima) de cada semilla y predice todas las
    horas de train: entrenamiento, brecha y validacion, con las mismas llamadas que la bateria. Por periodo
    guarda el sesgo del ensemble por variable, por hora UTC y por mes. Despues resta a la validacion cada
    desplazamiento de BIAS_VARIANTS y la evalua como la bateria. Sin desplazamiento, el ensemble debe
    reproducir el de comparacion.json. No genera submissions: restar un sesgo en la entrega cambia el
    procesamiento, que debe ser el mismo en el producto, y lo decide Daniel (DEF-08)."""
    require(device is not None or torch.cuda.is_available(), "Este analisis requiere una GPU CUDA")
    suite_dir = Path(suite_dir).resolve()
    specification = json.loads((suite_dir / "configuracion.json").read_text(encoding="utf-8"))
    comparison = json.loads((suite_dir / "comparacion.json").read_text(encoding="utf-8"))
    require(specification.get("kind") == "generalization_suite", f"No es una bateria de generalizacion: {suite_dir}")
    configs = specification["candidates"]
    if candidates is not None:
        unknown = set(candidates) - {config["name"] for config in configs}
        require(not unknown, f"Candidatos desconocidos: {sorted(unknown)}")
        configs = [config for config in configs if config["name"] in candidates]
    seeds = specification["seeds"]
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    require(data["hashes"] == specification["data_sha256"], "La data no coincide con la de la bateria")
    rows = {(row["protocol"], row["candidate"]): row for row in comparison["rows"]}
    months = np.array([stamp[:6] for stamp in data["times"]])
    print(f"Sesgo medio de {suite_dir.name}: {len(configs)} candidatos x {len(seeds)} semillas x "
          f"{len(specification['protocols'])} protocolos x 2 epocas, sin entrenar", flush=True)
    started = time.perf_counter()
    window_cache, results = {}, []
    for protocol, split in specification["protocols"].items():
        training, validation, _, reference = prepare_context(data, split["cutoff"], split["validation_start"])
        gap = ~training & ~validation
        recent_start = (pd.to_datetime(split["cutoff"], format="%Y%m%d%H")
                        - pd.Timedelta(days=BIAS_RECENT_DAYS)).strftime("%Y%m%d%H")
        segments = {"train_all": training, "train_last30": training & (data["times"] >= recent_start),
                    "validation": validation}
        if gap.any():
            segments["gap"] = gap
        target, validation_times = data["Y"][validation], data["times"][validation]
        for config in configs:
            row = rows[(protocol, config["name"])]
            key = config_windows(config)
            if key not in window_cache:
                window_cache[key] = make_windows(data["X"], data["times"], *key)
            windows = window_cache[key]
            for epoch, filename, suite_field, sha_field, bias_field in (
                    ("best_epoch", "checkpoint.pt", "ensemble_score", "checkpoint_sha256", "ensemble_mean_error"),
                    ("last_epoch", "checkpoint_last.pt", "last_epoch_ensemble_score", "last_checkpoint_sha256",
                     "last_epoch_ensemble_mean_error")):
                if row.get(suite_field) is None:
                    continue
                sums = {name: ResidualSums() for name in segments}
                month_total, month_count = {}, {}
                validation_sum, checkpoints = None, []
                for seed in seeds:
                    folder = suite_dir / protocol / f"{config['name']}_seed{seed}"
                    report = json.loads((folder / "metricas.json").read_text(encoding="utf-8"))
                    digest = sha256(folder / filename)
                    require(digest == report[sha_field], f"El checkpoint no coincide con metricas.json: {folder / filename}")
                    model, context, saved = load_candidate(folder / filename, device)
                    require(saved["cutoff_utc"] == split["cutoff"] and saved["data_sha256"] == data["hashes"]
                            and saved["config"] == {**config, "name": f"{config['name']}_seed{seed}", "seed": int(seed)},
                            f"Checkpoint de otra configuracion o corte: {folder / filename}")
                    prediction = np.empty(data["Y"].shape, dtype=np.float32)
                    for mask in (training, gap, validation):
                        if mask.any():
                            prediction[mask] = predict(model, windows[mask], data["times"][mask], context, device,
                                                       inference_batch_size)
                    del model, context
                    for name, mask in segments.items():
                        sums[name].add(prediction[mask], data["Y"][mask], data["times"][mask])
                    for month in np.unique(months):
                        selected = months == month
                        residual = (prediction[selected].astype(np.float64) - data["Y"][selected]).sum((0, 1, 2))
                        month_total[month] = month_total.get(month, 0.0) + residual
                        month_count[month] = month_count.get(month, 0) + int(selected.sum()) * 70 * 35
                    validation_sum = (prediction[validation].astype(np.float64) if validation_sum is None
                                      else validation_sum + prediction[validation])
                    checkpoints.append({"seed": int(seed), "checkpoint": f"{protocol}/{folder.name}/{filename}",
                                        "sha256": digest})
                    del prediction
                    gc.collect()
                    torch.cuda.empty_cache()
                ensemble = validation_sum / len(seeds)
                raw = offset_scores(ensemble.astype(np.float32), target, validation_times, reference)
                difference = raw["local_score"] - row[suite_field]
                require(abs(difference) < 1e-5, f"El ensemble no reproduce la bateria ({protocol}, {config['name']}, "
                                                f"{epoch}): diferencia {difference:.2e}")
                variants, skipped = {}, []
                for source, granularities in BIAS_VARIANTS.items():
                    period = "validation" if source == "oracle" else source
                    if period not in sums:
                        continue
                    for granularity in granularities:
                        if granularity != "global" and not (sums[period].count > 0).all():
                            skipped.append(f"{source}_{granularity}")   # el periodo no tiene las 24 horas UTC
                            continue
                        offset = sums[period].offset(granularity)
                        corrected = offset_scores(subtract_offset(ensemble, validation_times, offset, granularity),
                                                  target, validation_times, reference)
                        variants[f"{source}_{granularity}"] = {
                            **corrected,
                            **({"offset": dict(zip(VARS, map(float, offset)))} if granularity == "global" else {}),
                            "delta_local_score": corrected["local_score"] - raw["local_score"],
                            "delta_kaggle_constants_estimate":
                                corrected["kaggle_constants_estimate"] - raw["kaggle_constants_estimate"],
                            "delta_kaggle_estimate_kaggle_hours":
                                corrected["kaggle_estimate_kaggle_hours"] - raw["kaggle_estimate_kaggle_hours"]}
                results.append({
                    "protocol": protocol, "candidate": config["name"], "epoch": epoch, "checkpoints": checkpoints,
                    "hours_by_period": {name: int(mask.sum()) for name, mask in segments.items()},
                    "reproduces_suite": {"suite_local_score": row[suite_field], "difference": difference,
                                         "suite_mean_error": row.get(bias_field)},
                    "raw": raw,
                    "mean_error_by_period": {name: values.mean_error() for name, values in sums.items()},
                    "mean_error_by_utc_hour": {name: values.mean_error_by_hour() for name, values in sums.items()},
                    "mean_error_by_month": {month: {"mean_error": dict(zip(VARS, map(float, month_total[month]
                                                                                  / month_count[month]))),
                                                    "training_fraction": float(training[months == month].mean())}
                                            for month in sorted(month_total)},
                    "variants": variants, "skipped_variants": skipped})
                print(f"[{protocol}] {config['name']} {epoch}: sesgo RH/T/U/V en train "
                      f"{[round(value, 3) for value in results[-1]['mean_error_by_period']['train_all'].values()]}, "
                      f"en validacion {[round(value, 3) for value in results[-1]['mean_error_by_period']['validation'].values()]}",
                      flush=True)
        del training, validation
        gc.collect()
    protocols = list(specification["protocols"])
    deltas = {}
    for result in results:
        block = deltas.setdefault(result["epoch"], {}).setdefault(result["candidate"], {})
        for variant, values in result["variants"].items():
            block.setdefault(variant, {})[result["protocol"]] = values["delta_kaggle_estimate_kaggle_hours"]
    applicable = [f"{source}_{granularity}" for source in BIAS_APPLICABLE for granularity in BIAS_VARIANTS[source]]
    passing = {name: [variant for variant in applicable if variant in block
                      and all(block[variant].get(protocol, -1.0) >= BIAS_MIN_GAIN for protocol in protocols)]
               for name, block in deltas.get("last_epoch", {}).items()}
    summary = {"kind": "bias_offset_analysis", "suite": suite_dir.name, "candidate_set": specification["candidate_set"],
               "suite_engine_sha256": specification["engine_sha256"], "engine_sha256": engine_sha,
               "data_sha256": data["hashes"], "seeds": seeds, "protocols": specification["protocols"],
               "settings": {"recent_days": BIAS_RECENT_DAYS, "variants": {key: list(value) for key, value in BIAS_VARIANTS.items()},
                            "applicable_to_final": list(BIAS_APPLICABLE), "minimum_gain_kaggle_hours": BIAS_MIN_GAIN},
               "delta_kaggle_estimate_kaggle_hours": deltas, "passing_last_epoch": passing,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "kaggle_submission_uploaded": False, "rows": results}
    folder = Path(save_dir).resolve() / f"sesgo_medio_{suite_dir.name}"
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "resumen.json", summary)
    for epoch, by_candidate in deltas.items():
        table = pd.DataFrame([{"candidato": name, "variante": variant, **values}
                              for name, block in by_candidate.items() for variant, values in block.items()])
        print(f"{epoch}: cambio de la estimacion Kaggle en las horas de Kaggle al restar cada sesgo (positivo = mejor):")
        print(table.round(5).to_string(index=False), flush=True)
    print("Variantes aplicables a un final que ganan al menos", BIAS_MIN_GAIN, "en todos los protocolos con la ultima epoca:",
          json.dumps(passing), flush=True)
    print("Resumen:", folder / "resumen.json", flush=True)
    return {"folder": folder, "summary": summary}


def find_combined_final(save_dir, candidate_name, seeds):
    """Carpeta del final unido (combine_final_fits) de candidate_name con exactamente esas semillas."""
    matches = []
    for configuration in sorted(Path(save_dir).resolve().glob(f"final_{candidate_name}_combinado_*/configuracion.json")):
        specification = json.loads(configuration.read_text(encoding="utf-8"))
        if (specification.get("kind") == "final_combination" and specification.get("seeds") == list(seeds)
                and (configuration.parent / "seleccion.json").is_file()):
            matches.append(configuration.parent)
    require(len(matches) == 1, f"Se esperaba un final unido de {candidate_name} con las semillas {list(seeds)} y hay "
                               f"{len(matches)}: {[str(path) for path in matches]}. Indicarlo con OFFSET_SOURCE_DIR")
    return matches[0]


def final_recent_offset(data_dir, save_dir, engine_sha, source_dir, *, recent_days=BIAS_RECENT_DAYS,
                        inference_batch_size=128, generate_csv=True, device=None):
    """Final con el sesgo reciente por hora UTC y pixel restado: la variante train_last30_pixel_hour.

    En bias_offset_analysis fue la unica aplicable a un final que paso el criterio: con la ultima epoca,
    +0,0017 en A y +0,0024 en B en las horas de Kaggle. Aqui se mide el sesgo del ensemble de source_dir
    (un final de ultima epoca con todo el train, por ejemplo (b40e)) en sus propias horas de entrenamiento
    de los ultimos recent_days dias antes de FINAL_CUTOFF. No usa el test ni reentrena. Copia los
    checkpoints y guarda el sesgo junto al manifiesto (post_offset), asi que inference_from_manifest lo
    resta igual en el test y en el producto. Enviar el CSV o usarlo en el producto lo decide Daniel (DEF-08)."""
    require(device is not None or torch.cuda.is_available(), "Este final requiere una GPU CUDA")
    require(int(recent_days) == recent_days and recent_days >= 1, "recent_days: dias enteros, al menos 1")
    source_dir = Path(source_dir).resolve()
    source_specification = json.loads((source_dir / "configuracion.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((source_dir / "seleccion.json").read_text(encoding="utf-8"))
    require(source_specification.get("kind") in ("final_fit", "final_combination")
            and "selection" not in source_specification and source_specification.get("cutoff_utc") == FINAL_CUTOFF,
            f"Solo se corrigen finales de ultima epoca con todo el train: {source_dir}")
    require(source_manifest["aggregation"] == "weighted_mean" and source_manifest["variables"] == VARS
            and source_manifest["window_policy"] == WINDOW_POLICY and "post_offset" not in source_manifest,
            f"Manifiesto incompatible: {source_dir}")
    members = source_manifest["members"]
    weights = np.array([member["weight"] for member in members])
    require(abs(weights.sum() - 1) < 1e-7 and np.allclose(weights, weights[0]), "Se esperan pesos iguales por miembro")
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    require(data["hashes"] == source_specification["data_sha256"], "La data no coincide con la del final")
    start = (pd.to_datetime(FINAL_CUTOFF, format="%Y%m%d%H") - pd.Timedelta(days=int(recent_days))).strftime("%Y%m%d%H")
    recent = (data["times"] >= start) & (data["times"] < FINAL_CUTOFF)
    require(set(hours(data["times"][recent]).tolist()) == set(range(24)), "Faltan horas UTC en el periodo reciente")
    candidate_name = source_specification["candidate"]["name"]
    specification = {"kind": "final_recent_offset", "source": source_dir.name,
                     "source_manifest_sha256": sha256(source_dir / "seleccion.json"),
                     "source_engine_sha256": source_specification["engine_sha256"], "engine_sha256": engine_sha,
                     "candidate": source_specification["candidate"], "seeds": source_specification["seeds"],
                     "cutoff_utc": FINAL_CUTOFF, "data_sha256": data["hashes"], "window_policy": WINDOW_POLICY,
                     "offset": {"granularity": "pixel_hour", "period_utc": [start, FINAL_CUTOFF],
                                "recent_days": int(recent_days)}}
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = Path(save_dir).resolve() / f"final_{candidate_name}_sesgo{int(recent_days)}_{signature}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    print(f"Sesgo reciente de {source_dir.name}: {len(members)} checkpoints, {int(recent.sum())} horas de train "
          f"desde {start}", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    started = time.perf_counter()
    sums, windows_cache = ResidualSums(), {}
    for member in members:
        origin, destination = source_dir / member["checkpoint"], suite_dir / member["checkpoint"]
        require(sha256(origin) == member["sha256"], f"El checkpoint no coincide con su manifiesto: {origin}")
        if not (destination.is_file() and sha256(destination) == member["sha256"]):
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp")
            shutil.copyfile(origin, temporary)
            temporary.replace(destination)
            require(sha256(destination) == member["sha256"], f"La copia no coincide: {destination}")
        model, context, saved = load_candidate(destination, device)
        require(saved["cutoff_utc"] == FINAL_CUTOFF and saved["data_sha256"] == data["hashes"],
                f"Checkpoint de otro corte o data: {origin}")
        key = config_windows(saved["config"])
        if key not in windows_cache:
            windows_cache[key] = make_windows(data["X"], data["times"], *key)
        prediction = predict(model, windows_cache[key][recent], data["times"][recent], context, device,
                             inference_batch_size)
        sums.add(prediction, data["Y"][recent], data["times"][recent])
        del model, context, prediction
        gc.collect()
        torch.cuda.empty_cache()
    offset = sums.offset("pixel_hour")
    offset_path = suite_dir / "sesgo_pixel_hora.npy"
    with offset_path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, offset)
    offset_path.with_suffix(".tmp").replace(offset_path)
    evaluated_hours = list(KAGGLE_UTC_HOURS)
    references = np.array(OFFICIAL_RMSE)
    rms = np.sqrt((offset ** 2).mean((0, 1, 2)))
    rms_kaggle = np.sqrt((offset[evaluated_hours] ** 2).mean((0, 1, 2)))
    statistics = {"mean": dict(zip(VARS, map(float, offset.mean((0, 1, 2))))),
                  "rms": dict(zip(VARS, map(float, rms))),
                  "rms_kaggle_hours": dict(zip(VARS, map(float, rms_kaggle))),
                  "rms_kaggle_hours_relative_to_kaggle_constants": dict(zip(VARS, map(float, rms_kaggle / references))),
                  "max_abs": dict(zip(VARS, map(float, np.abs(offset).max((0, 1, 2))))),
                  "mean_error_by_hour": sums.mean_error_by_hour()}
    manifest = {**source_manifest, "selected_candidate": f"{candidate_name}_final_ensemble_sesgo{int(recent_days)}",
                "criterion": "final_fit_fixed_epochs_no_validation_minus_recent_pixel_hour_bias",
                "engine_sha256": engine_sha,
                "post_offset": {"file": offset_path.name, "sha256": sha256(offset_path), "granularity": "pixel_hour",
                                "period_utc": [start, FINAL_CUTOFF], "hours": int(recent.sum()),
                                "operation": "prediccion - sesgo[hora UTC]"},
                "derived_from": {"suite": source_dir.name, "manifest_sha256": specification["source_manifest_sha256"]}}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status, comparison = {"generated": False}, None
    if generate_csv:
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
        if (source_dir / "submission.csv").is_file():
            # El CSV corregido debe ser el del final menos el sesgo de cada hora y pixel, hasta el redondeo.
            corrected = pd.read_csv(suite_dir / "submission.csv")[VARS].to_numpy(np.float64)
            original = pd.read_csv(source_dir / "submission.csv")[VARS].to_numpy(np.float64)
            evaluated = np.array([t for t in data["times_test"] if int(t[-2:]) in KAGGLE_UTC_HOURS])
            expected = -offset[hours(evaluated)].reshape(-1, len(VARS))
            change = corrected - original
            comparison = {"source_csv_sha256": sha256(source_dir / "submission.csv"),
                          "max_abs_difference_vs_expected_change":
                              dict(zip(VARS, map(float, np.abs(change - expected).max(0)))),
                          "rms_change": dict(zip(VARS, map(float, np.sqrt((change ** 2).mean(0))))),
                          "rms_change_relative_to_kaggle_constants":
                              dict(zip(VARS, map(float, np.sqrt((change ** 2).mean(0)) / references))),
                          "mean_change": dict(zip(VARS, map(float, change.mean(0))))}
            require(max(comparison["max_abs_difference_vs_expected_change"].values()) < 0.01,
                    "El CSV corregido no difiere del original en el sesgo esperado")
    summary = {"status": "completed", "kind": "final_recent_offset", "candidate": candidate_name,
               "source": source_dir.name, "seeds": source_specification["seeds"], "members": len(members),
               "cutoff_utc": FINAL_CUTOFF, "offset_period_utc": [start, FINAL_CUTOFF], "offset_hours": int(recent.sum()),
               "offset_statistics": statistics, "comparison_with_source": comparison, "validation": None,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    print(json.dumps({key: summary[key] for key in ("offset_period_utc", "offset_hours", "comparison_with_source",
                                                     "submission")}, indent=2), flush=True)
    print("Sesgo restado, RMS en las horas de Kaggle:", {name: round(value, 4) for name, value in
                                                        statistics["rms_kaggle_hours"].items()}, flush=True)
    print("Resumen:", suite_dir / "resumen.json", flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "manifest": manifest}


# === VENTANA DEL SESGO: que horas del train estiman mejor el sesgo por hora UTC y pixel, sin reentrenar. ===
# (b40e) menos su sesgo de junio (train_last30_pixel_hour) gano +0,0019 en el publico: 0,50505. En
# bias_offset_analysis, con la ultima epoca del control, el sesgo de los ultimos 30 dias gano 2 a 4 veces
# mas que el de todo el train: el patron cambia con la estacion. Aqui se prueba, con los checkpoints de la
# misma bateria, si otra ponderacion de las horas de entrenamiento lo estima mejor:
#   lastN     -> las horas de los ultimos N dias antes del corte, con el mismo peso. last30 es la referencia,
#                la que se resto a (b40e);
#   decayN    -> todas las horas de entrenamiento, con peso exp(-edad / N dias), como hs_recency_t30;
#   train_all -> todas las horas de entrenamiento, con el mismo peso.
# Con pocos dias, el sesgo sigue mejor la estacion, pero cada hora y pixel se estima con menos muestras.
OFFSET_WINDOW_DAYS = (7, 15, 30, 45, 60, 90)
OFFSET_DECAY_DAYS = (7, 15, 30, 60)
OFFSET_REFERENCE = "last30"


def offset_weighting_variants():
    """Nombre de cada ponderacion -> (tipo, dias)."""
    variants = {f"last{days}": ("window", days) for days in OFFSET_WINDOW_DAYS}
    variants.update({f"decay{days}": ("decay", days) for days in OFFSET_DECAY_DAYS})
    variants["train_all"] = ("all", None)
    return variants


def offset_weights(times, cutoff, kind, days):
    """Peso de cada hora de entrenamiento para estimar el sesgo, con la edad en dias hasta el corte.

    "window" con N dias equivale a las horas >= corte - N dias, como train_last30 en bias_offset_analysis."""
    age = np.asarray((pd.to_datetime(cutoff, format="%Y%m%d%H") - pd.to_datetime(times, format="%Y%m%d%H"))
                     / pd.Timedelta(days=1), dtype=np.float64)
    require((age > 0).all(), "Solo se ponderan horas anteriores al corte")
    if kind == "window":
        return (age <= days).astype(np.float64)
    if kind == "decay":
        return np.exp(-age / days)
    require(kind == "all", f"Ponderacion desconocida: {kind}")
    return np.ones_like(age)


def effective_days(weights, times):
    """Muestras efectivas por hora UTC, (suma de pesos)^2 / suma de pesos^2, en promedio sobre las 24 horas.

    Hay una muestra por dia y hora UTC, asi que son dias efectivos."""
    utc = hours(times)
    values = []
    for hour in range(24):
        selected = weights[utc == hour]
        require(selected.sum() > 0, f"La hora UTC {hour:02d} no tiene peso")
        values.append(selected.sum() ** 2 / (selected ** 2).sum())
    return float(np.mean(values))


class WeightedResidualSums:
    """Suma ponderada de (prediccion - verdad) por hora UTC, pixel y variable, y suma de pesos por hora UTC.

    Con pesos 0 y 1 es ResidualSums sobre las horas de peso 1. Sumar aqui las semillas de un ensemble y
    dividir por la suma de pesos da el sesgo ponderado del ensemble."""

    def __init__(self):
        self.total = np.zeros((24, 70, 35, len(VARS)))
        self.weight = np.zeros(24)

    def add(self, residual, utc, weights):
        for hour in range(24):
            selected = utc == hour
            if selected.any():
                self.total[hour] += np.tensordot(weights[selected], residual[selected], axes=1)
                self.weight[hour] += weights[selected].sum()

    def offset(self):
        """Sesgo de (24, 70, 35, 4), como offset("pixel_hour") de ResidualSums."""
        require((self.weight > 0).all(), "Faltan horas UTC con peso para un sesgo por hora y pixel")
        return self.total / self.weight[:, None, None, None]


def offset_window_analysis(data_dir, save_dir, engine_sha, suite_dir, *, candidates=None, inference_batch_size=128,
                           device=None):
    """Sesgo por hora UTC y pixel del ensemble de ultima epoca, estimado con cada ponderacion del train.

    Carga checkpoint_last.pt de cada semilla de una bateria ya corrida (la de bias_offset_analysis) y
    predice sus horas de entrenamiento y de validacion con las mismas llamadas que la bateria. Para cada
    ponderacion de offset_weighting_variants resta a la validacion el sesgo ponderado y la evalua como la
    bateria. Compara cada variante con la referencia last30, la que se resto a (b40e).

    Comprobaciones: sin restar nada, el ensemble debe reproducir el de comparacion.json hasta 1e-5. Si en
    save_dir esta el resumen de bias_offset_analysis de la misma bateria, last30 y train_all deben repetir sus
    variantes train_last30_pixel_hour y train_all_pixel_hour. No genera submissions."""
    require(device is not None or torch.cuda.is_available(), "Este analisis requiere una GPU CUDA")
    suite_dir = Path(suite_dir).resolve()
    specification = json.loads((suite_dir / "configuracion.json").read_text(encoding="utf-8"))
    comparison = json.loads((suite_dir / "comparacion.json").read_text(encoding="utf-8"))
    require(specification.get("kind") == "generalization_suite", f"No es una bateria de generalizacion: {suite_dir}")
    configs = specification["candidates"]
    if candidates is not None:
        unknown = set(candidates) - {config["name"] for config in configs}
        require(not unknown, f"Candidatos desconocidos: {sorted(unknown)}")
        configs = [config for config in configs if config["name"] in candidates]
    seeds = specification["seeds"]
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    require(data["hashes"] == specification["data_sha256"], "La data no coincide con la de la bateria")
    rows = {(row["protocol"], row["candidate"]): row for row in comparison["rows"]}
    variants = offset_weighting_variants()
    earlier_path = Path(save_dir).resolve() / f"sesgo_medio_{suite_dir.name}" / "resumen.json"
    earlier = {}
    if earlier_path.is_file():
        for result in json.loads(earlier_path.read_text(encoding="utf-8"))["rows"]:
            if result["epoch"] == "last_epoch":
                earlier[(result["protocol"], result["candidate"])] = result["variants"]
    references = np.array(OFFICIAL_RMSE)
    evaluated_hours = list(KAGGLE_UTC_HOURS)
    print(f"Ventana del sesgo de {suite_dir.name}: {len(configs)} candidatos x {len(seeds)} semillas x "
          f"{len(specification['protocols'])} protocolos, ultima epoca, {len(variants)} ponderaciones, sin entrenar",
          flush=True)
    print("Resumen de bias_offset_analysis para comparar:", earlier_path if earlier else "no encontrado", flush=True)
    started = time.perf_counter()
    window_cache, results = {}, []
    for protocol, split in specification["protocols"].items():
        training, validation, _, reference = prepare_context(data, split["cutoff"], split["validation_start"])
        training_times, validation_times = data["times"][training], data["times"][validation]
        training_utc = hours(training_times)
        weights = {name: offset_weights(training_times, split["cutoff"], kind, days)
                   for name, (kind, days) in variants.items()}
        truth_training, target = data["Y"][training].astype(np.float64), data["Y"][validation]
        for config in configs:
            row = rows[(protocol, config["name"])]
            require(row.get("last_epoch_ensemble_score") is not None,
                    f"La bateria no tiene ultima epoca de {config['name']} en {protocol}")
            key = config_windows(config)
            if key not in window_cache:
                window_cache[key] = make_windows(data["X"], data["times"], *key)
            windows = window_cache[key]
            sums = {name: WeightedResidualSums() for name in variants}
            validation_sum, checkpoints = None, []
            for seed in seeds:
                folder = suite_dir / protocol / f"{config['name']}_seed{seed}"
                report = json.loads((folder / "metricas.json").read_text(encoding="utf-8"))
                digest = sha256(folder / "checkpoint_last.pt")
                require(digest == report["last_checkpoint_sha256"],
                        f"El checkpoint no coincide con metricas.json: {folder / 'checkpoint_last.pt'}")
                model, context, saved = load_candidate(folder / "checkpoint_last.pt", device)
                require(saved["cutoff_utc"] == split["cutoff"] and saved["data_sha256"] == data["hashes"]
                        and saved["config"] == {**config, "name": f"{config['name']}_seed{seed}", "seed": int(seed)},
                        f"Checkpoint de otra configuracion o corte: {folder / 'checkpoint_last.pt'}")
                residual = predict(model, windows[training], training_times, context, device,
                                   inference_batch_size).astype(np.float64) - truth_training
                for name, values in sums.items():
                    values.add(residual, training_utc, weights[name])
                del residual
                prediction = predict(model, windows[validation], validation_times, context, device, inference_batch_size)
                validation_sum = (prediction.astype(np.float64) if validation_sum is None
                                  else validation_sum + prediction)
                checkpoints.append({"seed": int(seed), "checkpoint": f"{protocol}/{folder.name}/checkpoint_last.pt",
                                    "sha256": digest})
                del model, context, prediction
                gc.collect()
                torch.cuda.empty_cache()
            ensemble = validation_sum / len(seeds)
            raw = offset_scores(ensemble.astype(np.float32), target, validation_times, reference)
            difference = raw["local_score"] - row["last_epoch_ensemble_score"]
            require(abs(difference) < 1e-5, f"El ensemble no reproduce la bateria ({protocol}, {config['name']}): "
                                            f"diferencia {difference:.2e}")
            scores = {}
            for name, values in sums.items():
                offset = values.offset()
                corrected = offset_scores(subtract_offset(ensemble, validation_times, offset, "pixel_hour"),
                                          target, validation_times, reference)
                rms = np.sqrt((offset[evaluated_hours] ** 2).mean((0, 1, 2)))
                scores[name] = {**corrected,
                                "delta_kaggle_estimate_kaggle_hours":
                                    corrected["kaggle_estimate_kaggle_hours"] - raw["kaggle_estimate_kaggle_hours"],
                                "offset_mean": dict(zip(VARS, map(float, offset.mean((0, 1, 2))))),
                                "offset_rms_kaggle_hours_relative_to_kaggle_constants":
                                    dict(zip(VARS, map(float, rms / references))),
                                "effective_days": effective_days(weights[name], training_times),
                                "training_hours_with_weight": int((weights[name] > 0).sum())}
            for values in scores.values():
                values["delta_vs_reference"] = (values["kaggle_estimate_kaggle_hours"]
                                                - scores[OFFSET_REFERENCE]["kaggle_estimate_kaggle_hours"])
            reproduces = None
            if (protocol, config["name"]) in earlier:
                previous = earlier[(protocol, config["name"])]
                reproduces = {name: scores[name]["delta_kaggle_estimate_kaggle_hours"]
                                    - previous[earlier_name]["delta_kaggle_estimate_kaggle_hours"]
                              for name, earlier_name in (("last30", "train_last30_pixel_hour"),
                                                         ("train_all", "train_all_pixel_hour"))
                              if earlier_name in previous}
                require(all(abs(value) < 1e-5 for value in reproduces.values()),
                        f"No se repite bias_offset_analysis ({protocol}, {config['name']}): {reproduces}")
            results.append({"protocol": protocol, "candidate": config["name"], "epoch": "last_epoch",
                            "checkpoints": checkpoints,
                            "hours": {"training": int(training.sum()), "validation": int(validation.sum())},
                            "reproduces_suite": {"suite_local_score": row["last_epoch_ensemble_score"],
                                                 "difference": difference},
                            "reproduces_bias_analysis": reproduces, "raw": raw, "variants": scores})
            versus_reference = {name: round(values["delta_vs_reference"], 5) for name, values in scores.items()}
            print(f"[{protocol}] {config['name']}: cambio frente a {OFFSET_REFERENCE} en las horas de Kaggle "
                  f"{versus_reference}", flush=True)
        del training, validation, truth_training
        gc.collect()
    protocols = list(specification["protocols"])
    table = {}
    for result in results:
        block = table.setdefault(result["candidate"], {})
        for name, values in result["variants"].items():
            entry = block.setdefault(name, {"delta_vs_raw": {}, "delta_vs_reference": {}})
            entry["delta_vs_raw"][result["protocol"]] = values["delta_kaggle_estimate_kaggle_hours"]
            entry["delta_vs_reference"][result["protocol"]] = values["delta_vs_reference"]
    passing = {name: [variant for variant, entry in block.items() if variant != OFFSET_REFERENCE
                      and all(entry["delta_vs_reference"].get(protocol, -1.0) >= BIAS_MIN_GAIN for protocol in protocols)]
               for name, block in table.items()}
    summary = {"kind": "offset_window_analysis", "suite": suite_dir.name, "candidate_set": specification["candidate_set"],
               "suite_engine_sha256": specification["engine_sha256"], "engine_sha256": engine_sha,
               "data_sha256": data["hashes"], "seeds": seeds, "protocols": specification["protocols"],
               "epoch": "last_epoch",
               "settings": {"variants": {name: {"kind": kind, "days": days} for name, (kind, days) in variants.items()},
                            "reference": OFFSET_REFERENCE, "granularity": "pixel_hour",
                            "minimum_gain_vs_reference_kaggle_hours": BIAS_MIN_GAIN},
               "bias_analysis_compared": earlier_path.parent.name if earlier else None,
               "delta_kaggle_estimate_kaggle_hours": table, "passing_vs_reference": passing,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "kaggle_submission_uploaded": False, "rows": results}
    folder = Path(save_dir).resolve() / f"ventana_sesgo_{suite_dir.name}"
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "resumen.json", summary)
    frame = pd.DataFrame([{"candidato": name, "variante": variant,
                           **{f"{protocol} vs crudo": entry["delta_vs_raw"].get(protocol) for protocol in protocols},
                           **{f"{protocol} vs {OFFSET_REFERENCE}": entry["delta_vs_reference"].get(protocol)
                              for protocol in protocols}}
                          for name, block in table.items() for variant, entry in block.items()])
    print("Cambio de la estimacion Kaggle en las horas de Kaggle con la ultima epoca (positivo = mejor):")
    print(frame.round(5).to_string(index=False), flush=True)
    print(f"Ponderaciones que ganan a {OFFSET_REFERENCE} por al menos", BIAS_MIN_GAIN, "en todos los protocolos:",
          json.dumps(passing), flush=True)
    print("Resumen:", folder / "resumen.json", flush=True)
    return {"folder": folder, "summary": summary}


# === MEZCLA DE LINEAS: promediar modelos distintos ya entrenados, sin reentrenar. ===
# Linea de referencia, la de (b40e), y miembros de cada final: (b40e) tiene 40 y un final nuevo, 20 como (b20).
BLEND_REFERENCE = "hourly_scale_huber"
BLEND_REFERENCE_MEMBERS = 40
BLEND_PARTNER_MEMBERS = 20
# Peso de la otra linea en la mezcla, igual en las cuatro variables. 1/3 con 40 + 20 miembros es el promedio
# simple de los 60 checkpoints; 0,3 es lo mas cercano de la grilla.
BLEND_WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5)
# Lineas con un final ya entrenado: su mezcla se compara con (b40e). Las demas necesitarian entrenar 20 semillas,
# asi que se comparan con 20 semillas mas de la referencia.
BLEND_EXISTING_FINALS = ("gfs_bias_wide_long_terrain",)


def blend_statistics(errors):
    """Errores de cada semilla, (semillas, horas, 70, 35, 4), en las horas de Kaggle.

    Devuelve el error medio del ensemble y, por variable, su MSE, la varianza entre semillas (estimador
    insesgado de la varianza de un miembro) y el MSE esperado con infinitas semillas: MSE - varianza / semillas."""
    seeds = len(errors)
    require(seeds >= 2, "Se necesitan al menos 2 semillas para medir la varianza entre semillas")
    mean = errors.astype(np.float64).mean(0)
    ensemble_mse = (mean ** 2).mean((0, 1, 2))
    seed_variance = np.zeros(len(VARS))
    for member in errors:
        seed_variance += ((member - mean) ** 2).mean((0, 1, 2))
    seed_variance /= seeds - 1
    return {"mean": mean, "ensemble_mse": ensemble_mse, "seed_variance": seed_variance,
            "limit_mse": ensemble_mse - seed_variance / seeds, "seeds": seeds}


def expected_mse(statistics, members):
    """MSE esperado de un ensemble de la misma linea con members semillas (np.inf: infinitas)."""
    return statistics["limit_mse"] + statistics["seed_variance"] / members


def expected_blend_mse(weight, reference, partner, cross, reference_members, partner_members):
    """MSE esperado de (1 - peso) * referencia + peso * otra linea, por variable.

    cross es el producto medio de los errores de los dos ensembles. Si dos lineas comparten semillas y su
    aleatoriedad se correlaciona, cross la incluye y la mezcla se estima algo peor: es conservador."""
    weight = np.broadcast_to(np.asarray(weight, dtype=np.float64), (len(VARS),))
    return ((1 - weight) ** 2 * expected_mse(reference, reference_members)
            + weight ** 2 * expected_mse(partner, partner_members) + 2 * weight * (1 - weight) * cross)


def optimal_blend_weight(reference, partner, cross, reference_members, partner_members, maximum):
    """Peso de la otra linea que minimiza el MSE esperado de cada variable, acotado a [0, maximum]."""
    a = expected_mse(reference, reference_members)
    b = expected_mse(partner, partner_members)
    denominator = a + b - 2 * cross
    weight = np.where(denominator > 0, (a - cross) / np.where(denominator > 0, denominator, 1.0), 0.0)
    return np.clip(weight, 0.0, maximum)


def estimate_from_mse(mse):
    """Estimacion con constantes de Kaggle a partir del MSE de cada variable en las horas de Kaggle."""
    return kaggle_constants_estimate(dict(zip(VARS, map(float, np.sqrt(np.maximum(mse, 0.0))))))


def line_blend_analysis(data_dir, save_dir, engine_sha, lines, *, reference=BLEND_REFERENCE, members=None,
                        weights=BLEND_WEIGHTS, existing_finals=BLEND_EXISTING_FINALS,
                        recent_days=BIAS_RECENT_DAYS, inference_batch_size=128, device=None):
    """Mezcla de la linea de referencia con otras lineas ya entrenadas, con la ultima epoca y sin reentrenar.

    lines: {candidato: carpeta de la bateria que lo entreno}; incluye la referencia. Carga checkpoint_last.pt
    de cada semilla, predice la validacion y los ultimos recent_days dias de entrenamiento, y le resta a cada
    semilla su sesgo por hora UTC y pixel de esos dias, como (b40e) menos su sesgo de junio. En las horas de
    Kaggle mide, por variable, el MSE del ensemble, la varianza entre semillas y el producto de los errores de
    cada par de lineas. Con eso estima cada mezcla con los miembros de los finales (members; por defecto 40 en
    la referencia y 20 en las demas), que se acercan al limite de infinitas semillas, sin que gane solo por
    tener mas miembros. Compara cada mezcla:
      - con la referencia sola (delta_vs_reference): (b40e) menos su sesgo;
      - con la referencia con los miembros de los dos finales (delta_vs_more_seeds): sumar semillas del mismo
        modelo en lugar de entrenar otra linea.
    Una mezcla pasa si gana al menos BIAS_MIN_GAIN en todos los protocolos frente a la referencia, si la otra
    linea ya tiene final (existing_finals), o frente a mas semillas de la referencia, si habria que entrenarlo.

    Comprobaciones: sin restar nada, el ensemble de cada linea debe reproducir el de su comparacion.json hasta
    1e-5. Si en save_dir esta el resumen de bias_offset_analysis de su bateria, el ensemble menos su sesgo debe
    repetir train_last30_pixel_hour. Las estadisticas deben reproducir el MSE del ensemble real en float64, y la
    formula de la mezcla, una mezcla real. No genera submissions."""
    require(device is not None or torch.cuda.is_available(), "Este analisis requiere una GPU CUDA")
    require(reference in lines and len(lines) >= 2, "lines debe incluir la referencia y al menos otra linea")
    require(all(0 < weight <= 0.5 for weight in weights), "Los pesos de la otra linea van de 0 a 0,5")
    members = {name: BLEND_REFERENCE_MEMBERS if name == reference else BLEND_PARTNER_MEMBERS
               for name in lines} | dict(members or {})
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    sources = {}
    for name, suite_dir in lines.items():
        suite_dir = Path(suite_dir).resolve()
        specification = json.loads((suite_dir / "configuracion.json").read_text(encoding="utf-8"))
        comparison = json.loads((suite_dir / "comparacion.json").read_text(encoding="utf-8"))
        require(specification.get("kind") == "generalization_suite", f"No es una bateria de generalizacion: {suite_dir}")
        require(data["hashes"] == specification["data_sha256"], f"La data no coincide con la de {suite_dir.name}")
        configs = [config for config in specification["candidates"] if config["name"] == name]
        require(len(configs) == 1, f"La bateria {suite_dir.name} no entreno {name}")
        rows = {row["protocol"]: row for row in comparison["rows"] if row["candidate"] == name}
        earlier_path = Path(save_dir).resolve() / f"sesgo_medio_{suite_dir.name}" / "resumen.json"
        earlier = {}
        if earlier_path.is_file():
            for result in json.loads(earlier_path.read_text(encoding="utf-8"))["rows"]:
                if result["epoch"] == "last_epoch" and result["candidate"] == name:
                    earlier[result["protocol"]] = result["variants"].get("train_last30_pixel_hour")
        sources[name] = {"suite_dir": suite_dir, "specification": specification, "config": configs[0],
                         "rows": rows, "earlier": earlier, "earlier_path": earlier_path if earlier else None}
    protocols = sources[reference]["specification"]["protocols"]
    require(all(source["specification"]["protocols"] == protocols for source in sources.values()),
            "Las baterias no usan los mismos protocolos")
    require(len(protocols) >= 2, "Los pesos por variable se ajustan en otro protocolo: se necesitan al menos 2")
    partners = [name for name in lines if name != reference]
    print(f"Mezcla de lineas: {reference} con {partners}, ultima epoca, sin entrenar", flush=True)
    for name, source in sources.items():
        print(f"  {name}: {source['suite_dir'].name}, semillas {source['specification']['seeds']}, "
              f"{members[name]} miembros en su final", flush=True)
    started = time.perf_counter()
    window_cache, results, tables = {}, [], {}
    for protocol, split in protocols.items():
        training, validation, _, local_reference = prepare_context(data, split["cutoff"], split["validation_start"])
        recent_start = (pd.to_datetime(split["cutoff"], format="%Y%m%d%H")
                        - pd.Timedelta(days=recent_days)).strftime("%Y%m%d%H")
        recent = training & (data["times"] >= recent_start)
        recent_times, validation_times = data["times"][recent], data["times"][validation]
        target = data["Y"][validation]
        evaluated = np.isin(hours(validation_times), KAGGLE_UTC_HOURS)
        evaluated_utc = hours(validation_times[evaluated])
        truth_evaluated = target[evaluated].astype(np.float64)
        statistics, line_rows = {}, {}
        for name, source in sources.items():
            config, row = source["config"], source["rows"].get(protocol)
            require(row is not None and row.get("last_epoch_ensemble_score") is not None,
                    f"La bateria {source['suite_dir'].name} no tiene ultima epoca de {name} en {protocol}")
            key = config_windows(config)
            if key not in window_cache:
                window_cache[key] = make_windows(data["X"], data["times"], *key)
            windows = window_cache[key]
            seeds = source["specification"]["seeds"]
            raw_errors = np.empty((len(seeds), int(evaluated.sum()), 70, 35, len(VARS)), dtype=np.float32)
            corrected_errors = np.empty_like(raw_errors)
            validation_sum, offset_sum, checkpoints = None, None, []
            for index, seed in enumerate(seeds):
                folder = source["suite_dir"] / protocol / f"{name}_seed{seed}"
                report = json.loads((folder / "metricas.json").read_text(encoding="utf-8"))
                digest = sha256(folder / "checkpoint_last.pt")
                require(digest == report["last_checkpoint_sha256"],
                        f"El checkpoint no coincide con metricas.json: {folder / 'checkpoint_last.pt'}")
                model, context, saved = load_candidate(folder / "checkpoint_last.pt", device)
                require(saved["cutoff_utc"] == split["cutoff"] and saved["data_sha256"] == data["hashes"]
                        and saved["config"] == {**config, "name": f"{name}_seed{seed}", "seed": int(seed)},
                        f"Checkpoint de otra configuracion o corte: {folder / 'checkpoint_last.pt'}")
                sums = ResidualSums()
                sums.add(predict(model, windows[recent], recent_times, context, device, inference_batch_size),
                         data["Y"][recent], recent_times)
                offset = sums.offset("pixel_hour")
                prediction = predict(model, windows[validation], validation_times, context, device, inference_batch_size)
                error = prediction[evaluated].astype(np.float64) - truth_evaluated
                raw_errors[index] = error
                corrected_errors[index] = error - offset[evaluated_utc]
                validation_sum = (prediction.astype(np.float64) if validation_sum is None
                                  else validation_sum + prediction)
                offset_sum = offset if offset_sum is None else offset_sum + offset
                checkpoints.append({"seed": int(seed), "checkpoint": f"{protocol}/{folder.name}/checkpoint_last.pt",
                                    "sha256": digest})
                del model, context, prediction, error
                gc.collect()
                torch.cuda.empty_cache()
            ensemble = validation_sum / len(seeds)
            raw = offset_scores(ensemble.astype(np.float32), target, validation_times, local_reference)
            difference = raw["local_score"] - row["last_epoch_ensemble_score"]
            require(abs(difference) < 1e-5, f"El ensemble no reproduce la bateria ({protocol}, {name}): "
                                            f"diferencia {difference:.2e}")
            corrected = offset_scores(subtract_offset(ensemble, validation_times, offset_sum / len(seeds), "pixel_hour"),
                                      target, validation_times, local_reference)
            reproduces_bias = None
            previous = source["earlier"].get(protocol)
            if previous is not None:
                reproduces_bias = corrected["kaggle_estimate_kaggle_hours"] - previous["kaggle_estimate_kaggle_hours"]
                require(abs(reproduces_bias) < 1e-5, f"No se repite bias_offset_analysis ({protocol}, {name}): "
                                                     f"diferencia {reproduces_bias:.2e}")
            statistics[name] = {"raw": blend_statistics(raw_errors), "corrected": blend_statistics(corrected_errors)}
            del raw_errors, corrected_errors
            gc.collect()
            # El MSE del ensemble real en float64. metric() acumula en float32 sobre ~274.000 valores y lo
            # subestima en ~2e-4 relativo (los cuadrados pequenos se redondean contra una suma grande): su
            # estimacion queda ~5e-5 por encima, igual para todas las lineas. Aqui se compara en float64.
            ensemble_error = ensemble[evaluated] - truth_evaluated
            direct = {"raw": (ensemble_error ** 2).mean((0, 1, 2)),
                      "corrected": ((ensemble_error - (offset_sum / len(seeds))[evaluated_utc]) ** 2).mean((0, 1, 2))}
            del ensemble_error
            checks = {kind: float(np.max(np.abs(statistics[name][kind]["ensemble_mse"] - values) / values))
                      for kind, values in direct.items()}
            require(all(value < 1e-6 for value in checks.values()),
                    f"Las estadisticas no reproducen el ensemble ({protocol}, {name}): {checks}")
            float32_difference = {kind: estimate_from_mse(direct[kind]) - scores["kaggle_estimate_kaggle_hours"]
                                  for kind, scores in (("raw", raw), ("corrected", corrected))}
            line_rows[name] = {
                "suite": source["suite_dir"].name, "seeds": seeds, "checkpoints": checkpoints, "final_members": members[name],
                "reproduces_suite": {"suite_local_score": row["last_epoch_ensemble_score"], "difference": difference},
                "reproduces_bias_analysis": reproduces_bias, "statistics_check_relative_mse": checks,
                "float64_minus_float32_metric_kaggle_hours": float32_difference,
                "raw": raw, "corrected": corrected,
                **{f"{kind}_by_variable": {
                    "ensemble_rmse": dict(zip(VARS, map(float, np.sqrt(values["ensemble_mse"])))),
                    "seed_rmse_spread": dict(zip(VARS, map(float, np.sqrt(values["seed_variance"])))),
                    "limit_rmse": dict(zip(VARS, map(float, np.sqrt(np.maximum(values["limit_mse"], 0)))))}
                   for kind, values in statistics[name].items()},
                "estimate_final_members": {kind: estimate_from_mse(expected_mse(values, members[name]))
                                           for kind, values in statistics[name].items()},
                "estimate_infinite_seeds": {kind: estimate_from_mse(values["limit_mse"])
                                            for kind, values in statistics[name].items()}}
            print(f"[{protocol}] {name}: {len(seeds)} semillas, horas de Kaggle sin y con la resta "
                  f"{raw['kaggle_estimate_kaggle_hours']:.5f} -> {corrected['kaggle_estimate_kaggle_hours']:.5f}", flush=True)
        reference_members = members[reference]
        partner_rows = {}
        for partner in partners:
            partner_members = members[partner]
            more_seeds = reference_members + partner_members
            blocks = {}
            for kind in ("raw", "corrected"):
                first, second = statistics[reference][kind], statistics[partner][kind]
                cross = (first["mean"] * second["mean"]).mean((0, 1, 2))
                direct = ((0.5 * first["mean"] + 0.5 * second["mean"]) ** 2).mean((0, 1, 2))
                formula = expected_blend_mse(0.5, {"limit_mse": first["ensemble_mse"], "seed_variance": np.zeros(len(VARS))},
                                             {"limit_mse": second["ensemble_mse"], "seed_variance": np.zeros(len(VARS))},
                                             cross, np.inf, np.inf)
                formula_check = float(np.max(np.abs(direct - formula) / direct))
                require(formula_check < 1e-9, f"La formula de la mezcla no reproduce una mezcla real: {formula_check:.2e}")
                alone = estimate_from_mse(expected_mse(first, reference_members))
                seeds_added = estimate_from_mse(expected_mse(first, more_seeds))
                alone_infinite = estimate_from_mse(first["limit_mse"])
                limits = np.maximum(first["limit_mse"], 1e-12) * np.maximum(second["limit_mse"], 1e-12)
                variants = {}
                for weight in weights:
                    blended = estimate_from_mse(expected_blend_mse(weight, first, second, cross,
                                                                   reference_members, partner_members))
                    infinite = estimate_from_mse(expected_blend_mse(weight, first, second, cross, np.inf, np.inf))
                    variants[f"w{weight:.1f}"] = {"weights": dict(zip(VARS, [float(weight)] * len(VARS))),
                                                  "estimate": blended, "delta_vs_reference": blended - alone,
                                                  "delta_vs_more_seeds": blended - seeds_added,
                                                  "delta_infinite_seeds": infinite - alone_infinite}
                optimum = optimal_blend_weight(first, second, cross, reference_members, partner_members, max(weights))
                blocks[kind] = {"cross": cross, "optimum": optimum, "alone": alone, "seeds_added": seeds_added,
                                "alone_infinite": alone_infinite, "variants": variants,
                                "formula_check": formula_check,
                                "limit_error_correlation": dict(zip(VARS, map(float, cross / np.sqrt(limits)))),
                                "optimal_weight_in_sample": dict(zip(VARS, map(float, optimum)))}
            partner_rows[partner] = blocks
        results.append({"protocol": protocol, "hours": {"recent_training": int(recent.sum()),
                                                        "validation": int(validation.sum()),
                                                        "validation_kaggle_hours": int(evaluated.sum())},
                        "lines": line_rows, "partners": partner_rows})
        # Para los pesos ajustados en el otro protocolo basta el MSE limite y la varianza entre semillas.
        tables[protocol] = {name: {kind: {field: values[field] for field in ("limit_mse", "seed_variance")}
                                   for kind, values in by_kind.items()}
                            for name, by_kind in statistics.items()}
        del statistics
        del training, validation, recent
        gc.collect()
    # Pesos por variable ajustados en los otros protocolos (A con los de B y B con los de A): no usa la propia
    # validacion para elegirlos, aunque A y B validan los mismos dias.
    for result in results:
        others = [item for item in results if item["protocol"] != result["protocol"]]
        statistics = tables[result["protocol"]]
        for partner, blocks in result["partners"].items():
            for kind, block in blocks.items():
                weight = np.mean([item["partners"][partner][kind]["optimum"] for item in others], axis=0)
                first, second = statistics[reference][kind], statistics[partner][kind]
                blended = estimate_from_mse(expected_blend_mse(weight, first, second, block["cross"],
                                                               members[reference], members[partner]))
                infinite = estimate_from_mse(expected_blend_mse(weight, first, second, block["cross"], np.inf, np.inf))
                block["variants"]["per_variable_cross"] = {
                    "weights": dict(zip(VARS, map(float, weight))), "estimate": blended,
                    "delta_vs_reference": blended - block["alone"], "delta_vs_more_seeds": blended - block["seeds_added"],
                    "delta_infinite_seeds": infinite - block["alone_infinite"]}
    for result in results:
        for blocks in result["partners"].values():
            for block in blocks.values():
                block["cross"] = dict(zip(VARS, map(float, block.pop("cross"))))
                block.pop("optimum")
    del tables
    gc.collect()
    table, passing = {}, []
    for partner in partners:
        for variant in results[0]["partners"][partner]["corrected"]["variants"]:
            entry = {}
            for field, kind, source_field in (("delta_vs_reference", "corrected", "delta_vs_reference"),
                                              ("delta_vs_more_seeds", "corrected", "delta_vs_more_seeds"),
                                              ("delta_infinite_seeds", "corrected", "delta_infinite_seeds"),
                                              ("delta_vs_reference_without_offset", "raw", "delta_vs_reference")):
                entry[field] = {result["protocol"]: result["partners"][partner][kind]["variants"][variant][source_field]
                                for result in results}
            entry["weights"] = {result["protocol"]: result["partners"][partner]["corrected"]["variants"][variant]["weights"]
                                for result in results}
            criterion = "delta_vs_reference" if partner in existing_finals else "delta_vs_more_seeds"
            entry["criterion"] = criterion
            table.setdefault(partner, {})[variant] = entry
            if all(value >= BIAS_MIN_GAIN for value in entry[criterion].values()):
                passing.append({"partner": partner, "variant": variant, "criterion": criterion,
                                "mean_gain": float(np.mean(list(entry[criterion].values())))})
    passing.sort(key=lambda item: -item["mean_gain"])
    summary = {"kind": "line_blend_analysis", "reference": reference,
               "lines": {name: {"suite": source["suite_dir"].name, "candidate_set": source["specification"]["candidate_set"],
                                "suite_engine_sha256": source["specification"]["engine_sha256"],
                                "seeds": source["specification"]["seeds"], "final_members": members[name],
                                "existing_final": name == reference or name in existing_finals,
                                "bias_analysis_compared": source["earlier_path"].parent.name if source["earlier_path"] else None}
                         for name, source in sources.items()},
               "engine_sha256": engine_sha, "data_sha256": data["hashes"], "protocols": protocols, "epoch": "last_epoch",
               "settings": {"weights": list(weights), "per_variable_cross": "pesos por variable ajustados en el otro protocolo",
                            "offset": {"granularity": "pixel_hour", "recent_days": recent_days, "per_seed": True},
                            "minimum_gain_kaggle_hours": BIAS_MIN_GAIN, "existing_finals": list(existing_finals),
                            "seed_noise": "MSE esperado = MSE con infinitas semillas + varianza entre semillas / miembros"},
               "delta_kaggle_estimate_kaggle_hours": table, "passing": passing,
               "best": passing[0] if passing else None,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "kaggle_submission_uploaded": False, "rows": results}
    folder = Path(save_dir).resolve() / f"mezcla_lineas_{sources[reference]['suite_dir'].name}"
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "resumen.json", summary)
    names = list(protocols)
    frame = pd.DataFrame([{"otra linea": partner, "mezcla": variant, "criterio": entry["criterion"],
                           **{f"{protocol} vs ref": entry["delta_vs_reference"][protocol] for protocol in names},
                           **{f"{protocol} vs mas semillas": entry["delta_vs_more_seeds"][protocol] for protocol in names}}
                          for partner, block in table.items() for variant, entry in block.items()])
    print("Cambio de la estimacion Kaggle en las horas de Kaggle, con la resta del sesgo (positivo = mejor):")
    print(frame.round(5).to_string(index=False), flush=True)
    print("Mezclas que pasan el criterio:", json.dumps(passing), flush=True)
    print("Resumen:", folder / "resumen.json", flush=True)
    return {"folder": folder, "summary": summary}


# === FINAL DE LA MEZCLA: (b40e) con el final de otra linea, menos el sesgo de junio de la mezcla. ===
# En line_blend_analysis solo paso run_gru, con los 6 pesos. best fue w0.4: frente a 20 semillas mas del modelo
# de (b40e), +0,0027 en A y +0,0030 en B; frente a (b40e) menos su sesgo, +0,0030 y +0,0034, en las horas de Kaggle.
# Su final obtuvo 0,51257 de publico. La linea que se entrena y se mezcla la elige el notebook
# (BLEND_FINAL_CANDIDATE y BLEND_FINAL_SET); el peso de la otra linea queda en 0,4.
BLEND_FINAL_WEIGHT = 0.4


def offset_statistics(offset):
    """Tamano del sesgo por hora UTC y pixel, en todas las horas y en las de Kaggle."""
    references = np.array(OFFICIAL_RMSE)
    rms_kaggle = np.sqrt((offset[list(KAGGLE_UTC_HOURS)] ** 2).mean((0, 1, 2)))
    return {"mean": dict(zip(VARS, map(float, offset.mean((0, 1, 2))))),
            "rms": dict(zip(VARS, map(float, np.sqrt((offset ** 2).mean((0, 1, 2)))))),
            "rms_kaggle_hours": dict(zip(VARS, map(float, rms_kaggle))),
            "rms_kaggle_hours_relative_to_kaggle_constants": dict(zip(VARS, map(float, rms_kaggle / references))),
            "max_abs": dict(zip(VARS, map(float, np.abs(offset).max((0, 1, 2)))))}


def csv_change(new, old):
    """RMS de la diferencia entre dos CSV, en unidades y relativo a las constantes de Kaggle."""
    rms = np.sqrt(((new - old) ** 2).mean(0))
    return {"rmse": dict(zip(VARS, map(float, rms))),
            "relative_to_kaggle_constants": dict(zip(VARS, map(float, rms / np.array(OFFICIAL_RMSE))))}


def final_line_blend(data_dir, save_dir, engine_sha, reference_dir, partner_dir, *, partner_weight=BLEND_FINAL_WEIGHT,
                     recent_days=BIAS_RECENT_DAYS, inference_batch_size=128, generate_csv=True, device=None):
    """Mezcla de dos finales de ultima epoca con todo el train, menos el sesgo reciente de la mezcla.

    Cada miembro de reference_dir (por ejemplo (b40e), 40 checkpoints) pesa (1 - partner_weight) / sus miembros,
    y cada uno de partner_dir (por ejemplo el final de run_gru, 20), partner_weight / sus miembros: la mezcla de
    line_blend_analysis. Mide el sesgo de cada final por hora UTC y pixel en sus horas de entrenamiento de los
    ultimos recent_days dias antes de FINAL_CUTOFF, como final_recent_offset, y resta el de la mezcla, que es
    la misma mezcla de los dos sesgos. Copia los checkpoints y guarda el sesgo junto al manifiesto (post_offset),
    asi que inference_from_manifest lo resta igual en el test y en el producto. No usa el test ni reentrena.

    Comprobaciones:
      - los dos son finales de ultima epoca con todo el train, sin un sesgo ya restado, con pesos iguales por
        miembro, la misma data y checkpoints con nombres distintos;
      - si en save_dir esta el final menos su sesgo (final_recent_offset) de reference_dir con los mismos dias,
        el sesgo de la referencia medido aqui debe repetir el suyo hasta 1e-4;
      - si los dos finales tienen CSV, el de la mezcla debe ser su mezcla menos el sesgo, hasta el redondeo.
    Enviar el CSV o usarlo en el producto lo decide Daniel (DEF-08)."""
    require(device is not None or torch.cuda.is_available(), "Este final requiere una GPU CUDA")
    require(0 < partner_weight < 1, "partner_weight va de 0 a 1")
    require(int(recent_days) == recent_days and recent_days >= 1, "recent_days: dias enteros, al menos 1")
    sources = []
    for role, folder, weight in (("reference", reference_dir, 1 - partner_weight), ("partner", partner_dir, partner_weight)):
        folder = Path(folder).resolve()
        specification = json.loads((folder / "configuracion.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "seleccion.json").read_text(encoding="utf-8"))
        require(specification.get("kind") in ("final_fit", "final_combination") and "selection" not in specification
                and specification.get("cutoff_utc") == FINAL_CUTOFF,
                f"Solo se mezclan finales de ultima epoca con todo el train: {folder}")
        require(manifest["aggregation"] == "weighted_mean" and manifest["variables"] == VARS
                and manifest["window_policy"] == WINDOW_POLICY and "post_offset" not in manifest,
                f"Manifiesto incompatible o con un sesgo ya restado: {folder}")
        member_weights = np.array([member["weight"] for member in manifest["members"]])
        require(abs(member_weights.sum() - 1) < 1e-7 and np.allclose(member_weights, member_weights[0]),
                f"Se esperan pesos iguales por miembro: {folder}")
        sources.append({"role": role, "folder": folder, "specification": specification, "manifest": manifest,
                        "name": specification["candidate"]["name"], "weight": float(weight),
                        "manifest_sha256": sha256(folder / "seleccion.json")})
    reference, partner = sources
    require(reference["name"] != partner["name"], "Los dos finales son de la misma linea")
    names = [member["checkpoint"] for source in sources for member in source["manifest"]["members"]]
    require(len(set(names)) == len(names), "Hay checkpoints con el mismo nombre en los dos finales")
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    require(all(data["hashes"] == source["specification"]["data_sha256"] for source in sources),
            "La data no coincide con la de los finales")
    start = (pd.to_datetime(FINAL_CUTOFF, format="%Y%m%d%H") - pd.Timedelta(days=int(recent_days))).strftime("%Y%m%d%H")
    recent = (data["times"] >= start) & (data["times"] < FINAL_CUTOFF)
    require(set(hours(data["times"][recent]).tolist()) == set(range(24)), "Faltan horas UTC en el periodo reciente")
    specification = {"kind": "final_line_blend", "engine_sha256": engine_sha, "cutoff_utc": FINAL_CUTOFF,
                     "data_sha256": data["hashes"], "window_policy": WINDOW_POLICY,
                     "sources": [{"role": source["role"], "suite": source["folder"].name,
                                  "candidate": source["specification"]["candidate"],
                                  "seeds": source["specification"]["seeds"], "weight": source["weight"],
                                  "members": len(source["manifest"]["members"]),
                                  "manifest_sha256": source["manifest_sha256"],
                                  "engine_sha256": source["specification"]["engine_sha256"]} for source in sources],
                     "offset": {"granularity": "pixel_hour", "period_utc": [start, FINAL_CUTOFF],
                                "recent_days": int(recent_days)}}
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    suite_dir = (Path(save_dir).resolve()
                 / f"final_mezcla_{reference['name']}_{partner['name']}_sesgo{int(recent_days)}_{signature}")
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_json(suite_dir / "configuracion.json", specification)
    print(f"Mezcla de finales: {1 - partner_weight:.2f} x {reference['folder'].name} "
          f"({len(reference['manifest']['members'])} checkpoints) + {partner_weight:.2f} x {partner['folder'].name} "
          f"({len(partner['manifest']['members'])}); sesgo de {int(recent.sum())} horas de train desde {start}", flush=True)
    print("Salidas persistentes:", suite_dir, flush=True)
    started = time.perf_counter()
    members, offsets, windows_cache = [], {}, {}
    for source in sources:
        sums, count = ResidualSums(), len(source["manifest"]["members"])
        for member in source["manifest"]["members"]:
            origin, destination = source["folder"] / member["checkpoint"], suite_dir / member["checkpoint"]
            require(sha256(origin) == member["sha256"], f"El checkpoint no coincide con su manifiesto: {origin}")
            if not (destination.is_file() and sha256(destination) == member["sha256"]):
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".tmp")
                shutil.copyfile(origin, temporary)
                temporary.replace(destination)
                require(sha256(destination) == member["sha256"], f"La copia no coincide: {destination}")
            for extra in ("metricas.json", "historial.json"):
                if (origin.parent / extra).is_file():
                    shutil.copyfile(origin.parent / extra, destination.parent / extra)
            model, context, saved = load_candidate(destination, device)
            require(saved["cutoff_utc"] == FINAL_CUTOFF and saved["data_sha256"] == data["hashes"],
                    f"Checkpoint de otro corte o data: {origin}")
            key = config_windows(saved["config"])
            if key not in windows_cache:
                windows_cache[key] = make_windows(data["X"], data["times"], *key)
            prediction = predict(model, windows_cache[key][recent], data["times"][recent], context, device,
                                 inference_batch_size)
            sums.add(prediction, data["Y"][recent], data["times"][recent])
            members.append({"checkpoint": member["checkpoint"], "weight": source["weight"] / count,
                            "sha256": member["sha256"]})
            del model, context, prediction
            gc.collect()
            torch.cuda.empty_cache()
        offsets[source["role"]] = sums.offset("pixel_hour")
        print(f"  {source['name']}: {count} checkpoints, sesgo medido", flush=True)
    del windows_cache
    gc.collect()
    # El sesgo es lineal en la prediccion: el de la mezcla es la mezcla de los sesgos de cada final.
    offset = reference["weight"] * offsets["reference"] + partner["weight"] * offsets["partner"]
    earlier = []
    for configuration in sorted(Path(save_dir).resolve().glob(f"final_{reference['name']}_sesgo{int(recent_days)}_*/configuracion.json")):
        previous = json.loads(configuration.read_text(encoding="utf-8"))
        if (previous.get("kind") == "final_recent_offset" and previous.get("source") == reference["folder"].name
                and previous.get("source_manifest_sha256") == reference["manifest_sha256"]
                and previous.get("offset", {}).get("period_utc") == [start, FINAL_CUTOFF]
                and (configuration.parent / "sesgo_pixel_hora.npy").is_file()):
            earlier.append(configuration.parent)
    reproduces_reference_offset = None
    if earlier:
        saved_offset = np.load(earlier[0] / "sesgo_pixel_hora.npy", allow_pickle=False)
        reproduces_reference_offset = {"suite": earlier[0].name,
                                       "max_abs_difference": float(np.abs(saved_offset - offsets["reference"]).max())}
        require(reproduces_reference_offset["max_abs_difference"] < 1e-4,
                f"El sesgo de la referencia no repite el de {earlier[0].name}: "
                f"{reproduces_reference_offset['max_abs_difference']:.2e}")
    offset_path = suite_dir / "sesgo_pixel_hora.npy"
    with offset_path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, offset)
    offset_path.with_suffix(".tmp").replace(offset_path)
    weights = np.array([member["weight"] for member in members])
    require(abs(weights.sum() - 1) < 1e-9, "Los pesos de la mezcla no suman 1")
    manifest = {"version": 1, "selected_candidate": f"mezcla_{reference['name']}_{partner['name']}_sesgo{int(recent_days)}",
                "aggregation": "weighted_mean", "members": members, "local_score": None,
                "criterion": "line_blend_of_final_fits_minus_recent_pixel_hour_bias", "cutoff_utc": FINAL_CUTOFF,
                "engine_sha256": engine_sha, "variables": VARS, "window_policy": WINDOW_POLICY,
                "blend": {source["role"]: {"suite": source["folder"].name, "candidate": source["name"],
                                           "weight": source["weight"], "members": len(source["manifest"]["members"])}
                          for source in sources},
                "post_offset": {"file": offset_path.name, "sha256": sha256(offset_path), "granularity": "pixel_hour",
                                "period_utc": [start, FINAL_CUTOFF], "hours": int(recent.sum()),
                                "operation": "prediccion - sesgo[hora UTC]"},
                "derived_from": [{"suite": source["folder"].name, "manifest_sha256": source["manifest_sha256"]}
                                 for source in sources]}
    save_json(suite_dir / "seleccion.json", manifest)
    csv_status, comparison = {"generated": False}, None
    if generate_csv:
        test_prediction = inference_from_manifest(suite_dir, data["X_test"], data["times_test"], manifest,
                                                   device, inference_batch_size)
        csv_status = write_submission(test_prediction, data["times_test"], data["sample"], suite_dir / "submission.csv")
        blended = pd.read_csv(suite_dir / "submission.csv")[VARS].to_numpy(np.float64)
        evaluated = np.array([t for t in data["times_test"] if int(t[-2:]) in KAGGLE_UTC_HOURS])
        comparison = {"sources_with_csv": [source["folder"].name for source in sources
                                           if (source["folder"] / "submission.csv").is_file()]}
        if len(comparison["sources_with_csv"]) == len(sources):
            frames = {source["role"]: pd.read_csv(source["folder"] / "submission.csv")[VARS].to_numpy(np.float64)
                      for source in sources}
            # El CSV de la mezcla debe ser la mezcla de los CSV de los dos finales menos el sesgo, hasta el redondeo.
            expected = (reference["weight"] * frames["reference"] + partner["weight"] * frames["partner"]
                        - offset[hours(evaluated)].reshape(-1, len(VARS)))
            comparison["max_abs_difference_vs_expected"] = dict(zip(VARS, map(float, np.abs(blended - expected).max(0))))
            require(max(comparison["max_abs_difference_vs_expected"].values()) < 0.01,
                    "El CSV de la mezcla no es la mezcla de los CSV de los finales menos el sesgo")
            comparison["rms_change_vs_source"] = {source["folder"].name: csv_change(blended, frames[source["role"]])
                                                  for source in sources}
        if earlier and (earlier[0] / "submission.csv").is_file():
            # Frente a la referencia menos su propio sesgo, por ejemplo (b40e) menos su sesgo de junio (0,50505).
            comparison["reference_minus_offset_csv"] = earlier[0].name
            comparison["rms_change_vs_reference_minus_offset"] = csv_change(
                blended, pd.read_csv(earlier[0] / "submission.csv")[VARS].to_numpy(np.float64))
        # Frente a las otras mezclas de la misma referencia y los mismos dias, por ejemplo la de run_gru (0,51257).
        other_blends = {}
        for configuration in sorted(Path(save_dir).resolve().glob(
                f"final_mezcla_{reference['name']}_*_sesgo{int(recent_days)}_*/configuracion.json")):
            if configuration.parent == suite_dir or not (configuration.parent / "submission.csv").is_file():
                continue
            previous = json.loads(configuration.read_text(encoding="utf-8"))
            previous_reference = [item for item in previous.get("sources", []) if item.get("role") == "reference"]
            if (previous.get("kind") == "final_line_blend" and len(previous_reference) == 1
                    and previous_reference[0].get("manifest_sha256") == reference["manifest_sha256"]
                    and previous.get("offset", {}).get("period_utc") == [start, FINAL_CUTOFF]):
                other_blends[configuration.parent.name] = csv_change(
                    blended, pd.read_csv(configuration.parent / "submission.csv")[VARS].to_numpy(np.float64))
        comparison["rms_change_vs_other_blends"] = other_blends
    summary = {"status": "completed", "kind": "final_line_blend",
               "blend": manifest["blend"], "members": len(members), "cutoff_utc": FINAL_CUTOFF,
               "offset_period_utc": [start, FINAL_CUTOFF], "offset_hours": int(recent.sum()),
               "offset_statistics": {"blend": offset_statistics(offset),
                                     **{source["role"]: offset_statistics(offsets[source["role"]]) for source in sources}},
               "reproduces_reference_offset": reproduces_reference_offset,
               "comparison": comparison, "validation": None,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "submission": csv_status, "kaggle_submission_uploaded": False, "public_score": None, "private_score": None}
    save_json(suite_dir / "resumen.json", summary)
    print(json.dumps({key: summary[key] for key in ("blend", "offset_hours", "reproduces_reference_offset",
                                                     "comparison", "submission")}, indent=2), flush=True)
    print("Resumen:", suite_dir / "resumen.json", flush=True)
    return {"suite_dir": suite_dir, "summary": summary, "manifest": manifest}


# === TERCERA LINEA: otra linea sobre la mezcla de 0,51257, sin entrenar. ===
# La mezcla de lineas (line_blend_analysis) encontro run_gru: errores correlacionados 0,96 con los de la CNN de
# (b40e), +0,003 estimado y +0,0075 de publico. Las variantes de la misma CNN se correlacionan 0,994 a 0,998 y no
# pasaron. Aqui la base es la mezcla de 0,51257 y se busca una tercera linea que le sume.
THIRD_LINE_BASE_WEIGHTS = (0.6, 0.4)     # CNN de (b40e) y run_gru, como en la mezcla de 0,51257
THIRD_LINE_BASE_MEMBERS = (40, 20)       # miembros de sus finales
THIRD_LINE_MEMBERS = 20                  # miembros del final de la tercera linea
# Pesos (CNN, run_gru, tercera linea). "add" agrega la tercera linea sin cambiar la proporcion 60/40 de la base;
# "split_gru" le da la mitad del peso de run_gru, y "replace_gru", todo.
THIRD_LINE_MIXES = {"add0.1": (0.54, 0.36, 0.10), "add0.2": (0.48, 0.32, 0.20), "add0.3": (0.42, 0.28, 0.30),
                    "split_gru": (0.6, 0.2, 0.2), "replace_gru": (0.6, 0.0, 0.4)}
# Lineas con un final ya entrenado: su mezcla se compara con la base. Las demas necesitarian entrenar 20
# semillas, asi que se comparan con gastar esas 20 en la base: 12 de la CNN y 8 de run_gru.
THIRD_LINE_EXISTING_FINALS = ("gfs_bias_wide_long_terrain",)


def expected_mix_mse(weights, statistics, crosses, members):
    """MSE esperado de suma_i peso_i * linea_i, por variable, con members[i] miembros en cada linea.

    statistics[i] es el blend_statistics de cada linea y crosses[(i, j)], con i < j, el producto medio de los
    errores de sus ensembles. Con dos lineas es expected_blend_mse."""
    total = np.zeros(len(VARS))
    for weight, line, count in zip(weights, statistics, members):
        total += weight ** 2 * expected_mse(line, count)
    for (first, second), cross in crosses.items():
        total += 2 * weights[first] * weights[second] * cross
    return total


def third_line_source(name, suite_dir, data):
    """Configuracion y comparacion de un candidato en su bateria, como en line_blend_analysis."""
    suite_dir = Path(suite_dir).resolve()
    specification = json.loads((suite_dir / "configuracion.json").read_text(encoding="utf-8"))
    comparison = json.loads((suite_dir / "comparacion.json").read_text(encoding="utf-8"))
    require(specification.get("kind") == "generalization_suite", f"No es una bateria de generalizacion: {suite_dir}")
    require(data["hashes"] == specification["data_sha256"], f"La data no coincide con la de {suite_dir.name}")
    configs = [config for config in specification["candidates"] if config["name"] == name]
    require(len(configs) == 1, f"La bateria {suite_dir.name} no entreno {name}")
    return {"name": name, "suite_dir": suite_dir, "specification": specification, "config": configs[0],
            "rows": {row["protocol"]: row for row in comparison["rows"] if row["candidate"] == name}}


def third_line_statistics(source, protocol, split, data, period, window_cache, device, inference_batch_size):
    """Errores de cada semilla de una linea en las horas de Kaggle de la validacion, menos su sesgo por hora UTC
    y pixel de los ultimos dias de entrenamiento: la misma medicion que line_blend_analysis con "corrected".

    Comprueba que el ensemble sin restar nada reproduzca su bateria y que las estadisticas reproduzcan el MSE
    del ensemble menos su sesgo, en float64."""
    name, config, row = source["name"], source["config"], source["rows"].get(protocol)
    require(row is not None and row.get("last_epoch_ensemble_score") is not None,
            f"La bateria {source['suite_dir'].name} no tiene ultima epoca de {name} en {protocol}")
    key = config_windows(config)
    if key not in window_cache:
        window_cache[key] = make_windows(data["X"], data["times"], *key)
    windows = window_cache[key]
    seeds = source["specification"]["seeds"]
    errors = np.empty((len(seeds), int(period["evaluated"].sum()), 70, 35, len(VARS)), dtype=np.float32)
    validation_sum, offset_sum, checkpoints = None, None, []
    for index, seed in enumerate(seeds):
        folder = source["suite_dir"] / protocol / f"{name}_seed{seed}"
        report = json.loads((folder / "metricas.json").read_text(encoding="utf-8"))
        digest = sha256(folder / "checkpoint_last.pt")
        require(digest == report["last_checkpoint_sha256"],
                f"El checkpoint no coincide con metricas.json: {folder / 'checkpoint_last.pt'}")
        model, context, saved = load_candidate(folder / "checkpoint_last.pt", device)
        require(saved["cutoff_utc"] == split["cutoff"] and saved["data_sha256"] == data["hashes"]
                and saved["config"] == {**config, "name": f"{name}_seed{seed}", "seed": int(seed)},
                f"Checkpoint de otra configuracion o corte: {folder / 'checkpoint_last.pt'}")
        sums = ResidualSums()
        sums.add(predict(model, windows[period["recent"]], period["recent_times"], context, device, inference_batch_size),
                 data["Y"][period["recent"]], period["recent_times"])
        offset = sums.offset("pixel_hour")
        prediction = predict(model, windows[period["validation"]], period["validation_times"], context, device,
                             inference_batch_size)
        error = prediction[period["evaluated"]].astype(np.float64) - period["truth"]
        errors[index] = error - offset[period["evaluated_utc"]]
        validation_sum = prediction.astype(np.float64) if validation_sum is None else validation_sum + prediction
        offset_sum = offset if offset_sum is None else offset_sum + offset
        checkpoints.append({"seed": int(seed), "checkpoint": f"{protocol}/{folder.name}/checkpoint_last.pt",
                            "sha256": digest})
        del model, context, prediction, error
        gc.collect()
        torch.cuda.empty_cache()
    ensemble = validation_sum / len(seeds)
    raw = offset_scores(ensemble.astype(np.float32), period["target"], period["validation_times"], period["reference"])
    difference = raw["local_score"] - row["last_epoch_ensemble_score"]
    require(abs(difference) < 1e-5, f"El ensemble no reproduce la bateria ({protocol}, {name}): "
                                    f"diferencia {difference:.2e}")
    statistics = blend_statistics(errors)
    del errors
    gc.collect()
    corrected_error = (ensemble[period["evaluated"]] - period["truth"]
                       - (offset_sum / len(seeds))[period["evaluated_utc"]])
    direct = (corrected_error ** 2).mean((0, 1, 2))
    check = float(np.max(np.abs(statistics["ensemble_mse"] - direct) / direct))
    require(check < 1e-6, f"Las estadisticas no reproducen el ensemble ({protocol}, {name}): {check:.2e}")
    return statistics, {"suite": source["suite_dir"].name, "seeds": seeds, "checkpoints": checkpoints,
                        "reproduces_suite": {"suite_local_score": row["last_epoch_ensemble_score"],
                                             "difference": difference},
                        "statistics_check_relative_mse": check,
                        "by_variable": {"ensemble_rmse": dict(zip(VARS, map(float, np.sqrt(statistics["ensemble_mse"])))),
                                        "seed_rmse_spread": dict(zip(VARS, map(float, np.sqrt(statistics["seed_variance"])))),
                                        "limit_rmse": dict(zip(VARS, map(float, np.sqrt(np.maximum(statistics["limit_mse"], 0)))))}}


def third_line_analysis(data_dir, save_dir, engine_sha, base, candidates, *, base_weights=THIRD_LINE_BASE_WEIGHTS,
                        base_members=THIRD_LINE_BASE_MEMBERS, members=THIRD_LINE_MEMBERS, mixes=THIRD_LINE_MIXES,
                        existing_finals=THIRD_LINE_EXISTING_FINALS, recent_days=BIAS_RECENT_DAYS,
                        inference_batch_size=128, device=None, not_found=None, tag=None):
    """Busca, sin entrenar, una tercera linea que sume a la mezcla de 0,51257 (0,6 CNN de (b40e) + 0,4 run_gru).

    base: {candidato: carpeta de su bateria}, la CNN y run_gru, en ese orden. candidates: {etiqueta: (candidato,
    carpeta de su bateria)}. Carga checkpoint_last.pt de cada semilla y le resta su sesgo por hora UTC y pixel de
    los ultimos recent_days dias de entrenamiento, como line_blend_analysis. En las horas de Kaggle mide el MSE de
    cada ensemble, la varianza entre semillas y el producto de los errores de cada par de lineas. Con eso estima
    cada mezcla de THIRD_LINE_MIXES con los miembros de los finales (40 + 20 en la base y 20 en la tercera linea),
    descontando el ruido de las semillas: una mezcla no gana solo por tener mas miembros. Compara cada mezcla:
      - con la base sola (delta_vs_base): la mezcla de 0,51257;
      - con la base con 20 miembros mas, 12 de la CNN y 8 de run_gru (delta_vs_more_seeds): gastar el
        entrenamiento del final de la tercera linea en la base.
    Una linea pasa si alguna mezcla gana al menos BIAS_MIN_GAIN en todos los protocolos frente a la base, si ya
    tiene final (existing_finals), o frente a mas semillas de la base, si habria que entrenarlo.

    Si una tercera linea no carga o no reproduce su bateria, queda en excluded con el motivo y sigue con las
    demas; la base debe cargar siempre. Si en save_dir esta la mezcla de lineas de la misma CNN y run_gru, la base
    debe repetir su estimacion de w0.4 hasta 1e-6. not_found registra las lineas cuya bateria no se encontro.
    tag separa corridas con otras lineas candidatas: guarda en tercera_linea_<tag>_<bateria de la CNN> en lugar
    de tercera_linea_<bateria de la CNN>, para no sobrescribir la corrida anterior. No genera submissions."""
    require(tag is None or (tag.isascii() and tag.replace("_", "").isalnum()), "tag: letras, numeros o _")
    require(device is not None or torch.cuda.is_available(), "Este analisis requiere una GPU CUDA")
    require(len(base) == 2 and len(base_weights) == 2 and abs(sum(base_weights) - 1) < 1e-9
            and len(base_members) == 2, "La base son dos lineas, con pesos que suman 1 y sus miembros")
    require(candidates, "Indicar al menos una tercera linea")
    require(all(len(weights) == 3 and min(weights) >= 0 and abs(sum(weights) - 1) < 1e-9 for weights in mixes.values()),
            "Cada mezcla: tres pesos no negativos que suman 1")
    device = torch.device(device or "cuda")
    data = load_official_data(data_dir)
    base_sources = [third_line_source(name, suite_dir, data) for name, suite_dir in base.items()]
    protocols = base_sources[0]["specification"]["protocols"]
    require(base_sources[1]["specification"]["protocols"] == protocols, "Las baterias de la base no usan los mismos protocolos")
    sources, excluded = {}, {}
    for label, (name, suite_dir) in candidates.items():
        try:
            source = third_line_source(name, suite_dir, data)
            require(source["specification"]["protocols"] == protocols, "Su bateria no usa los protocolos de la base")
            sources[label] = source
        except (OSError, KeyError, ValueError) as error:
            excluded[label] = {"stage": "configuracion", "reason": f"{type(error).__name__}: {error}"}
            print(f"  Excluida {label}: {excluded[label]['reason']}", flush=True)
    more_members = tuple(count + round(members * weight) for count, weight in zip(base_members, base_weights))
    print(f"Tercera linea sobre {list(base)} ({base_weights[0]:.1f} / {base_weights[1]:.1f}), ultima epoca, sin entrenar: "
          f"{len(sources)} lineas", flush=True)
    for label, source in sources.items():
        print(f"  {label}: {source['suite_dir'].name}, semillas {source['specification']['seeds']}", flush=True)
    earlier_path = Path(save_dir).resolve() / f"mezcla_lineas_{base_sources[0]['suite_dir'].name}" / "resumen.json"
    earlier = None
    if earlier_path.is_file() and tuple(base_weights) == (0.6, 0.4) and tuple(base_members) == (40, 20):
        previous = json.loads(earlier_path.read_text(encoding="utf-8"))
        previous_lines = previous.get("lines", {})
        if all(previous_lines.get(source["name"], {}).get("suite") == source["suite_dir"].name
               and previous_lines.get(source["name"], {}).get("final_members") == count
               for source, count in zip(base_sources, base_members)):
            earlier = {row["protocol"]: row["partners"][base_sources[1]["name"]]["corrected"]["variants"]["w0.4"]["estimate"]
                       for row in previous["rows"]}
    started = time.perf_counter()
    window_cache, results = {}, []
    for protocol, split in protocols.items():
        training, validation, _, local_reference = prepare_context(data, split["cutoff"], split["validation_start"])
        recent_start = (pd.to_datetime(split["cutoff"], format="%Y%m%d%H")
                        - pd.Timedelta(days=recent_days)).strftime("%Y%m%d%H")
        recent = training & (data["times"] >= recent_start)
        validation_times = data["times"][validation]
        evaluated = np.isin(hours(validation_times), KAGGLE_UTC_HOURS)
        period = {"recent": recent, "recent_times": data["times"][recent], "validation": validation,
                  "validation_times": validation_times, "target": data["Y"][validation], "evaluated": evaluated,
                  "evaluated_utc": hours(validation_times[evaluated]),
                  "truth": data["Y"][validation][evaluated].astype(np.float64), "reference": local_reference}
        base_statistics, base_rows = [], {}
        for source in base_sources:
            statistics, line_row = third_line_statistics(source, protocol, split, data, period, window_cache, device,
                                                         inference_batch_size)
            base_statistics.append(statistics)
            base_rows[source["name"]] = line_row
            print(f"[{protocol}] base {source['name']}: {len(line_row['seeds'])} semillas", flush=True)
        base_cross = {(0, 1): (base_statistics[0]["mean"] * base_statistics[1]["mean"]).mean((0, 1, 2))}
        base_alone = estimate_from_mse(expected_mix_mse(base_weights, base_statistics, base_cross, base_members))
        base_more = estimate_from_mse(expected_mix_mse(base_weights, base_statistics, base_cross, more_members))
        base_limit_mse = expected_mix_mse(base_weights, base_statistics, base_cross, (np.inf, np.inf))
        base_infinite = estimate_from_mse(base_limit_mse)
        reproduces_line_blend = None
        if earlier is not None and protocol in earlier:
            reproduces_line_blend = base_alone - earlier[protocol]
            require(abs(reproduces_line_blend) < 1e-6, f"La base no repite la mezcla de lineas ({protocol}): "
                                                      f"{reproduces_line_blend:.2e}")
        candidate_rows = {}
        for label, source in sources.items():
            if label in excluded:
                continue
            try:
                statistics, line_row = third_line_statistics(source, protocol, split, data, period, window_cache,
                                                             device, inference_batch_size)
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                excluded[label] = {"stage": protocol, "reason": f"{type(error).__name__}: {error}"}
                print(f"  Excluida {label}: {excluded[label]['reason']}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            lines = base_statistics + [statistics]
            crosses = {(0, 1): base_cross[(0, 1)],
                       (0, 2): (base_statistics[0]["mean"] * statistics["mean"]).mean((0, 1, 2)),
                       (1, 2): (base_statistics[1]["mean"] * statistics["mean"]).mean((0, 1, 2))}
            check_weights = THIRD_LINE_MIXES["add0.3"]
            direct = ((check_weights[0] * base_statistics[0]["mean"] + check_weights[1] * base_statistics[1]["mean"]
                       + check_weights[2] * statistics["mean"]) ** 2).mean((0, 1, 2))
            observed = [{"limit_mse": line["ensemble_mse"], "seed_variance": np.zeros(len(VARS))} for line in lines]
            formula = expected_mix_mse(check_weights, observed, crosses, (np.inf, np.inf, np.inf))
            formula_check = float(np.max(np.abs(direct - formula) / direct))
            require(formula_check < 1e-9, f"La formula de la mezcla no reproduce una mezcla real: {formula_check:.2e}")
            counts = (*base_members, members)
            variants = {}
            for mix, weights in mixes.items():
                estimate = estimate_from_mse(expected_mix_mse(weights, lines, crosses, counts))
                infinite = estimate_from_mse(expected_mix_mse(weights, lines, crosses, (np.inf, np.inf, np.inf)))
                variants[mix] = {"weights": dict(zip(("cnn", "gru", "third"), map(float, weights))), "estimate": estimate,
                                 "delta_vs_base": estimate - base_alone, "delta_vs_more_seeds": estimate - base_more,
                                 "delta_infinite_seeds": infinite - base_infinite}
            limit = np.maximum(statistics["limit_mse"], 1e-12)
            with_base = base_weights[0] * crosses[(0, 2)] + base_weights[1] * crosses[(1, 2)]
            line_row.update({
                "candidate": source["name"], "final_members": members,
                "estimate_final_members": estimate_from_mse(expected_mse(statistics, members)),
                "estimate_infinite_seeds": estimate_from_mse(statistics["limit_mse"]),
                "limit_error_correlation": {
                    "base": dict(zip(VARS, map(float, with_base / np.sqrt(limit * np.maximum(base_limit_mse, 1e-12))))),
                    base_sources[0]["name"]: dict(zip(VARS, map(float, crosses[(0, 2)] / np.sqrt(
                        limit * np.maximum(base_statistics[0]["limit_mse"], 1e-12))))),
                    base_sources[1]["name"]: dict(zip(VARS, map(float, crosses[(1, 2)] / np.sqrt(
                        limit * np.maximum(base_statistics[1]["limit_mse"], 1e-12)))))},
                "formula_check": formula_check, "variants": variants})
            candidate_rows[label] = line_row
            best_mix = max(variants, key=lambda mix: variants[mix]["delta_vs_more_seeds"])
            print(f"[{protocol}] {label}: correlacion con la base "
                  f"{np.mean(list(line_row['limit_error_correlation']['base'].values())):.3f}, mejor {best_mix} "
                  f"{variants[best_mix]['delta_vs_base']:+.5f} frente a la base, "
                  f"{variants[best_mix]['delta_vs_more_seeds']:+.5f} frente a mas semillas", flush=True)
            del statistics, lines, crosses
            gc.collect()
        results.append({"protocol": protocol, "hours": {"recent_training": int(recent.sum()),
                                                        "validation": int(validation.sum()),
                                                        "validation_kaggle_hours": int(evaluated.sum())},
                        "base": {"lines": base_rows, "estimate": base_alone, "estimate_more_seeds": base_more,
                                 "estimate_infinite_seeds": base_infinite, "more_seeds_members": list(more_members),
                                 "reproduces_line_blend_w0.4": reproduces_line_blend},
                        "candidates": candidate_rows})
        del base_statistics, base_cross
        del training, validation, recent
        gc.collect()
    del window_cache
    gc.collect()
    table, passing = {}, []
    for label, source in sources.items():
        if label in excluded:
            continue
        criterion = "delta_vs_base" if source["name"] in existing_finals else "delta_vs_more_seeds"
        for mix in mixes:
            entry = {field: {result["protocol"]: result["candidates"][label]["variants"][mix][field] for result in results}
                     for field in ("delta_vs_base", "delta_vs_more_seeds", "delta_infinite_seeds")}
            entry["criterion"] = criterion
            table.setdefault(label, {})[mix] = entry
            if all(value >= BIAS_MIN_GAIN for value in entry[criterion].values()):
                passing.append({"line": label, "candidate": source["name"], "mix": mix, "criterion": criterion,
                                "mean_gain": float(np.mean(list(entry[criterion].values())))})
    passing.sort(key=lambda item: -item["mean_gain"])
    summary = {"kind": "third_line_analysis",
               "base": {source["name"]: {"suite": source["suite_dir"].name,
                                         "candidate_set": source["specification"]["candidate_set"],
                                         "suite_engine_sha256": source["specification"]["engine_sha256"],
                                         "seeds": source["specification"]["seeds"], "weight": float(weight),
                                         "final_members": int(count)}
                        for source, weight, count in zip(base_sources, base_weights, base_members)},
               "lines": {label: {"candidate": source["name"], "suite": source["suite_dir"].name,
                                 "candidate_set": source["specification"]["candidate_set"],
                                 "suite_engine_sha256": source["specification"]["engine_sha256"],
                                 "seeds": source["specification"]["seeds"], "final_members": members,
                                 "existing_final": source["name"] in existing_finals}
                         for label, source in sources.items() if label not in excluded},
               "excluded": excluded, "not_found": dict(not_found or {}), "engine_sha256": engine_sha,
               "data_sha256": data["hashes"],
               "protocols": protocols, "epoch": "last_epoch",
               "settings": {"mixes": {mix: list(map(float, weights)) for mix, weights in mixes.items()},
                            "base_weights": list(map(float, base_weights)), "base_members": list(base_members),
                            "more_seeds_members": list(more_members), "third_line_members": members,
                            "offset": {"granularity": "pixel_hour", "recent_days": recent_days, "per_seed": True},
                            "minimum_gain_kaggle_hours": BIAS_MIN_GAIN, "existing_finals": list(existing_finals),
                            "seed_noise": "MSE esperado = MSE con infinitas semillas + varianza entre semillas / miembros"},
               "delta_kaggle_estimate_kaggle_hours": table, "passing": passing,
               "best": passing[0] if passing else None,
               "elapsed_seconds_this_session": time.perf_counter() - started,
               "evaluation_environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
               "kaggle_submission_uploaded": False, "rows": results}
    prefix = "tercera_linea_" if tag is None else f"tercera_linea_{tag}_"
    folder = Path(save_dir).resolve() / f"{prefix}{base_sources[0]['suite_dir'].name}"
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "resumen.json", summary)
    names = list(protocols)
    frame = pd.DataFrame([{"linea": label, "mezcla": mix, "criterio": entry["criterion"],
                           **{f"{protocol} vs base": entry["delta_vs_base"][protocol] for protocol in names},
                           **{f"{protocol} vs mas semillas": entry["delta_vs_more_seeds"][protocol] for protocol in names}}
                          for label, block in table.items() for mix, entry in block.items()])
    if len(frame):
        frame["media vs mas semillas"] = frame[[f"{protocol} vs mas semillas" for protocol in names]].mean(axis=1)
        frame = frame.sort_values("media vs mas semillas", ascending=False)
        print("Cambio de la estimacion Kaggle en las horas de Kaggle, con la resta del sesgo (positivo = mejor); "
              "las 20 mejores:")
        print(frame.head(20).round(5).to_string(index=False), flush=True)
    print("Excluidas:", json.dumps(excluded, ensure_ascii=False), flush=True)
    print("Mezclas que pasan el criterio:", json.dumps(passing), flush=True)
    print("Resumen:", folder / "resumen.json", flush=True)
    return {"folder": folder, "summary": summary}
