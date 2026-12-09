"""Contrato de entrada, cronología UTC y caché del pronóstico GFS."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from urllib.parse import urlencode
import numpy as np

CHANNELS = ["RH", "T", "U", "V"]
FORMAT = "%Y%m%d%H"


def static_grid(path):
    with np.load(path) as raw:
        values = {k: raw[k] for k in ("vars","dem","wrf_lats","wrf_lons","gfs_lats","gfs_lons")}
    if list(values["vars"]) != CHANNELS:
        raise ValueError("Orden de canales incompatible")
    for key, size, direction in [("wrf_lats",70,1),("wrf_lons",35,1),("gfs_lats",17,-1),("gfs_lons",13,1)]:
        axis = values[key]
        if axis.shape != (size,) or not np.isfinite(axis).all() or not (np.diff(axis)*direction > 0).all():
            raise ValueError(f"Eje inválido: {key}")
    if values["dem"].shape != (70,35) or not np.isfinite(values["dem"]).all():
        raise ValueError("Relieve inválido")
    return values


def window(fields, times, target):
    index = {str(t): i for i,t in enumerate(times)}
    keys = [(target-timedelta(hours=h)).strftime(FORMAT) for h in (2,1,0)]
    if any(k not in index for k in keys):
        raise ValueError("Faltan horas consecutivas t−2, t−1, t")
    tensor = fields[[index[k] for k in keys]]
    if tensor.shape != (3,17,13,4) or not np.isfinite(tensor).all():
        raise ValueError("Entrada GFS inválida")
    return tensor


def check_series(fields, times):
    if fields.shape != (len(times),17,13,4) or not len(times) or not np.isfinite(fields).all():
        raise ValueError("Pronóstico GFS incompleto")
    stamps = [datetime.strptime(str(t),FORMAT) for t in times]
    if any(b-a != timedelta(hours=1) for a,b in zip(stamps, stamps[1:])):
        raise ValueError("Serie horaria discontinua")


def mock_fields(tensor,static):
    """Sustituto reproducible para probar la interfaz de inferencia con GFS y DEM."""
    from rutas import resample
    if tensor.shape!=(3,17,13,4) or not np.isfinite(tensor).all():
        raise ValueError("Entrada al mock incompatible")
    smooth=.1*tensor[0]+.2*tensor[1]+.7*tensor[2]
    out=resample(smooth,(static["gfs_lats"],static["gfs_lons"]),(static["wrf_lats"],static["wrf_lons"]))
    dem=static["dem"]
    padded=np.pad(dem,3,mode="edge")
    mean=np.lib.stride_tricks.sliding_window_view(padded,(7,7)).mean(axis=(-1,-2))
    out[:,:,1]-=.006*(dem-mean)
    out[:,:,0]=np.clip(out[:,:,0],0,100)
    if out.shape!=(70,35,4) or not np.isfinite(out).all():
        raise ValueError("Salida de simulación incompatible")
    return out.astype("float32")


def download(static, hours, past_hours=2):
    points = [(a,b) for a in static["gfs_lats"] for b in static["gfs_lons"]]
    columns, stamps = [], None
    for i in range(0,len(points),32):
        group = points[i:i+32]
        query = urlencode(dict(latitude=",".join(str(a) for a,b in group),
                               longitude=",".join(str(b) for a,b in group),
                               hourly="relative_humidity_2m,temperature_2m,wind_speed_10m,wind_direction_10m",
                               timezone="GMT", models="gfs_global", wind_speed_unit="ms",
                               past_hours=past_hours, forecast_hours=hours))
        with urlopen("https://api.open-meteo.com/v1/forecast?"+query,timeout=10) as response:
            payload = json.load(response)
        if len(payload) != len(group):
            raise ValueError("Cantidad de ubicaciones incompleta")
        for location in payload:
            h = location["hourly"]
            times = [datetime.fromisoformat(t).strftime(FORMAT) for t in h["time"]]
            if stamps is not None and times != stamps:
                raise ValueError("Corridas horarias incompatibles")
            stamps = times
            speed = np.asarray(h["wind_speed_10m"],dtype=float)
            angle = np.radians(h["wind_direction_10m"])
            columns.append(np.stack([h["relative_humidity_2m"],np.array(h["temperature_2m"])+273.15,
                                     -speed*np.sin(angle),-speed*np.cos(angle)],axis=-1))
    fields = np.stack(columns,axis=1).reshape(len(stamps),17,13,4).astype("float32")
    return fields, np.array(stamps)


def forecast(static, directory, hours=24):
    if not 16 <= hours <= 384:
        raise ValueError("El horizonte admite entre 16 y 384 horas")
    directory.mkdir(parents=True,exist_ok=True)
    path = directory / f"gfs-{hours}.npz"
    now = datetime.now(timezone.utc)
    prior = None
    if path.exists():
        try:
            with np.load(path) as saved:
                fields, times = saved["X"], saved["times"]
                meta = json.loads(str(saved["metadata"]))
            check_series(fields,times)
            elapsed = now-datetime.fromisoformat(meta["descarga_utc"])
            if 0 <= elapsed.total_seconds() < 3600:
                return fields,times,dict(meta,estado="Caché reciente")
            prior = fields,times,meta
        except (KeyError,ValueError,OSError,EOFError):
            pass
    try:
        fields,times = download(static,hours)
        check_series(fields,times)
    except (OSError,ValueError,TypeError,KeyError) as error:
        if prior is None:
            raise ValueError(f"GFS sin cobertura disponible: {error}") from error
        fields,times,meta = prior
        return fields,times,dict(meta,estado="Caché por fallo de red; comprobar vigencia")
    meta = dict(descarga_utc=now.isoformat(),inicio=str(times[0]),fin=str(times[-1]),proveedor="Open-Meteo / gfs_global")
    with NamedTemporaryFile(dir=directory,suffix=".npz",delete=False) as tmp:
        np.savez_compressed(tmp,X=fields,times=times,metadata=json.dumps(meta))
    Path(tmp.name).replace(path)
    with NamedTemporaryFile(dir=directory,suffix=".json",mode="w",encoding="utf8",delete=False) as summary:
        json.dump(meta,summary,ensure_ascii=False)
    Path(summary.name).replace(path.with_suffix(".json"))
    return fields,times,dict(meta,estado="Descarga verificada")


