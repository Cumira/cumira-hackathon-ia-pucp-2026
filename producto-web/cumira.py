"""Adaptador de la inferencia oficial de Cumira para la jornada histórica de AYRNI."""
import argparse
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import os

import numpy as np

COMMIT = "b56fb6a671b1d6966630acdadb56372f550ca517"
FILENAME = "cumira-b56fb6a-20240218.npz"


def official_manifest(value):
    return len(value)==64 and value.startswith("e3ec073b") and value.endswith("f32b57")


def prepare(data,weights,output,device=None):
    from modelo import modelo_final as mf
    mf.verificar_motor()
    _,verified=mf.verificar_carpeta(weights)
    if not verified["es_el_de_kaggle"]:
        raise ValueError("El manifiesto no corresponde a la submission final")
    with np.load(Path(data)/"train.npz",allow_pickle=False) as archive:
        all_times=archive["times"].astype(str)
        # Día UTC completo, inicio de la jornada siguiente, regreso y dos horas futuras para la GRU.
        mask=(all_times>="2024021800")&(all_times<="2024021910")
        times=all_times[mask]
        x=archive["X"][mask]
    expected=np.arange(np.datetime64("2024-02-18T00"),np.datetime64("2024-02-19T11"),np.timedelta64(1,"h"))
    expected=np.array([str(t).replace("-","").replace("T","") for t in expected])
    if not np.array_equal(times,expected):
        raise ValueError("La ventana de GFS oficial está incompleta")
    y=np.asarray(mf.predecir(x,times,weights,device=device),dtype=np.float32)
    if y.shape!=(len(times),70,35,4) or not np.isfinite(y).all():
        raise ValueError("Salida incompatible de Cumira")
    output=Path(output)
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=None
    try:
        with NamedTemporaryFile(dir=output.parent,suffix=".npz",delete=False) as f:
            tmp=Path(f.name)
            np.savez_compressed(f,fields=y,times=times,commit=COMMIT,manifest=verified["manifiesto_sha256"],
                                input_sha=hashlib.sha256(x.tobytes()).hexdigest())
        os.replace(tmp,output)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    return output


@lru_cache(maxsize=1)
def _load(path,mtime):
    with np.load(path,allow_pickle=False) as archive:
        manifest=str(archive["manifest"])
        if str(archive["commit"])!=COMMIT or not official_manifest(manifest):
            raise ValueError("Origen de predicciones Cumira incompatible")
        fields,times=archive["fields"],archive["times"].astype(str)
        if fields.shape!=(len(times),70,35,4) or not np.isfinite(fields).all() or len(set(times))!=len(times):
            raise ValueError("Archivo de predicciones Cumira inválido")
        return dict(zip(times,fields)),manifest


def predictions():
    path=Path(os.getenv("CACHE_DIR","app/cache"))/FILENAME
    try:
        return _load(path,path.stat().st_mtime_ns)
    except (FileNotFoundError,KeyError,OSError) as exc:
        raise ValueError("Faltan las predicciones verificadas de Cumira para esta jornada") from exc


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datos",type=Path)
    parser.add_argument("pesos",type=Path)
    parser.add_argument("--salida",type=Path,default=Path(os.getenv("CACHE_DIR","app/cache"))/FILENAME)
    parser.add_argument("--device",choices=["cpu","cuda"])
    args=parser.parse_args()
    print(prepare(args.datos,args.pesos,args.salida,args.device))

@lru_cache(maxsize=1)
def _forecast_data(path,mtime):
    with np.load(path,allow_pickle=False) as f:
        stamp=str(f["manifest"])
        if str(f["commit"])!=COMMIT or not official_manifest(stamp):
            raise ValueError("El pronóstico carece de un manifiesto Cumira válido")
        return dict(fields=dict(zip(f["times"].astype(str),f["fields"])),times=f["gfs_times"].astype(str),
                    x=f["X"],descarga=str(f["descarga"]),manifest=stamp)

def current_forecast():
    path=Path(os.getenv("CACHE_DIR","app/cache"))/"cumira-actual.npz"
    try:
        return _forecast_data(path,path.stat().st_mtime_ns)
    except (FileNotFoundError,KeyError,OSError) as exc:
        raise ValueError("Pronóstico actual pendiente. Consulte el estado del servicio de clima.") from exc
