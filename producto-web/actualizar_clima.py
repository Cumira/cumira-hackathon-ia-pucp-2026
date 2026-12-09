"""Actualiza la ventana meteorológica de AYRNI desde GFS con el ensamble oficial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile
import shutil
from datetime import datetime,timezone,timedelta

import numpy as np
from datos import download, check_series, static_grid, FORMAT
from cumira import COMMIT
SHA="e3ec073bc4ddf7672e8aef0400e87d0aa81ff1cf6d8fdf6a58abc4bd49f32b57"

def run(data,weights,cache):
    from modelo import modelo_final as mf
    import torch
    torch.set_num_threads(2)
    now=datetime.now(timezone.utc)
    static=static_grid(Path(data)/"static.npz")
    x,times=download(static,72,past_hours=26)
    check_series(x,times)
    if now.strftime(FORMAT) not in times or str(times[-1]) < (now+timedelta(hours=24)).strftime(FORMAT):
        raise ValueError("La fuente no cubre la fecha actual y el próximo día")
    with zipfile.ZipFile(weights) as z,tempfile.TemporaryDirectory() as tmp:
        name=next(n for n in z.namelist() if n.endswith("/seleccion.json") or n=="seleccion.json")
        raw=z.read(name)
        if hashlib.sha256(raw).hexdigest()!=SHA:
            raise ValueError("El manifiesto difiere de la submission")
        m=json.loads(raw)
        for file in ["seleccion.json",m["post_offset"]["file"]]+[i["checkpoint"] for i in m["members"]]:
            out=(Path(tmp)/file).resolve()
            if not out.is_relative_to(Path(tmp).resolve()):
                raise ValueError("Archivo fuera de la carpeta de pesos")
            out.parent.mkdir(exist_ok=True,parents=True)
            with z.open(name[:-len("seleccion.json")]+file) as src,out.open("wb") as dst:
                shutil.copyfileobj(src,dst)
        mf.verificar_motor()
        y=mf.predecir(x,times,tmp)
    if y.shape!=(len(times),70,35,4) or not np.isfinite(y).all():
        raise ValueError("Predicción incompleta")
    # Eliminar el contexto anterior y las dos últimas horas sin futuro para la GRU.
    keep=(times>=now.strftime(FORMAT))&(times<=times[-3])
    path=Path(cache);path.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path,delete=False) as f:
        np.savez_compressed(f,fields=y[keep],X=x,times=times[keep],gfs_times=times,commit=COMMIT,manifest=SHA,descarga=now.isoformat())
    os.replace(f.name,path/"cumira-actual.npz")
    print("Cumira actualizado:",times[keep][0],times[keep][-1],"UTC",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("data");parser.add_argument("weights");parser.add_argument("cache");parser.add_argument("--loop",action="store_true");a=parser.parse_args()
    while True:
        try:
            run(a.data,a.weights,a.cache)
            delay=21600
        except Exception as exc:
            if not a.loop:raise
            print("Actualización pendiente:",exc,flush=True)
            delay=900
        if not a.loop:break
        time.sleep(delay)
