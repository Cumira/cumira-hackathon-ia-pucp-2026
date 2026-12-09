"""Empaquetar y descargar los pesos del modelo final.

Los 80 archivos de pesos pesan varios cientos de MB, más de lo que GitHub acepta, así que se publican
como un solo archivo modelo_final.zip (en Google Drive o Hugging Face) y aquí solo va el enlace.

  python -m modelo.pesos empaquetar <carpeta de la mezcla> <destino.zip>
  python -m modelo.pesos descargar <enlace> [models/modelo_final]
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from . import modelo_final as mf

RAIZ = Path(__file__).resolve().parents[1]
CARPETA_POR_DEFECTO = RAIZ / "models" / "modelo_final"


def empaquetar(carpeta_mezcla, destino_zip):
    """Copia en un zip solo lo que el modelo necesita: seleccion.json, el sesgo y los 80 archivos de pesos.

    No incluye submission.csv ni los registros de entrenamiento. Verifica todo antes de escribir."""
    carpeta = Path(carpeta_mezcla).resolve()
    manifiesto, resumen = mf.verificar_carpeta(carpeta)
    archivos = ["seleccion.json", manifiesto["post_offset"]["file"],
                *(m["checkpoint"] for m in manifiesto["members"])]
    destino = Path(destino_zip).resolve()
    with zipfile.ZipFile(destino, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for nombre in archivos:
            z.write(carpeta / nombre, f"modelo_final/{nombre}")
    resumen["zip"] = str(destino)
    resumen["zip_mb"] = round(destino.stat().st_size / 2 ** 20, 1)
    resumen["zip_sha256"] = mf.motor.sha256(destino)
    return resumen


def descargar(enlace, carpeta=CARPETA_POR_DEFECTO):
    """Descarga modelo_final.zip desde Google Drive (enlace de archivo) o desde una URL directa,
    lo descomprime en `carpeta` y verifica los 80 archivos. Si la carpeta ya está completa, no descarga."""
    carpeta = Path(carpeta).resolve()
    try:
        return mf.verificar_carpeta(carpeta)[1]
    except (ValueError, FileNotFoundError, KeyError):
        pass
    with tempfile.TemporaryDirectory() as temporal:
        zip_local = Path(temporal) / "modelo_final.zip"
        if "drive.google.com" in enlace:
            import re
            import gdown   # pip install gdown
            identificador = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", enlace)
            mf.motor.require(identificador is not None, f"Enlace de Google Drive sin identificador: {enlace}")
            # Con el identificador funciona en gdown 4, 5 y 6 (la 6 ya no acepta fuzzy=True).
            gdown.download(id=next(g for g in identificador.groups() if g), output=str(zip_local), quiet=False)
        else:
            import requests
            with requests.get(enlace, stream=True, timeout=60) as respuesta:
                respuesta.raise_for_status()
                with zip_local.open("wb") as salida:
                    shutil.copyfileobj(respuesta.raw, salida)
        with zipfile.ZipFile(zip_local) as z:
            nombres = z.namelist()
            mf.motor.require(all(n.startswith("modelo_final/") and ".." not in n for n in nombres),
                             "El zip no tiene la estructura esperada (modelo_final/...)")
            z.extractall(carpeta.parent)
    extraida = carpeta.parent / "modelo_final"
    if extraida != carpeta:
        shutil.move(str(extraida), str(carpeta))
    return mf.verificar_carpeta(carpeta)[1]


if __name__ == "__main__":
    accion, *argumentos = sys.argv[1:]
    if accion == "empaquetar":
        print(empaquetar(*argumentos))
    elif accion == "descargar":
        print(descargar(*argumentos))
    else:
        raise SystemExit(__doc__)
