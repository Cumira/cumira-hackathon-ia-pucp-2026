"""Genera train/submission_notebook.ipynb. Correr desde la raíz del repositorio: python train/generar_notebook.py"""
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent
REPO = "https://github.com/Cumira/cumira-hackathon-ia-pucp-2026.git"


def celda(tipo, texto):
    base = {"cell_type": tipo, "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}
    return {**base, "execution_count": None, "outputs": []} if tipo == "code" else base


celdas = [
    celda("markdown", """
# Cumira · Notebook de la submission final (0,51417 en el leaderboard público)

Este notebook genera el `submission.csv` de nuestra submission final usando **solo la data oficial** de la competencia.

**Qué hace el modelo.** Convierte el pronóstico GFS (celdas de 27 km) en mapas de 3 km de humedad relativa (RH),
temperatura (T) y viento (U, V) sobre la Cordillera Blanca. Combina dos redes neuronales:

| Red | Qué mira | Peso en la mezcla |
| --- | --- | --- |
| **CNN** | El GFS de las horas t−2, t−1 y t, y el relieve | 0,45 |
| **GRU** | Lo mismo, más el GFS del día desde las 00 UTC y el de t+1 y t+2 | 0,55 |

- Cada red se entrena **40 veces** con todo el train (18 de febrero a 30 de junio de 2024). Solo cambia el número
  que fija su punto de partida al azar (0 a 39). Su predicción es el promedio de esas 40 versiones.
- A la mezcla se le resta el **error medio que tenía en junio**, calculado por separado para cada hora UTC y cada
  píxel. Esa corrección se mide en el train, nunca en el test.

Detalle completo en [`MODELO_FINAL.md`](../MODELO_FINAL.md).

## Dos formas de correrlo

| `MODO` | Qué hace | Tiempo |
| --- | --- | --- |
| `"entrenar"` (por defecto) | Entrena las 80 redes desde cero, calcula la corrección de junio y escribe `submission.csv` | 7 a 8 h en una GPU T4 |
| `"pesos"` | Descarga los pesos que generaron la submission de Kaggle y escribe `submission.csv` con ellos | Unos minutos con GPU |

Con `"entrenar"` el resultado no es idéntico al de Kaggle al último decimal, porque la GPU no repite exactamente las
mismas operaciones; la diferencia esperada en el score es de milésimas. Con `"pesos"` se obtiene la misma submission.

El entrenamiento se puede interrumpir: al volver a ejecutar todo, las redes que ya terminaron se reutilizan.
En Colab conviene guardar las salidas en Google Drive (ver la celda de configuración).
"""),
    celda("markdown", "## 1. Configuración"),
    celda("code", """
MODO = "entrenar"            # "entrenar" o "pesos"
ENLACE_PESOS = "https://drive.google.com/file/d/10hEP7SwJyM3okPfA25rKEBSqrDIAR5JW/view?usp=sharing"  # enlace a modelo_final.zip (ver models/README.md); solo para MODO = "pesos"
CARPETA_DATOS = None         # None: busca train.npz, test.npz, static.npz y sample_submission.csv
CARPETA_SALIDAS = None       # None: train/salidas. En Colab, por ejemplo: "/content/drive/MyDrive/cumira_salidas"
"""),
    celda("markdown", "## 2. Código del repositorio y librerías"),
    celda("code", f"""
import os, shutil, subprocess, sys
from pathlib import Path

# Si el notebook se abrió suelto (por ejemplo, en Colab desde GitHub), se clona el repositorio.
raiz = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "modelo" / "modelo_final.py").is_file()), None)
if raiz is None:
    subprocess.run(["git", "clone", "--depth", "1", "{REPO}", "cumira"], check=True)
    raiz = Path("cumira").resolve()
sys.path.insert(0, str(raiz))
if MODO == "pesos":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
if str(CARPETA_SALIDAS or "").startswith("/content/drive") or str(CARPETA_DATOS or "").startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")

import numpy as np, pandas as pd, torch
from modelo import modelo_final as mf, pesos

print("Repositorio:", raiz)
print("Motor verificado:", mf.verificar_motor()[:12], "...")
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no hay")
"""),
    celda("markdown", "## 3. Data oficial"),
    celda("code", """
archivos = ["train.npz", "test.npz", "static.npz", "sample_submission.csv"]
if CARPETA_DATOS is None:
    lugares = [raiz / "data", Path("/kaggle/input"), Path("/content/data")]
    encontradas = sorted({p.parent.resolve() for lugar in lugares if lugar.is_dir() for p in lugar.rglob("train.npz")
                          if all((p.parent / a).is_file() for a in archivos)})
    if len(encontradas) != 1:
        raise FileNotFoundError(f"Poner los 4 archivos oficiales en {raiz / 'data'} o fijar CARPETA_DATOS ({len(encontradas)} encontradas)")
    CARPETA_DATOS = encontradas[0]
CARPETA_DATOS = Path(CARPETA_DATOS).resolve()
CARPETA_SALIDAS = Path(CARPETA_SALIDAS or raiz / "train" / "salidas").resolve()
CARPETA_SALIDAS.mkdir(parents=True, exist_ok=True)
datos = mf.motor.load_official_data(CARPETA_DATOS)   # comprueba formas, orden de IDs y valores
print("Data:", CARPETA_DATOS)
for nombre, sha in datos["hashes"].items():
    print(f"  {nombre}: {sha}")
print("Salidas:", CARPETA_SALIDAS)
del datos
"""),
    celda("markdown", """
## 4. Generar la submission

- `"entrenar"`: primero las 40 CNN (unas 2 h en T4), luego las 40 GRU (unas 5 h), y al final la mezcla con la
  corrección de junio (unos 5 min). Cada red se guarda al terminar.
- `"pesos"`: descarga `modelo_final.zip`, comprueba la huella SHA-256 de cada archivo y predice el test.
"""),
    celda("code", """
destino = raiz / "train" / "submission.csv"
if MODO == "entrenar":
    carpeta_modelo = mf.entrenar(CARPETA_DATOS, CARPETA_SALIDAS)
    shutil.copyfile(carpeta_modelo / "submission.csv", destino)
    print("Carpeta del modelo entrenado:", carpeta_modelo)
elif MODO == "pesos":
    if not ENLACE_PESOS:
        raise ValueError("Falta ENLACE_PESOS (ver models/README.md)")
    carpeta_modelo = raiz / "models" / "modelo_final"
    print(pesos.descargar(ENLACE_PESOS, carpeta_modelo))
    print(mf.csv_desde_pesos(CARPETA_DATOS, carpeta_modelo, destino))
else:
    raise ValueError('MODO debe ser "entrenar" o "pesos"')
"""),
    celda("markdown", "## 5. Revisar el archivo"),
    celda("code", """
sub = pd.read_csv(destino)
muestra = pd.read_csv(CARPETA_DATOS / "sample_submission.csv")
assert sub.shape == (646800, 5) and sub["id"].equals(muestra["id"]) and np.isfinite(sub[mf.motor.VARS].to_numpy()).all()
print("submission.csv:", destino, "| SHA-256:", mf.motor.sha256(destino))
print(sub.describe().loc[["mean", "std", "min", "max"]].round(3))
sub.head()
"""),
]

notebook = {"cells": celdas,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}
destino = AQUI / "submission_notebook.ipynb"
destino.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
print(destino)
