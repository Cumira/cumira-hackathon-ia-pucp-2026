# models/

Aquí van los **pesos del modelo final**: los mismos que generaron nuestra submission de Kaggle (0,51417 de público) y que carga el producto. Qué es el modelo: [`MODELO_FINAL.md`](../MODELO_FINAL.md).

Son 80 archivos de pesos, uno por red entrenada (40 CNN y 40 GRU), más el archivo con la corrección de junio. En total pesan varios cientos de MB, más de los 100 MB que acepta GitHub. Por eso se publican en un solo archivo, `modelo_final.zip`, fuera del repositorio.

**Enlace a los pesos:** https://drive.google.com/file/d/10hEP7SwJyM3okPfA25rKEBSqrDIAR5JW/view?usp=sharing

## Descargarlos

Desde la raíz del repositorio:

```bash
pip install gdown
python -m modelo.pesos descargar "<enlace>"
```

Queda así:

```text
models/modelo_final/
├── seleccion.json                         ← lista de los 80 archivos, su peso en la mezcla y su SHA-256
├── sesgo_pixel_hora.npy                   ← corrección de junio (24 horas UTC × 70 × 35 × 4)
├── hourly_scale_huber_final_seed0/checkpoint.pt   … seed39   ← las 40 CNN
└── run_gru_lead2_final_seed0/checkpoint.pt        … seed39   ← las 40 GRU
```

La descarga comprueba la huella SHA-256 de cada archivo. Cada archivo guarda solo los pesos de la red y los valores con que se normalizaron sus datos; no incluye el estado del optimizador. `models/modelo_final/` está en el `.gitignore`.

## Publicarlos (una sola vez)

Lo hace quien tenga la carpeta original de la submission, `final_mezcla_hourly_scale_huber_run_gru_lead2_sesgo30_9ca8bfed31b7210cf805`, en su Drive. En Colab, con el repositorio clonado:

```bash
python -m modelo.pesos empaquetar "/content/drive/MyDrive/<ruta>/final_mezcla_hourly_scale_huber_run_gru_lead2_sesgo30_9ca8bfed31b7210cf805" modelo_final.zip
```

1. Correr el comando. Antes de escribir el zip, verifica los 80 archivos, los pesos 0,45 / 0,55 y la corrección de junio. Imprime `es_el_de_kaggle: True` si el `seleccion.json` es el de la submission.
2. Subir `modelo_final.zip` a Google Drive, con acceso para cualquiera con el enlace, o a Hugging Face.
3. Pegar el enlace arriba, en el README principal y en `ENLACE_PESOS` del notebook.

El zip no incluye el `submission.csv` ni los registros del entrenamiento.
