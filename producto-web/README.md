# AYRNI · Conectando vidas desde el aire.

Simulador de asistencia aérea humanitaria en Huaraz con dos roles sin login. El jefe de microrred ubica la misión en un mapa interactivo de OpenStreetMap (las calles requieren conexión a Internet) y envía la solicitud. El operador recomienda un equipo, calcula rutas con clima histórico y revisa la coordinación aérea. El jefe confirma la propuesta y el operador sincroniza el dron e inicia el seguimiento compartido.

## Ejecutar en Docker

Necesita Docker con Compose v2, la data oficial de la competencia y los pesos del modelo final (`modelo_final.zip`, 364 MB, en Google Drive).

```sh
git clone https://github.com/Cumira/cumira-hackathon-ia-pucp-2026.git
cd cumira-hackathon-ia-pucp-2026/producto-web
pip install gdown
gdown 10hEP7SwJyM3okPfA25rKEBSqrDIAR5JW -O modelo_final.zip
```

El servicio `clima` solo acepta el zip si su `seleccion.json` es el de la submission de Kaggle (SHA-256 `e3ec073b…f32b57`).

1. Descargue la [data oficial de Kaggle](../data/README.md) y coloque `static.npz` y `train.npz` en `data/`, junto a su README. Si ya tiene esos archivos en otra carpeta, indique la ruta en `DATOS` en el siguiente paso.
2. Entre en `producto-web/` y copie `.env.example` a `.env` (PowerShell: `Copy-Item .env.example .env`; Linux/macOS: `cp .env.example .env`). Escriba una contraseña aleatoria en `AYRNI_DB_PASSWORD` antes del primer arranque. El puerto local predeterminado es 62333.
3. Desde `producto-web/`, ejecute:

```sh
docker compose up -d --build --wait
docker compose ps
docker compose logs -f clima
```

Abra [AYRNI](http://127.0.0.1:62333/) y compruebe la [salud del backend](http://127.0.0.1:62333/health). Nginx sirve la interfaz y reenvía las solicitudes a Python. PostgreSQL guarda las misiones en el volumen `ayrni_postgres`. El servicio `clima` necesita acceso a Open-Meteo para generar el pronóstico con los pesos de `modelo_final.zip`. El primer cálculo puede seguir en curso cuando el frontend ya esté disponible. Espere el mensaje `Cumira actualizado` para planificar con datos vigentes. Si aparece `Actualización pendiente`, el mensaje indica la causa y el servicio reintenta a los 15 minutos. Ctrl+C cierra el seguimiento del log.

Para detener los servicios use `docker compose stop`. Para reanudarlos con los mismos datos use `docker compose start`. Las predicciones quedan en `app/cache/` y pueden reutilizarse entre arranques.

La portada histórica también abre directamente desde `simulacion.html`. La configuración de misiones y OCR utilizan el servicio web. Para GFS actual se requiere salida a Open-Meteo al menos una vez y el archivo estático. Con una descarga previa, el servicio puede usar la caché fechada. Una caché vencida se notifica al operador.

## Laboratorio meteorológico anterior (/laboratorio)

En **Preparar misión** seleccione el origen y el destino del catálogo o indique coordenadas dentro de la grilla. El perfil comercial usa la ficha del DJI Matrice 350 RTK; para ensayar otra batería, masa o autonomía use **Modificado**. El perfil personalizado permite definir los parámetros de un prototipo. Carga y embalaje se suman en la ida; el regreso conserva el embalaje. El límite de masa se comprueba con el equipo vacío y la carga.

**Modelo mock 3 km** utiliza tres horas GFS, una media ponderada y un ajuste térmico por las diferencias del relieve. Es un sustituto de integración con salida RH/T/U/V de 70 × 35, sin pesos entrenados. Los escenarios históricos de frío y viento aplican perturbaciones explícitas. La grilla delimita cobertura numérica; aún falta medir la precisión predictiva local.

Seleccione horario, perfil y trazado. La vista principal expresa el dictamen de esa salida y la primera alternativa posterior del mismo corredor. La ruta A* usa la meteorología de salida y se reevalúa por segmentos en la ida y la vuelta. La comparación de A* histórico incluye la evaluación del trazado GFS sobre WRF. Las capas, el perfil y la exportación JSON presentan la evidencia disponible.

En **Revisión previa** puede elegir un tipo de misión, describir el contenido y adjuntar una fotografía. El OCR local de Tesseract admite español e inglés. Revise y corrija el texto. La proximidad al punto SPHZ de Anta es una referencia parcial para el ejercicio; la cobertura de aeródromos y restricciones es incompleta. La conformidad se registra manualmente y se distingue de un permiso expedido por una autoridad. La bitácora guarda las fotos reducidas, los datos revisados y los hitos simulados en este navegador. No hay cuentas de usuario ni telemetría física.

## Reproducir y evaluar

Con Python 3.12 instale `python -m pip install -r requirements.txt`. Ejecute `python -m unittest -v test_producto`. Para generar otra página, use `python simular.py data --origen Huaraz --destino Paria --scenario "Modelo mock 3 km" --salida escenario.html`. La opción `--actual` descarga GFS; `--horas` acepta de 16 a 384 horas. El planificador compara cinco salidas hasta +12 h. El histórico admite `--inicio 2024-02-18T11:00` en UTC.

Para comprobar el flujo con Edge instalado: `npm install --no-save playwright-core @axe-core/playwright` y `node prueba_interfaz.cjs http://127.0.0.1:62333/laboratorio`. Se utiliza un contexto aislado para que las misiones de prueba no aparezcan en la bitácora del operador.

**Prueba del operador:** prepare una entrega de 500 g desde Huaraz a Marcac y decida si aceptaría la salida de mediodía. Busque la primera alternativa viable, registre el motivo y lleve una misión simulada desde revisión hasta retorno. Anote el tiempo total, dónde tuvo dudas y si pudo explicar su decisión sin ayuda. La evaluación humana queda abierta.

El informe técnico se encuentra en REPORTE_PRODUCTO.md. demo-operador.mp4 muestra la versión anterior del laboratorio. El repositorio de entrega, sus integrantes y el modelo final quedan para la etapa que defina el equipo.


## Recorrido AYRNI para una revisión en cinco minutos

| Tiempo | Acción que se muestra |
| --- | --- |
| 0:00–0:40 | Presentar la dificultad de llegar a comunidades altoandinas y entrar por la portada. Explicar cómo colaboran ambos roles. |
| 0:40–1:35 | Como jefe, marcar Huaraz y Marcac en el mapa. Pedir 0,5 kg de medicamentos a las 12:00. Mostrar la cobertura del modelo Cumira y enviar la solicitud. |
| 1:35–2:50 | Como operador, abrir la solicitud, comprobar equipo y batería y calcular a mediodía. Revisar el descarte, cambiar la hora a las 17:00 de Lima y recalcular. Mostrar el resultado, las alternativas y la distancia a Anta. Completar la revisión y proponer el vuelo. |
| 2:50–3:30 | Como jefe, comparar hora, ruta y carga con la solicitud. Mostrar la opción de pedir un ajuste y aprobar la propuesta final. |
| 3:30–4:30 | Como operador, sincronizar e iniciar. Mostrar la posición, la altitud, el regreso, el relieve frontal sintético y la misma misión en el seguimiento del jefe. |
| 4:30–5:00 | Cerrar con la bitácora, la cobertura simulada y lo pendiente de validar con el modelo entrenado, el personal de la microrred y datos aeronáuticos oficiales. |

Ejecute las pruebas con `python -m unittest -v test_producto test_flujo`. La prueba de navegador `node prueba_ayrni.cjs URL_DE_PRUEBA` requiere Edge, playwright-core y @axe-core/playwright y crea una misión en esa instancia. Use un volumen separado para pruebas. La evaluación humana puede repetir el recorrido y anotar el tiempo y las dificultades en cada cambio de rol.

El catálogo de modelos importa fichas JSON con nombre, motor (cumira, mock o gfs) y área [oeste, este, sur, norte]. Las fichas de drones incluyen nombre, tipo, velocidad, viento, techo, energia, vacio, maximo, embalaje, autonomia y salud, en las unidades indicadas en la interfaz. El perímetro Huaraz y los 15 km de coordinación con Anta son parámetros de demostración. El modo sin login comparte los registros y sus adjuntos entre visitantes de la instancia. Use datos ficticios para el jurado.

## Modelo final de Cumira

El código de inferencia en modelo/ procede sin cambios del commit b56fb6a671b1d6966630acdadb56372f550ca517 de Cumira/cumira-hackathon-ia-pucp-2026. Para preparar la jornada histórica con PyTorch y pandas instalados en el entorno de cálculo, ejecute `python cumira.py CARPETA_DATOS CARPETA_PESOS`. El adaptador verifica el motor, los 80 checkpoints, el sesgo de junio y la huella del manifiesto antes de ejecutar predecir sobre el GFS oficial desde las 00 UTC. Solo se utiliza X para la inferencia. El resultado se escribe de forma atómica en app/cache/cumira-b56fb6a-20240218.npz. El contenedor debe ver ese archivo bajo /cache. Compose monta app/cache directamente para que el backend detecte la predicción.

La aplicación detecta los campos horarios publicados y selecciona Cumira para las nuevas solicitudes. La planificación consulta RH/T/U/V de esa fuente tanto en A* como al evaluar los tramos de las alternativas y el regreso. El resultado conserva el commit y el identificador del manifiesto. Sin el archivo verificado el catálogo muestra Cumira pendiente y las misiones de demostración siguen identificadas como mock. La jornada se encuentra en el periodo de entrenamiento, por lo que su reproducción no mide generalización.



## Comparación de rutas y flota

En la solicitud se estima el alcance en línea recta para ida y vuelta, con el peso útil, embalaje, salud de batería, dos minutos de maniobras y una reserva de 20 %. El cálculo detallado del operador incorpora relieve y tiempo meteorológico. Entre las rutas evaluadas se prioriza el estado favorable frente a precaución y, dentro del mismo estado, el menor consumo. Cada cálculo guarda en PostgreSQL sus condiciones, alternativas y motivos, incluidos los intentos inviables. Ambos roles pueden consultarlos en Historial.

El perfil comercial del DJI Matrice 300 RTK utiliza dos baterías TB60 de 274 Wh, 6,3 kg de equipo y 55 minutos como referencia sin carga. Para el escenario con hélices 2110 se limita la masa total a 7 kg y el techo a 5 000 m. El crucero de 8 m/s y el embalaje de 0,2 kg son supuestos de la simulación. Los perfiles Andino ligero, de carga y de alcance son prototipos simulados. [Ficha técnica de DJI](https://enterprise.dji.com/matrice-300/downloads)

## Entregas y pronóstico vigente

Una solicitud nueva exige el destino y su radio de ajuste (25–5000 m). La base de partida es opcional. La referencia inicial del operador es el hospital de Huaraz cuando la microrred omite A. El operador confirma A y puede mover B dentro del círculo solicitado. El backend valida área, radio y salida futura en hora de Lima. Los registros antiguos conservan su fecha de simulación histórica.

El cuarto servicio de Compose, clima, lee el ZIP oficial en modo lectura (variable PESOS_CUMIRA), descarga las cuatro variables GFS de Open-Meteo y ejecuta el ensamble cada seis horas. Publica atómicamente los campos vigentes en /cache. La interfaz informa la fecha de descarga y el horizonte disponible. Una fecha fuera del horizonte impide calcular. Cumira entrega campos horarios de unos 3 km. El planificador interpola entre horas y celdas y muestra las predicciones en A, en un punto intermedio y en B para el instante de salida, además de evaluar cada tramo de ida y vuelta durante el vuelo. La geometría está dentro de la cuadrícula oficial; no constituye validación de precisión local. Para comprobar vientos locales harían falta mediciones independientes a altura de vuelo. El DEM actual y la altura supuesta sobre el terreno tampoco acreditan franqueamiento de obstáculos individuales.

Los perfiles Brigada local y Rescate regional son hipótesis simuladas de flota. El alcance se estima para la carga indicada, incluyendo la reserva y el retorno. El cálculo detallado puede descartar un recorrido aun cuando supere el filtro preliminar.
