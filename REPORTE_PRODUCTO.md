# Reporte del producto · Cumira

**Integrantes:** [completar con nombres] · Daniel (`DACS-SLL`) · Carlos Mijail Mamani Anccasi (`CharlsMikhail`) · Abel (`abeluciano`) · [completar]
**Producto:** AYRNI. Se ejecuta en local con Docker; ver el [README](README.md#probarlo-en-pocos-pasos-docker). [Pegar enlace si se publica en línea]
**Video pitch:** [pegar enlace]

---

## 1. ¿Qué modelo o arquitectura usaron?

Una mezcla de dos redes neuronales que predicen la corrección que le falta al GFS para parecerse al WRF de 3 km:
- **CNN** (peso 0,45): mira el GFS de t−2, t−1 y t y el relieve.
- **GRU convolucional** (peso 0,55): además recorre el GFS del día desde las 00 UTC, cuando se reinicia el WRF, y mira t+1 y t+2.

**Entrenamiento y corrección:**
- Cada red se entrenó 40 veces con todo el train (18 de febrero a 30 de junio de 2024), cambiando solo la semilla, y se promedian.
- A la mezcla se le resta su error medio del 1 al 30 de junio, por hora UTC y píxel, medido en el train.
- La pérdida es Huber sobre el residuo escalado por hora en la CNN, y MSE en la GRU.
- 50 pasadas por el train, quedándose con la última.

**Validación:** cuatro cortes temporales de dos semanas (mayo y junio de 2024), siempre entrenando con días anteriores al periodo evaluado. Detalle en [`MODELO_FINAL.md`](MODELO_FINAL.md).

| | |
|---|---|
| Arquitectura | 40 CNN + 40 GRU convolucionales; promedio ponderado 0,45 / 0,55 y corrección de junio por hora y píxel |
| Parámetros / tamaño de los pesos | 511.250 por CNN y 715.922 por GRU (49,1 millones en total); 399 MB (zip de 364 MB) |
| Score en el leaderboard público | **0,51417** |
| Score en tu validación local | 0,488 · 0,521 · 0,495 · 0,495 en los cuatro cortes (estimado con las constantes de Kaggle) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | 78 s para 26 horas en CPU (8 hilos, sin GPU), medido; en una GPU T4 son segundos |

## 2. ¿Para quién es y qué problema le resuelve?

**Usuarios:**
- el coordinador de logística sanitaria o el piloto de drones médicos o de rescate que despacha desde Huaraz (por ejemplo, la red de salud de Áncash o una brigada de rescate de alta montaña);
- el jefe de microrred o el médico de una posta rural que pide el envío.

**El problema:** hoy, cuando un deslizamiento corta la carretera, una posta a 20 km en línea recta puede quedar a 3–5 horas por tierra. Un dron llega en minutos, pero el operador decide con un pronóstico global de 27 km. Ese pronóstico promedia valle y cumbre en la misma celda, y no muestra el viento encajonado en una quebrada ni el frío de un paso alto. El dron puede tener que abortar o no volver.

**Con AYRNI:** el operador ve, antes de despegar, si la ruta es viable a esa hora, qué tramo tiene viento en contra, riesgo de hielo o frío que agota la batería, y cuál es la primera hora segura.

## 3. ¿Cuál es la propuesta de valor del producto?

AYRNI convierte el pronóstico de 3 km en una decisión de vuelo clara y justificada: apto, precaución o no despegar, con ruta, hora de salida, tiempo de ida y vuelta, y batería de reserva. Así se evitan despegues que terminan en un aterrizaje forzoso y la pérdida de un equipo de USD 5.000–25.000.

Ejemplo simulado para Huaraz–Marcac, con 0,5 kg de carga en un DJI Matrice 350:
- **a mediodía**, ninguna ruta pasa la evaluación;
- **a las 17:00**, la ruta directa es favorable: 29 minutos de ida y vuelta y 37 % de batería de reserva.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Una app de clima muestra el tiempo; AYRNI decide el vuelo.** Combina el pronóstico de 3 km con el relieve, la carga y la batería del dron, la ida y la vuelta, y busca rutas que rodean las zonas de riesgo (búsqueda A* sobre las 2.450 celdas).
- **Coordina a los dos lados.** La microrred pide y aprueba; el operador evalúa, propone y sigue el vuelo simulado. Todo queda registrado en una bitácora.
- **Usa un modelo propio verificado.** Son los mismos pesos de la submission de Kaggle, con su huella comprobada al cargarlos.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **El servicio `clima`, cada 6 horas:**
   - descarga de Open-Meteo el GFS de la grilla oficial (17 × 13) desde la madrugada anterior hasta 72 horas adelante;
   - corre el modelo final, el mismo `modelo_final.predecir` de la submission;
   - guarda los mapas horarios de 70 × 35 con RH, T, U y V.
2. **El planificador**, con esos mapas:
   - interpola el tiempo a lo largo de cada tramo de la ruta, a la hora en que el dron pasará por ahí;
   - proyecta el viento sobre la dirección de vuelo y calcula velocidad sobre el suelo, energía y reserva;
   - marca riesgo de hielo (T < 0 °C con RH ≥ 85 %) y frío que reduce la batería;
   - compara varias rutas y horas de salida.
3. **La interfaz** muestra:
   - el dictamen y sus motivos;
   - la ruta en un mapa de OpenStreetMap;
   - los valores de A, un punto intermedio y B;
   - la fecha del pronóstico en uso.

No usa modelos de lenguaje. El OCR local (Tesseract) solo sirve para leer la etiqueta del envío.

## 6. Limitaciones y próximos pasos

**Limitaciones:**
- **El modelo falla más en el viento** (error relativo U 0,59 y V 0,69, frente a RH 0,35 y T 0,41), sobre todo en la tarde (21 UTC) y en los valles más bajos. Justo ahí se juega la decisión de vuelo, por eso los umbrales son conservadores.
- **El modelo se entrenó con febrero a junio de 2024.** En otras estaciones puede ser menos fiable.
- **El consumo de energía del dron es una aproximación** a partir de la ficha del fabricante. No modela ráfagas ni obstáculos individuales.
- **No hay validación con vuelos reales** ni con personal de salud.
- **El espacio aéreo es solo informativo** (distancia al aeródromo de Anta): no emite permisos.

**Próximos pasos:**
- probar el recorrido con un coordinador de la red de salud;
- validar el consumo con un simulador de vuelo (PX4 y Gazebo) y luego con vuelos de prueba;
- sumar mediciones de viento a altura de vuelo;
- reentrenar el modelo con más meses.
