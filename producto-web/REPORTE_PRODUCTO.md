# AYRNI · Estado de la demostración de la microrred

La versión para evaluación abre en la portada AYRNI y ofrece dos roles sin cuenta. Las solicitudes, propuestas, adjuntos y el historial se comparten desde PostgreSQL en el proyecto Docker Compose ayrni. En dos sesiones independientes se comprobó el recorrido desde la creación hasta el cierre, incluida la devolución, el bloqueo de un inicio anticipado y la coordinación cuando el escenario la requiere.

Se ejecutaron 18 pruebas unitarias y seis comprobaciones automáticas de accesibilidad en Edge con axe. La evaluación de usabilidad con una persona y la validación aeronáutica siguen pendientes. El README incluye un recorrido de cinco minutos. El video demo-operador.mp4 corresponde al laboratorio anterior.

La integración meteorológica está fijada al commit b56fb6a de Cumira. El simulador detecta los campos generados con los pesos verificados. Se verificaron los 80 checkpoints y el sesgo de junio del paquete oficial. El manifiesto SHA-256 es e3ec073bc4ddf7672e8aef0400e87d0aa81ff1cf6d8fdf6a58abc4bd49f32b57. La inferencia generó 35 campos horarios de 70 × 35 celdas y cuatro variables. Docker selecciona Cumira por defecto. Para Huaraz–Marcac el 18/02/2024, con el M350, 0,5 kg y reserva mínima de 20 %, ninguna alternativa supera la evaluación de mediodía. A las 17:00 de Lima la ruta directa es favorable, con 29,3 min de ida y vuelta, 330,8 Wh y 37,2 % de reserva simulada. El ensayo de viento en test_flujo usa campos sintéticos para comprobar que cambian la admisibilidad de la ruta. La precisión de la red sobre nuevos vuelos es una evaluación distinta.

## Evidencia de la versión anterior del laboratorio

# Evaluación simulada del corredor sanitario Huaraz–Marcac

## Problema, usuario y decisión

Un coordinador de logística sanitaria necesita decidir cuándo sería razonable atender una solicitud considerando la carga, el clima y la energía para regresar. El primer caso compara cinco salidas para una entrega de material sanitario inerte. Los establecimientos son reales. El pedido, la disponibilidad del dron y el cierre vial son escenarios hipotéticos. Falta contrastar con personal local la demanda, las demoras por carretera y el tiempo máximo aceptable para atender el pedido.

El corredor de referencia parte del Hospital Víctor Ramos Guardia (−9.534568, −77.529311) y llega al Puesto de Salud Marcac (−9.483906, −77.539745). Se usaron las coordenadas institucionales en hemisferios sur y oeste. Las ubicaciones identifican establecimientos y quedan pendientes la idoneidad del terreno y los obstáculos. [Hospital, sección 2.8](https://www.hospitalvrg.gob.pe/wp-content/uploads/2024/09/ASIS-Hospitalario-2024.pdf#page=20) · [Municipalidad Distrital de Independencia, establecimientos de salud](https://cdn.www.gob.pe/uploads/document/file/5118091/PLAN%20DE%20PREPARACI%C3%93N%20DEL%20DISTRITO%20DE%20INDEPENDENCIA.pdf#page=32)

## Aeronave y modificaciones virtuales

Se eligió el DJI Matrice 350 RTK por su ficha pública. Pesa aproximadamente 6,47 kg con dos TB65 de 263,2 Wh cada una. Con hélices 2110s el fabricante publica una altitud máxima de vuelo de 5.000 m bajo la condición de masa al despegue ≤7,4 kg. El máximo de 55 min corresponde a unos 8 m/s, sin carga, sin viento y agotando la batería. El simulador usa esa medición para estimar potencia de referencia; la resistencia al viento publicada es 12 m/s. [Ficha del fabricante](https://enterprise.dji.com/matrice-350-rtk/specs)

El perfil base agrega 500 g de material y 200 g de embalaje con soporte hipotético. La variante ligera entrega 200 g y conserva el mismo embalaje. Reducir carga cambia la utilidad de la misión y requiere comprobar con la posta que la cantidad sea suficiente. Otra variante mantiene toda la carga y reduce la capacidad disponible al 80 %. La compatibilidad mecánica, la posición del centro de masa y el comportamiento térmico del embalaje quedan por caracterizar. La ficha de DJI exige cargas de terceros certificadas. El alcance acordado son ensayos virtuales.

## Método y cambios de alcance

* Se utiliza el primer día del archivo de entrenamiento, con inicio a las 06:00 en Lima. Cada ventana emplea GFS o WRF histórico para la misma fecha. Esto permite comprobar el comportamiento del producto. La evaluación de generalización del modelo del equipo requiere horas reservadas y pesos finales.
* Se integran 12 segmentos por sentido en el corredor directo y 18 por sentido en cada desvío con interpolación bilineal sobre las coordenadas de la grilla correspondiente. El viento se proyecta en la dirección de avance. El campo horario se selecciona al entrar en cada segmento. Subdividir el corredor mejora la integración numérica y mantiene la resolución meteorológica original.
* La potencia estimada parte de 526,4 Wh divididos por 55 minutos y se ajusta por masa y densidad estándar. Se suma trabajo de ascenso con eficiencia supuesta de 70 % y una penalización ilustrativa de 1,5 % por grado por debajo de 10 °C. El DEM interpolado más 60 m es una hipótesis de altura. La regla de potencia conjunta aproxima el consumo y requiere contraste independiente. Se contabiliza un minuto equivalente de maniobras por sentido y tres minutos de entrega en tierra. No se modelan ráfagas, descenso regenerativo, temperatura interna de la carga, capacidad de enlace ni obstáculos.
* La ida y el retorno forman una sola misión. Se actualiza la hora de regreso según llegada y entrega. Las ventanas son 0, +3, +6, +9 y +12 h. Cada una conserva su motivo de evaluación. Las diferencias de décimas de reserva son menores que la incertidumbre física del método.
* Si falta un campo al evaluarlo, se informa «Datos insuficientes». Se descarta al alcanzar 12 m/s de viento, agotar el avance útil (≤2 m/s), superar el perfil de altura o masa, o cruzar el umbral ilustrativo de frío húmedo (T < 0 °C y RH ≥85 %). Este último representa condiciones favorables al engelamiento. Entre 0 y 2 °C inclusive con RH ≥85 % se marca precaución. Reserva <20 % descarta, [20 %, 30 %) indica precaución y ≥30 % permite una evaluación favorable si se cumplen las demás reglas. Si la energía requerida excede la capacidad, se muestra la demanda y se omite el ETA de misión completada.
* La versión actual compara el corredor directo con dos desvíos hipotéticos cuyo punto intermedio se desplaza 3 km al este u oeste. La selección prioriza el dictamen y luego la reserva entre las alternativas simuladas. La comparación futura con A* deberá usar los mismos extremos, fuente, horario y presupuesto de regreso. Para evaluar calidad meteorológica, comparar el modelo y GFS contra WRF reservado por variable y hora. Para evaluar valor, contar cambios de ventana y de dictamen. Las tres pantallas de comparación deben identificar GFS, WRF histórico y predicción del equipo por separado.

## Tres viabilidades

| Dimensión | Evidencia disponible | Qué permitiría avanzar |
|---|---|---|
| Técnica | La portada contiene 160 evaluaciones de cinco horarios, dos campos, cuatro configuraciones y cuatro trazados. A las 12:00 del 18/02/2024 el perfil base requiere 695,1 Wh con WRF y 330,9 Wh con GFS. | Integrar los pesos finales y sus transformaciones. Verificar paridad con el notebook y medir errores frente a WRF reservado. Repetir con más días, direcciones y cargas. Contrastar la sensibilidad a masa y viento con un modelo dinámico independiente. |
| Económica | La demo local utiliza datos y equipo existentes, con gasto incremental previsto de S/0 en aeronave. Presupuesto ilustrativo: 16 horas-persona × S/35 + S/30 de alojamiento = S/590; con 24 horas serían S/870. Son supuestos de planificación. | Registrar horas y tarifa de alojamiento efectivas. Para estudiar un eventual servicio, dividir costos fijos entre entregas completadas y sumar personal, energía, desgaste de baterías, mantenimiento, seguros y embalaje. Comparar con transporte terrestre del mismo corredor usando cotizaciones y volúmenes locales. La rentabilidad queda abierta. |
| Operativa | El coordinador escoge un perfil y revisa reserva, ventana y motivo; la posta identificaría insumo y plazo. A las 09:00 una batería al 80 % cambia la evaluación a precaución. | En una prueba de escritorio, solicitar a un coordinador y a un representante de posta que identifiquen ventana, motivo y vigencia en menos de dos minutos sin ayuda. Registrar aciertos y confusiones. Definir qué ocurre si ninguna ventana cumple el plazo clínico. |

Para una eventual operación física se requeriría además revisar la modalidad aplicable con la DGAC. El ejercicio de escritorio termina con un informe para el coordinador. [Reglamento peruano de RPAS](https://www.gob.pe/institucion/mtc/normas-legales/8196915-012-2026-mtc)

## Simulación dinámica, despliegue y entrega

La siguiente fase propuesta usa PX4 SITL con Gazebo y su cuadricóptero genérico x500 para contrastar tendencias en calma, viento frontal y viento transversal. Mantener igual distancia, carga y viento al comparar, registrar duración y velocidad sobre el suelo, y documentar qué parámetros del vehículo difieren. Un x500 representa su propia dinámica. Harían falta curvas independientes de empuje, potencia y descarga para validar energía absoluta del M350. Esta fase está propuesta y queda pendiente de ejecución. [Documentación de PX4 y Gazebo](https://docs.px4.io/main/en/sim_gazebo_gz/)

El HTML generado funciona desconectado y puede servirse desde un único contenedor. La futura aplicación con inferencia requerirá CPU, caché por corrida/hora/firma y una política de caducidad que distinga datos históricos del pronóstico vigente. Conservar como objetivos a medir menos de 5 s de inferencia y menos de 50 ms por búsqueda, y medir también dos consultas concurrentes y el tiempo total de cinco ventanas. En accesibilidad, comprobar teclado, contraste, etiquetas, lectura de tabla y navegación móvil contra WCAG 2.2 AA. La vista inicial expresa cada estado con palabras. [WCAG 2.2](https://www.w3.org/TR/WCAG22/)

Para la entrega oficial quedan la plantilla definitiva, el candidato Kaggle, las identidades de los integrantes y la publicación. Se probó la descarga GFS y existe un video local de demostración. El caso del mediodía permite explicar en menos de cinco minutos por qué cambiar de resolución puede cambiar una decisión. La demo final deberá mostrar el resultado efectivo del modelo entrenado. [Convocatoria](https://luma.com/rdg0awcq)



## Consola de escritorio del operador · actualización del 8 de diciembre

La consola incorpora un catálogo de cuatro establecimientos, coordenadas libres dentro del dominio, aeronave comercial, modificada o personalizada y un cálculo de ida y regreso que utiliza carga, embalaje, masa, potencia de referencia y reserva del perfil. Paria y Marian proceden del mismo inventario municipal citado arriba. El operador selecciona la hora antes de ver el dictamen. Puede guardar un dictamen desfavorable, y el visto bueno simulado requiere resultado viable, referencia de coordinación y revisión explícita.

GFS se obtiene mediante Open-Meteo y se valida en la grilla oficial. El sustituto gfs-dem-v1 transforma tres horas consecutivas y el DEM en cuatro campos de 70 × 35. Aplica pesos temporales de 10, 20 y 70 % y una corrección térmica ilustrativa de 0,006 K/m del relieve respecto de su media local. La cobertura del dominio y una buena puntuación predictiva son propiedades diferentes; para esta última se requiere el candidato del equipo y datos reservados. [API de Open-Meteo](https://open-meteo.com/en/docs/gfs-api)

El cuarto trazado se calcula mediante A* en ocho direcciones sobre las 2.450 celdas con bloqueo en diagonales que atraviesan esquinas cerradas. El coste utiliza tiempo de avance, ascenso, frío y precaución. El camino minimiza ese coste aproximado a la salida. Para el regreso se reevalúa la misma geometría según la hora alcanzada. La visualización incluye riesgo, humedad, temperatura, viento, elevación y curvas por distancia. La descarga JSON registra los puntos evaluados, las condiciones y el dictamen.

Para la revisión de espacio aéreo se muestra la distancia mínima desde la trayectoria al punto de referencia de Anta (SPHZ). La comparación es informativa y el inventario es parcial. El sistema dirige al operador al AIP y solicita confirmar la coordinación del ejercicio. No se conecta a la torre ni emite autorizaciones. [Referencia SPHZ](https://mesonet3.agron.iastate.edu/sites/site.php?network=PE__ASOS&station=SPHZ) · [AIP Perú](https://eaip-peru.corpac.gob.pe/)

En una prueba local sobre 96 horas WRF para Huaraz–Marcac, la búsqueda A* obtuvo mediana 0,28 ms, percentil 95 de 0,83 ms y máximo de 8,47 ms. Estas mediciones excluyen la carga del archivo, la presentación y la inferencia. La prueba de Edge comprobó decisiones, controles por teclado, exportación, OCR, bitácora y una vista de 320 px de ancho. Axe no reportó infracciones en las dos vistas analizadas. La prueba de usabilidad con el operador y una evaluación manual de accesibilidad siguen pendientes.


