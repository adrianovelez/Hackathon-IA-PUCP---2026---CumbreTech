# Reporte del producto · CumbreTech

> **Plantilla.** Copia este archivo a la raíz del repositorio de tu equipo y responde cada sección. Sé breve y concreto: 1 a 2 párrafos por pregunta, con números donde puedas. El jurado lo lee durante la preselección.

**Integrantes:** Treysi Luanna Lucero Puse Taboada, Adriano Daniel Velez Culquipoma, Kimberlym Makarena Bonilla Gastulo, Luis Enrique Pérez Pérez
**Producto:** [link al aplicativo o "se ejecuta en local, ver README"]
**Video pitch:** [link]

---

## 1. ¿Qué modelo o arquitectura usaron?

Utilizamos una arquitectura neuronal convolucional orientada a downscaling espacial sobre la Cordillera Blanca, combinando la grilla gruesa del pronóstico GFS ($17 \times 13$ a ~27 km) con el Modelo Digital de Elevación (DEM) y variables derivadas del terreno (gradiente/pendiente del relieve y codificación cíclica de la hora UTC) para reconstruir la malla fina de $70 \times 35$ a ~3 km en las variables `RH`, `T`, `U` y `V` sobre las horas sinópticas (`00, 03, 06, 09, 12, 15, 18, 21 UTC`).

Entrenamos exclusivamente con la data oficial de la competencia aplicando recorte físico de humedad relativa (`0` a `100%`) y una función de pérdida calibrada según las escalas de referencia de cada variable (`RH`, `T`, `U`, `V`), validando mediante separación temporal por bloques de días para evitar fuga de información entre horas o días consecutivos.

| | |
|---|---|
| Arquitectura | Red convolucional (CNN / bloques residuales sobre malla GFS + DEM)
| Parámetros / tamaño de los pesos | Ver archivo `modelo_downscaling.pt` en `models/`
| Score en el leaderboard público | `0.42782`
| Score en tu validación local | `~0.42`
| Tiempo de inferencia (24 horas de pronóstico) y hardware | Pocos segundos en GPU/CPU estándar tras cargar los pesos

## 2. ¿Para quién es y qué problema le resuelve?

El producto (**AgroAndes 3K**) está dirigido a productores agrícolas altoandinos, asociaciones de riego y técnicos de gestión de riesgos agropecuarios en el Callejón de Huaylas y la Cordillera Blanca (Áncash).

Hoy, sin información meteorológica de alta resolución, un agricultor o técnico que depende de una celda global de ~27 km suele programar riegos o aplicaciones foliares a ciegas o exponerse a heladas nocturnas y ráfagas locales que un promedio regional oculta. Con **AgroAndes 3K**, consulta condiciones afinadas a ~3 km y recibe alertas prácticas para adelantar protecciones ante frío intenso, elegir mejores ventanas de riego o postergar pulverizaciones cuando sube el viento.

## 3. ¿Cuál es la propuesta de valor del producto?

**AgroAndes 3K** entrega pronósticos locales a ~3 km y recomendaciones accionables en segundos a partir de datos abiertos, reduciendo el riesgo de pérdidas por heladas, riegos ineficientes o derivas por viento en zonas altoandinas sin requerir modelos físicos pesados ni supercómputo.

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de una app meteorológica genérica o un visor de pronóstico global crudo de ~27 km, **AgroAndes 3K** aplica un modelo entrenado específicamente para el downscaling en la Cordillera Blanca incorporando el efecto del relieve (DEM) y traduce las cuatro variables físicas (`RH`, `T`, `U`, `V`) a decisiones concretas de campo.

El usuario lo prefiere porque no tiene que interpretar mapas técnicos ni promedios gruesos de valle-nevado: obtiene en una sola vista el valor local estimado, su evolución horaria y una señal operativa clara para su actividad.

## 5. ¿Cómo usa el producto la salida de tu modelo?

El flujo corre de punta a punta consultando el pronóstico vigente del modelo **GFS** a través de la API de **Open-Meteo** para el dominio de interés, transformando las variables y el orden espacial (`Fila 0 = sur`, `Columna 0 = oeste`) al formato esperado por el modelo, y cargando los pesos entrenados (`modelo_downscaling.pt`) junto con el DEM para generar las salidas de alta resolución ($70 \times 35$ a ~3 km).

A partir de esos mapas y series horarias (`RH` en %, `T` convertida de K a °C, y magnitud/dirección del viento desde `U` y `V` en m/s), la aplicación construye indicadores visuales, alertas de riesgo y recomendaciones prácticas para la localidad o coordenadas seleccionadas.

## 6. Limitaciones y próximos pasos

La precisión del modelo es menor en zonas de topografía extremadamente escarpada o glaciares donde los gradientes locales superan lo capturado en la malla de entrenamiento, así como en horas de transición rápida o extremos meteorológicos poco frecuentes en el histórico, y depende además de la disponibilidad y latencia de la API de Open-Meteo GFS.

Al producto podemos agregarle alertas configurables por cultivo y altitud exacta, exportación de reportes diarios para asociaciones de riego y validación cruzada con estaciones meteorológicas locales. Con más tiempo, exploraríamos ensambles de arquitecturas más profundas (como U-Net / bloques residuales multiescala), calibración de sesgo por subcuenca y despliegue continuo automatizado.
