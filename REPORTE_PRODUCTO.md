# Reporte del producto · CumbreTech

Integrantes: Treysi Luanna Lucero Puse Taboada, Adriano Daniel Velez Culquipoma, Luis Enrique Pérez Pérez, Kimberlym Makarena Bonilla Gastulo 

Producto: https://colab.research.google.com/drive/1n3jN_B_MFP8V_-sIF_TMhZwJCe9krrWJ?usp=sharing

Video pitch: https://youtu.be/doTWHpyi6YI

## 1. ¿Qué modelo o arquitectura usaron?
Utilizamos una arquitectura neuronal convolucional (`Net`) orientada a downscaling espacial sobre la Cordillera Blanca, combinando la grilla gruesa del pronóstico GFS (17 × 13 en ventanas de 3 pasos temporales con codificación cíclica de la hora UTC) con el Modelo Digital de Elevación (DEM) y parámetros estáticos aprendibles para reconstruir la malla fina de 70 × 35 a ~3 km en las variables `RH`, `T`, `U` y `V`.

Entrenamos exclusivamente con la data oficial de la competencia prediciendo anomalías respecto a la climatología horaria (`climatology(Y, t)`), recortando la humedad relativa al rango físico de `0` a `100%` y validando mediante corte temporal (`ttr >= '2024061600'`) para evitar fuga de información entre horas o días consecutivos.

Arquitectura | Red convolucional (`Net` con codificador Conv2d + GELU, `grid_sample`, DEM + parámetro estático y decodificador Conv2d)
Parámetros / tamaño de los pesos | `models/modelo_downscaling.pt` (`567 KB`, guardado con `state_dict`)
Score en el leaderboard público | `0.42782`
Score en tu validación local | [Completar con tu score exacto de validación local]
Tiempo de inferencia (24 horas de pronóstico) y hardware | Pocos segundos en GPU/CPU estándar tras cargar los pesos

## 2. ¿Para quién es y qué problema le resuelve?
El producto (**AgroAndes 3K**) está dirigido a productores agrícolas altoandinos, asociaciones de riego y técnicos de gestión de riesgos agropecuarios en el Callejón de Huaylas y la Cordillera Blanca (Áncash).

Hoy, sin información meteorológica de alta resolución, un agricultor o técnico que depende de una celda global de ~27 km suele programar riegos o aplicaciones foliares a ciegas o exponerse a heladas nocturnas y ráfagas locales que un promedio regional oculta. Con **AgroAndes 3K**, consulta condiciones afinadas a ~3 km y recibe alertas prácticas para adelantar protecciones ante frío intenso, elegir mejores ventanas de riego o postergar pulverizaciones cuando sube el viento.

## 3. ¿Cuál es la propuesta de valor del producto?
**AgroAndes 3K** entrega pronósticos locales a ~3 km y recomendaciones accionables en segundos a partir de datos abiertos, reduciendo el riesgo de pérdidas por heladas, riegos ineficientes o derivas por viento en zonas altoandinas sin requerir modelos físicos pesados ni supercómputo.

## 4. ¿Por qué tu producto es diferente a algo usual?
A diferencia de una app meteorológica genérica o un visor de pronóstico global crudo de ~27 km, **AgroAndes 3K** aplica un modelo entrenado específicamente para el downscaling en la Cordillera Blanca incorporando el efecto del relieve (DEM) y traduce las cuatro variables físicas (`RH`, `T`, `U`, `V`) a decisiones concretas de campo.

El usuario lo prefiere porque no tiene que interpretar mapas técnicos ni promedios gruesos de valle-nevado: obtiene en una sola vista el valor local estimado, su evolución horaria y una señal operativa clara para su actividad.

## 5. ¿Cómo usa el producto la salida de tu modelo?
El flujo corre de punta a punta consultando el pronóstico vigente del modelo **GFS** a través de la API de **Open-Meteo** para el dominio de interés, armando las ventanas temporales y el orden espacial esperado por el modelo, y cargando los pesos entrenados (`models/modelo_downscaling.pt`) junto con el relieve para generar las salidas de alta resolución (70 × 35 a ~3 km).

A partir de esos mapas y series horarias (`RH` en %, `T` convertida de K a °C, y rapidez del viento desde `U` y `V` en m/s), la aplicación construye indicadores visuales, alertas de helada y recomendaciones prácticas para el manejo agrícola.

## 6. Limitaciones y próximos pasos
La precisión del modelo es menor en zonas de topografía extremadamente escarpada o glaciares donde los gradientes locales superan lo capturado en la malla de entrenamiento, así como en horas de transición rápida o extremos meteorológicos poco frecuentes en el histórico, y depende además de la disponibilidad y latencia de la API de Open-Meteo GFS.

Al producto podemos agregarle alertas configurables por cultivo y altitud exacta, exportación de reportes diarios para asociaciones de riego y validación cruzada con estaciones meteorológicas locales. Con más tiempo, exploraríamos ensambles de arquitecturas más profundas (como U-Net / bloques residuales multiescala), calibración de sesgo por subcuenca y despliegue continuo automatizado.
