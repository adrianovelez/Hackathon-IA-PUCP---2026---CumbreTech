# AgroAndes 3K · Hackathon IA PUCP 2026

**Equipo:** CumbreTech  
**Reto:** Downscaling meteorológico en la Cordillera Blanca (GFS ~27 km → 3 km)  
**Integrantes:** Treysi Luanna Lucero Puse Taboada, Adriano Daniel Velez Culquipoma, Kimberlym Makarena Bonilla Gastulo 
, Luis Enrique Pérez Pérez 

**Video pitch:** - 

**AgroAndes 3K** convierte pronósticos meteorológicos globales de GFS (~27 km) en mapas y alertas locales de alta resolución (~3 km) para `RH` (%), `T` (K / °C), `U` (m/s) y `V` (m/s) en la Cordillera Blanca y el Callejón de Huaylas, apoyando a productores agrícolas, asociaciones de riego y técnicos locales a anticipar heladas, planificar ventanas de riego y evitar aplicaciones foliares con viento fuerte.

## Estructura del repositorio

```text
├── README.md                      ← esta guía
├── REPORTE_PRODUCTO.md            ← reporte del producto para evaluación
├── requirements.txt               ← dependencias del proyecto
├── data/                          ← data oficial de Kaggle (no se sube a GitHub)
├── train/
│   └── submission_notebook.ipynb  ← notebook reproducible de entrenamiento y submission
├── models/
│   └── modelo.pt                  ← pesos del modelo final (o enlace si > 100 MB)
└── app/
    ├── gfs_forecast.py            ← descarga y caché del pronóstico GFS (Open-Meteo)
    └── ejemplo_producto.py        ← flujo punta a punta: GFS → modelo → alertas/mapas

# Instalación
python -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Ejecución
python app/ejemplo_producto.py --horas 24
# Fechas pasadas (opcional):
python app/ejemplo_producto.py --desde 2026-07-01 --hasta 2026-07-02
