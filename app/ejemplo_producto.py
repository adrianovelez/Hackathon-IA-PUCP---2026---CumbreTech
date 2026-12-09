"""
AgroAndes 3K (Equipo CumbreTech) · Flujo punta a punta para agricultura altoandina.

    GFS actual (Open-Meteo) -> modelo de downscaling (3 km) -> alertas agrícolas

Genera en app/salidas/alerta_heladas.png un panel con:
  1. Temperatura mínima proyectada (°C) a resolución de 3 km.
  2. Zonas con riesgo de helada (< 0 °C) sobre el relieve (DEM) y recomendación operativa.
"""
import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS, get_gfs_forecast, make_windows

VARS = ["RH", "T", "U", "V"]
APP = Path(__file__).resolve().parent
RAIZ = APP.parent


# ===========================================================================
# 1. CONECTA AQUÍ TU ARQUITECTURA EXACTA DE KAGGLE
# ===========================================================================
# Copia aquí la clase `nn.Module` (ej. `class MiModelo(nn.Module): ...`) y las
# constantes/estadísticos de normalización de tu notebook `submission_notebook.ipynb`.

def predecir(Xw, static):
    """
    Entrada:
      Xw     : (N, 3, 17, 13, 4) ventanas [t-2, t-1, t] de GFS (RH %, T K, U m/s, V m/s).
      static : diccionario de static.npz (dem, wrf_lats, wrf_lons, ...).
    Salida:
      Y      : (N, 70, 35, 4) mapas a 3 km (RH %, T K, U m/s, V m/s), fila 0 = sur.
    """
    ruta_pesos = RAIZ / "models" / "modelo.pt"

    # --- BLOQUE PARA TU MODELO DE KAGGLE ---
    # Una vez pegues tu clase de red neuronal arriba, descomenta y ajusta esto:
    #
    # import torch
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # modelo = MiModelo(...).to(device)
    # modelo.load_state_dict(torch.load(ruta_pesos, map_location=device))
    # modelo.eval()
    # with torch.no_grad():
    #     # 1) Preprocesa y normaliza Xw y static["dem"] igual que en tu notebook
    #     # 2) Ejecuta pred = modelo(...)
    #     # 3) Desnormaliza y asegura forma (N, 70, 35, 4) con RH recortado a [0, 100]
    #     return Y_pred

    # --- RESPALDO TEMPORAL (reemplazar por tu modelo de arriba antes de entregar) ---
    Xt = Xw[:, -1]
    Y = _interpolar_a_wrf(Xt, static["wrf_lats"], static["wrf_lons"])
    dem = static["dem"].astype(np.float32)
    dem_suave = _suavizar(dem, k=9)
    Y[..., 1] -= 0.0065 * (dem - dem_suave)
    return Y


# ===========================================================================
# 2. LÓGICA DE PRODUCTO: ALERTAS DE HELADA Y RECOMENDACIONES AGRÍCOLAS
# ===========================================================================
def alerta_heladas(Y, times, umbral_c=0.0):
    """Calcula temperatura mínima (°C), hora en Lima y máscara de helada."""
    T_c = Y[..., 1] - 273.15
    tmin = T_c.min(axis=0)
    hora_min = np.asarray(times)[T_c.argmin(axis=0)]
    helada = tmin < umbral_c
    return tmin, hora_min, helada


def resumen_operativo_agricola(Y, helada):
    """Genera una recomendación práctica de riego/pulverización según RH y viento."""
    rh_media = float(Y[..., 0].mean())
    viento_ms = float(np.sqrt(Y[..., 2] ** 2 + Y[..., 3] ** 2).mean())
    pct_helada = float(100.0 * helada.mean())

    if pct_helada >= 25.0:
        alerta = "ALTA (Helada extensa)"
        accion = "Proteger cultivos sensibles antes de la madrugada y evitar riego nocturno expuesto."
    elif pct_helada > 0.0:
        alerta = "MODERADA (Helada localizada)"
        accion = "Priorizar riego temprano o resguardo en zonas bajas/hondonadas."
    else:
        alerta = "BAJA"
        accion = "Condiciones térmicas favorables para labores de campo y riego."

    if viento_ms >= 6.0:
        viento_nota = f"Viento moderado/fuerte ({viento_ms:.1f} m/s): evitar aplicaciones foliares por deriva."
    else:
        viento_nota = f"Viento calmo/moderado ({viento_ms:.1f} m/s) y RH media de {rh_media:.0f}%."

    return alerta, f"{accion} {viento_nota}"


def a_hora_lima(t_utc):
    return (datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)).strftime("%a %d/%m %H:00")


def guardar_mapa(tmin, helada, static, titulo, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lats, lons = static["wrf_lats"], static["wrf_lons"]
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 8), constrained_layout=True)
    im = ax[0].imshow(tmin, origin="lower", extent=ext, cmap="coolwarm")
    ax[0].set_title("Temperatura mínima (°C)")
    fig.colorbar(im, ax=ax[0], shrink=0.7)

    ax[1].imshow(static["dem"], origin="lower", extent=ext, cmap="gray")
    ax[1].contourf(
        np.linspace(ext[0], ext[1], tmin.shape[1]),
        np.linspace(ext[2], ext[3], tmin.shape[0]),
        helada.astype(float),
        levels=[0.5, 1.5],
        colors=["#4aa3ff"],
        alpha=0.6,
    )
    ax[1].set_title("AgroAndes 3K · Zonas con helada (azul)")
    for a in ax:
        a.set_xlabel("Longitud")
        a.set_ylabel("Latitud")
    fig.suptitle(titulo)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def _interpolar_a_wrf(Xt, wrf_lats, wrf_lons):
    """Bilineal por coordenadas: (N, 17, 13, 4) GFS -> (N, 70, 35, 4) WRF (fila 0 = sur)."""
    lat_g = GFS_LATS[::-1]
    Xs = Xt[:, ::-1]
    fi = np.interp(wrf_lats, lat_g, np.arange(len(lat_g)))
    fj = np.interp(wrf_lons, GFS_LONS, np.arange(len(GFS_LONS)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g) - 2)
    di = (fi - i0)[None, :, None, None]
    j0 = np.clip(np.floor(fj).astype(int), 0, len(GFS_LONS) - 2)
    dj = (fj - j0)[None, None, :, None]
    A = Xs[:, i0][:, :, j0]
    B = Xs[:, i0][:, :, j0 + 1]
    C = Xs[:, i0 + 1][:, :, j0]
    D = Xs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1 - dj) + B * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(np.float32)


def _suavizar(a, k=9):
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += ap[di:di + a.shape[0], dj:dj + a.shape[1]]
    return out / (k * k)


def main():
    ap = argparse.ArgumentParser(description="AgroAndes 3K: alerta de heladas y manejo agrícola")
    ap.add_argument("--static", default=str(RAIZ / "data" / "static.npz"), help="ruta a static.npz")
    ap.add_argument("--horas", type=int, default=24, help="horas de pronóstico hacia adelante")
    ap.add_argument("--desde", help="fecha pasada YYYY-MM-DD (opcional)")
    ap.add_argument("--hasta", help="fecha pasada YYYY-MM-DD (opcional)")
    a = ap.parse_args()

    if not os.path.exists(a.static):
        raise SystemExit(f"No encuentro {a.static}. Coloca static.npz de Kaggle en data/.")

    static = dict(np.load(a.static))
    if a.desde:
        X, times = get_gfs_forecast(start_date=a.desde, end_date=a.hasta or a.desde)
    else:
        X, times = get_gfs_forecast(forecast_hours=a.horas, cache_path=str(APP / "gfs_cache.npz"))

    Xw, times = make_windows(X, times)
    Y = predecir(Xw, static)
    assert Y.shape[1:] == (70, 35, 4), f"predecir() debe devolver (N, 70, 35, 4), devolvió {Y.shape}"

    tmin, hora_min, helada = alerta_heladas(Y, times)
    alerta, recomendacion = resumen_operativo_agricola(Y, helada)

    os.makedirs(APP / "salidas", exist_ok=True)
    ruta = str(APP / "salidas" / "alerta_heladas.png")
    periodo = f"{a_hora_lima(times[0])} a {a_hora_lima(times[-1])} (hora de Lima)"
    guardar_mapa(tmin, helada, static, f"AgroAndes 3K · Alerta de heladas · {periodo}", ruta)

    print("Equipo: CumbreTech | Producto: AgroAndes 3K")
    print(f"Periodo: {periodo}")
    print(f"Alerta: {alerta} | {recomendacion}")
    print(f"Temperatura mínima en el dominio: {tmin.min():.1f} °C")
    print(f"Zonas con helada: {100 * helada.mean():.0f}% del territorio")
    if helada.any():
        i, j = np.unravel_index(tmin.argmin(), tmin.shape)
        print(
            f"Punto más frío: lat {static['wrf_lats'][i]:.2f}, lon {static['wrf_lons'][j]:.2f}, "
            f"{static['dem'][i, j]:.0f} m, {tmin[i, j]:.1f} °C el {a_hora_lima(hora_min[i, j])}"
        )
    print("Mapa guardado en", ruta)


if __name__ == "__main__":
    main()
