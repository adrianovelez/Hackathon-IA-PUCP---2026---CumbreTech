"""
AgroAndes 3K (Equipo CumbreTech) · Flujo punta a punta para agricultura altoandina.

    GFS actual (Open-Meteo) -> modelo de downscaling (3 km) -> alertas agrícolas
"""
import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS, get_gfs_forecast, make_windows

VARS = ["RH", "T", "U", "V"]
APP = Path(__file__).resolve().parent
RAIZ = APP.parent


# ===========================================================================
# 1. ARQUITECTURA EXACTA DE KAGGLE + PARÁMETROS DE PREPROCESO
# ===========================================================================
# TODO: Si deseas inferencia neuronal pura con modelo_downscaling.pt, pega aquí
# desde tu notebook:
#   - mu_x, sd_x y la función to_t(...)
#   - gx, gy (para construir GRID)
#   - climatology(Y, t) o el arreglo clim_trn de forma (24, 70, 35, 4)

def hour_from_times(t):
    return np.array([int(str(k)[-2:]) for k in t], dtype=np.int64)


class Net(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(14, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, 4, 1),
        )

    def forward(self, x, h, grid, dem_t):  # x: (B, 3, 17, 13, 4), h: (B,) hora UTC
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, grid.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, dem_t.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


def predecir(Xw, static, times=None, bs=128):
    """
    Entrada:
      Xw     : (N, 3, 17, 13, 4) ventanas [t-2, t-1, t] de GFS (RH %, T K, U m/s, V m/s).
      static : diccionario de static.npz (dem, wrf_lats, wrf_lons, ...).
      times  : arreglo opcional (N,) en formato 'YYYYMMDDHH' (UTC).
    Salida:
      Y      : (N, 70, 35, 4) mapas a 3 km (RH %, T K, U m/s, V m/s), fila 0 = sur.
    """
    ruta_pesos = RAIZ / "models" / "modelo_downscaling.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dem_np = static["dem"].astype(np.float32)
    dem_t = torch.tensor((dem_np - dem_np.mean()) / (dem_np.std() + 1e-8), dtype=torch.float32, device=dev)[None, None]

    # Si pegaste gx, gy, mu_x, sd_x, to_t y clim_trn desde tu notebook, usa el modelo neuronal:
    if (
        os.path.exists(ruta_pesos)
        and all(name in globals() for name in ("gx", "gy", "mu_x", "sd_x", "to_t", "clim_trn"))
    ):
        grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
        modelo = Net(w=64).to(dev)
        modelo.load_state_dict(torch.load(ruta_pesos, map_location=dev))
        modelo.eval()

        t_arr = times if times is not None else np.array(["2026070100"] * len(Xw))
        hrs = hour_from_times(t_arr)

        out = []
        with torch.no_grad():
            for s in range(0, len(Xw), bs):
                w_sub = Xw[s:s + bs]
                h_sub = hrs[s:s + bs]
                x_in = to_t((w_sub - mu_x) / sd_x).to(dev)
                h_in = torch.tensor(h_sub, dtype=torch.float32, device=dev)
                pred_norm = modelo(x_in, h_in, grid, dem_t).cpu().numpy()
                pred = clim_trn[h_sub] + pred_norm
                out.append(pred)

        Y = np.concatenate(out, axis=0).astype(np.float32)
        Y[..., 0] = np.clip(Y[..., 0], 0.0, 100.0)
        return Y

    # Respaldo base si aún no pegas gx, gy, mu_x, sd_x, to_t y clim_trn:
    Xt = Xw[:, -1]
    Y = _interpolar_a_wrf(Xt, static["wrf_lats"], static["wrf_lons"])
    dem_suave = _suavizar(dem_np, k=9)
    Y[..., 1] -= 0.0065 * (dem_np - dem_suave)
    return Y


# ===========================================================================
# 2. LÓGICA DE PRODUCTO: ALERTAS DE HELADA Y RECOMENDACIONES AGRÍCOLAS
# ===========================================================================
def alerta_heladas(Y, times, umbral_c=0.0):
    T_c = Y[..., 1] - 273.15
    tmin = T_c.min(axis=0)
    hora_min = np.asarray(times)[T_c.argmin(axis=0)]
    helada = tmin < umbral_c
    return tmin, hora_min, helada


def resumen_operativo_agricola(Y, helada):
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
    Y = predecir(Xw, static, times=times)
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
```[cite: 7, 9, 10]

### Cómo pegarlo en GitHub
1. Entra a la carpeta `app/` en tu repositorio y abre `ejemplo_producto.py`[cite: 3].
2. Haz clic en el ícono del lápiz (**Edit this file**).
3. Selecciona todo (`Ctrl + A`), pega el código de arriba y haz clic en **Commit changes**.
