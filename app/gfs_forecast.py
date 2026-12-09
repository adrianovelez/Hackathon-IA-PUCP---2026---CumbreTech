"""
AgroAndes 3K (Equipo CumbreTech) · Pronóstico GFS actual para el producto.

Descarga el pronóstico GFS más reciente desde Open-Meteo (sin API key) en el
mismo formato de entrada X de la competencia:

    X: (horas, 17, 13, 4)  ->  RH (%), T (K), U (m/s), V (m/s)
    grilla 0.25°: lat -7.25 a -11.25 (fila 0 = norte), lon -79.0 a -76.0 (columna 0 = oeste)
    times: 'YYYYMMDDHH' en UTC
"""
import os
import time
from datetime import datetime, timezone

import numpy as np
import requests

API = "https://api.open-meteo.com/v1/forecast"
API_HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
VARS = ["RH", "T", "U", "V"]

LATS = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)  # 17, fila 0 = norte
LONS = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)    # 13, columna 0 = oeste
assert len(LATS) == 17 and len(LONS) == 13


def _fetch_chunk(lats, lons, past_hours, forecast_hours, start_date=None, end_date=None, retries=5):
    params = {
        "latitude": ",".join(str(a) for a in lats),
        "longitude": ",".join(str(b) for b in lons),
        "hourly": HOURLY,
        "models": "gfs_global",
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    if start_date:
        url = API_HIST
        params.update(start_date=start_date, end_date=end_date or start_date)
    else:
        url = API
        params.update(past_hours=past_hours, forecast_hours=forecast_hours)

    for intento in range(retries):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            js = r.json()
            return js if isinstance(js, list) else [js]
        if r.status_code == 429:
            time.sleep(30 * (intento + 1))
            continue
        r.raise_for_status()
    raise RuntimeError("Open-Meteo no respondió después de varios intentos (límite de peticiones).")


def get_gfs_forecast(
    forecast_hours=48,
    past_hours=2,
    start_date=None,
    end_date=None,
    chunk=50,
    cache_path=None,
    cache_max_age_h=2.0,
):
    """
    Devuelve (X, times):
      X     : np.ndarray float32 (H, 17, 13, 4) con RH (%), T (K), U, V (m/s)
      times : np.ndarray str (H,) 'YYYYMMDDHH' en UTC
    """
    if cache_path and not start_date and os.path.exists(cache_path):
        age_h = (time.time() - os.path.getmtime(cache_path)) / 3600
        if age_h < cache_max_age_h:
            d = np.load(cache_path)
            return d["X"], d["times"]

    LA, LO = np.meshgrid(LATS, LONS, indexing="ij")
    pts = list(zip(LA.ravel().tolist(), LO.ravel().tolist()))
    series, times = {}, None

    for i in range(0, len(pts), chunk):
        sub = pts[i:i + chunk]
        js = _fetch_chunk(
            [a for a, _ in sub],
            [b for _, b in sub],
            past_hours,
            forecast_hours,
            start_date,
            end_date,
        )
        if start_date and i + chunk < len(pts):
            time.sleep(5)
        for (a, b), j in zip(sub, js):
            h = j["hourly"]
            times = h["time"]
            ws = np.array(h["wind_speed_10m"], dtype=float)
            wd = np.deg2rad(np.array(h["wind_direction_10m"], dtype=float))
            series[(a, b)] = np.stack(
                [
                    np.array(h["relative_humidity_2m"], dtype=float),
                    np.array(h["temperature_2m"], dtype=float) + 273.15,
                    -ws * np.sin(wd),
                    -ws * np.cos(wd),
                ],
                axis=1,
            )

    X = np.stack(
        [np.stack([series[(LATS[r], LONS[c])] for c in range(13)], axis=1) for r in range(17)],
        axis=1,
    ).astype(np.float32)
    t = np.array([s.replace("-", "").replace("T", "")[:10] for s in times])

    ok = ~np.isnan(X).any(axis=(1, 2, 3))
    X, t = X[ok], t[ok]

    if cache_path and not start_date:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.savez_compressed(cache_path, X=X, times=t)
    return X, t


def make_windows(X, times, k=3):
    """Arma ventanas [t-(k-1), ..., t]: (H, k, 17, 13, 4)."""
    idx = np.arange(len(X))
    win = np.stack([X[np.clip(idx - (k - 1 - j), 0, None)] for j in range(k)], axis=1)
    return win, times


if __name__ == "__main__":
    X, t = get_gfs_forecast(forecast_hours=24)
    print("X:", X.shape, "| desde", t[0], "hasta", t[-1], "UTC")
    for c, v in enumerate(VARS):
        print(f"  {v}: min {X[..., c].min():7.2f}  media {X[..., c].mean():7.2f}  max {X[..., c].max():7.2f}")
    print("Ahora (UTC):", datetime.now(timezone.utc).strftime("%Y%m%d%H"))
