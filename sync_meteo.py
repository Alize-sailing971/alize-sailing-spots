#!/usr/bin/env python3
"""Alizé Sailing Spots - synchronisation météo.
AROME Antilles (Météo-France) pour les 2 premiers jours, GFS via Open-Meteo au-delà,
vagues via Open-Meteo, sargasses via le bulletin de Météo-France.
Écrit data/meteo.json lu par le site."""
import json, re, io, os, sys, unicodedata
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests

TZ = ZoneInfo("America/Guadeloupe")
KN = 1.943844          # m/s -> noeuds
NDAYS = 7
spots = json.load(open("spots.json", encoding="utf-8"))
today = datetime.now(TZ).date()
DAYS = [(today + timedelta(days=i)).isoformat() for i in range(NDAYS)]
problems = []

def hkey(dt):
    return dt.strftime("%Y-%m-%dT%H:00")

def note(msg):
    print(msg, flush=True)
    problems.append(msg)

# ---------------------------------------------------------------- AROME Antilles
def point(da, lat, lon):
    la = next(c for c in ("latitude", "lat") if c in da.coords)
    lo = next(c for c in ("longitude", "lon") if c in da.coords)
    if float(da[lo].max()) > 180:
        lon = lon % 360
    return da.sel({la: lat, lo: lon}, method="nearest")

def valid_times(da):
    tc = "valid_time" if "valid_time" in da.coords else "time"
    secs = da[tc].values.astype("datetime64[s]").astype("int64")
    return [datetime.fromtimestamp(int(t), timezone.utc).astimezone(TZ) for t in secs]

def fetch_arome():
    import numpy as np
    from meteofetch import AromeOutreMerAntilles
    sp1 = AromeOutreMerAntilles.get_latest_forecast(paquet="SP1")
    print("Variables AROME :", list(sp1.keys()), flush=True)
    out = {}
    for s in spots:
        def ser(name):
            da = point(sp1[name], s["lat"], s["lon"])
            return dict(zip(valid_times(da), da.values.astype(float).tolist()))
        u, v = ser("u10"), ser("v10")
        wdir = ser("wdir10") if "wdir10" in sp1 else {}
        gust = ser("fg10") if "fg10" in sp1 else {}
        temp = ser("t2m") if "t2m" in sp1 else {}
        tp = ser("tp") if "tp" in sp1 else {}
        # pluie : cumul depuis le début du run -> mm par heure
        rain, prev = {}, 0.0
        for t in sorted(tp):
            d = tp[t] - prev
            rain[t] = d if d >= -0.01 else tp[t]
            prev = tp[t]
        rows = {}
        for t in sorted(u):
            ws = (u[t] ** 2 + v[t] ** 2) ** 0.5 * KN
            d = wdir.get(t)
            if d is None or d != d:
                d = (270 - np.degrees(np.arctan2(v[t], u[t]))) % 360
            g = gust.get(t)
            g = ws * 1.3 if g is None or g != g else g * KN
            tc = temp.get(t)
            if tc is not None and tc > 150:
                tc -= 273.15
            rows[hkey(t)] = dict(wind=ws, gust=max(g, ws), dir=d, temp=tc, rain=max(rain.get(t, 0.0), 0.0))
        out[s["id"]] = rows
    return out

# ---------------------------------------------------------------- Open-Meteo (GFS + vagues)
def om(url, **params):
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()

def pick(h, name):
    for k in (name, name + "_gfs_seamless", name + "_gfs025"):
        if k in h:
            return h[k]
    return [None] * len(h["time"])

def fetch_gfs(s):
    j = om("https://api.open-meteo.com/v1/forecast", latitude=s["lat"], longitude=s["lon"],
           models="gfs_seamless", wind_speed_unit="kn", timezone="America/Guadeloupe", forecast_days=NDAYS,
           hourly="wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m,precipitation")
    h = j["hourly"]
    ws, wg, wd = pick(h, "wind_speed_10m"), pick(h, "wind_gusts_10m"), pick(h, "wind_direction_10m")
    tt, pr = pick(h, "temperature_2m"), pick(h, "precipitation")
    return {t: dict(wind=ws[i], gust=wg[i], dir=wd[i], temp=tt[i], rain=pr[i] or 0.0) for i, t in enumerate(h["time"])
            if ws[i] is not None}

def fetch_waves(s):
    # le modèle de vagues est au large : si le point est vide (lagon), on cherche un point voisin
    for dy, dx in [(0, 0), (0.05, 0), (0, 0.05), (-0.05, 0), (0, -0.05), (0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]:
        j = om("https://marine-api.open-meteo.com/v1/marine", latitude=s["lat"] + dy, longitude=s["lon"] + dx,
               timezone="America/Guadeloupe", forecast_days=NDAYS, hourly="wave_height,wave_direction,wave_period")
        h = j["hourly"]
        if any(v is not None for v in h["wave_height"]):
            return {t: dict(swell=h["wave_height"][i], swellDir=h["wave_direction"][i], swellPer=h["wave_period"][i])
                    for i, t in enumerate(h["time"])}
    return {}

# ---------------------------------------------------------------- Sargasses (bulletin Météo-France)
ZONES = {"la desirade": "La Désirade", "est basse-terre": "Est Basse-Terre", "marie-galante": "Marie-Galante",
         "nord grande-terre": "Nord Grande-Terre", "sud grande-terre": "Sud Grande-Terre", "les saintes": "Les Saintes"}
LEVELS = {"absence": 0, "faible": 1, "moyen": 2, "modere": 2, "fort": 3, "tres fort": 3}

def norm(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").lower()

def parse_bulletin(text):
    t = norm(text)
    zones = {}
    for z, name in ZONES.items():
        m = re.search(re.escape(z) + r"\s+(absence|faible|moyen|modere|tres fort|fort)", t)
        if m:
            zones[name] = LEVELS[m.group(1)]
    c = re.search(r"indice de confiance\s*:\s*(\d)\s*/\s*5", t)
    return zones, int(c.group(1)) if c else None

def fetch_bulletin():
    from pypdf import PdfReader
    for back in range(0, 21):
        d = today - timedelta(days=back)
        url = f"https://www.archipel-des-sciences.org/wp-content/uploads/2020/11/bulletin_sargasses_{d:%Y%m%d}_guadeloupe.pdf"
        r = requests.get(url, timeout=60)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(r.content)).pages)
            zones, conf = parse_bulletin(text)
            if len(zones) >= 4:
                return dict(date=d.isoformat(), confiance=conf, zones=zones, url=url)
    return None

def sarg_levels(s, bulletin):
    cfg = s.get("sargasses", {})
    if cfg.get("mode") == "fixe":
        return [cfg.get("niveau", 0)] * NDAYS
    if not bulletin:
        return [None] * NDAYS
    bd = datetime.fromisoformat(bulletin["date"]).date()
    lv = [bulletin["zones"].get(z) for z in cfg.get("zones", [])]
    lv = [x for x in lv if x is not None]
    level = max(lv) if lv else None
    out = []
    for i in range(NDAYS):
        age = (today + timedelta(days=i) - bd).days
        out.append(level if level is not None and 0 <= age <= 6 else None)
    return out

# ---------------------------------------------------------------- Assemblage
def main():
    arome = {}
    try:
        arome = fetch_arome()
        print("AROME OK", flush=True)
    except Exception as e:
        note(f"AROME indisponible : {e!r} -> GFS utilisé à la place")
    try:
        bulletin = fetch_bulletin()
        if not bulletin:
            note("Bulletin sargasses introuvable")
    except Exception as e:
        bulletin = None
        note(f"Bulletin sargasses : {e!r}")

    result = {}
    for s in spots:
        try:
            gfs = fetch_gfs(s)
        except Exception as e:
            gfs = {}
            note(f"GFS indisponible pour {s['nom']} : {e!r}")
        try:
            waves = fetch_waves(s)
        except Exception as e:
            waves = {}
            note(f"Vagues indisponibles pour {s['nom']} : {e!r}")
        ar = arome.get(s["id"], {})
        rows = []
        for t in sorted(gfs):
            day = t[:10]
            if day not in DAYS:
                continue
            hour = int(t[11:13])
            j = DAYS.index(day)
            if j < 2 and t in ar:
                src, model = ar[t], "AROME"
            elif j < 2:
                src, model = gfs[t], "GFS"
            elif hour % 2 == 1:
                src, model = gfs[t], "GFS"
            else:
                continue
            w = waves.get(t, {})
            rows.append(dict(t=t, wind=round(src["wind"], 1), gust=round(src["gust"], 1), dir=round(src["dir"]),
                             swell=w.get("swell"), swellDir=w.get("swellDir"), swellPer=w.get("swellPer"),
                             temp=None if src["temp"] is None else round(src["temp"], 1),
                             rain=round(src["rain"] or 0, 1), model=model))
        result[s["id"]] = dict(hours=rows, sargasses=dict(mode=s.get("sargasses", {}).get("mode"),
                                                           levels=sarg_levels(s, bulletin)))
    if not any(v["hours"] for v in result.values()):
        sys.exit("Aucune donnée météo récupérée : fichier précédent conservé.")
    os.makedirs("data", exist_ok=True)
    out = dict(generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), days=DAYS,
               sources=dict(arome="ok" if arome else "indisponible", gfs="Open-Meteo", vagues="Open-Meteo",
                            sargasses="Météo-France" if bulletin else "indisponible"),
               problems=problems, sargasses=bulletin and dict(bulletin=bulletin["date"], confiance=bulletin["confiance"],
                                                              zones=bulletin["zones"]),
               spots=result)
    json.dump(out, open("data/meteo.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("data/meteo.json écrit :", sum(len(v["hours"]) for v in result.values()), "lignes", flush=True)

if __name__ == "__main__":
    main()
