"""National extension of Study 2: download data for all of Japan and assign 250 m cells to municipalities.

1. Administrative boundaries N03 (2026-01-01) for the 47 prefectures (National Land Numerical Information, CC BY 4.0),
   dissolved to municipalities (wards of designated cities are kept as separate units, as in the census tables).
2. First-level meshes (80 km) that intersect Japan.
3. 2020 Population Census tables from e-Stat: T001142 and T001145 (250 m grid, by first-level mesh) and
   T001082 (small areas, by prefecture). Meshes without data return HTTP 404 and are skipped.
4. Each inhabited 250 m cell (including suppressed cells) is assigned to the municipality containing its centroid
   (areas not assigned to any municipality, code xx000, are excluded);
   cells whose centroid falls outside every polygon (coast, lakes) go to the nearest municipality.
Outputs: data/derived/national_mesh250_cells.csv.gz, data/derived/national_municipalities_simplified.gpkg,
         data/raw/national_municipalities.gpkg (cached full boundaries)
Raw downloads are cached in data/raw/ (about 1 GB) and are not part of the archive.
"""
import io, os, sys, time, zipfile, urllib.request, urllib.error
import numpy as np, pandas as pd, geopandas as gpd
from shapely import points, box

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw"); DER = os.path.join(ROOT, "data", "derived")
os.makedirs(DER, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}

def fetch(url, path, tries=4):
    if os.path.exists(path):
        return True
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                data = r.read()
            if not data[:2] == b"PK":
                return False
            open(path, "wb").write(data); return True
        except urllib.error.HTTPError as e:
            if e.code == 404: return False
            time.sleep(5 * (k + 1))
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError("download failed: " + url)

# ---- 1. municipal boundaries
gpkg = os.path.join(RAW, "national_municipalities.gpkg")
if not os.path.exists(gpkg):
    d = os.path.join(RAW, "ksj_N03"); os.makedirs(d, exist_ok=True)
    parts = []
    for p in range(1, 48):
        path = os.path.join(d, f"N03-20260101_{p:02d}_GML.zip")
        fetch(f"https://nlftp.mlit.go.jp/ksj/gml/data/N03/N03-2026/N03-20260101_{p:02d}_GML.zip", path)
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.lower().endswith(".geojson")][0]
            g = gpd.read_file(io.BytesIO(z.read(name))).to_crs(6668)
        g = g[g.N03_007.notna()]
        g["muni_name"] = g.N03_004.fillna("") + g.N03_005.fillna("")
        names = g.drop_duplicates("N03_007").set_index("N03_007")[["N03_001", "muni_name"]]
        m = g[["N03_007", "geometry"]].dissolve(by="N03_007", as_index=False).join(names, on="N03_007")
        parts.append(m); print("N03", p, len(m), flush=True)
    muni = pd.concat(parts, ignore_index=True).rename(columns={"N03_007": "muni_code", "N03_001": "pref_name"})
    muni = gpd.GeoDataFrame(muni, geometry="geometry", crs=6668)
    muni.to_file(gpkg, driver="GPKG")
muni = gpd.read_file(gpkg)
muni = muni[~muni.muni_code.str.endswith("000")]   # "shozoku mitei-chi": areas not assigned to a municipality
print("municipal units:", len(muni))

# ---- 2. first-level meshes intersecting Japan (1st mesh: 40' latitude x 1 degree longitude)
minx, miny, maxx, maxy = muni.total_bounds
cands = [(p, u) for p in range(int(miny * 1.5), int(maxy * 1.5) + 1) for u in range(int(minx) - 100, int(maxx) - 100 + 1)]
boxes = gpd.GeoDataFrame({"code": [f"{p:02d}{u:02d}" for p, u in cands]},
                         geometry=[box(u + 100, p / 1.5, u + 101, (p + 1) / 1.5) for p, u in cands], crs=6668)
mesh1 = sorted(gpd.sjoin(boxes, muni[["geometry"]], predicate="intersects").code.unique())
print("first-level meshes intersecting Japan:", len(mesh1))

# ---- 3. census tables
URL = "https://www.e-stat.go.jp/gis/statmap-search/data?statsId={}&code={}&downloadType=2"
for sid in ("T001142", "T001145"):
    d = os.path.join(RAW, f"estat_{sid}_national"); os.makedirs(d, exist_ok=True)
    got = 0
    for c in mesh1:
        got += fetch(URL.format(sid, c), os.path.join(d, f"tbl{sid}Q{c}.zip")); time.sleep(0.3)
    print(sid, "meshes with data:", got, flush=True)
d = os.path.join(RAW, "estat_T001082_national"); os.makedirs(d, exist_ok=True)
for p in range(1, 48):
    fetch(URL.format("T001082", f"{p:02d}"), os.path.join(d, f"tblT001082C{p:02d}.zip")); time.sleep(0.3)

# ---- 4. assign inhabited cells to municipalities
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idwidth import read_tbl
t = read_tbl(RAW, "T001142_national")
t = t[pd.to_numeric(t.T001142001.replace("-", "0"), errors="coerce").fillna(0) > 0].drop_duplicates("KEY_CODE")
code = t.KEY_CODE.astype(str)
def centroid(c):
    pp, uu = c.str[0:2].astype(int), c.str[2:4].astype(int)
    q, v, r, w = (c.str[i].astype(int) for i in (4, 5, 6, 7))
    h, qq = c.str[8].astype(int) - 1, c.str[9].astype(int) - 1
    I = pp * 320 + q * 40 + r * 4 + 2 * (h // 2) + qq // 2
    J = (uu + 100) * 320 + v * 40 + w * 4 + 2 * (h % 2) + qq % 2
    return (J + 0.5) / 320, (I + 0.5) / 480
lon, lat = centroid(code)
pts = gpd.GeoDataFrame({"mesh250": code.values}, geometry=points(lon.values, lat.values), crs=6668)
j = gpd.sjoin(pts, muni[["muni_code", "muni_name", "pref_name", "geometry"]], predicate="within", how="left")
j = j[~j.index.duplicated()]
miss = j.muni_code.isna()
if miss.any():
    near = gpd.sjoin_nearest(pts[miss.values].to_crs(6677), muni[["muni_code", "muni_name", "pref_name", "geometry"]].to_crs(6677),
                             how="left", distance_col="dist_m")
    near = near[~near.index.duplicated()]
    for c in ("muni_code", "muni_name", "pref_name"): j.loc[miss, c] = near[c].values
    j.loc[miss, "nearest_m"] = near["dist_m"].round(0).values
out = pd.DataFrame({"mesh250": j.mesh250, "muni_code": j.muni_code, "muni_name": j.muni_name, "pref_name": j.pref_name,
                    "lon": lon.round(6).values, "lat": lat.round(6).values,
                    "assigned": np.where(miss, "nearest", "within"), "nearest_m": j.get("nearest_m")})
out.sort_values("mesh250").to_csv(os.path.join(DER, "national_mesh250_cells.csv.gz"), index=False, compression="gzip")
print("inhabited cells:", len(out), " assigned to nearest municipality:", int(miss.sum()),
      " max distance (m):", float(out.nearest_m.max()) if miss.any() else 0)

# ---- 5. simplified municipal boundaries for the national map (Figure 4)
simp = muni[["muni_code", "geometry"]].copy()
simp["geometry"] = simp.geometry.simplify(0.003, preserve_topology=True)
simp.to_file(os.path.join(DER, "national_municipalities_simplified.gpkg"), driver="GPKG")
