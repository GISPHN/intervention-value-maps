"""Build the table of 250 m (quarter-mesh, JIS X 0410) cells whose centroid lies in Nara Prefecture.

Input : National Land Numerical Information, administrative boundaries N03 (2026-01-01, Nara), CC BY 4.0,
        downloaded from https://nlftp.mlit.go.jp/ksj/ (cached in data/raw/ksj_N03/).
Output: data/derived/nara_mesh250_cells.csv  (mesh250, muni_code, muni_name, lon, lat; JGD2011)
"""
import io, os, zipfile, urllib.request
import numpy as np, pandas as pd, geopandas as gpd
from shapely import points

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "ksj_N03"); os.makedirs(RAW, exist_ok=True)
URL = "https://nlftp.mlit.go.jp/ksj/gml/data/N03/N03-2026/N03-20260101_29_GML.zip"
zpath = os.path.join(RAW, "N03-20260101_29_GML.zip")
if not os.path.exists(zpath):
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(zpath, "wb") as f:
        f.write(r.read())
with zipfile.ZipFile(zpath) as z:
    name = [n for n in z.namelist() if n.lower().endswith(".geojson")][0]
    n03 = gpd.read_file(io.BytesIO(z.read(name))).to_crs(6668)

muni = n03.dissolve(by="N03_007", as_index=False)[["N03_007", "geometry"]]
muni = muni.join(n03.drop_duplicates("N03_007").set_index("N03_007")[["N03_004"]], on="N03_007")

# quarter-mesh grid: 1/480 degree latitude x 1/320 degree longitude
minx, miny, maxx, maxy = muni.total_bounds
I = np.arange(int(np.floor(miny * 480)), int(np.ceil(maxy * 480)))
J = np.arange(int(np.floor(minx * 320)), int(np.ceil(maxx * 320)))
II, JJ = np.meshgrid(I, J, indexing="ij"); II = II.ravel(); JJ = JJ.ravel()

def mesh_code(I, J):
    p = I // 320; r1 = I % 320; q = r1 // 40; r2 = r1 % 40; r = r2 // 4; sl = r2 % 4
    u = J // 320 - 100; s1 = J % 320; v = s1 // 40; s2 = s1 % 40; w = s2 // 4; sn = s2 % 4
    half = 1 + (sn // 2) + 2 * (sl // 2); quar = 1 + (sn % 2) + 2 * (sl % 2)
    return [f"{a:02d}{b:02d}{c}{d}{e}{f}{g}{h}" for a, b, c, d, e, f, g, h in zip(p, u, q, v, r, w, half, quar)]

pts = gpd.GeoDataFrame({"I": II, "J": JJ}, geometry=points((JJ + 0.5) / 320, (II + 0.5) / 480), crs=6668)
cells = gpd.sjoin(pts, muni, predicate="within", how="inner")
cells["mesh250"] = mesh_code(cells.I.values, cells.J.values)
out = pd.DataFrame({"mesh250": cells.mesh250, "muni_code": cells.N03_007, "muni_name": cells.N03_004,
                    "lon": cells.geometry.x.round(6), "lat": cells.geometry.y.round(6)}).sort_values("mesh250")
os.makedirs(os.path.join(ROOT, "data", "derived"), exist_ok=True)
out.to_csv(os.path.join(ROOT, "data", "derived", "nara_mesh250_cells.csv"), index=False)
print("cells with centroid in Nara Prefecture:", len(out), " municipalities:", out.muni_code.nunique())
