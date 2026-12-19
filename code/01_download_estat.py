"""Download the 2020 Population Census tables used in Study 2 from e-Stat (statistical GIS data download).

T001142: 250 m grid, population and households (by first-level mesh)
T001145: 250 m grid, employment, schooling and duration of residence (by first-level mesh)
T001082: small areas, population by 5-year age group (Nara Prefecture, code 29)
Source: Statistics Bureau of Japan, e-Stat, https://www.e-stat.go.jp/gis/statmap-search?type=1
Terms : e-Stat terms of use (Government of Japan Standard Terms of Use 2.0; compatible with CC BY 4.0).
Files are saved unchanged to data/raw/estat_<ID>/.
"""
import os, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://www.e-stat.go.jp/gis/statmap-search/data?statsId={}&code={}&downloadType=2"
cells = pd.read_csv(os.path.join(ROOT, "data", "derived", "nara_mesh250_cells.csv"), dtype={"mesh250": str})
mesh1 = sorted(cells.mesh250.str[:4].unique())
jobs = [("T001142", f"Q{c}", c) for c in mesh1] + [("T001145", f"Q{c}", c) for c in mesh1] + [("T001082", "C29", "29")]
for sid, tag, code in jobs:
    d = os.path.join(ROOT, "data", "raw", f"estat_{sid}"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"tbl{sid}{tag}.zip")
    if os.path.exists(path):
        continue
    with urllib.request.urlopen(URL.format(sid, code), timeout=180) as r, open(path, "wb") as f:
        f.write(r.read())
    print("downloaded", os.path.basename(path))
print("first-level meshes:", mesh1)
