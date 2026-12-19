# From risk maps to intervention-value maps for public health nursing: code and data

Code and derived data for the article *From risk maps to intervention-value maps for public health nursing: a simulation and census-grid study of small-area targeting in Nara Prefecture, Japan* (Horiike R, Itatani T, Nakai H; F1000Research).

Archived version: https://doi.org/10.5281/zenodo.25402023

## Contents

| Path | What it does |
| --- | --- |
| `code/00_mesh_base.py` | Downloads the 2026 administrative boundaries of Nara Prefecture (N03) and lists the 55,515 quarter-mesh (250 m) cells whose centroid lies in the prefecture |
| `code/01_download_estat.py` | Downloads the 2020 Population Census tables T001142, T001145 (250 m grid) and T001082 (small areas) from e-Stat |
| `code/02_identification_width.py` | Study 2: point estimates and assumption-free bounds for three target groups in 11,344 inhabited cells |
| `code/03_synthetic_disaggregation.py` | Study 1: recovering 250 m relative risk from municipal totals in synthetic prefectures (needs PyTorch) |
| `code/04_allocation_simulation.py` | Study 3: allocation of nurse contact time in synthetic prefectures |
| `code/05_figures.py` | Figures 1–3 of the article |
| `data/derived/` | Outputs of the scripts (see below) |
| `figures/` | Figures 1–3 (PNG, PDF) |

## How to reproduce

```bash
pip install -r requirements.txt
python3 code/00_mesh_base.py
python3 code/01_download_estat.py
python3 code/02_identification_width.py
python3 code/03_synthetic_disaggregation.py
python3 code/04_allocation_simulation.py
python3 code/05_figures.py
```

Run the scripts from this folder. Scripts 00 and 01 need internet access; downloaded files are cached in `data/raw/` (not included). Script 03 takes tens of minutes on a laptop CPU. Scripts 02 and 04 reproduce the archived outputs exactly. Script 03 uses PyTorch; results can differ slightly between PyTorch versions and platforms.

## Derived data (`data/derived/`)

| File | Content |
| --- | --- |
| `nara_mesh250_cells.csv` | 250 m cell code (`mesh250`), municipality code and name, centroid longitude and latitude (JGD2011) |
| `identification_bounds.csv` | For each inhabited cell: population (`pop`) and, for `child` (preschool children with < 1 year at the residence), `adult` (aged 40–74) and `old` (aged ≥ 75 living alone), the point estimate (`_est`), lower (`_L`) and upper (`_U`) bounds, width (`_W`) and whether the cell belongs to a suppression group (`_secret`) |
| `identification_summary.txt` | Prefecture-level summary of Study 2 |
| `synthetic_disaggregation_rows.csv` | Study 1: one row per replicate, unobserved share (`unobs`), training setting and method; within-municipality Spearman correlation (`rho_within`), overall correlation (`rho_all`) and top-10% recovery (`top10_recall`) |
| `synthetic_disaggregation_summary.csv` | Study 1: means and SDs over replicates |
| `allocation_results.csv` | Study 3: one row per replicate (`seed`), unobserved share, misperception share (`voice`), policy and budget (`fte`, nurse-years); events prevented (`gain`), contacts, contacts with unsupported residents, and events prevented in the most deprived (`gain_dep`) and most remote (`gain_far`) 20% of cells |
| `allocation_summary_ratio_20fte.csv` | Study 3: ratio of events prevented to uniform allocation at 20 nurse-years (mean, min, max over replicates) |

All parameters of the synthetic prefectures (Studies 1 and 3) were set by the authors and are not estimates for Nara Prefecture.

## Sources and licences

- Code: MIT License (`LICENSE`).
- Derived data and figures: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Derived from: Statistics Bureau of Japan, 2020 Population Census, 250 m grid statistics and small-area statistics, e-Stat (https://www.e-stat.go.jp/), used under the e-Stat terms of use (Government of Japan Standard Terms of Use 2.0, compatible with CC BY 4.0); Ministry of Land, Infrastructure, Transport and Tourism, National Land Numerical Information, administrative boundaries N03 (2026), CC BY 4.0 (https://nlftp.mlit.go.jp/ksj/). The derived data were created by the authors and are not endorsed by these agencies.
