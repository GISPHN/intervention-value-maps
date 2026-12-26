# From risk maps to intervention-value maps for public health nursing: code and data

Code and derived data for the article *From risk maps to intervention-value maps for public health nursing: a simulation and census-grid study of small-area targeting in Japan* (Horiike R; F1000Research).

Archived version: https://doi.org/10.5281/zenodo.25402023

## Contents

| Path | What it does |
| --- | --- |
| `code/00_mesh_base.py` | Downloads the 2026 administrative boundaries of Nara Prefecture (N03) and lists the 55,515 quarter-mesh (250 m) cells whose centroid lies in the prefecture |
| `code/01_download_estat.py` | Downloads the 2020 Population Census tables T001142, T001145 (250 m grid) and T001082 (small areas) from e-Stat |
| `code/02_identification_width.py` | Study 2: point estimates and assumption-free bounds for three target groups in 11,344 inhabited cells |
| `code/03_synthetic_disaggregation.py` | Study 1: recovering 250 m relative risk from municipal totals in synthetic prefectures (needs PyTorch) |
| `code/04_allocation_simulation.py` | Study 3: allocation of nurse contact time in synthetic prefectures |
| `code/05_figures.py` | Figures 1–4 of the article |
| `code/06_national_data.py` | National extension: downloads boundaries for the 47 prefectures and the census tables for all of Japan, and assigns 1,163,775 inhabited cells to municipalities |
| `code/07_national_identification.py` | National extension of Study 2: bounds for every inhabited cell and summaries for 1,891 municipal units |
| `code/idwidth.py` | Shared functions for Study 2 (definitions of the three target groups and of the bounds) |
| `data/derived/` | Outputs of the scripts (see below) |
| `figures/` | Figures 1–4 (PNG, PDF) |

## How to reproduce

```bash
pip install -r requirements.txt
python3 code/00_mesh_base.py
python3 code/01_download_estat.py
python3 code/02_identification_width.py
python3 code/03_synthetic_disaggregation.py
python3 code/04_allocation_simulation.py
python3 code/06_national_data.py
python3 code/07_national_identification.py
python3 code/05_figures.py
```

Run the scripts from this folder. Scripts 00, 01 and 06 need internet access; downloaded files are cached in `data/raw/` (not included; about 1 GB for the national data). Script 03 takes tens of minutes on a laptop CPU. Scripts 02 and 04 reproduce the archived outputs exactly. Script 03 uses PyTorch; results can differ slightly between PyTorch versions and platforms.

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
| `national_mesh250_cells.csv.gz` | All inhabited 250 m cells of Japan with municipality code, name, prefecture, centroid and how they were assigned (`within` the municipal polygon or `nearest`, with distance in metres) |
| `national_identification_cells.csv.gz` | National extension of Study 2: population, point estimates, bounds, widths and suppression flags for every inhabited cell (same columns as `identification_bounds.csv`) |
| `national_identification_municipal.csv` | One row per municipal unit (wards of designated cities separate): type (`ward`, `city`, `town_village`), population, inhabited cells, residents per inhabited cell, share of cells and of population in suppression groups, and summed estimates, widths and width/estimate ratios for the three target groups |
| `national_identification_summary.txt` | National summary |
| `national_municipalities_simplified.gpkg` | Simplified 2026 municipal boundaries used for the map in Figure 4 |

All parameters of the synthetic prefectures (Studies 1 and 3) were set by the author and are not estimates for Nara Prefecture.

## Sources and licences

- Code: MIT License (`LICENSE`).
- Derived data and figures: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Derived from: Statistics Bureau of Japan, 2020 Population Census, 250 m grid statistics and small-area statistics, e-Stat (https://www.e-stat.go.jp/), used under the e-Stat terms of use (Government of Japan Standard Terms of Use 2.0, compatible with CC BY 4.0); Ministry of Land, Infrastructure, Transport and Tourism, National Land Numerical Information, administrative boundaries N03 (2026, all 47 prefectures), CC BY 4.0 (https://nlftp.mlit.go.jp/ksj/). The derived data were created by the author and are not endorsed by these agencies.
