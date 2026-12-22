# Analysis code for convective elements in Typhoon Chanthu (2021) over northern Taiwan

Code for Figs. 2–4 of the paper:

> Tsubaki Hosokawa and Cheng-Ku Yu (2026). Orographic Enhancement of Landfalling Convective Elements embedded in Typhoon Chanthu (2021). *Geophysical Research Letters*, in revision.

Code author: Tsubaki Hosokawa

Figs. 1 and 5 are not covered by this repository.
The codes are provided primarily for methodological transparency rather than as turnkey software.


## Contents

```
preprocess/
  detect_ce_centers.py              detection of the convective-element (CE) centers
  coastal_distance.py               distance of the CEs from their landfall point
tools/
  calc_dsd_param.py                 raindrop size distribution (DSD) parameters from Z_H and Z_DR
  phase.py                          classification into Ocean, Coast, Windward and Leeside
  composite.py                      selection of the CEs and averaging (Figs. 3 and 4)
  cross_section.py                  interpolation to vertical cross sections (Figs. 2 and 3)
  dataio.py                         reading the radar data and the CE tracks
  get_topo.py                       reading the terrain data
  plot_settings.py, nclcmaps.py     colors
plot/
  fig2_trajectory.py                Fig. 2 (a, d)
  fig2_cross_sections.py            Fig. 2 (b, c, e, f)
  fig3_composite_cross_sections.py  Fig. 3
  fig4_dsd_profiles.py              Fig. 4
```

## Environment

```
conda env create -f environment.yaml
conda activate my_env
```

## Input data

No observational data are included. See the Open Research section of the paper for how to obtain
them. The files are given as command-line options.

| Option | Content | Used by |
|---|---|---|
| `--dual` | dual-Doppler synthesis (NetCDF): `w` (m/s), `ref` (dBZ), `topo` (m) | `preprocess/`, Fig. 2 (b, c, e, f) |
| `--cappi` | polarimetric CAPPI (NetCDF): `DZ` (Z_H, dBZ), `ZD` (Z_DR, dB), `KDP` (deg/km), `topo` (m) | phase classification, Fig. 2 (a, d), Figs. 3 and 4 |
| `--first-guess` | visually tracked CE positions (xlsx), one sheet per CE (`Cell1`–`Cell15`, `OCell1`–`OCell4`) with the columns `datetime`, `ox`, `oy` | `detect_ce_centers.py` |
| `--topo400` | 400-m terrain used for the dual-Doppler synthesis (text) | `coastal_distance.py` |
| `--dem` (optional) | DEM of Taiwan (GeoTIFF, TWD97 / TM2 zone 121) for the base map | `fig2_trajectory.py` |

Both radar files have the dimensions `time`, `z` (km), `y`, `x` on an 81 x 81 grid with 1-km spacing,
and the projected coordinates `cx`, `cy` (m).

## Usage

Run the scripts from the top directory of the repository. Results are written to `output/`
(`--outdir` and `--center-dir` change the locations). `-h` lists the options of each script.

```
DUAL=/path/to/dual.nc
CAPPI=/path/to/cappi.nc
DEM=/path/to/dem.tif

# 1. CE tracks (output/center/)
python preprocess/detect_ce_centers.py --dual $DUAL --first-guess /path/to/first_guess.xlsx
python preprocess/coastal_distance.py  --dual $DUAL --topo400 /path/to/topo400.dat

# 2. Figures
python plot/fig2_trajectory.py     --cappi $CAPPI --dem $DEM --cell-type OCell --cellno 1
python plot/fig2_cross_sections.py --dual $DUAL --cell-type OCell --cellno 1 --varname ref
python plot/fig2_cross_sections.py --dual $DUAL --cell-type OCell --cellno 1 --varname w
python plot/fig2_trajectory.py     --cappi $CAPPI --dem $DEM --cell-type Cell --cellno 5
python plot/fig2_cross_sections.py --dual $DUAL --cappi $CAPPI --cell-type Cell --cellno 5 --varname ref
python plot/fig2_cross_sections.py --dual $DUAL --cappi $CAPPI --cell-type Cell --cellno 5 --varname w
python plot/fig3_composite_cross_sections.py --cappi $CAPPI
python plot/fig4_dsd_profiles.py             --cappi $CAPPI
```

Without `--dem`, `fig2_trajectory.py` draws the 1-km terrain in the CAPPI file as the base map.

## CE tracks

`Cell_<n>_localmax.xlsx` are landfalling CEs, and `OCell_<n>_localmax.xlsx` are non-landfalling CEs.

- `datetime`: time of the radar volume (UTC)
- `ox`, `oy`: CE center, in km from the lower-left corner of the grid
- `cdist`: distance from the landfall point in km, negative = offshore (landfalling CEs only)

## Notes on the processing

- CE centers are detected on the dual-Doppler grid. The same positions (`ox`, `oy`) are used on the CAPPI grid.
- The radar volume at 08:53 UTC is excluded because the polarimetric CAPPI is missing.
- The center of Cell 6 at 09:22 UTC was set by visual inspection, because the automatic detection
  missed the target CE.
- The phase of a landfalling CE is always determined from the CAPPI data (terrain height and Z_H) and `cdist`. See `tools/phase.py`.
- Figs. 3 and 4 use the CEs that have at least one position in every phase (12 of 15).
- In Fig. 4, a height is shown only where all of these CEs have data. The 95% confidence intervals
  are obtained by resampling the CEs (bootstrap, percentile method, fixed random seed).
- DSD parameters follow Brandes et al. (2004) for Z_DR < 0.3 dB and Zhang (2017, *Weather Radar
  Polarimetry*, Ch. 6) for Z_DR >= 0.3 dB.
- The scripts produce individual panels, not assembled figures. The generated panels were then combined and annotated using PowerPoint.

## License

MIT License (see `LICENSE`).

The two color tables in `tools/nclcmaps.py` are from the NCAR Command Language (Copyright 2019 University Corporation for Atmospheric Research), which is released under the [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0).
