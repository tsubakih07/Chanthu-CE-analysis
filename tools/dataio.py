"""
Reading the gridded radar data (NetCDF) and the convective-element (CE) tracks.

Both radar products are on 81 x 81 grids with 1-km spacing. The horizontal axes of
both are expressed here as x, y = 0..80 km from the lower-left corner of the grid.
CE positions (ox, oy) are given on the same axes and are used as they are for both
products (no offset between the dual-Doppler and CAPPI grids is applied).
"""
import os
import numpy as np
import pandas as pd
import xarray as xr

LANDFALLING = range(1, 16)        # 'Cell'  1-15: landfalling CEs
NON_LANDFALLING = range(1, 5)     # 'OCell' 1-4 : non-landfalling CEs

# Radar times excluded from the analysis (UTC).
# 08:53: the polarimetric CAPPI is missing, and few dual-Doppler winds are valid.
EXCLUDED_TIMES = pd.to_datetime(['2021-09-12 08:53'])

DEFAULT_CENTER_DIR = os.path.join('output', 'center')


def _open(path, variables, kind):
    ds = xr.open_dataset(path)
    missing = [v for v in variables if v not in ds]
    if missing:
        raise SystemExit(f'{path}: variable(s) {missing} not found. '
                         f'A {kind} file with {variables} is required.')
    ds = ds[variables]
    return ds.assign_coords(x=np.arange(ds.sizes['x'], dtype=float),
                            y=np.arange(ds.sizes['y'], dtype=float))


def open_dual(path):
    """Dual-Doppler synthesis: w (m/s), ref (dBZ), topo (m)."""
    return _open(path, ['w', 'ref', 'topo'], 'dual-Doppler (DUAL)')


def open_cappi(path):
    """Polarimetric CAPPI: DZ (Z_H, dBZ), ZD (Z_DR, dB), KDP (deg/km), topo (m)."""
    ds = _open(path, ['DZ', 'ZD', 'KDP', 'topo'], 'polarimetric CAPPI')
    ds['topo'] = ds['topo'].fillna(0)
    ds['KDP'] = ds['KDP'].where(ds['KDP'] >= 0, 0)      # negative K_DP to zero
    return ds


def center_file(center_dir, cell_type, cellno):
    """cell_type: 'Cell' (landfalling CE) or 'OCell' (non-landfalling CE)."""
    return os.path.join(center_dir, f'{cell_type}_{cellno}_localmax.xlsx')


def read_track(center_dir, cell_type, cellno):
    """
    CE track without the excluded times.
    Columns: datetime (UTC); ox, oy (km from the lower-left corner of the grid);
    cdist (km from the landfall point, negative = offshore; landfalling CEs only).
    """
    path = center_file(center_dir, cell_type, cellno)
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found. Run the scripts in preprocess/ first, or set --center-dir.')
    df = pd.read_excel(path)
    if cell_type == 'Cell' and 'cdist' not in df:
        raise SystemExit(f"{path}: no column 'cdist'. Run preprocess/coastal_distance.py first.")
    return df[~df['datetime'].isin(EXCLUDED_TIMES)].reset_index(drop=True)
