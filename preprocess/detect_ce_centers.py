"""
Step 1: detection of the convective-element (CE) centers.

For each CE and radar time, the center is the local maximum of the column-maximum
dual-Doppler reflectivity that lies closest to a visually tracked first-guess position,
within a 10 km x 10 km box centered on the first guess.

  python preprocess/detect_ce_centers.py --dual DUAL.nc --first-guess FIRST_GUESS.xlsx

First guess: one sheet per CE (Cell1-Cell15, OCell1-OCell4) with the columns
  datetime (UTC), ox, oy (integers; km from the lower-left corner of the grid)
Output: <center-dir>/{Cell,OCell}_<n>_localmax.xlsx (datetime, ox, oy)
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.dataio import (DEFAULT_CENTER_DIR, EXCLUDED_TIMES, LANDFALLING, NON_LANDFALLING, center_file,
                          open_dual)

BOX = 10            # km, side of the search box
FILTER_SIZE = 3     # grid points, window of the maximum filter

# The automatic detection missed the target CE at this time; the position was set by visual inspection.
MANUAL = {('Cell', 6, '2021-09-12 09:22'): (26, 39)}


def detect_peaks(data, filter_size=FILTER_SIZE):
    """(row, column) indices of the local maxima (>= 0 dBZ) of a 2-D field."""
    local_max = maximum_filter(data, footprint=np.ones((filter_size, filter_size)), mode='constant')
    return np.where((data == local_max) & (data >= 0))


def find_center(zmax, ox, oy):
    """Local maximum of zmax (dims y, x) closest to the first guess (ox, oy)."""
    half = BOX / 2
    box = zmax.sel(x=slice(ox - half, ox + half), y=slice(oy - half, oy + half))
    rows, cols = detect_peaks(box.values)
    if len(rows) == 0:
        raise SystemExit(f'{pd.Timestamp(zmax.time.values)}: no local maximum around ({ox}, {oy})')
    xs, ys = box.x.values[cols], box.y.values[rows]
    k = np.argmin(np.hypot(xs - ox, ys - oy))
    return int(xs[k]), int(ys[k])


def main(args):
    os.makedirs(args.center_dir, exist_ok=True)
    zmax = open_dual(args.dual)['ref'].max('z').load() # use column-maximum reflectivity for the detection of the CE centers
    for cell_type, n in [('Cell', n) for n in LANDFALLING] + [('OCell', n) for n in NON_LANDFALLING]:
        df = pd.read_excel(args.first_guess, sheet_name=f'{cell_type}{n}')
        df = df[~df['datetime'].isin(EXCLUDED_TIMES)]
        rows = []
        for time, ox, oy in zip(df['datetime'], df['ox'], df['oy']):
            key = (cell_type, n, time.strftime('%Y-%m-%d %H:%M'))
            x, y = MANUAL[key] if key in MANUAL else find_center(zmax.sel(time=time), ox, oy)
            rows.append((time, x, y))
        out = center_file(args.center_dir, cell_type, n)
        pd.DataFrame(rows, columns=['datetime', 'ox', 'oy']).to_excel(out, index=False)
        print('Output:', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Detection of the CE centers')
    p.add_argument('--dual', required=True, metavar='FILE', help='dual-Doppler synthesis (.nc)')
    p.add_argument('--first-guess', required=True, metavar='FILE', help='first-guess positions (.xlsx)')
    p.add_argument('--center-dir', default=DEFAULT_CENTER_DIR, metavar='DIR',
                   help='output directory of the CE tracks (default: %(default)s)')
    main(p.parse_args())
