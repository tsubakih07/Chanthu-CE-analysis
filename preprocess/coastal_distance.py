"""
Step 2: distance of the landfalling CEs from their landfall point ('cdist').

  1. Coastline: 0-m contour of the terrain data (400-m grid) within
     x = 30-50 km, y = 22-40 km (northern coast of the analysis area).
  2. Landfall point: intersection of the coastline with the track segment along which the
     signed distance to the nearest coastline vertex changes from < 0 to > 0.
  3. cdist: distance (km) from the landfall point; positive to the southeast (after landfall),
     negative to the northwest.  When the direction is ambiguous, the sign is positive over
     land and otherwise taken from the previous point.

  python preprocess/coastal_distance.py --dual DUAL.nc --topo400 topo400.dat

The column 'cdist' is added to <center-dir>/Cell_<n>_localmax.xlsx (output of step 1).
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import LineString

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.dataio import DEFAULT_CENTER_DIR, LANDFALLING, center_file, open_dual
from tools.get_topo import get_topo_from_dat

COAST_X, COAST_Y = (30, 50), (22, 40)      # km from the lower-left corner


def check_terrain(topo, dual):
    """Stop if the 400-m terrain does not match the terrain in the dual-Doppler file."""
    t = topo.sel(x=dual.x, y=dual.y, method='nearest').values
    td = dual['topo'].fillna(0).values
    r = np.corrcoef(t.ravel(), td.ravel())[0, 1]
    agree = np.mean((t > 0) == (td > 0))
    print(f'400-m terrain vs dual-Doppler terrain: r = {r:.3f}, sea/land agreement = {agree:.3f}')
    if r < 0.9 or agree < 0.95:
        raise SystemExit('The 400-m terrain does not match the terrain in the dual-Doppler file.')


def coastline_vertices(topo):
    fig, ax = plt.subplots()
    segs = ax.contour(topo.x, topo.y, topo, levels=[0]).allsegs[0]
    plt.close(fig)
    return np.vstack([s for s in segs if len(s)])


def signed(dx, dy, on_land, prev_sign):
    """Signed distance of a point displaced by (dx, dy) from a coastal point."""
    d = np.hypot(dx, dy)
    if dx > 0 and dy < 0:
        return d
    if dx < 0 and dy > 0:
        return -d
    return d if on_land else prev_sign * d


def coastal_distance(xs, ys, topo, coast):
    """cdist (km) at each position of a track."""
    land = [float(topo.sel(x=x, y=y, method='nearest')) > 0 for x, y in zip(xs, ys)]
    ### signed distance to the nearest coastline vertex
    near = []
    for x, y, on_land in zip(xs, ys, land):
        vx, vy = coast[np.argmin(np.hypot(coast[:, 0] - x, coast[:, 1] - y))]
        near.append(signed(x - vx, y - vy, on_land, np.sign(near[-1]) if near else 1.0))
    near = np.array(near)
    ### landfall point
    j = np.where((near[:-1] < 0) & (near[1:] > 0))[0][0]
    pt = LineString([(xs[j], ys[j]), (xs[j + 1], ys[j + 1])]).intersection(LineString(coast))
    if pt.geom_type == 'MultiPoint':
        pt = list(pt.geoms)[-1]
    if pt.geom_type != 'Point':
        raise SystemExit(f'the track does not cross the coastline between positions {j} and {j + 1}')
    print(f'landfall point: x = {pt.x:.2f} km, y = {pt.y:.2f} km')
    return [signed(x - pt.x, y - pt.y, land[i], np.sign(near[i - 1]) if i else 1.0)
            for i, (x, y) in enumerate(zip(xs, ys))]


def main(args):
    dual = open_dual(args.dual)
    topo = get_topo_from_dat(args.topo400)
    check_terrain(topo, dual)
    coast = coastline_vertices(topo.sel(x=slice(*COAST_X), y=slice(*COAST_Y)))
    for n in LANDFALLING:
        path = center_file(args.center_dir, 'Cell', n)
        df = pd.read_excel(path)[['datetime', 'ox', 'oy']]
        print(f'Cell {n:2d}', end=': ')
        df['cdist'] = coastal_distance(df['ox'].values, df['oy'].values, topo, coast)
        df.to_excel(path, index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Distance of the landfalling CEs from the landfall point')
    p.add_argument('--dual', required=True, metavar='FILE', help='dual-Doppler synthesis (.nc)')
    p.add_argument('--topo400', required=True, metavar='FILE', help='400-m terrain of the dual-Doppler synthesis')
    p.add_argument('--center-dir', default=DEFAULT_CENTER_DIR, metavar='DIR',
                   help='CE tracks from detect_ce_centers.py (default: %(default)s)')
    main(p.parse_args())
