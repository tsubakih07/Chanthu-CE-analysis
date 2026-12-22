"""
Fig. 2 (a, d): CE trajectory with the column-maximum Z_H within 5 km of the CE center
(polarimetric CAPPI).

  python plot/fig2_trajectory.py --cappi CAPPI.nc --dem DEM.tif --cell-type OCell --cellno 1
  python plot/fig2_trajectory.py --cappi CAPPI.nc --dem DEM.tif --cell-type Cell  --cellno 5

The base map is the DEM (GeoTIFF, TWD97 / TM2 zone 121) given with --dem.  Without --dem,
the 1-km terrain in the CAPPI file is drawn.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.dataio import DEFAULT_CENTER_DIR, LANDFALLING, NON_LANDFALLING, open_cappi, read_track
from tools.get_topo import get_topo_dem
from tools.phase import LEE_LINE, PHASES, RIDGE_LINE, classify_phase, line_func
from tools.plot_settings import DZ_LEVELS, PHASE_COLORS, dz_track_cmap, outline

RADIUS = 5      # km


def draw_terrain(ax, ds, dem_file):
    """Terrain height and coastline (sea: -999.9)."""
    if dem_file:
        x = np.arange(0, 80 + 1e-6, 0.5)
        topo = get_topo_dem(dem_file, float(ds.cx[0]) + x * 1e3, float(ds.cy[0]) + x * 1e3)
    else:
        x, topo = ds.x.values, ds['topo'].where(ds['topo'] > 0, -999.9)
    ax.contourf(x, x, topo, levels=np.arange(0, 1400, 200), cmap='Greys')
    ax.contour(x, x, topo, levels=[0], colors='k', linewidths=.5)


def main(args):
    ds = open_cappi(args.cappi)
    track = read_track(args.center_dir, args.cell_type, args.cellno)

    plt.rcParams['font.size'] = 12
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_facecolor('gray')
    draw_terrain(ax, ds, args.dem)

    ### selected CE: track, Z_H and time
    ax.plot(track['ox'], track['oy'], c='k', marker='o', lw=1, ls='--', zorder=4)
    cmap = dz_track_cmap()
    norm = BoundaryNorm(DZ_LEVELS, ncolors=cmap.N)
    clv = DZ_LEVELS[DZ_LEVELS >= 30]
    for time, x, y in zip(track['datetime'], track['ox'], track['oy']):
        dist = np.hypot(ds.x - x, ds.y - y)
        zmax = ds['DZ'].sel(time=time).max(dim='z').where(dist <= RADIUS).transpose('y', 'x')
        con = ax.contourf(zmax.x, zmax.y, zmax, levels=clv, cmap=cmap, norm=norm, alpha=0.7, zorder=3)
        ax.annotate(time.strftime('%H:%M'), xy=(x, y), xytext=(x - 10, y - 10), xycoords='data',
                    va='center', ha='left', clip_on=True,
                    arrowprops=dict(arrowstyle='-', color='#444444', lw=1, zorder=5),
                    fontsize=15, c='k', path_effects=outline())

    ### all CEs of the same type
    if args.cell_type == 'Cell':
        for c in LANDFALLING:
            df = read_track(args.center_dir, 'Cell', c)
            df['phase'] = classify_phase(df, ds)
            ax.plot(df['ox'], df['oy'], c='k', marker='.', lw=0.5, ls='--', zorder=2)
            style = dict(s=70, zorder=100) if c == args.cellno else dict(s=30, zorder=2, alpha=0.8, lw=0.5)
            for x, y, phase in zip(df['ox'], df['oy'], df['phase']):
                if phase in PHASES:
                    ax.scatter(x, y, fc=PHASE_COLORS[phase], ec='k', marker='o', **style)
        for phase in PHASES:
            ax.scatter([], [], fc=PHASE_COLORS[phase], ec='k', s=70, label=phase)
        ax.legend(loc='lower left')
        xs = ds.x.values
        for line in (RIDGE_LINE, LEE_LINE):
            ax.plot(xs, line_func(xs, *line), color='#444444', lw=1, ls=':')
        ax.set_title('Landfalling CE trajectory', fontsize=14)
    else:
        for c in NON_LANDFALLING:
            df = read_track(args.center_dir, 'OCell', c)
            ax.plot(df['ox'], df['oy'], c='k', marker='.', lw=0.5, ls='--', zorder=2)
        ax.set_title('Non-landfalling CE trajectory', fontsize=14)

    ### color bar
    p = ax.get_position()
    cax = fig.add_axes((p.x0 + 0.48, p.y1 - 0.03, p.width * 0.35, p.height * 0.02))
    cb = fig.colorbar(con, cax=cax, orientation='horizontal')
    cb.set_label('Column Max Z (dBZ)', fontdict={'color': 'k', 'fontsize': 10, 'path_effects': outline()})
    cb.set_ticks(clv[::4])
    cb.set_ticklabels([str(int(v)) for v in clv[::4]],
                      fontdict={'color': 'k', 'fontsize': 8, 'path_effects': outline()})

    ax.set(xlim=(0, 80), ylim=(0, 80), xlabel='x (km)', ylabel='y (km)')
    ax.set_xticks(np.arange(0, 81, 10))
    ax.set_yticks(np.arange(0, 81, 10))

    outdir = os.path.join(args.outdir, 'fig2')
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f'trajectory_{args.cell_type}{args.cellno}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print('Output:', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Fig. 2 (a, d): CE trajectory')
    p.add_argument('--cappi', required=True, metavar='FILE', help='polarimetric CAPPI (.nc)')
    p.add_argument('--dem', metavar='FILE', help='DEM for the base map (.tif)')
    p.add_argument('--cell-type', default='Cell', choices=['Cell', 'OCell'],
                   help='Cell: landfalling CE (default), OCell: non-landfalling CE')
    p.add_argument('--cellno', type=int, default=5, help='CE number (default: 5)')
    p.add_argument('--center-dir', default=DEFAULT_CENTER_DIR, metavar='DIR', help='CE tracks (default: %(default)s)')
    p.add_argument('--outdir', default='output', metavar='DIR', help='output directory (default: %(default)s)')
    main(p.parse_args())
