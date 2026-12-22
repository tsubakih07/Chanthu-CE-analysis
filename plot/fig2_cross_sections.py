"""
Fig. 2 (b, c, e, f): vertical cross sections through the CE center at each radar time,
from the dual-Doppler synthesis.  Sections are 15 km long and oriented northwest-southeast.

  python plot/fig2_cross_sections.py --dual DUAL.nc --cell-type OCell --cellno 1 --varname ref
  python plot/fig2_cross_sections.py --dual DUAL.nc --cappi CAPPI.nc --cell-type Cell --cellno 5 --varname w

The phase of a landfalling CE (label above each section) is determined from the polarimetric
CAPPI (tools/phase.py); --cappi is therefore required for --cell-type Cell.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.cross_section import HALF, LENGTH, get_slice
from tools.dataio import DEFAULT_CENTER_DIR, open_cappi, open_dual, read_track
from tools.phase import classify_phase
from tools.plot_settings import DZ_LEVELS, MELTING_LEVEL, PHASE_COLORS, W_LEVELS, dz_cmap, w_cmap

ORIENTATION = 135       # deg, clockwise from north


def main(args):
    dual = open_dual(args.dual)
    track = read_track(args.center_dir, args.cell_type, args.cellno)
    if args.cell_type == 'Cell':
        track['phase'] = classify_phase(track, open_cappi(args.cappi))
    var = args.varname
    if var == 'w':
        cmap, clv, extend, unit = w_cmap(), W_LEVELS, 'both', ' (m/s)'     # |w| > 4 m/s in the end colors
    else:
        cmap, clv, extend, unit = dz_cmap(), DZ_LEVELS, 'neither', ' (dBZ)'

    n = len(track)
    plt.rcParams['font.size'] = 15
    fig = plt.figure(figsize=(n, 7))
    for i, row in track.iterrows():
        cs = get_slice(dual.sel(time=row['datetime']), row['ox'], row['oy'], ORIENTATION)
        ax = fig.add_subplot(2, n, n + i + 1, facecolor='lightgray')
        cf = ax.contourf(cs.index, cs.z, cs[var], cmap=cmap, levels=clv, extend=extend)

        ### maximum reflectivity near the CE center
        core = cs['ref'].sel(index=slice(HALF - 2, HALF + 2))
        maxz_y = core.max(dim='index').idxmax(dim='z')
        maxz_x = core.max(dim='z').idxmax()
        ax.scatter(maxz_x, maxz_y, marker='o', fc='navy', ec='w', s=70, linewidths=1, zorder=10)
        if core.max().round(0) > 30:
            ax.contour(cs.index, cs.z, cs['ref'], levels=[30], colors='k', linestyles='-')
        else:
            ax.contour(cs.index, cs.z, cs['ref'], levels=[25], colors='k', linestyles=':', linewidths=[0.5])

        ### terrain
        ax.fill_between(cs.index, 0, cs['topo'].fillna(0) * 1e-3, color='k', zorder=5, lw=0.5)

        ### phase
        if args.cell_type == 'Cell':
            ax.text(HALF, 7.5, row['phase'], fontsize=8, ha='center', c='white', zorder=7,
                    bbox=dict(boxstyle='round,pad=0.2', fc=PHASE_COLORS[row['phase']], ec='w', lw=0.5))

        if var == 'w':
            ax.contour(cs.index, cs.z, cs['w'], levels=np.arange(1, 6), colors='brown', linewidths=0.5)

        ### melting level
        ax.axhline(MELTING_LEVEL, color='w', ls='--', lw=2)

        ax.set_ylim(0, 8)
        ax.spines[['right', 'top']].set_visible(False)
        ax.xaxis.set_ticks([0, HALF, LENGTH])
        if args.cell_type == 'Cell':
            ax.xaxis.set_ticklabels(['', round(row['cdist'], 1), ''])   # distance from the landfall point
        else:
            ax.xaxis.set_ticklabels([0, '', LENGTH])
        ax.set_title(row['datetime'].strftime('%H:%M') if var == 'ref' else '', fontsize=15)
        ax.grid(ls='--', lw=0.5)
        if i == 0:
            ax.set_ylabel('Height (km)')
            ax.text(HALF, MELTING_LEVEL + 0.1, '0℃', ha='center', color='w', zorder=7)
        else:
            ax.spines['left'].set_visible(False)
            ax.yaxis.set_ticks_position('none')
            ax.yaxis.set_ticklabels([])

    fig.supxlabel('X (km)', x=0.5, y=0.05)
    fig.tight_layout()

    outdir = os.path.join(args.outdir, 'fig2')
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f'cross_sections_{args.cell_type}{args.cellno}_{var}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print('Output:', out)

    ### color bar
    plt.rcParams['font.size'] = 12
    fig, cax = plt.subplots(figsize=(6, 0.4))
    mappable = plt.cm.ScalarMappable(norm=cf.norm, cmap=cf.cmap)
    fig.colorbar(mappable, cax=cax, orientation='horizontal', boundaries=clv, extend=extend,
                 ticks=[c for c in clv if round(c * 10) % 10 == 0]).set_label(unit, fontsize=12)
    out = os.path.join(outdir, f'colorbar_{var}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print('Output:', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Fig. 2 (b, c, e, f): cross sections along the CE track')
    p.add_argument('--dual', required=True, metavar='FILE', help='dual-Doppler synthesis (.nc)')
    p.add_argument('--cappi', metavar='FILE',
                   help='polarimetric CAPPI (.nc) for the phase of landfalling CEs (required for --cell-type Cell)')
    p.add_argument('--cell-type', default='Cell', choices=['Cell', 'OCell'],
                   help='Cell: landfalling CE (default), OCell: non-landfalling CE')
    p.add_argument('--cellno', type=int, default=5, help='CE number (default: 5)')
    p.add_argument('--varname', default='ref', choices=['ref', 'w'],
                   help='ref: reflectivity (default), w: vertical velocity')
    p.add_argument('--center-dir', default=DEFAULT_CENTER_DIR, metavar='DIR', help='CE tracks (default: %(default)s)')
    p.add_argument('--outdir', default='output', metavar='DIR', help='output directory (default: %(default)s)')
    args = p.parse_args()
    if args.cell_type == 'Cell' and not args.cappi:
        p.error('--cappi is required for --cell-type Cell (the phase is determined from the CAPPI data)')
    main(args)
