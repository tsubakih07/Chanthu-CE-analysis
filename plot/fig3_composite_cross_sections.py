"""
Fig. 3: composite cross sections of Z_H, Z_DR and K_DP in each phase (polarimetric CAPPI).

Sections are 15 km long, centered on the CE and oriented along its direction of motion.
The sections of each CE are averaged first, and then the CEs.  Z_H and Z_DR are averaged
in linear units.

  python plot/fig3_composite_cross_sections.py --cappi CAPPI.nc                (all 12 panels)
  python plot/fig3_composite_cross_sections.py --cappi CAPPI.nc --var ZD --phase Coast
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.composite import ce_samples, mean_linear, select_ces
from tools.cross_section import HALF, get_slice
from tools.dataio import DEFAULT_CENTER_DIR, open_cappi
from tools.phase import PHASES
from tools.plot_settings import DZ_LEVELS, MELTING_LEVEL, dz_cmap, outline, pol_cmap

VARIABLES = {
    'DZ': dict(cmap=dz_cmap(), levels=DZ_LEVELS, name='$Z_{H}$', unit='(dBZ)', color='navy'),
    'ZD': dict(cmap=pol_cmap(), levels=np.arange(-0.05, 1.5 + 1e-6, 0.05), name='$Z_{DR}$', unit='(dB)',
               color='firebrick'),
    'KDP': dict(cmap=pol_cmap(), levels=np.linspace(-0.1, .2, 31), name='$K_{DP}$', unit='(deg km$^{-1}$)',
                color='forestgreen'),
}


def composite(ds, tracks, phase):
    """Composite section of one phase (dims z, index)."""
    samples = ce_samples(tracks, phase,
                         lambda r: get_slice(ds.sel(time=r['datetime']), r['ox'], r['oy'], r['dir']))
    topo = samples['topo'].mean('sample')
    mean = mean_linear(samples.where(samples['DZ'].notnull()), 'sample')
    mean['topo'] = topo
    return mean


def find_max(field, half_width):
    """Maximum within half_width (km) of the CE center: value, position and height."""
    f = field.sel(index=slice(HALF - half_width, HALF + half_width))
    return float(f.max()), float(f.max(dim='z').idxmax()), float(f.max(dim='index').idxmax(dim='z'))


def plot(cs, var, phase, n_ce, outdir):
    v = VARIABLES[var]
    plt.rcParams['font.size'] = 12
    fig = plt.figure(figsize=(5, 6))
    ax = fig.add_subplot(1, 1, 1, facecolor='lightgray')
    cf = ax.contourf(cs.index, cs.z, cs[var], extend='both', cmap=v['cmap'], levels=v['levels'])
    cbar = plt.colorbar(cf, ax=ax, orientation='vertical', pad=0.05, aspect=40)
    cbar.set_label(f"{v['name']} {v['unit']}", fontsize=12)

    ### maximum Z_H, and maximum of the plotted variable (where Z_H > 30 dBZ)
    dz_max, x, y = find_max(cs['DZ'], 2)
    ax.scatter(x, y, marker='o', fc='navy', ec='w', s=60, linewidths=1, zorder=15)
    if var == 'DZ':
        ax.contour(cs.index, cs.z, cs['DZ'], levels=[30], colors='k', linestyles='-')
        text, pad = f'{dz_max:.1f}', 0.15
    else:
        lines = ax.contour(cs.index, cs.z, cs['DZ'], levels=[10, 20, *np.arange(30, 50 + 1e-5, 2.5)],
                           colors='k', linestyles='-',
                           linewidths=[0.5, 0.5, 2.5, 1, 1, 1, 2.5, 1, 1, 1, 2.5], zorder=9)
        for label in ax.clabel(lines, inline=False, fontsize=13):
            label.set_path_effects(outline(3))
        v_max, x, y = find_max(cs[var].where(cs['DZ'] > 30), 1)
        ax.scatter(x, y, marker='o', fc=v['color'], ec='w', s=60, linewidths=1, zorder=15)
        text, pad = f'{v_max:.2f}', 0.1
    ax.annotate(f"{v['name']} MAX\n{text}", xy=(x, y), xytext=(HALF + 5, y + 0.5),
                fontsize=12, ha='center', c=v['color'], zorder=15,
                bbox=dict(boxstyle=f'round,pad={pad}', fc='w', ec='k', lw=0.5),
                arrowprops=dict(arrowstyle='->', lw=1.5, color=v['color']))

    ax.text(0.15, 0.2, f'Samples: {n_ce}', ha='left', c='k', zorder=15,
            path_effects=outline(2 if var == 'DZ' else 3))
    ax.fill_between(cs.index, 0, cs['topo'] * 1e-3, color='k', zorder=5, lw=0.5)
    ax.axhline(MELTING_LEVEL, color='w', ls='--', lw=2, path_effects=outline(2.5, '#444444'), zorder=7)

    ax.set_ylim(0, 7)
    ax.xaxis.set_ticks([0, 2.5, 5, HALF, 10, 12.5, 15])
    ax.xaxis.set_ticklabels([0, '', 5, '', 10, '', 15])
    ax.set_xlabel('Distance (km)')
    ax.set_ylabel('Height (km)')
    ax.set_title(f'Composite Cross-section: {phase}', fontsize=12)
    ax.grid(ls='--', lw=0.5)

    out = os.path.join(outdir, f'composite_{var}_{phase}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Output:', out)


def main(args):
    outdir = os.path.join(args.outdir, 'fig3')
    os.makedirs(outdir, exist_ok=True)
    ds = open_cappi(args.cappi).load()
    tracks = select_ces(ds, args.center_dir)
    for phase in args.phase:
        cs = composite(ds, tracks, phase)
        for var in args.var:
            plot(cs, var, phase, len(tracks), outdir)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Fig. 3: composite cross sections')
    p.add_argument('--cappi', required=True, metavar='FILE', help='polarimetric CAPPI (.nc)')
    p.add_argument('--var', nargs='+', default=list(VARIABLES), choices=list(VARIABLES),
                   help='DZ: Z_H, ZD: Z_DR, KDP: K_DP (default: all)')
    p.add_argument('--phase', nargs='+', default=PHASES, choices=PHASES, help='(default: all)')
    p.add_argument('--center-dir', default=DEFAULT_CENTER_DIR, metavar='DIR', help='CE tracks (default: %(default)s)')
    p.add_argument('--outdir', default='output', metavar='DIR', help='output directory (default: %(default)s)')
    main(p.parse_args())
