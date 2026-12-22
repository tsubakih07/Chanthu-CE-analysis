"""
Fig. 4: vertical profiles of D0, Nt, W and R in each phase, and their differences between
successive phases (polarimetric CAPPI).

For each CE and phase, the grid points within 3 km of the CE center are averaged over the
positions of the CE in that phase.  The medians of Z_H and Z_DR at each height are converted
to DSD parameters.  Lines are means over the CEs, and shading is the 95% bootstrap confidence
interval of the mean (percentile method), in which the CEs are resampled.

  python plot/fig4_dsd_profiles.py --cappi CAPPI.nc
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.calc_dsd_param import get_D0_hybrid, get_Nt_hybrid, get_R_hybrid, get_W_hybrid
from tools.composite import ce_samples, level_mask, select_ces
from tools.dataio import DEFAULT_CENTER_DIR, open_cappi
from tools.phase import PHASES

RADIUS = 3              # km
Z_THRESHOLD = 0         # dBZ
SEED = 0                # random seed of the bootstrap
COLORS = {'Ocean': '#1e90ff', 'Coast': '#007500', 'Windward': '#ff6347', 'Leeside': '#8b008b'}
DIFFERENCES = [('Coast', 'Ocean'), ('Windward', 'Coast'), ('Leeside', 'Windward')]
PARAMS = {      # function of (Z_H, Z_DR), axis label, x limits of the profiles and of the differences
    'D0': (lambda zh, zdr: get_D0_hybrid(zdr), 'D$_{0}$ (mm)', (0.8, 1.2), (-0.2, 0.2)),
    'Nt': (lambda zh, zdr: np.log10(get_Nt_hybrid(zh, zdr)), 'log$_{10}$ N$_{t}$ (m$^{-3}$)', (1, 4), (-1.25, 1.25)),
    'W': (get_W_hybrid, 'Liquid water content (g m$^{-3}$)', (0, 1), (-0.6, 0.6)),
    'R': (get_R_hybrid, 'Rain rate (mm h$^{-1}$)', (0, 15), (-10, 10)),
}


def ce_medians(ds, tracks, phase):
    """Median Z_H and Z_DR of each CE at each height (dims sample, z)."""
    def extract(row):
        data = ds.sel(time=row['datetime'])
        near = np.hypot(data.x - row['ox'], data.y - row['oy']) <= RADIUS
        return data.where(near, drop=True)
    cells = ce_samples(tracks, phase, extract)
    cells = cells.where(cells['DZ'] >= Z_THRESHOLD)
    return cells.median(dim=['x', 'y']).transpose('sample', 'z')


def bootstrap_ci(values):
    """95% confidence interval of the mean over the CEs at each height (values: sample, z)."""
    low, high = np.full((2, values.shape[1]), np.nan)
    for iz in range(values.shape[1]):
        v = values[:, iz][~np.isnan(values[:, iz])]
        if len(v) >= 2:
            ci = bootstrap((v,), np.mean, confidence_level=0.95, n_resamples=9999, method='percentile',
                           random_state=np.random.default_rng(SEED)).confidence_interval
            low[iz], high[iz] = ci.low, ci.high
    return low, high


def new_axes():
    plt.rcParams['font.size'] = 15
    fig = plt.figure(figsize=(6, 6))
    return fig, fig.add_subplot(111, facecolor='w')


def save(fig, out):
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Output:', out)


def main(args):
    outdir = os.path.join(args.outdir, 'fig4')
    os.makedirs(outdir, exist_ok=True)
    ds = open_cappi(args.cappi).load()
    tracks = select_ces(ds, args.center_dir)
    medians = {p: ce_medians(ds[['DZ', 'ZD']].drop_vars(['cx', 'cy'], errors='ignore'), tracks, p) for p in PHASES}
    valid = {p: level_mask(medians[p]['ZD']) for p in PHASES}       # heights with enough CEs
    z = ds.z.values

    for name, (func, label, xlim, dlim) in PARAMS.items():
        values = {p: np.asarray(func(medians[p]['DZ'], medians[p]['ZD'])) for p in PHASES}
        mean = {p: np.array([np.mean(v[~np.isnan(v)]) if valid[p][iz] else np.nan
                             for iz, v in enumerate(values[p].T)]) for p in PHASES}

        ### profiles
        fig, ax = new_axes()
        for p in PHASES:
            low, high = np.where(valid[p], bootstrap_ci(values[p]), np.nan)
            ax.plot(mean[p], z, color=COLORS[p], alpha=0.9, lw=3, label=p)
            ax.fill_betweenx(z, low, high, color=COLORS[p], alpha=0.1)
        if name == 'D0':
            ax.fill_betweenx([10, 10], xlim[0], 0, color='gray', alpha=0.1, label='95% CI')    # for the legend
            ax.legend()
            ax.text(xlim[0] + .02, 1.2, f'N={len(tracks)}', color='k', fontsize=20)
        ax.set_xlim(xlim)
        ax.set_ylim(1, 4)
        ax.set_xlabel(label, fontsize=16)
        ax.set_ylabel('Height (km)')
        ax.grid(ls=':')
        save(fig, os.path.join(outdir, f'profile_{name}.png'))

        ### differences between phases
        for p1, p2 in DIFFERENCES:
            diff = mean[p1] - mean[p2]
            low, high = np.where(valid[p2], bootstrap_ci(values[p1] - values[p2]), np.nan)
            fig, ax = new_axes()
            ax.plot(diff, z, color='k', alpha=0.9, lw=2, label=f'{p1} $-$ {p2}')
            ax.fill_betweenx(z, low, high, color='gray', alpha=0.2, label='95% CI')
            ax.fill_betweenx(z, 0, diff, interpolate=True, where=diff >= 0, alpha=0.2, color='r')
            ax.fill_betweenx(z, 0, diff, interpolate=True, where=diff < 0, alpha=0.2, color='b')
            ax.vlines(0, 0, 4, colors='gray', ls='-', lw=1.5)
            if name == 'D0':
                ax.legend(loc='lower left')
            ax.set_xlim(dlim)
            ax.set_ylim(0, 4)
            ax.set_xlabel(label.replace('Liquid water content', 'LWC'), fontsize=20)
            ax.set_ylabel('Height (km)')
            ax.grid(ls='-', lw=0.5)
            save(fig, os.path.join(outdir, f'difference_{name}_{p1}-{p2}.png'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Fig. 4: vertical profiles of DSD parameters')
    p.add_argument('--cappi', required=True, metavar='FILE', help='polarimetric CAPPI (.nc)')
    p.add_argument('--center-dir', default=DEFAULT_CENTER_DIR, metavar='DIR', help='CE tracks (default: %(default)s)')
    p.add_argument('--outdir', default='output', metavar='DIR', help='output directory (default: %(default)s)')
    main(p.parse_args())
