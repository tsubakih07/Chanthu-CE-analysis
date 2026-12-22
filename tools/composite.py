"""Selection of the CEs that enter the composites of Figs. 3 and 4, and averaging within a CE."""
import numpy as np
import pandas as pd
import xarray as xr
from tools.dataio import LANDFALLING, read_track
from tools.phase import PHASES, classify_phase

# In the vertical profiles, a height is shown only where at least this fraction
# of the composited CEs has data (1.0 = all CEs).
# ==> all CE should have representative value at each height
#     for calculating the mean and 95%CI of the composite.
CE_MIN_FRACTION = 1.0


def add_direction(df):
    """Add 'dir': direction (deg, clockwise from north) from each position to the next.
    The last value is repeated."""
    d = np.degrees(np.arctan2(np.diff(df['ox']), np.diff(df['oy'])))
    df['dir'] = np.append(d, d[-1])
    return df


def select_ces(ds, center_dir):
    """
    Tracks of the landfalling CEs that have at least one position in EVERY phase, so that
    all phases are composed of the same CEs.  Returns {CE number: track}; the tracks hold
    the classified positions only, with the columns 'phase' and 'dir'.
    """
    tracks, table = {}, {}
    for c in LANDFALLING:
        df = add_direction(read_track(center_dir, 'Cell', c))
        df['phase'] = classify_phase(df, ds)
        df = df[df['phase'].isin(PHASES)]
        table[c] = {p: int((df['phase'] == p).sum()) for p in PHASES}
        if min(table[c].values()) > 0:
            tracks[c] = df
    print('Positions per CE and phase:')
    print(pd.DataFrame(table).T.to_string())
    print(f'Selected CEs (positions in all phases): {list(tracks)} (N = {len(tracks)})')
    return tracks


def mean_linear(ds, dim, variables=('DZ', 'ZD')):
    """Mean over dim, with Z_H and Z_DR averaged in linear units."""
    ds = ds.copy()
    for v in variables:
        ds[v] = 10**(ds[v] / 10)
    ds = ds.mean(dim=dim)
    for v in variables:
        ds[v] = 10 * np.log10(ds[v])
    return ds


def ce_samples(tracks, phase, extract):
    """
    One sample per CE: the data returned by extract(row) are averaged over the positions
    of the CE in the given phase.  The CEs are stacked along the dimension 'sample'.
    """
    options = dict(data_vars='all', coords='minimal', compat='override', join='outer')
    samples = []
    for df in tracks.values():
        rows = df[df['phase'] == phase]
        data = [extract(row).drop_vars('time') for _, row in rows.iterrows()]
        if len(data) == 1:
            samples.append(data[0])
        else:
            samples.append(mean_linear(xr.concat(data, dim='time', **options), 'time'))
    return xr.concat(samples, dim='sample', **options)


def level_mask(zdr):
    """Heights at which at least CE_MIN_FRACTION of the CEs have data (zdr: dims sample, z)."""
    n = zdr.notnull().sum('sample').values
    return n >= np.ceil(CE_MIN_FRACTION * zdr.sizes['sample'] - 1e-9)
