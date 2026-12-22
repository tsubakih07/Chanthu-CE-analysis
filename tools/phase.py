"""
Classification of convective-element (CE) positions into phases:
Ocean, Coast, Windward, Leeside.  Shared by Figs. 2-4.

The phase is always determined from the polarimetric CAPPI (terrain height and Z_H).

  1. Land/sea: mean terrain height within a BOX_WIDTH x BOX_WIDTH km box centered
     on the CE center.  > 0 m -> land, otherwise -> 'Ocean'.
  2. Land points are split by two 45-degree lines:
       above RIDGE_LINE                         -> 'Windward'
       between RIDGE_LINE and LEE_LINE (incl.)  -> 'Leeside'
  3. Any point below LEE_LINE (land or sea)     -> 'NaN' (not classified).
  4. Points with COAST_RANGE[0] < cdist < COAST_RANGE[1] -> 'Coast',
     regardless of steps 1-3.
  5. 'Ocean' points where the column-maximum Z_H at the CE center is below
     OCEAN_ZMAX_MIN                             -> 'NaN'.
"""
import numpy as np
import pandas as pd

PHASES = ['Ocean', 'Coast', 'Windward', 'Leeside']

BOX_WIDTH = 5.0                 # km
LINE_ANGLE = 45.0               # deg
RIDGE_LINE = (47.0, 23.0)       # a point (x, y) on the ridge line, km from the lower-left corner
LEE_LINE = (55.0, 15.0)         # a point (x, y) on the leeside line
COAST_RANGE = (-10.0, 0.0)      # km
OCEAN_ZMAX_MIN = 30.0           # dBZ


def line_func(x, x0, y0, theta=LINE_ANGLE):
    """y at x on the line through (x0, y0) with direction theta (deg)."""
    a = np.tan(np.radians(theta))
    return a * x + (y0 - a * x0)


def classify_phase(df, cappi):
    """
    Return a pandas Series of phase labels (PHASES or 'NaN') for the rows of df.

    df    : CE track with datetime, ox, oy (km from the lower-left corner) and cdist (km)
    cappi : polarimetric CAPPI (tools.dataio.open_cappi) with DZ (Z_H, dBZ) and topo (m)
    """
    topo = cappi['topo'].fillna(0)      # missing values are sea
    half = BOX_WIDTH / 2
    labels = []
    for time, x, y, cdist in zip(df['datetime'], df['ox'], df['oy'], df['cdist']):
        height = float(topo.sel(x=slice(x - half, x + half), y=slice(y - half, y + half)).mean())
        if COAST_RANGE[0] < cdist < COAST_RANGE[1]:
            label = 'Coast'
        elif y < line_func(x, *LEE_LINE):
            label = 'NaN'
        elif not height > 0:
            zmax = float(cappi['DZ'].sel(time=time).sel(x=x, y=y, method='nearest').max(dim='z'))
            label = 'NaN' if zmax < OCEAN_ZMAX_MIN else 'Ocean'
        elif y > line_func(x, *RIDGE_LINE):
            label = 'Windward'
        else:
            label = 'Leeside'
        labels.append(label)
    return pd.Series(labels, index=df.index, name='phase')
