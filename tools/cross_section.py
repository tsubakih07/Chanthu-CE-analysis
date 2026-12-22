"""Vertical cross sections through a CE center (Figs. 2 and 3)."""
import numpy as np
import xarray as xr

LENGTH = 15             # km
HALF = LENGTH / 2


def get_cross_points(stxy, direction, dis):
    """Point at distance dis from stxy = (x, y) in the given direction (deg, clockwise from north)."""
    ex = dis * np.cos(np.deg2rad(90 - direction))
    ey = dis * np.sin(np.deg2rad(90 - direction))
    return stxy[0] + ex, stxy[1] + ey


def get_slice(ds, x, y, direction):
    """
    Linear interpolation of ds to a section of LENGTH km centered on (x, y) and oriented
    along direction, at LENGTH + 1 points (new dimension 'index', in km).
    """
    x1, y1 = get_cross_points((x, y), direction + 180, HALF)
    x2, y2 = get_cross_points((x, y), direction, HALF)
    out = ds.interp(x=xr.DataArray(np.linspace(x1, x2, LENGTH + 1), dims='index'),
                    y=xr.DataArray(np.linspace(y1, y2, LENGTH + 1), dims='index'), method='linear')
    out = out.drop_vars(['x', 'y', 'cx', 'cy'], errors='ignore')
    return out.assign_coords(index=np.arange(LENGTH + 1))
