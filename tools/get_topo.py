"""Reading the terrain data."""
import numpy as np
import pandas as pd
import xarray as xr


def get_topo_dem(path, x, y):
    """
    Terrain height (m) of a DEM (GeoTIFF, TWD97 / TM2 zone 121) interpolated linearly to the
    projected coordinates x, y (m).  Missing values (sea) are set to -999.9.
    """
    import rioxarray as rxr
    da = rxr.open_rasterio(path).squeeze()
    margin = 1e3
    da = da.sel(x=slice(x[0] - margin, x[-1] + margin), y=slice(y[-1] + margin, y[0] - margin))
    da = da.where(da != da.attrs['_FillValue'], -999.9)
    return da.interp(x=x, y=y, method='linear')


def get_topo_from_dat(path, size=80.0, dxy=0.4):
    """
    Terrain height (m) used for the dual-Doppler synthesis (text file, 400-m grid).
    Axes: km from the lower-left corner of the domain.
    """
    z = pd.read_csv(path, header=None, sep=r'\s+').to_numpy()
    n = int(round(size / dxy)) + 1
    if z.size != n * n:
        raise SystemExit(f'{path}: {z.size} values, expected {n} x {n}')
    axis = np.round(np.arange(n) * dxy, 3)
    return xr.DataArray(z.reshape(n, n), dims=['y', 'x'], coords={'y': axis, 'x': axis})
