"""Colors and contour levels shared by the figures."""
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from tools.nclcmaps import CAT12, MPL_RDBU

PHASE_COLORS = {'Ocean': 'dodgerblue', 'Coast': 'forestgreen', 'Windward': 'tomato',
                'Leeside': 'darkmagenta', 'NaN': 'gray'}
MELTING_LEVEL = 5.5     # km MSL based on Banciao (BC) sounding data 

DZ_LEVELS = np.arange(10, 50 + 1e-5, 2.5)                       # dBZ
W_LEVELS = np.array([*np.arange(-4, 0, 0.25), -0.1, 0.1, *np.arange(0.25, 4 + 1e-6, 0.25)])   # m/s


def dz_cmap():
    """Z_H in cross sections."""
    return LinearSegmentedColormap.from_list('dz', [
        '#d8ffff', '#8dffff', '#32a0ff', '#49d439', '#00b31b', '#00a217',
        '#dada35', '#e8b246', '#e1692e', '#bb232c', '#e000d4', '#7452ab'], 256)


def dz_track_cmap():
    """Column-maximum Z_H on the trajectory maps. (for 30-50 dBZ, 2.5 dBZ intervals)"""
    return LinearSegmentedColormap.from_list('dz_track', np.array([
        [224, 255, 255], [170, 255, 255], [85, 160, 255], [126, 229, 91], [78, 204, 67], [46, 178, 57],
        [255, 255, 102], [255, 204, 102], [255, 136, 76], [204, 61, 61], [237, 0, 237], [137, 103, 205]]) / 255, 256)


def w_cmap():
    return ListedColormap(MPL_RDBU / MPL_RDBU.max(), name='MPL_RdBu').reversed()


def pol_cmap():
    """Z_DR and K_DP (based on the NCL table Cat12)."""
    c = CAT12[[8, 7, 4, 2, 3, 1, 11]]
    c = np.insert(c, 2, [0.251, 0.878, 0.816], axis=0)
    c = np.append(c, [[0.5, 0, 0]], axis=0)
    return LinearSegmentedColormap.from_list('pol', c, 256)


def outline(width=2, color='w'):
    """Outline for text and lines. (patheffects)"""
    return [patheffects.Stroke(linewidth=width, foreground=color), patheffects.Normal()]
