"""
Retrieval of raindrop size distribution (DSD) parameters from Z_H and Z_DR
(S-band), used for Fig. 4.

Hybrid method:
  Z_DR <  0.3 dB        : Brandes et al. (2004)
  0.3 <= Z_DR <= 3 dB   : Zhang (2017), Weather Radar Polarimetry, CRC Press (Chapter 6)
  Z_DR >  3 dB          : not retrieved (NaN)

The *_hybrid functions are used for the figure.
"""
import numpy as np
import xarray as xr
from scipy.special import gamma


def get_D0_Brandes2004(zdr):
    """
    Calculate D0 from differential reflectivity (for Zdr<0.3 dB)
    Reference: Brandes et al. (2004)

    Args:
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        D0: median volume diameter in mm
    """
    D0 = 0.171*zdr**3 - 0.725*zdr**2 + 1.479*zdr + 0.717
    return D0

def get_Nt_Brandes2004(zh,zdr):
    """
    Calculate Nt from radar reflectivity and differential reflectivity (for Zdr<0.3 dB)
    Reference: Brandes et al. (2004)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        Nt: total number concentration in m^-3
    """
    Nt = 2.085*10**(zh/10)*10**(0.728*zdr**2 - 2.066*zdr)
    return Nt

def get_W_Brandes2004(zh,zdr):
    """
    Calculate W from radar reflectivity and differential reflectivity (for Zdr<0.3 dB)
    Reference: Brandes et al. (2004)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        W: rain water content in g/m^3
    """
    W = 5.589*1e-4*10**(zh/10)*10**(0.223*zdr**2 - 1.124*zdr)
    return W

def get_R_Brandes2004(zh,zdr):
    """
    Calculate R from radar reflectivity and differential reflectivity (for Zdr<0.3 dB)
    Reference: Brandes et al. (2004)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        R: rain rate in mm/h
    """
    R = 0.00760*10**(zh/10)*10**(0.165*zdr**2 - 0.897*zdr)
    return R

def calc_lamda_Zdr(zdr):
    """
    Calculate lamda from differential reflectivity
    Reference: Zhang (2017) Eq. (6.20)

    Args:
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        lamda: slope parameter of gamma DSD in mm^-1
    """
    ### only applicable for 0.3 dB < Zdr and Zdr < 3 dB
    zdr = np.where(zdr<0.3, np.nan, zdr)
    zdr = np.where(zdr>3, np.nan, zdr)    
    lamda = 0.0125*zdr**(-3) - 0.3068*zdr**(-2) + 3.3830*zdr**(-1) + 0.1790
    
    ## range of lamda
    lamda = np.where(lamda<0, float('nan'), lamda)
    return lamda

def calc_mu_Zdr(zdr):
    """
    Calculate mu from differential reflectivity
    Reference: Zhang (2017) Eq. (6.15)

    Args:
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        mu: shape parameter of gamma DSD
    """
    lamda = calc_lamda_Zdr(zdr)
    mu = -0.0201*lamda**2 + 0.902*lamda - 1.718
    return mu

def calc_N0(zh,zdr):
    """
    Calculate N0 from radar reflectivity and differential reflectivity
    Reference: Zhang (2017) Eq. (6.21)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        N0: intercept parameter of gamma DSD in mm^-1 m^-3
    """
    lamda = calc_lamda_Zdr(zdr)
    zhl = 10**(zh/10)
    N0 = zhl*10**(0.00285*lamda**3 - 0.0926*lamda**2 + 1.409*lamda - 3.764)
    return N0

def get_D0_Zhang2017(zdr):
    """
    Calculate D0 from differential reflectivity
    Reference: Zhang (2017) Eq. (6.22)

    Args:
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        D0: median volume diameter in mm
    """
    lamda = calc_lamda_Zdr(zdr)
    mu = calc_mu_Zdr(zdr)
    D0 = (3.67+mu)/lamda
    return D0

def get_Nt_Zhang2017(zh,zdr):
    """
    Calculate Nt from radar reflectivity and differential reflectivity
    Reference: Zhang (2017) Eq. (6.23)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        Nt: total number concentration in m^-3
    """
    lamda = calc_lamda_Zdr(zdr)
    mu = calc_mu_Zdr(zdr)
    N0 = calc_N0(zh,zdr)
    Nt = N0 * gamma(mu + 1) / (lamda ** (mu + 1))
    return Nt

def get_W_Zhang2017(zh,zdr):
    """
    Calculate W from radar reflectivity and differential reflectivity
    Reference: Zhang (2017) Eq. (6.22)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        W: rain water content in g/m^3
    """
    rho_w=1e-3 # density of water in g/mm^3
    D0 = get_D0_Zhang2017(zdr)
    mu = calc_mu_Zdr(zdr)
    N0 = calc_N0(zh,zdr)
    W = (np.pi * rho_w * N0 / 6) * gamma(mu + 4) * D0 ** (mu + 4) / ((mu + 3.67) ** (mu + 4))  # g m^-3
    return W

def get_R_Zhang2017(zh,zdr):
    """
    Calculate R from radar reflectivity and differential reflectivity
    Reference: Zhang (2017) Eq. (6.25)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB

    Returns:
        R: rain rate in mm/h
    """
    lamda = calc_lamda_Zdr(zdr)
    mu = calc_mu_Zdr(zdr)
    N0 = calc_N0(zh,zdr)
    # terminal velocity v(D) = 9.65 - 10.3*exp(-0.6*D) in m/s, with D in mm
    R = (np.pi / 6) * N0 * (9.65*(gamma(mu + 4) / (lamda ** (mu + 4)))-10.3*((gamma(mu + 4)/(lamda + 0.6)**(mu + 4))))
    R = R *3.6e-3 # convert to mm/hr
    return R

def get_D0_hybrid(zdr):
    """
    Calculate D0 from radar reflectivity and differential reflectivity
    Hybrid of Brandes et al. (2004) and Zhang (2017)
    for Zdr<0.3 dB: Brandes et al. (2004)
    for Zdr>=0.3 dB: Zhang (2017)

    Args:
        zdr (float,array-like): differential reflectivity in dB
    Returns:
        D0: median volume diameter in mm
    """
    if isinstance(zdr, xr.DataArray):
        D0 = xr.where(zdr<0.3, get_D0_Brandes2004(zdr), get_D0_Zhang2017(zdr))
    else:
        D0=np.where(zdr<0.3, get_D0_Brandes2004(zdr), get_D0_Zhang2017(zdr))
    return D0

def get_Nt_hybrid(zh,zdr):
    """
    Calculate Nt from radar reflectivity and differential reflectivity
    Hybrid of Brandes et al. (2004) and Zhang (2017)
    for Zdr<0.3 dB: Brandes et al. (2004)
    for Zdr>=0.3 dB: Zhang (2017)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB
    Returns:
        Nt: total number concentration in m^-3
    """
    if isinstance(zdr, xr.DataArray):
        Nt = xr.where(zdr<0.3, get_Nt_Brandes2004(zh,zdr), get_Nt_Zhang2017(zh,zdr))
    else:
        Nt=np.where(zdr<0.3, get_Nt_Brandes2004(zh,zdr), get_Nt_Zhang2017(zh,zdr))
    return Nt

def get_W_hybrid(zh,zdr):
    """
    Calculate W from radar reflectivity and differential reflectivity
    Hybrid of Brandes et al. (2004) and Zhang (2017)
    for Zdr<0.3 dB: Brandes et al. (2004)
    for Zdr>=0.3 dB: Zhang (2017)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB
    Returns:
        W: rain water content in g/m^3
    """
    if isinstance(zdr, xr.DataArray):
        W = xr.where(zdr<0.3, get_W_Brandes2004(zh,zdr), get_W_Zhang2017(zh,zdr))
    else:
        W=np.where(zdr<0.3, get_W_Brandes2004(zh,zdr), get_W_Zhang2017(zh,zdr))
    return W

def get_R_hybrid(zh,zdr):
    """
    Calculate R from radar reflectivity and differential reflectivity
    Hybrid of Brandes et al. (2004) and Zhang (2017)
    for Zdr<0.3 dB: Brandes et al. (2004)
    for Zdr>=0.3 dB: Zhang (2017)

    Args:
        zh (float,array-like): radar reflectivity in dBZ
        zdr (float,array-like): differential reflectivity in dB
    Returns:
        R: rain rate in mm/h
    """
    if isinstance(zdr, xr.DataArray):
        R = xr.where(zdr<0.3, get_R_Brandes2004(zh,zdr), get_R_Zhang2017(zh,zdr))
    else:
        R=np.where(zdr<0.3, get_R_Brandes2004(zh,zdr), get_R_Zhang2017(zh,zdr))
    return R
