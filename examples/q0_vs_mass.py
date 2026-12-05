"""
The code below was produced by Claude with edits by Adam.
https://claude.ai/code/cshk_01GczGVtuf53Xnzpx3U2FLUrLLmq95zYjdfdmv6hNYPNd4


Hydrogen-ionizing photon rate Q0 versus stellar mass for young massive stars.

Compares six calibrations:

* Panagia (1973, AJ 78, 929), Tables I & II, "ZAMS" columns.  Panagia gives
  spectral type, Teff, log L, log R and log N_Lyc but *no masses*; masses here
  are assigned by matching his ZAMS log L to the Ekstrom et al. (2012) ZAMS.
* Vacca, Garmany & Shull (1996, ApJ 460, 914), Table 5 (class V).  Both the
  spectroscopic masses (what ``imf.lum`` uses) and the evolutionary masses are
  tabulated; both are shown.
* Sternberg, Hoffmann & Pauldrach (2003, ApJ 599, 1333), Tables 1-3 (WM-basic
  fluxes for the VGS96 stellar parameters; M = VGS96 evolutionary mass).
* Martins, Schaerer & Hillier (2005, A&A 436, 1049), Tables 1-3 (theoretical
  Teff scale; M = spectroscopic mass).
* Weidner & Vink (2010, A&A 524, A98), Tables 4 & 5: initial (ZAMS) masses
  of the MSH05 class V spectral types from Meynet & Maeder (2003) tracks,
  rotating and non-rotating.  WV10 has no Q0 of its own; it is a mass scale
  for the MSH05 types, so it is plotted with the MSH05 Q0.
* CB19 (Plat et al. 2019; PARSEC ZAMS + TLUSTY atmospheres), as used in
  Juarez-Gama et al. (W49A), whose Table 3 tabulates the binned ZAMS relation
  (mean log Q0 and its standard error vs. ZAMS mass).  Plat et al. (2019) do
  not tabulate a per-star Q0(M), so the relation is also *rebuilt* here from
  the same ingredients (PARSEC v1.2S Z=0.017 tracks; TLUSTY OSTAR2002 and
  BSTAR2006 solar-composition Lyman-continuum fluxes), which lets it be
  evolved off the ZAMS like the others.

Figure 1 (``q0_vs_mass_zams``):
  (a) Q0 vs. mass *as published*: each calibration on its own mass scale, with
      dashed extensions where a power law (log-log fit to the three end points,
      as in ``imf.lum``) is needed beyond the tabulated range.  The strip below
      shows the tabulated mass range of each calibration.
  (b) Q0 on a common mass scale: each calibration's surface flux q0(Teff[, log
      g]) evaluated along the Ekstrom et al. (2012) ZAMS, Q0 = 4 pi R^2 q0.
      Dashed where Teff or log g of the track lies outside the atmosphere
      grid.  CB19 uses PARSEC instead.  The lower axis shows the offset from
      the rebuilt CB19 curve.

Figure 2 (``q0_vs_mass_age``): one column per age (ZAMS, 1 Myr, 2 Myr) with
all calibrations overlaid, and below it the change Delta log Q0 at fixed
initial mass relative to the same calibration's ZAMS value.  None of the
static calibrations has an age; the time dependence comes entirely from the
tracks (L, R, Teff and log g change on the main sequence), which is the same
procedure Sternberg et al. (2003) used for their cluster models.  The bottom
left panel shows that driver: the change in log L and log Teff along the
tracks.  Over the first 2 Myr the change is small (< 0.1 dex) below ~40 Msun;
it only becomes large for the most massive stars, which cool rapidly as they
approach the end of the main sequence at ~3 Myr.

Requires astroquery (for the Ekstrom et al. 2012 tracks from VizieR) and
network access to the PARSEC track archive (or set the PARSEC_ZIP environment
variable to a local copy of Z0.017Y0.279.zip).  The PARSEC download uses
``cryptography`` and ``certifi`` to work around the server's incomplete TLS
certificate chain.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from imf import lum
from massive_star_tracks import (get_ekstrom_tracks, get_parsec_tracks,
                                 track_props, LOG_4PI_RSUN2)
from massive_star_tracks import stars_at as _stars_at

# ---------------------------------------------------------------------------
# Tabulated data
# ---------------------------------------------------------------------------

# Panagia 1973, Table I (ZAMS columns) and Table II (log N_L, ZAMS)
panagia_sp = ['O4', 'O5', 'O5.5', 'O6', 'O6.5', 'O7', 'O7.5', 'O8', 'O8.5',
              'O9', 'O9.5', 'B0', 'B0.5', 'B1', 'B2', 'B3']
panagia_teff = np.array([50000, 47000, 44500, 42000, 40000, 38500, 37500,
                         36500, 35500, 34500, 33000, 30900, 26200, 22600,
                         20500, 17900.])
panagia_logL = np.array([6.11, 5.83, 5.60, 5.40, 5.17, 5.00, 4.92, 4.81, 4.73,
                         4.66, 4.58, 4.40, 4.04, 3.72, 3.46, 3.02])
panagia_logR = np.array([1.18, 1.10, 1.03, 0.98, 0.91, 0.86, 0.84, 0.81, 0.79,
                         0.78, 0.78, 0.74, 0.71, 0.68, 0.63, 0.53])
panagia_logQ = np.array([49.93, 49.62, 49.36, 49.08, 48.82, 48.62, 48.51,
                         48.35, 48.21, 48.08, 47.84, 47.36, 46.23, 45.29,
                         44.65, 43.69])

# Vacca, Garmany & Shull 1996, Table 5 (luminosity class V), O3 - B0.5
vgs_teff = np.array([51230, 48670, 47400, 46120, 44840, 43560, 42280, 41010,
                     39730, 38450, 37170, 35900, 34620, 33340, 32060.])
vgs_logg_evol = np.array([4.149, 4.106, 4.093, 4.081, 4.060, 4.042, 4.030,
                          4.021, 4.006, 3.989, 3.974, 3.959, 3.947, 3.932,
                          3.914])
vgs_mspec = np.array([51.3, 44.2, 41.0, 38.1, 35.5, 33.1, 30.8, 28.8, 26.9,
                      25.1, 23.6, 22.1, 20.8, 19.5, 18.4])
vgs_mevol = np.array([87.6, 68.9, 62.3, 56.6, 50.4, 45.2, 41.0, 37.7, 34.1,
                      30.8, 28.0, 25.4, 23.3, 21.2, 19.3])
vgs_logq = np.array([24.85, 24.74, 24.68, 24.62, 24.56, 24.50, 24.42, 24.34,
                     24.25, 24.15, 24.03, 23.89, 23.73, 23.54, 23.30])
vgs_logQ = np.array([49.87, 49.70, 49.61, 49.53, 49.43, 49.34, 49.23, 49.12,
                     49.00, 48.87, 48.72, 48.56, 48.38, 48.16, 47.90])

# Sternberg, Hoffmann & Pauldrach 2003, Tables 1-3: Teff, log g, M, log QH,
# log qH.  Class V rows are O3 - B0.5, III rows O3 - B0.5 (no O7.5), I rows
# O3 - O9.5 (no O7).
shp_V = np.array([
    [51230, 4.149, 87.6, 49.87, 24.84], [48670, 4.106, 68.9, 49.68, 24.72],
    [47400, 4.093, 62.3, 49.59, 24.66], [46120, 4.081, 56.6, 49.49, 24.59],
    [44840, 4.060, 50.4, 49.39, 24.52], [43560, 4.042, 45.2, 49.29, 24.45],
    [42280, 4.030, 41.0, 49.18, 24.37], [41010, 4.021, 37.7, 49.06, 24.28],
    [39730, 4.006, 34.1, 48.92, 24.17], [38450, 3.989, 30.8, 48.75, 24.03],
    [37170, 3.974, 28.0, 48.61, 23.92], [35900, 3.959, 25.4, 48.47, 23.80],
    [34620, 3.947, 23.3, 48.26, 23.62], [33340, 3.932, 21.2, 48.02, 23.40],
    [32060, 3.914, 19.3, 47.71, 23.12]])
shp_III = np.array([
    [50960, 4.084, 101.4, 49.98, 24.83], [48180, 4.005, 82.8, 49.86, 24.71],
    [46800, 3.971, 75.8, 49.78, 24.64], [45410, 3.931, 68.4, 49.72, 24.58],
    [44020, 3.891, 62.0, 49.64, 24.51], [42640, 3.855, 56.6, 49.56, 24.43],
    [41250, 3.820, 52.0, 49.46, 24.33], [39860, 3.782, 47.4, 49.36, 24.24],
    [37090, 3.700, 39.0, 49.12, 24.00], [35700, 3.660, 35.6, 49.01, 23.89],
    [34320, 3.621, 32.6, 48.86, 23.74], [32930, 3.582, 29.9, 48.67, 23.55],
    [31540, 3.542, 27.4, 48.39, 23.27], [30160, 3.500, 25.1, 48.06, 22.93]])
shp_I = np.array([
    [50680, 4.013, 115.9, 50.10, 24.82], [47690, 3.928, 104.7, 50.02, 24.70],
    [46200, 3.866, 95.7, 49.98, 24.63], [44700, 3.800, 86.5, 49.93, 24.56],
    [43210, 3.740, 79.5, 49.87, 24.48], [41710, 3.690, 74.7, 49.82, 24.41],
    [40210, 3.636, 69.6, 49.75, 24.31], [37220, 3.516, 59.2, 49.57, 24.08],
    [35730, 3.456, 54.8, 49.50, 23.99], [34230, 3.395, 50.6, 49.37, 23.84],
    [32740, 3.333, 46.7, 49.24, 23.68], [31240, 3.269, 43.1, 49.04, 23.44]])

# Martins, Schaerer & Hillier 2005, Tables 1-3 (theoretical Teff scale),
# O3 - O9.5: Teff, log g, Mspec, log q0, log Q0
msh_V = np.array([
    [44616, 3.92, 58.34, 24.56, 49.63], [43419, 3.92, 46.16, 24.50, 49.47],
    [41540, 3.92, 37.28, 24.38, 49.26], [40062, 3.92, 34.17, 24.28, 49.11],
    [38151, 3.92, 31.73, 24.15, 48.96], [36826, 3.92, 29.02, 24.04, 48.80],
    [35531, 3.92, 26.52, 23.91, 48.63], [34419, 3.92, 24.15, 23.76, 48.44],
    [33383, 3.92, 21.95, 23.65, 48.29], [32522, 3.92, 19.82, 23.50, 48.10],
    [31524, 3.92, 18.03, 23.34, 47.90], [30488, 3.92, 16.46, 23.04, 47.56]])
msh_III = np.array([
    [42942, 3.77, 58.62, 24.49, 49.71], [41486, 3.73, 48.80, 24.41, 49.59],
    [39507, 3.69, 41.48, 24.29, 49.44], [38003, 3.67, 38.92, 24.19, 49.33],
    [36673, 3.65, 36.38, 24.08, 49.22], [35644, 3.63, 33.68, 23.99, 49.11],
    [34638, 3.61, 31.17, 23.89, 49.00], [33487, 3.59, 29.06, 23.79, 48.89],
    [32573, 3.57, 26.89, 23.68, 48.76], [31689, 3.55, 24.84, 23.57, 48.64],
    [30737, 3.53, 23.07, 23.37, 48.42], [30231, 3.51, 21.04, 23.27, 48.30]])
msh_I = np.array([
    [42551, 3.73, 66.89, 24.47, 49.79], [40702, 3.65, 58.03, 24.38, 49.71],
    [38520, 3.57, 50.87, 24.25, 49.61], [37070, 3.52, 48.29, 24.15, 49.53],
    [35747, 3.48, 45.78, 24.04, 49.44], [34654, 3.44, 43.10, 23.95, 49.36],
    [33326, 3.40, 40.91, 23.84, 49.27], [31913, 3.36, 39.17, 23.68, 49.14],
    [31009, 3.32, 36.77, 23.56, 49.03], [30504, 3.28, 33.90, 23.48, 48.95],
    [29569, 3.23, 31.95, 23.31, 48.80], [28430, 3.19, 30.41, 23.17, 48.69]])

# CB19 ZAMS calibration as tabulated in Juarez-Gama et al. (W49A), Table 3:
# ZAMS mass [Msun], mean log Q0 [s^-1] and its standard error, mean
# log(L/Lsun) (the asymmetric L errors are not used here).
cb19_table = np.array([
    [8.0, 44.537, 0.069, 3.510], [8.2, 44.613, 0.075, 3.562],
    [8.4, 44.741, 0.076, 3.597], [8.6, 44.840, 0.098, 3.630],
    [8.8, 44.940, 0.082, 3.664], [9.0, 45.011, 0.097, 3.682],
    [9.2, 45.118, 0.074, 3.713], [9.4, 45.230, 0.082, 3.743],
    [9.6, 45.302, 0.100, 3.772], [9.8, 45.410, 0.097, 3.801],
    [10.0, 45.522, 0.124, 3.829], [11.0, 45.938, 0.079, 3.961],
    [12.0, 46.319, 0.098, 4.076], [14.0, 46.995, 0.076, 4.278],
    [16.0, 47.495, 0.208, 4.444], [18.0, 47.936, 0.072, 4.586],
    [20.0, 48.184, 0.010, 4.695], [21.9, 48.325, 0.016, 4.821],
    [23.8, 48.444, 0.038, 4.913], [25.8, 48.610, 0.017, 4.982],
    [27.8, 48.723, 0.032, 5.067], [29.7, 48.810, 0.033, 5.128],
    [34.5, 49.000, 0.021, 5.277], [39.5, 49.162, 0.017, 5.392],
    [49.1, 49.399, 0.013, 5.589], [58.6, 49.556, 0.010, 5.739],
    [68.6, 49.693, 0.010, 5.855], [77.5, 49.802, 0.010, 5.9616],
    [82.2, 49.847, 0.010, 6.0056], [87.6, 49.896, 0.010, 6.045],
    [92.3, 49.935, 0.010, 6.083], [97.1, 49.971, 0.010, 6.120],
    [106.6, 50.038, 0.010, 6.187]])
assert cb19_table.shape == (33, 4)
cb19_mass, cb19_logQ, cb19_err, cb19_logL = cb19_table.T

# Weidner & Vink 2010 (A&A 524, A98) initial masses for class V O stars,
# Table 5 (non-rotating) and Table 4 (rotating, 300 km/s) Meynet & Maeder 2003
# models, for the MSH05 class V subtypes above (O3, O4, O5, O5.5, ..., O9.5).
# WV10 define the spectral types with the MSH05 Teff and L, so the matching
# Q0 is the MSH05 one.  Columns: m_ini, -err, +err.
wv10_V_nonrot = np.array([
    [66, 10, 10], [54, 8, 9], [44, 7, 9], [39, 7, 9], [34, 8, 8], [30, 7, 8],
    [27, 6, 8], [24, 5, 8], [22, 5, 7], [20, 5, 6], [19, 5, 5], [17, 4, 5]])
wv10_V_rot = np.array([
    [67, 9, 9], [56, 8, 7], [45, 7, 8], [40, 7, 8], [35, 7, 6], [31, 7, 6],
    [28, 6, 8], [25, 5, 7], [23, 6, 6], [21, 6, 5], [19, 5, 5], [18, 5, 4]])
assert wv10_V_nonrot.shape == wv10_V_rot.shape == (msh_V.shape[0], 3)


# TLUSTY solar-composition Lyman-continuum surface fluxes, log q0
# [photons s^-1 cm^-2], the atmospheres used by CB19 for OB stars.
# OSTAR2002 (Lanz & Hubeny 2003, ApJS 146, 417), Table 4, "1." (solar)
# column, Teff >= 32500 K: rows are [Teff, log g, log q0].
ostar2002 = np.array([
    [32500, 3.25, 23.82], [32500, 3.50, 23.70], [32500, 3.75, 23.60],
    [32500, 4.00, 23.50], [32500, 4.25, 23.41], [32500, 4.50, 23.33],
    [32500, 4.75, 23.26], [35000, 3.25, 24.08], [35000, 3.50, 23.98],
    [35000, 3.75, 23.90], [35000, 4.00, 23.84], [35000, 4.25, 23.78],
    [35000, 4.50, 23.72], [35000, 4.75, 23.67], [37500, 3.50, 24.20],
    [37500, 3.75, 24.13], [37500, 4.00, 24.08], [37500, 4.25, 24.04],
    [37500, 4.50, 24.00], [37500, 4.75, 23.97], [40000, 3.50, 24.38],
    [40000, 3.75, 24.32], [40000, 4.00, 24.28], [40000, 4.25, 24.24],
    [40000, 4.50, 24.21], [40000, 4.75, 24.19], [42500, 3.75, 24.48],
    [42500, 4.00, 24.44], [42500, 4.25, 24.41], [42500, 4.50, 24.39],
    [42500, 4.75, 24.37], [45000, 3.75, 24.62], [45000, 4.00, 24.58],
    [45000, 4.25, 24.56], [45000, 4.50, 24.54], [45000, 4.75, 24.52],
    [47500, 3.75, 24.74], [47500, 4.00, 24.71], [47500, 4.25, 24.69],
    [47500, 4.50, 24.67], [47500, 4.75, 24.66], [50000, 4.00, 24.82],
    [50000, 4.25, 24.80], [50000, 4.50, 24.79], [50000, 4.75, 24.78],
    [52500, 4.00, 24.92], [52500, 4.25, 24.90], [52500, 4.50, 24.89],
    [52500, 4.75, 24.88], [55000, 4.00, 25.01], [55000, 4.25, 24.99],
    [55000, 4.50, 24.98], [55000, 4.75, 24.97]])
assert ostar2002.shape == (53, 3)
# BSTAR2006 (Lanz & Hubeny 2007, ApJS 169, 83), Table 4 (solar), Teff <=
# 30000 K, at log g = 4 and 3.  BSTAR2006 is used where the grids overlap.
bstar2006_teff = np.array([30000, 29000, 28000, 27000, 26000, 25000, 24000,
                           23000, 22000, 21000, 20000, 19000, 18000, 17000,
                           16000, 15000.])
bstar2006_g4 = np.array([22.90, 22.63, 22.35, 22.06, 21.76, 21.44, 21.12,
                         20.81, 20.51, 20.21, 19.90, 19.59, 19.26, 18.92,
                         18.57, 18.20])
bstar2006_g3 = np.array([23.62, 23.45, 23.25, 22.99, 22.66, 22.25, 21.82,
                         21.40, 20.95, 20.54, 20.16, 19.82, 19.47, 19.11,
                         18.74, 18.35])

ekstrom = get_ekstrom_tracks()
parsec = get_parsec_tracks()

mgrid = np.logspace(np.log10(8), np.log10(120), 300)


def stars_at(tracks, age):
    """Teff [K], log g [cgs] and log R [Rsun] on ``mgrid`` at ``age``."""
    return _stars_at(tracks, age, mgrid)


# ---------------------------------------------------------------------------
# q0(Teff [, log g]) for each calibration
# ---------------------------------------------------------------------------


def _interp_extrap(x, xp, fp):
    """Linear interpolation; linear extrapolation from the two end points."""
    o = np.argsort(xp)
    xp, fp = np.asarray(xp)[o], np.asarray(fp)[o]
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y


OK, EXTRAP_LOGG, EXTRAP_TEFF = 0, 1, 2


def q0_1d(teff_tab, logq_tab):
    """q0 depends on Teff only (logg ignored)."""
    def func(teff, logg):
        lq = _interp_extrap(teff, teff_tab, logq_tab)
        inT = (teff >= teff_tab.min()) & (teff <= teff_tab.max())
        return lq, np.where(inT, OK, EXTRAP_TEFF)
    return func


def q0_2d(sequences):
    """q0(Teff, log g) from several luminosity-class sequences, each given as
    (Teff, logg, logq).  Interpolate in Teff along each sequence, then
    linearly in log g between the sequences at that Teff.  Returns a status
    code per point: OK, EXTRAP_LOGG (log g outside the span of the sequences
    at that Teff; extrapolated linearly in log g) or EXTRAP_TEFF (Teff
    outside the class V range; extrapolated linearly in Teff)."""
    def func(teff, logg):
        lqs = np.array([_interp_extrap(teff, s[0], s[2]) for s in sequences])
        gs = np.array([np.interp(teff, np.sort(s[0]), s[1][np.argsort(s[0])])
                       for s in sequences])
        lq = np.empty_like(teff)
        status = np.full(teff.shape, OK)
        for i in range(teff.size):
            o = np.argsort(gs[:, i])
            g, q = gs[o, i], lqs[o, i]
            if logg[i] < g[0] or logg[i] > g[-1]:
                status[i] = EXTRAP_LOGG
                j = 0 if logg[i] < g[0] else -2
                lq[i] = q[j] + (logg[i] - g[j]) * (q[j + 1] - q[j]) / (g[j + 1] - g[j])
            else:
                lq[i] = np.interp(logg[i], g, q)
        tV = sequences[0][0]
        status[(teff < tV.min()) | (teff > tV.max())] = EXTRAP_TEFF
        return lq, status
    return func


def q0_tlusty():
    """q0(Teff, log g) on the TLUSTY grid: at each Teff node, linear in log g
    (linear extrapolation beyond the node's log g range, flagged
    EXTRAP_LOGG); then linear in Teff between nodes (linear extrapolation
    outside 15-55 kK, flagged EXTRAP_TEFF)."""
    nodes = {}
    for teff, g, q in ostar2002:
        nodes.setdefault(teff, []).append((g, q))
    for teff, q4, q3 in zip(bstar2006_teff, bstar2006_g4, bstar2006_g3):
        nodes[teff] = [(3.0, q3), (4.0, q4)]
    tnodes = np.array(sorted(nodes))

    def at_node(t, g):
        gg, qq = np.array(nodes[t]).T
        j = 0 if g < gg[0] else (len(gg) - 2 if g > gg[-1] else None)
        if j is None:
            return np.interp(g, gg, qq), True
        return qq[j] + (g - gg[j]) * (qq[j + 1] - qq[j]) / (gg[j + 1] - gg[j]), False

    def func(teff, logg):
        lq = np.empty(teff.shape)
        status = np.full(teff.shape, OK)
        for i, (t, g) in enumerate(zip(teff, logg)):
            j = int(np.clip(np.searchsorted(tnodes, t) - 1, 0, len(tnodes) - 2))
            q1, ok1 = at_node(tnodes[j], g)
            q2, ok2 = at_node(tnodes[j + 1], g)
            lq[i] = q1 + (t - tnodes[j]) * (q2 - q1) / (tnodes[j + 1] - tnodes[j])
            if t < tnodes[0] or t > tnodes[-1]:
                status[i] = EXTRAP_TEFF
            elif not (ok1 and ok2):
                status[i] = EXTRAP_LOGG
        return lq, status
    return func


panagia_logq = panagia_logQ - LOG_4PI_RSUN2 - 2 * panagia_logR

calibrations = {
    'Panagia 1973': dict(
        q0=q0_1d(panagia_teff, panagia_logq), color='#257de0', marker='o'),
    'Vacca+ 1996': dict(
        q0=q0_1d(vgs_teff, vgs_logq), color='#f47230', marker='s'),
    'Sternberg+ 2003': dict(
        q0=q0_2d([(s[:, 0], s[:, 1], s[:, 4]) for s in (shp_V, shp_III, shp_I)]),
        color='#00b894', marker='^'),
    'Martins+ 2005': dict(
        q0=q0_2d([(s[:, 0], s[:, 1], s[:, 3]) for s in (msh_V, msh_III, msh_I)]),
        color='#6a4ce2', marker='D'),
}
for cal in calibrations.values():
    cal['tracks'] = ekstrom
CB19_COLOR = '#191919'
CB19_NAME = 'CB19 rebuilt (PARSEC + TLUSTY)'
calibrations[CB19_NAME] = dict(q0=q0_tlusty(), tracks=parsec,
                               color=CB19_COLOR, marker='')


def track_Q0(name, age):
    cal = calibrations[name]
    teff, logg, logR = stars_at(cal['tracks'], age)
    lq, status = cal['q0'](teff, logg)
    return lq + LOG_4PI_RSUN2 + 2 * logR, status


STYLES = {OK: dict(ls='-', lw=2),
          EXTRAP_LOGG: dict(ls=':', lw=2, alpha=0.8),
          EXTRAP_TEFF: dict(ls='--', lw=1.5, alpha=0.6)}


def plot_flagged(ax, x, y, status, **kw):
    """Solid inside the grid, dotted for log g-only extrapolation, dashed for
    Teff extrapolation.  ``status`` may also be boolean (True = OK).  Each
    segment is extended by one sample so the line stays continuous."""
    label = kw.pop('label', None)
    status = np.asarray(status)
    if status.dtype == bool:
        status = np.where(status, OK, EXTRAP_TEFF)
    for code, sty in STYLES.items():
        sel = status == code
        sel = sel | np.r_[sel[1:], False]   # extend by one sample
        if sel.any():
            ax.plot(x, np.ma.masked_where(~sel, y), label=label, **sty, **kw)
            label = None


def powerlaw_extension(m, logQ, mlo=8, mhi=150, nend=3):
    """Log-log linear fits to the ``nend`` lowest/highest-mass points, as in
    ``imf.lum``; returns (m_low, Q_low, m_high, Q_high)."""
    o = np.argsort(m)
    lm, lq = np.log10(m[o]), logQ[o]
    mlow = np.logspace(np.log10(mlo), lm[0], 30)
    mhigh = np.logspace(lm[-1], np.log10(mhi), 30)
    plo = np.polyfit(lm[:nend], lq[:nend], 1)
    phi = np.polyfit(lm[-nend:], lq[-nend:], 1)
    return (mlow, np.polyval(plo, np.log10(mlow)),
            mhigh, np.polyval(phi, np.log10(mhigh)))


def style_mass_axis(ax):
    ax.set_xscale('log')
    ax.set_xlim(8, 150)
    ax.set_xticks([8, 10, 15, 20, 30, 50, 70, 100, 150])
    ax.set_xticklabels(['8', '10', '15', '20', '30', '50', '70', '100', '150'])
    ax.minorticks_off()
    ax.grid(color='#e5e5e5', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# Panagia masses from the Ekstrom ZAMS mass-luminosity relation
zams_minis, zams = track_props(ekstrom, 0)
panagia_mass = 10**np.interp(panagia_logL, zams[:, 0], np.log10(zams_minis))

# ---------------------------------------------------------------------------
# Figure 1: ZAMS comparison
# ---------------------------------------------------------------------------

published = [
    # name, mass, logQ, color, marker, linestyle-of-points
    ('Panagia 1973 (M from ZAMS L)', panagia_mass, panagia_logQ,
     '#257de0', 'o'),
    (r'Vacca+ 1996, $M_\mathrm{evol}$', vgs_mevol, vgs_logQ, '#f47230', 's'),
    (r'Vacca+ 1996, $M_\mathrm{spec}$ (imf.lum)', vgs_mspec, vgs_logQ,
     '#f47230', 'x'),
    (r'Sternberg+ 2003, $M_\mathrm{evol}$', shp_V[:, 2], shp_V[:, 3],
     '#00b894', '^'),
    (r'Martins+ 2005, $M_\mathrm{spec}$', msh_V[:, 2], msh_V[:, 4],
     '#6a4ce2', 'D'),
    (r'Martins+ 2005 $Q_0$ at Weidner & Vink 2010 $M_\mathrm{ini}$',
     wv10_V_nonrot[:, 0], msh_V[:, 4], '#c2185b', 'v'),
    ('CB19, W49A Table 3', cb19_mass, cb19_logQ, CB19_COLOR, 'o'),
]
W49A_LABEL = 'CB19, W49A Table 3'

fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 2, height_ratios=[4, 1.5], hspace=0.08, wspace=0.22)
axA = fig.add_subplot(gs[0, 0])
axAc = fig.add_subplot(gs[1, 0], sharex=axA)
axB = fig.add_subplot(gs[0, 1], sharey=axA)
axBr = fig.add_subplot(gs[1, 1], sharex=axB)

for i, (name, m, lq, c, mk) in enumerate(published):
    o = np.argsort(m)
    if 'imf.lum' in name:
        # show what the package actually does for this grid
        mm = np.logspace(np.log10(8), np.log10(150), 400)
        inside = (mm >= m.min()) & (mm <= m.max())
        plot_flagged(axA, mm, lum.lyc_of_star(mm, grid='VGS'), inside,
                     color=c)
        axA.plot(m, lq, mk, color=c, ms=6, mew=1.5, label=name)
    else:
        mlo, qlo, mhi, qhi = powerlaw_extension(m, lq)
        axA.plot(mlo, qlo, '--', color=c, lw=1.5, alpha=0.6)
        axA.plot(mhi, qhi, '--', color=c, lw=1.5, alpha=0.6)
        if name == W49A_LABEL:
            axA.errorbar(m, lq, yerr=cb19_err, fmt='o', color=c, ms=3,
                         elinewidth=1, capsize=0, label=name, zorder=3)
        elif 'Weidner' in name:
            axA.plot(m[o], lq[o], '-', marker=mk, color=c, lw=2, ms=6,
                     mec='white', mew=0.8, label=name + ' (non-rot.)')
            axA.plot(wv10_V_rot[:, 0], lq, ls='', marker=mk, mfc='none',
                     color=c, ms=6, mew=1.2, label='    ... rotating')
        else:
            axA.plot(m[o], lq[o], '-', marker=mk, color=c, lw=2, ms=6,
                     mec='white', mew=0.8, label=name)
# the rebuilt CB19 ZAMS relation on its own (PARSEC) mass scale
lQ, st = track_Q0(CB19_NAME, 0)
plot_flagged(axA, mgrid, lQ, st, color=CB19_COLOR, label=CB19_NAME)


def draw_coverage(ax, xlabel=r'Stellar mass [M$_\odot$]'):
    """Strip showing the tabulated (published) mass range of each
    calibration; outside it, Q0(M) is extrapolated."""
    for i, (name, m, lq, c, mk) in enumerate(published):
        ax.plot([m.min(), m.max()], [i, i], '-', color=c, lw=5,
                solid_capstyle='round')
    ax.set_yticks(range(len(published)))
    ax.set_yticklabels(['Panagia', r'VGS $M_\mathrm{evol}$',
                          r'VGS $M_\mathrm{spec}$', 'SHP03', 'MSH05',
                          'MSH05@WV10', 'CB19 (W49A)'],
                         fontsize=8)
    ax.set_ylim(len(published) - 0.4, -0.6)
    ax.set_xlabel(xlabel)
    # ax.set_title('tabulated mass range (outside = extrapolated)', fontsize=8,
    #               loc='left', color='#666666')
    style_mass_axis(ax)


draw_coverage(axAc)
style_mass_axis(axA)
plt.setp(axA.get_xticklabels(), visible=False)
axA.set_ylabel(r'log $Q_0$ [photons s$^{-1}$]')
axA.set_ylim(43.5, 50.6)
axA.set_title('(a) $M$ as published',  # : each calibration on its own mass scale',
              loc='left', fontsize=10)
handles, labels = axA.get_legend_handles_labels()
handles.append(Line2D([], [], color='#666666', ls='--', lw=1.5))
labels.append('extrapolated (power law / outside grid)')
axA.legend(handles, labels, fontsize=8, loc='lower right', frameon=False)

EXTRAP_HANDLES = [Line2D([], [], color='#666666', **STYLES[EXTRAP_LOGG]),
                  Line2D([], [], color='#666666', **STYLES[EXTRAP_TEFF])]
EXTRAP_LABELS = ['log g outside atmosphere grid',
                 r'$T_\mathrm{eff}$ outside atmosphere grid']

cb19_ref, _ = track_Q0(CB19_NAME, 0)


def draw_common_mass_scale(axB, axBr, prefix='(b) '):
    """ZAMS Q0 of every calibration on a common (track) mass scale, and
    (on ``axBr``, unless it is None) the offset from the rebuilt CB19
    relation."""
    for name, cal in calibrations.items():
        lQ, ok = track_Q0(name, 0)
        plot_flagged(axB, mgrid, lQ, ok, color=cal['color'], label=name)
        if axBr is not None and name != CB19_NAME:
            plot_flagged(axBr, mgrid, lQ - cb19_ref, ok, color=cal['color'])
    axB.errorbar(cb19_mass, cb19_logQ, yerr=cb19_err, fmt='o', ms=3,
                 color=CB19_COLOR, elinewidth=1, capsize=0, zorder=3)
    style_mass_axis(axB)
    plt.setp(axB.get_xticklabels(), visible=False)
    # axB.set_title(prefix + r'Common mass scale: '
    #               r'$q_0(T_\mathrm{eff}, \log g)\times'
    #               r'4\pi R^2$ on the ZAMS' '\n'
    #               r'(Ekstr$\"o$m+ 2012 tracks; PARSEC for CB19)', loc='left',
    #               fontsize=10)
    handles = [Line2D([], [], color=cal['color'], lw=2)
               for cal in calibrations.values()]
    labels = list(calibrations)
    handles += [Line2D([], [], color=CB19_COLOR, ls='', marker='o', ms=3)] + \
        EXTRAP_HANDLES
    labels += [W49A_LABEL] + EXTRAP_LABELS
    axB.legend(handles, labels, fontsize=8, loc='lower right', frameon=False)
    if axBr is None:
        return
    inr = cb19_mass <= mgrid[-1]
    axBr.errorbar(cb19_mass[inr],
                  cb19_logQ[inr] - np.interp(cb19_mass[inr], mgrid, cb19_ref),
                  yerr=cb19_err[inr], fmt='o', ms=3, color=CB19_COLOR,
                  elinewidth=1, capsize=0, zorder=3)
    axBr.axhline(0, color=CB19_COLOR, lw=1)
    style_mass_axis(axBr)
    axBr.set_ylabel(r'$\Delta$ vs CB19 [dex]', fontsize=9)
    axBr.set_ylim(-1.2, 1.2)
    axBr.set_xlabel(r'Initial stellar mass [M$_\odot$]')


draw_common_mass_scale(axB, axBr)

fig.savefig('q0_vs_mass_zams.png', dpi=150, bbox_inches='tight')
fig.savefig('q0_vs_mass_zams.pdf', bbox_inches='tight')

# Figure 1 without panel (a) or the Delta panel: the common-mass-scale panel
# and the tabulated mass-range strip, stacked vertically
fig1v, (axV, axVc) = plt.subplots(
    2, 1, figsize=(6.5, 8), sharex=True,
    gridspec_kw=dict(height_ratios=[3, 1.4], hspace=0.08))
draw_common_mass_scale(axV, None, prefix='')
draw_coverage(axVc, xlabel=r'Initial stellar mass [M$_\odot$]')
axV.set_ylabel(r'log $Q_0$ [photons s$^{-1}$]')
axV.set_ylim(43.5, 50.6)
fig1v.savefig('q0_vs_mass_zams_common.png', dpi=150, bbox_inches='tight')
fig1v.savefig('q0_vs_mass_zams_common.pdf', bbox_inches='tight')

# ---------------------------------------------------------------------------
# Figure 2: age dependence along the tracks
# ---------------------------------------------------------------------------

ages = [0, 1e6, 2e6]
age_titles = ['ZAMS (0 Myr)', '1 Myr after ZAMS', '2 Myr after ZAMS']

fig2, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True,
                          gridspec_kw=dict(height_ratios=[3, 1.6],
                                           hspace=0.12, wspace=0.12))
zams_Q0 = {name: track_Q0(name, 0)[0] for name in calibrations}
for j, (age, title) in enumerate(zip(ages, age_titles)):
    ax, axd = axes[0, j], axes[1, j]
    for name, cal in calibrations.items():
        lQ, ok = track_Q0(name, age)
        plot_flagged(ax, mgrid, lQ, ok, color=cal['color'], label=name)
        if age > 0:
            plot_flagged(axd, mgrid, lQ - zams_Q0[name], ok,
                         color=cal['color'])
    if age == 0:
        ax.errorbar(cb19_mass, cb19_logQ, yerr=cb19_err, fmt='o', ms=3,
                    color=CB19_COLOR, elinewidth=1, capsize=0, zorder=3,
                    label=W49A_LABEL)
    else:
        axd.axhline(0, color='#999999', lw=0.8)
        axd.set_title(r'$\Delta\log Q_0$ at ' + title.split()[0] +
                      ' Myr vs. the same calibration on the ZAMS',
                      loc='left', fontsize=9)
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold')
    ax.set_ylim(44, 50.6)
    axd.set_ylim(-0.45, 0.2)
    axd.set_xlabel(r'Initial mass [M$_\odot$]')
    for a in (ax, axd):
        style_mass_axis(a)
        a.set_xticks([8, 10, 20, 30, 50, 100])
        a.set_xticklabels(['8', '10', '20', '30', '50', '100'])
        a.set_xlim(8, 125)
    if j > 0:
        plt.setp(ax.get_yticklabels(), visible=False)
        if j > 1:
            plt.setp(axd.get_yticklabels(), visible=False)

# bottom left: what drives the change -- the tracks themselves
axt = axes[1, 0]
axt.set_ylim(-0.25, 0.15)
for tracks, ls, tname in ((ekstrom, '-', r'Ekstr$\"o$m'),
                          (parsec, '--', 'PARSEC')):
    t0, g0, r0 = stars_at(tracks, 0)
    for age, c in ((1e6, '#9ec5f0'), (2e6, '#0b3f7a')):
        t, g, r = stars_at(tracks, age)
        axt.plot(mgrid, np.log10(t / t0), ls, color=c, lw=1.5)
        axt.plot(mgrid, (2 * r + 4 * np.log10(t)) - (2 * r0 + 4 *
                 np.log10(t0)), ls, color=c, lw=1.5, alpha=0.5)
axt.axhline(0, color='#999999', lw=0.8)
axt.text(9, 0.09, r'$\Delta\log L$', fontsize=9, color='#555555')
axt.text(9, -0.1, r'$\Delta\log T_\mathrm{eff}$', fontsize=9,
         color='#555555')
axt.set_title(r'Track change since ZAMS ($\Delta\log L$ faint, '
              r'$\Delta\log T_\mathrm{eff}$ strong)', loc='left', fontsize=9)
axt.legend([Line2D([], [], color='#9ec5f0', lw=1.5),
            Line2D([], [], color='#0b3f7a', lw=1.5),
            Line2D([], [], color='#666666', ls='-', lw=1.5),
            Line2D([], [], color='#666666', ls='--', lw=1.5)],
           ['1 Myr', '2 Myr', r'Ekstr$\"o$m+ 2012', 'PARSEC v1.2S'],
           fontsize=7.5, loc='lower left', frameon=False, ncol=2)
axt.set_ylabel('[dex]')
axes[0, 0].set_ylabel(r'log $Q_0$ [photons s$^{-1}$]')

handles = [Line2D([], [], color=cal['color'], lw=2)
           for cal in calibrations.values()]
handles += [Line2D([], [], color=CB19_COLOR, ls='', marker='o', ms=3)] + \
    EXTRAP_HANDLES
labels = list(calibrations) + [W49A_LABEL + ' (ZAMS)'] + EXTRAP_LABELS
axes[0, 2].legend(handles, labels, fontsize=8, loc='lower right',
                  frameon=False)
fig2.suptitle(r'$Q_0 = 4\pi R^2 q_0(T_\mathrm{eff}, \log g)$ at fixed '
              r'initial mass, evaluated along Ekstr$\"o$m+ 2012 tracks '
              '(Z=0.014, non-rotating); PARSEC v1.2S (Z=0.017) for CB19',
              x=0.125, ha='left', y=0.98, fontsize=11)
fig2.savefig('q0_vs_mass_age.png', dpi=150, bbox_inches='tight')
fig2.savefig('q0_vs_mass_age.pdf', bbox_inches='tight')

# check of the CB19 rebuild against W49A Table 3
cb_teff, cb_logg, cb_logR = stars_at(parsec, 0)
inr = cb19_mass <= mgrid[-1]
dQ = cb19_logQ[inr] - np.interp(cb19_mass[inr], mgrid, cb19_ref)
_, pz = track_props(parsec, 0)
dL = cb19_logL[inr] - np.interp(np.log10(cb19_mass[inr]),
                                np.log10(sorted(parsec)), pz[:, 0])
print('W49A Table 3 minus CB19 rebuild: dlogQ0 median %.3f, range %.3f..%.3f;'
      ' dlogL median %.3f, range %.3f..%.3f' % (np.median(dQ), dQ.min(),
                                                dQ.max(), np.median(dL),
                                                dL.min(), dL.max()))

# print a short numerical summary
print('log Q0 on the ZAMS / at 2 Myr (track-based):')
for m in (10, 15, 20, 30, 50, 85, 120):
    i = np.argmin(np.abs(mgrid - m))
    row = [f'{m:4d} Msun']
    for name in calibrations:
        q0, s0 = track_Q0(name, 0)
        q2, s2 = track_Q0(name, 2e6)
        row.append(f'{name.split()[0][:7]:>7s} {q0[i]:.2f}{" gT"[s0[i]]}'
                   f'/{q2[i]:.2f}{" gT"[s2[i]]}')
    print('  '.join(row))
print('(g = log g extrapolated, T = Teff extrapolated)')
