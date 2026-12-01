#!/usr/bin/env python
"""1D spectra binned from the particle files.

The spectra panel can show the spectra Tristan saves, or bin its own from the
particles, which works when no spectra were saved and can be restricted to the
particles in the zoomed 2D view. From particles a spectrum can be taken of any
of QUANTITIES, recorded in the panel's 'spect_quantity' param:

    'momentum' -- |u| = gamma*beta, shown as p^4 f(p), as the saved spectra are
    'energy'   -- gamma - 1, shown as E dN/dE / N, as the saved spectra are
    'gamma'    -- the Lorentz factor, shown as gamma dN/dgamma / N
    'beta'     -- |v|/c, shown as dN/dbeta / N
    'ux', ... 'betaz' -- a component of the four- or three-velocity, shown as
                  dN/dq / N

The momentum and energy spectra are binned in gamma - 1 and handed back in the
same form the saved spectra are loaded in, so the fits and measurements the
panel makes of those work on either.

Nothing here depends on Tk.
"""
import numpy as np

import phase_space

QUANTITIES = ('momentum', 'energy', 'gamma', 'beta',
              'ux', 'uy', 'uz', 'betax', 'betay', 'betaz')

# The quantities the saved spectra hold.
FILE_QUANTITIES = ('momentum', 'energy')

# Binned logarithmically and shown on a log axis. The others can be negative,
# or are bounded (|beta| < 1), so they are binned linearly.
LOG_QUANTITIES = ('momentum', 'energy', 'gamma')

DISPLAY_NAMES = {'momentum': 'Momentum  |γβ|',
                 'energy': 'Energy  γ−1',
                 'gamma': 'γ',
                 'beta': '|β| = |v|/c',
                 'ux': 'ux = γβx',
                 'uy': 'uy = γβy',
                 'uz': 'uz = γβz',
                 'betax': 'βx = vx/c',
                 'betay': 'βy = vy/c',
                 'betaz': 'βz = vz/c'}


def spectrum_quantity(get_param, from_particles=True):
    """The quantity a spectra panel shows.

    'spect_quantity' is None in views saved before it existed, which only knew
    'spectral_type' (0 momentum, 1 energy). The saved spectra only hold those
    two, so any other choice falls back to 'spectral_type' when the panel
    shows them.
    """
    try:
        quantity = get_param('spect_quantity')
    except KeyError:
        quantity = None
    allowed = QUANTITIES if from_particles else FILE_QUANTITIES
    if quantity in allowed:
        return quantity
    return FILE_QUANTITIES[1 if get_param('spectral_type') == 1 else 0]


def is_log(quantity):
    return quantity in LOG_QUANTITIES


def values_of(quantities, quantity):
    """The value of `quantity` for each particle.

    `quantities` is a phase_space.ParticleQuantities. 'momentum' and 'energy'
    are both given as gamma - 1, the variable they are binned in.
    """
    if quantity in ('momentum', 'energy'):
        ux, uy, uz = (quantities(q) for q in ('ux', 'uy', 'uz'))
        u2 = ux**2 + uy**2 + uz**2
        if quantities.boost is None:
            # u^2/(gamma + 1) keeps the precision gamma - 1 loses for slow particles.
            return u2 / (np.sqrt(1 + u2) + 1)
        return quantities('gamma') - 1
    if quantity == 'beta':
        ux, uy, uz = (quantities(q) for q in ('ux', 'uy', 'uz'))
        return np.sqrt(ux**2 + uy**2 + uz**2) / quantities('gamma')
    return quantities(quantity)


def bin_edges(samples, n_bins, log):
    """The edges of `n_bins` bins spanning every value in `samples`.

    `samples` is a list of arrays, one per species, so the species share their
    bins and can be drawn as a pair of lines against one set of centres.
    """
    n_bins = max(int(n_bins), 1)
    values = [np.asarray(v, dtype=float) for v in samples]
    values = np.concatenate(values) if values else np.empty(0)
    values = values[np.isfinite(values)]
    if log:
        values = values[values > 0]
        if len(values) == 0:
            return np.logspace(-3, 3, n_bins + 1)
        low, high = values.min(), values.max()
        if high <= low * (1 + 1E-6):
            low, high = low / 2, high * 2
        edges = np.logspace(np.log10(low), np.log10(high), n_bins + 1)
        # Rounding can leave the extreme particles just outside the bins.
        edges[0], edges[-1] = low, high
        return edges
    low, high = phase_space.data_range(values)
    return np.linspace(low, high, n_bins + 1)


def bin_centres(edges, log):
    if log:
        return np.sqrt(edges[1:] * edges[:-1])
    return 0.5 * (edges[1:] + edges[:-1])


def density(values, edges, scale):
    """dN/dq of `values` over the bins `edges`, times `scale`.

    Returns (dN/dq, number of particles binned). A particle on the last edge is
    counted in the last bin.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, bins=edges)
    return counts * scale / np.diff(edges), int(counts.sum())


def energy_spectrum(dnde, gamma):
    """The saved spectra's (edist, momdist) from dN/dE.

    `gamma` is the bin centres in gamma - 1 (the saved spectra call it gamma
    too). edist is E dN/dE, and momdist is p^4 f(p), where f is the
    distribution in momentum space: f(p) = (dN/dE)/(4 pi p (gamma + 1)).
    """
    momentum = np.sqrt((gamma + 1)**2 - 1)
    edist = gamma * dnde
    momdist = dnde / (4 * np.pi * momentum) / (gamma + 1) * momentum**4
    return edist, momdist


def axis_labels(quantity, boosted=False):
    """The (x label, y label) of a spectrum of `quantity`."""
    p = r'\prime' if boosted else ''
    if quantity == 'momentum':
        return rf'$\gamma{p}\beta{p}$', r'$p^4f(p)$'
    if quantity == 'energy':
        return rf'$\gamma{p}-1$', r'$E(dn/dE)/n$'
    if quantity == 'gamma':
        return rf'$\gamma{p}$', rf'$\gamma{p}\,(dn/d\gamma{p})/n$'
    if quantity == 'beta':
        return rf'$|\beta{p}|$', rf'$(dn/d|\beta{p}|)/n$'
    comp = quantity[-1]
    if quantity.startswith('beta'):
        sym = rf'\beta{p}_{comp}'
    else:
        sym = rf'\gamma{p}\beta{p}_{comp}'
    return f'${sym}$', rf'$(dn/d{sym})/n$'
