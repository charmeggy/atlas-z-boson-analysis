"""
Functions I use in the two Z boson notebooks.

Careful with the units: the ROOT files are in MeV, but the masses are in GeV.
"""

import logging

import awkward as ak
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import uproot
from scipy.optimize import curve_fit

plt.style.use(hep.style.ATLAS)
# Without this I get a font warning for the square root (it does nothing bad)
logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)

Z_MASS = 91.19    # GeV, the accepted value (from the PDG)

# Numbers used in the data to say which particle it is
ELECTRON = 11
MUON = 13

# Same bins in all the plots, so I can compare them
BINS = np.arange(50, 121, 2)    # from 50 to 120 GeV, every 2 GeV


def load_data(filename):
    """Open the ROOT file and get the info of the leptons."""
    names = ["pt", "eta", "phi", "E", "charge", "type"]
    with uproot.open(filename) as file:
        tree = file["mini"]
        # Not all events have the same number of leptons, so numpy arrays
        # don't work here. Awkward arrays can have rows of different length
        return {name: tree["lep_" + name].array() for name in names}


def select_events(data, lepton_type):
    """Keep only events with 4 muons (or 4 electrons) and total charge 0."""
    four_leptons = ak.num(data["pt"]) == 4
    same_type = ak.all(data["type"] == lepton_type, axis=1)
    neutral = ak.sum(data["charge"], axis=1) == 0

    # An event has to pass the three conditions
    mask = four_leptons & same_type & neutral
    return {name: values[mask] for name, values in data.items()}


def apply_cuts(data, pt_min=25000, eta_max=2.5):
    """Remove leptons with low pT (in MeV) or too close to the beam (high eta)."""
    # I check each lepton separately. If I ask all 4 to pass the cut,
    # I lose almost all the events, because two of them usually have low pT
    good = (data["pt"] > pt_min) & (abs(data["eta"]) < eta_max)
    return {name: values[good] for name, values in data.items()}


def invariant_masses(data):
    """Get the mass (in GeV) of every pair with opposite charges."""
    # The data gives pT, eta and phi, but I need px, py and pz
    leptons = ak.zip({
        "px": data["pt"] * np.cos(data["phi"]),
        "py": data["pt"] * np.sin(data["phi"]),
        "pz": data["pt"] * np.sinh(data["eta"]),
        "E": data["E"],
        "charge": data["charge"],
    })

    # Make all the pairs in each event. AB and BA are the same pair,
    # so 4 leptons give 6 pairs. l1 is the first lepton and l2 the second
    l1, l2 = ak.unzip(ak.combinations(leptons, 2))

    # + times - is negative, so this keeps the pairs with opposite charges
    # (4 of the 6). The Z is neutral, so it decays into one + and one -
    opposite = l1.charge * l2.charge < 0
    l1, l2 = l1[opposite], l2[opposite]

    # m^2 = E^2 - p^2, adding the energy and momentum of the two leptons
    m2 = ((l1.E + l2.E)**2 - (l1.px + l2.px)**2
          - (l1.py + l2.py)**2 - (l1.pz + l2.pz)**2)

    # m2 can be a bit below 0 because of rounding, and then the root fails
    m = np.sqrt(np.maximum(m2, 0)) / 1000    # MeV -> GeV
    return ak.to_numpy(ak.flatten(m))


def peak(m, height, mean, sigma, slope, const):
    """Curve for the fit: a Gaussian for the peak plus a line for the background."""
    return height * np.exp(-(m - mean)**2 / (2 * sigma**2)) + slope * (m - Z_MASS) + const


def fit_peak(masses, low=75, high=105):
    """Fit the peak and return the parameters and their errors."""
    counts, _ = np.histogram(masses, bins=BINS)
    centers = (BINS[:-1] + BINS[1:]) / 2

    # Use only the bins near the peak. Far from it the background
    # doesn't look like a straight line
    window = (centers > low) & (centers < high)
    x, y = centers[window], counts[window]

    # We are counting pairs, so the error of each bin is sqrt(N).
    # Empty bins get 1, because the fit divides by the error
    errors = np.sqrt(np.maximum(y, 1))

    start = [y.max(), Z_MASS, 3, 0, 2]    # where the fit starts looking
    params, cov = curve_fit(peak, x, y, p0=start, sigma=errors, absolute_sigma=True)
    return params, np.sqrt(np.diag(cov))


def plot_masses(ax, masses, params, title, color="black"):
    """Plot the masses, the fit and the expected value."""
    counts, _, _ = ax.hist(masses, bins=BINS, histtype="step", color=color,
                           linewidth=2, label="Simulation")

    m = np.linspace(75, 105, 300)
    ax.plot(m, peak(m, *params), color="green", linewidth=2, label="Fit")

    # My result (red) and the accepted value (blue)
    ax.axvline(params[1], color="red", linestyle="--", linewidth=2,
               label=f"Measured: {params[1]:.1f} GeV")
    ax.axvline(Z_MASS, color="blue", linestyle=":", linewidth=2,
               label=f"Expected: {Z_MASS:.1f} GeV")

    style_axes(ax, title, counts.max())


def plot_overlay(ax, masses_mu, masses_e):
    """Plot muons and electrons together to compare them."""
    counts_mu, _, _ = ax.hist(masses_mu, bins=BINS, histtype="step", color="blue",
                              linewidth=2, label=r"$\mu^+\mu^-$")
    ax.hist(masses_e, bins=BINS, histtype="step", color="red",
            linewidth=2, label=r"$e^+e^-$")
    ax.axvline(Z_MASS, color="gray", linestyle=":", linewidth=2,
               label=f"Expected: {Z_MASS:.1f} GeV")

    style_axes(ax, "Channels overlay", counts_mu.max())


def style_axes(ax, title, max_counts):
    """Things that are the same in all the plots: labels, legend, grid..."""
    ax.set_title(title)
    ax.set_xlim(50, 120)
    ax.set_ylim(0, 1.5 * max_counts)    # leave some space for the ATLAS label
    ax.set_xlabel("Invariant Mass [GeV]")
    ax.set_ylabel("Pairs / 2 GeV")
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.8), fontsize="small")
    ax.grid(True, alpha=0.3)

    # data=False writes "Simulation", because these are not real collisions
    hep.atlas.label("Open Data", data=False, ax=ax)
