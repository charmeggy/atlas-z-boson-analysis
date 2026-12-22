"""
Functions shared by the Z boson notebooks (ATLAS Open Data, 4-lepton files).

Energies and momenta are stored in MeV in the ROOT files.
Invariant masses are returned in GeV.
"""

import awkward as ak
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import uproot
from scipy.optimize import curve_fit

plt.style.use(hep.style.ATLAS)

Z_MASS = 91.19    # GeV, PDG value

# Particle codes used in the lep_type branch
ELECTRON = 11
MUON = 13

# Same binning in every plot, so that the channels can be compared
BINS = np.arange(50, 121, 2)    # 2 GeV bins from 50 to 120 GeV


def load_data(filename):
    """Read the lepton variables from the ROOT file."""
    names = ["pt", "eta", "phi", "E", "charge", "type"]
    with uproot.open(filename) as file:
        tree = file["mini"]
        # Each event can have a different number of leptons, so these are
        # awkward arrays (lists of different length) and not numpy arrays
        return {name: tree["lep_" + name].array() for name in names}


def select_events(data, lepton_type):
    """Keep events with 4 leptons of the given type and zero total charge."""
    four_leptons = ak.num(data["pt"]) == 4
    same_type = ak.all(data["type"] == lepton_type, axis=1)
    neutral = ak.sum(data["charge"], axis=1) == 0

    mask = four_leptons & same_type & neutral
    return {name: values[mask] for name, values in data.items()}


def apply_cuts(data, pt_min=25000, eta_max=2.5):
    """Keep only leptons with pT > pt_min (in MeV) and |eta| < eta_max."""
    # The cut is applied lepton by lepton. Asking all 4 leptons to pass it
    # removes almost every event, because usually two of them have low pT.
    good = (data["pt"] > pt_min) & (abs(data["eta"]) < eta_max)
    return {name: values[good] for name, values in data.items()}


def invariant_masses(data):
    """Invariant mass (GeV) of all the opposite-charge pairs."""
    # From (pT, eta, phi) to cartesian components
    leptons = ak.zip({
        "px": data["pt"] * np.cos(data["phi"]),
        "py": data["pt"] * np.sin(data["phi"]),
        "pz": data["pt"] * np.sinh(data["eta"]),
        "E": data["E"],
        "charge": data["charge"],
    })

    # All possible pairs inside each event: 6 with 4 leptons,
    # and 4 of them have opposite charge
    l1, l2 = ak.unzip(ak.combinations(leptons, 2))
    opposite = l1.charge * l2.charge < 0
    l1, l2 = l1[opposite], l2[opposite]

    # m^2 = E^2 - p^2 for the sum of the two four-momenta
    m2 = ((l1.E + l2.E)**2 - (l1.px + l2.px)**2
          - (l1.py + l2.py)**2 - (l1.pz + l2.pz)**2)

    # Rounding can give a tiny negative m2, so it is set to 0 before the root
    m = np.sqrt(np.maximum(m2, 0)) / 1000    # MeV -> GeV
    return ak.to_numpy(ak.flatten(m))


def peak(m, height, mean, sigma, slope, const):
    """Gaussian (Z peak) on top of a straight line (background)."""
    return height * np.exp(-(m - mean)**2 / (2 * sigma**2)) + slope * (m - Z_MASS) + const


def fit_peak(masses, low=75, high=105):
    """Fit the Z peak between low and high (GeV). Returns parameters and errors."""
    counts, _ = np.histogram(masses, bins=BINS)
    centers = (BINS[:-1] + BINS[1:]) / 2

    # Only the region around the peak, where a straight line
    # is a reasonable description of the background
    window = (centers > low) & (centers < high)
    x, y = centers[window], counts[window]

    # Poisson error of each bin. Empty bins get 1 to avoid dividing by zero
    errors = np.sqrt(np.maximum(y, 1))

    start = [y.max(), Z_MASS, 3, 0, 2]    # initial guess for the fit
    params, cov = curve_fit(peak, x, y, p0=start, sigma=errors, absolute_sigma=True)
    return params, np.sqrt(np.diag(cov))


def plot_masses(ax, masses, params, errors, label, color="black"):
    """Draw the mass histogram with its error bars and the fitted curve."""
    counts, _ = np.histogram(masses, bins=BINS)
    centers = (BINS[:-1] + BINS[1:]) / 2
    ax.errorbar(centers, counts, yerr=np.sqrt(counts), xerr=1, fmt="o",
                markersize=4, color=color, label=label)

    m = np.linspace(75, 105, 300)
    ax.plot(m, peak(m, *params), color=color,
            label=f"Fit: {params[1]:.1f} ± {errors[1]:.1f} GeV")
    ax.axvline(Z_MASS, color="gray", linestyle=":", label=f"PDG: {Z_MASS:.1f} GeV")

    ax.set_xlim(50, 120)
    ax.set_ylim(0, 1.8 * counts.max())    # free space for the labels
    ax.set_xlabel(r"$m_{\ell\ell}$ [GeV]")
    ax.set_ylabel("Pairs / 2 GeV")
    ax.legend(loc="upper right", fontsize="x-small")
    ax.text(0.04, 0.95, "ATLAS Open Data\nSimulation, 13 TeV",
            transform=ax.transAxes, va="top", fontsize="small")
