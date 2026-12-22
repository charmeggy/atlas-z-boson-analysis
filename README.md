# Z boson reconstruction with ATLAS Open Data

Python analysis of simulated ATLAS Open Data (13 TeV). It reconstructs the Z boson peak from the invariant mass of opposite-charge lepton pairs, in events with four muons or four electrons.

## Results

Gaussian plus linear background fit (statistical uncertainties only):

| Channel | Events | Pairs | Fitted mass (GeV) |
|---|---|---|---|
| Z → μ⁺μ⁻ | 112 | 448 | 90.92 ± 0.37 |
| Z → e⁺e⁻ | 86 | 344 | 89.76 ± 0.57 |
| Combined | 198 | 792 | 90.59 ± 0.32 |

PDG value: 91.19 GeV. All opposite-charge pairs are used, so pairs from the same event are not independent.

## How to run

1. Install the libraries: `pip install uproot awkward mplhep numpy scipy matplotlib notebook`
2. Download `mc_361107.Zmumu.4lep.root` and `mc_361106.Zee.4lep.root` from ATLAS Open Data (opendata.atlas.cern) into a `data/` folder.
3. Open the notebooks in `Exercici_1` and `Exercici_2`.

## Next steps

- Study the effect of kinematic cuts
- Extend the analysis to H → ZZ → 4ℓ

## About this project

This is a learning project. I used an AI assistant to suggest the exercises, to help me write and improve the code, and to understand the parts that were new to me.

Author: Nedal Bensalah, Physics student, University of Barcelona
