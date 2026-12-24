# SSLimPy

SSLimPy is a Python package for computing observables for line-intensity mapping (LIM) surveys. It combines cosmological, halo-model, and line-emission calculations with tools for computing LIM power spectra, covariances, and higher-order clustering statistics.

## Installation

SSLimPy requires Python 3.10 or newer. From the repository root, install the base package with:

```bash
pip install .
```

To run the notebooks and produce Fisher forecasts or MCMC analyses, install the optional dependencies with:

```bash
pip install ".[notebooks]"
```

Development and packaging tools can be installed with:

```bash
pip install ".[dev]"
```

## Features

- **Cosmology:** interface to the `CAMB` and `CLASS` Einstein–Boltzmann solvers, including linear and nonlinear matter power spectra, distances, and growth functions.
- **Halo model:** halo mass functions, halo bias models, concentration–mass relations, halo profiles, and halo-model power spectra.
- **Line astrophysics:** line emission parameterized by either halo luminosity functions or mass–luminosity relations, yielding mean line temperatures and luminosity-weighted biases.
- **LIM observables:** redshift-space power spectra with survey window and resolution effects and Alcock–Paczyński distortions, power-spectrum multipoles, Gaussian, non-Gaussian, and super-sample covariances, and higher-order clustering statistics including the perturbation-theory bispectrum and trispectrum.

## Usage and code style

SSLimPy can be used through its classes or through the modules in `SSLimPy.interface`. The `SSLimPy.interface.sslimpy.SSLimPy` class is the main entry point: it initializes the fiducial cosmology, halo model, survey specifications, and astrophysics from parameter dictionaries, and its `compute()` method returns the requested power spectrum and covariance results. Lower-level updates are handled by `SSLimPy.interface.updater`, which reuses previously constructed objects whenever the corresponding parameters are unchanged. For example, changing only halo-model parameters does not require rerunning the Einstein–Boltzmann solver.

Global options that typically remain fixed during a Fisher forecast or MCMC run are stored in `SSLimPy.interface.config.Configuration`. The available defaults and settings are defined in `SSLimPy/interface/config.py`.

Many array-valued calculations are vectorized with NumPy. Outputs preserve the ordering of the input grid dimensions; for example, power-spectrum calculations on `k`, `mu`, and `z` grids return arrays ordered as `(nk, nmu, nz)`, making shapes predictable.

Selected computationally expensive or frequently called routines use Numba just-in-time compilation. Compilation adds a one-time overhead on first call, after which these routines run much faster.

## Paper and notebooks

The code and its applications are presented in Pamuk et al. (2026). The demo notebooks in `notebooks/SSLimPy_Demo_*` showcase cosmology, halo astrophysics, power spectra, covariances, higher-order statistics, and Fisher forecasts. The results presented in the paper can be reproduced with the `notebooks/SSC_of_LIM_*` notebooks.

Some simulation-validation notebooks require external simulation data that are not included in the repository. These files can be provided upon request.

## Citation

If you use SSLimPy in your work, please cite Pamuk et al. (2026):

```bibtex
@ARTICLE{2026arXiv260904488P,
       author = {{Pamuk}, Sefa and {Bernal}, Jos{\'e} Luis and {Moradinezhad Dizgah}, Azadeh},
        title = "{The Super-Sample Covariance of Line-Intensity Mapping Power Spectrum}",
      journal = {arXiv e-prints},
     keywords = {Cosmology and Nongalactic Astrophysics},
         year = 2026,
        month = sep,
          eid = {arXiv:2609.04488},
        pages = {arXiv:2609.04488},
          doi = {10.48550/arXiv.2609.04488},
archivePrefix = {arXiv},
       eprint = {2609.04488},
 primaryClass = {astro-ph.CO},
       adsurl = {https://scixplorer.org/abs/2026arXiv260904488P},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Future plans

- Add voxel intensity distributions (VIDs) for intensity maps as an additional observable.
- Include redshift-space distortions in the super-sample covariance response.
- Add tools for modeling line-interloper contamination in LIM power spectra.

We welcome suggestions for future updates and reports of unexpected behavior. Please open an issue on [GitHub](https://github.com/Sefa76/SSLimPy/issues).
