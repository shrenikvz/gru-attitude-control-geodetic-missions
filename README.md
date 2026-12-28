# gru-attitude-control-geodetic-missions

This repository replicates the result of the paper "Leveraging Gated Recurrent Units for Iterative Online Precise Attitude Control for Geodetic Missions".

Authors: [Vrushabh Zinage](https://scholar.google.com/citations?user=hyHy9DQAAAAJ&hl=en&oi=ao), [Shrenik Zinage](https://scholar.google.com/citations?user=CuaVvXsAAAAJ&hl=en), [Srinivas Bettadpur](https://scholar.google.com/citations?user=u4E5AboAAAAJ&hl=en&oi=ao), [Efstathios Bakolas](https://scholar.google.com/citations?user=mnXfihQAAAAJ&hl=en&oi=ao).

<p align="center">
  <img src="figures/fig1_schematic.svg" width="850" alt="Three-panel schematic. Panel (a) shows the Earth-centered inertial frame and two satellites on the same orbit; the body frame of one satellite has its X axis pointing at the other satellite and its Z axis pointing at the Earth. Panel (b) shows the PID control loop: capacitive detection feeds the PID controller, which drives an actuator with two DVA blocks. Panel (c) shows the same loop with a compensator Δ(t) added in parallel with the PID controller.">
</p>

**Figure 1 of the paper.** (a) The Earth-centered inertial frame `O_e X_e Y_e Z_e` and the satellite body frame `O_b X_b Y_b Z_b`, with `X_b` along the line of sight to the other satellite. (b) The attitude PID control block in the GRACE-FO satellites ([Kornfeld et al., 2019](https://doi.org/10.2514/1.A34326)). (c) The proposed minimally modified PID controller. A GRU predicts the time-varying disturbance, and its prediction `Δ(t)` is subtracted from the PID output to compensate for it. TikZ source: [`figures/fig1_schematic.tex`](figures/fig1_schematic.tex).

## Code outline

The code is structured as follows:

+ [data](./data): Data for disturbances.
+ [src](./src): Contains the Python codes required to implement the methodology.
+ [figures](./figures): Contains saved figures and the TikZ source of the schematic above.
+ [main](./main.py): Python code that implements the methodology. 

## Installation

Ensure that you have Python 3.8 or later installed on your system.
In addition to the common python packages (`numpy`, `matplotlib`, etc.), you will need to install [jax](https://jax.readthedocs.io/en/latest/index.html) to run the codes.

**Note:** If, while installing `jax` on a Mac with an M1 chip, you run into the error saying something like
```
RuntimeError: This version of jaxlib was built using AVX instructions, which your CPU and/or operating system do not support. You may be able work around this issue by building jaxlib from source.
```
a workaround for now is to install `jax` and `jaxlib` via conda-forge, as mentioned in [this comment](https://github.com/google/jax/issues/5501#issuecomment-1032891169).
```
conda install -c conda-forge jaxlib
conda install -c conda-forge jax
```

To install `equinox` and `optax` libraries type the following in the terminal:

```
pip install equinox
pip install optax
```

The requirements for the Python plotting scripts are (ignoring standard libraries):
+ [matplotlib](https://matplotlib.org)
+ [seaborn](https://seaborn.pydata.org)
+ [texlive](https://tug.org/texlive/) If you are on OS X and using homebrew, then run
    ```
    brew install texlive
    ```
    If for some reason you cannot install texlive, you will need to manually edit the Python plotting scripts and comment out the lines:
    ```
        plt.rcParams['text.latex.preamble']=[r"\usepackage{lmodern}"]
        params = {'text.usetex' : True,
                'font.size' : 9,
                'font.family' : 'lmodern'
                }
    ```

## Reproducing the paper results

**Note:** Due to the variability of the random seed with each execution of the code, the resulting figures may differ slightly from those presented in the paper. We chose not to fix the random seed to avoid a positive results bias, or ``hero'' runs.

## Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{zinage2025leveraging,
  title={Leveraging gated recurrent units for iterative online precise attitude control for geodetic missions},
  author={Zinage, Vrushabh and Zinage, Shrenik and Bettadpur, Srinivas and Bakolas, Efstathios},
  booktitle={AIAA SCITECH 2025 Forum},
  pages={1701},
  year={2025}
}
