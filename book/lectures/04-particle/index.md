# 4.3 Particle filters

When the model is nonlinear or the noise is not Gaussian, the posterior has no closed form. Particle filters represent it by a cloud of weighted samples. This part builds the bootstrap filter from importance sampling, explains degeneracy and resampling, and applies the filter to bearings-only tracking.

- **Slides:** [Theory and implementation of particle filters (PDF)](../../../Lec4/Particle_filter_slides.pdf)
- **Notebook:** [Improved particle filters for bearings-only tracking](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec4/bearings_only_particle_filter.ipynb) (opens in Colab)

```{tableofcontents}
```
