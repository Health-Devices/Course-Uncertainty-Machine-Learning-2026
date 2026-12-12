# How to use this course

## Follow the chapters in order

The topics build on each other. Part I sets up the Bayesian language used everywhere else, so start there even if some of it is familiar.

Each topic page has the lecture slides (open them in your browser, or expand a *Preview* panel to page through them), the notebooks, and suggested reading. Lectures that have been written up as **book chapters** (so far: [state space models](lectures/04-ssm/index.md), [the Kalman filter](lectures/04-kalman/index.md) and [particle filters](lectures/04-particle/index.md)) also have:

- the slide material as readable text, with derivations in fold-out boxes;
- **computational examples**: short code cells whose results are shown on the page;
- **interactive figures**: move a slider to change a parameter and see the result update. The code behind each figure is hidden; click *Show code cell source* to see it;
- **problems** next to the material they test, and more at the end of each lecture. Try them first; the solutions open with a click.

## Running the notebooks

### In Google Colab (recommended, nothing to install)

Click the ![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg) badge next to a notebook on any topic page. You need a Google account.

- Use **Runtime → Run all** to run the notebook from the top.
- Notebooks that train neural networks or use pretrained vision models (Chapters 6 and 7) run much faster on a GPU: **Runtime → Change runtime type → GPU**.
- Notebooks that need extra packages (for example NumPyro) install them in their first cell.
- Your changes are not saved unless you use **File → Save a copy in Drive**.

### On your own computer

```bash
git clone https://github.com/Health-Devices/Course-Uncertainty-Machine-Learning-2026.git
cd Course-Uncertainty-Machine-Learning-2026
pip install numpy scipy matplotlib seaborn pandas scikit-learn ipywidgets jupyterlab
pip install jax numpyro arviz torch   # needed for Chapters 1, 3, 5 and 6
jupyter lab
```

## Background you will need

- **Probability:** random variables, expectations, conditional probability, Bayes' rule
- **Linear algebra:** matrix products, inverses, eigenvalues. Chapter 3 includes a short primer.
- **Python:** NumPy and Matplotlib basics

For a refresher on the mathematics, the probability chapters of [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) by Simon Prince are a good free resource.
