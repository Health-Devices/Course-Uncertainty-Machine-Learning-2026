# Course website: setup

These files turn the repository into a website built with
[Jupyter Book](https://jupyterbook.org) and hosted free on GitHub Pages.
Your existing `Lec*` folders are used as they are; nothing in them changes.

## Files added

| File | Purpose |
|---|---|
| `_config.yml` | Site title, author, Colab button, settings |
| `_toc.yml` | Table of contents: parts, chapters and the notebooks under each |
| `index.md` | Front page |
| `book/how-to-use.md` | "How to use this course" page |
| `book/chapters/*.md` | One page per topic: slides, Colab notebook links, reading, video slot |
| `book/lectures/04-kalman/*.md` | The Kalman filter lecture as book chapters (text, code, sliders, problems) |
| `book/_lib/bookplot.py`, `book/_lib/kalman.py` | Helper code used by the chapter pages (slider figures, filter functions) |
| `book/images/learning-path.svg` | Learning-path diagram on the front page |
| `book/_static/custom.css` | Small style tweaks |
| `build_book.sh` | Builds the site into `_build/html` |
| `requirements-book.txt` | Packages used to build the site (Jupyter Book, NumPy, SciPy, Plotly) |
| `.github/workflows/deploy-book.yml` | Rebuilds and publishes the site on every push to `master` |
| `.gitignore` | Keeps the `_build` folder out of git |

## Publish (one time)

1. Copy these files into the root of the repository, keeping the folders, and push to `master`.
2. On GitHub, open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. Open the **Actions** tab. When the "Build and deploy course website" run turns green,
   the site is live at
   `https://health-devices.github.io/Course-Uncertainty-Machine-Learning-2026/`

After that, every push to `master` updates the site within a few minutes.

## Unlisted until launch

While the course is being prepared, every page carries a `noindex, nofollow`
tag (set by `myst_html_meta` in `_config.yml`), so search engines will not list
it. The site is still reachable by anyone who has the link. **At launch, delete
the `myst_html_meta` lines from `_config.yml` and push.**

## Everyday edits

- **Add a lecture video:** in the topic page under `book/chapters/`, follow the
  `% VIDEO:` comment (paste the YouTube ID, uncomment the iframe line, delete
  "Video coming soon").
- **Change the course name:** `title:` in `_config.yml` and the heading in `index.md`.

## How the book chapters work

Each chapter in `book/lectures/` is a Markdown file with code cells
(MyST notebook format). The code runs when the site is built, so every number,
figure and slider on the page is computed fresh.

- A normal ` ```{code-cell} ipython3 ` block is shown with its output.
- `:tags: [hide-input]` hides the code behind a "Show code" button but shows
  the result. The slider figures use this.
- `:tags: [remove-cell]` hides the cell completely (imports, setup).
- `:tags: [hide-cell]` collapses code and output (the "Check with code" cells
  next to solutions, so they don't give the answer away).
- Solutions use `:::{dropdown} Solution` ... `:::`.

Slider figures are made with `slider_figure()` from `book/_lib/bookplot.py`:
you give it a list of slider values and a function that draws the figure for
one value. All positions are computed at build time, so the page needs no
Python server.

## Preview on your own computer

```bash
pip install -r requirements-book.txt
bash build_book.sh
# open _build/html/index.html in a browser
```

## Notes

- The lecture notebooks in the `Lec*` folders are linked to Google Colab; they
  are not run or shown on the site.
- When previewing locally after editing only `book/_lib/*.py`, run
  `jupyter-book build . --all` so the chapters are re-run. GitHub always builds
  from scratch.
