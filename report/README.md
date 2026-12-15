# Building the report

The [compiled PDF](../SleepTracker-Report-GitHub.pdf) was built from `project.tex` using pdfLaTeX and Biber with TeX Live 2026. The course files `project.sty` and `watml.sty` are unchanged.

## Local build

With a full TeX Live installation, run the following command in the directory containing `project.tex`.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error project.tex
```

The output is `project.pdf`. To build without latexmk, run `pdflatex project.tex`, then `biber project`, then `pdflatex project.tex` twice.

## Overleaf

Upload the contents of this directory as one ZIP archive. Select `project.tex` as the main document and pdfLaTeX as the compiler. Keep the `fig` directory alongside the main file. The bibliography uses Biber.

## Files

- `project.tex` contains the text, equations, and citations.
- `split-table.tex`, `models.tex`, `quality.tex`, and `transfer.tex` contain Tables 1–4.
- `fig/calibration.png` contains both panels of Figure 1.
- `references.bib` contains the eight cited works.

The main file defines three theorem environments before loading the course macros to avoid a shared-counter error in TeX Live 2026. This leaves the course layout unchanged.
