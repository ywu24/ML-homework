# Homework report

LaTeX source for the 4–6 page report required by `HOMEWORK.md`.

## Compile

From this directory:

```bash
latexmk -pdf main.tex
```

or, without `latexmk`:

```bash
pdflatex main
biber main
pdflatex main
pdflatex main
```

The build reads figures directly from `../src/results/figures/` (see
`\graphicspath` in `main.tex`). Run the Python pipeline before the final build
so the figures match the table:

```bash
cd ..
python src/checks.py
python src/train.py
python src/experiment_c.py
python src/decision_regions.py
cd report
latexmk -pdf main.tex
```

## Structure

```text
report/
├── main.tex                     # preamble, title, abstract, section includes
├── references.bib               # biblatex/biber references
├── README.md
├── sections/
│   ├── 01_introduction.tex      # central question + pre-training prediction
│   ├── 02_experimental_setup.tex# data, preprocessing, models, grids, protocol
│   ├── 03_implementation_checks.tex # Section 4 evidence
│   ├── 04_results.tex           # Experiments A/B/C, decision regions, curves
│   ├── 05_discussion.tex        # answers to the five Section 6 questions
│   ├── 06_conclusion.tex        # answer + limitations + reproducibility
│   └── 07_appendix.tex          # candidate validation table + checklist
└── tables/
    └── results_table.tex        # compact Section 6 results table
```

## Mapping to `HOMEWORK.md`

| Report location | Homework requirement |
|---|---|
| `02_experimental_setup.tex` | Sections 2, 3, 5 (data, models, grids, budget) |
| `03_implementation_checks.tex` | Section 4 (checks before experiments) |
| `04_results.tex` §4.1 + `tables/results_table.tex` | Section 5.1, Section 6.1 |
| `04_results.tex` §4.2 | Section 6.2 (decision regions) |
| `04_results.tex` §4.3 | Section 5.2 (Experiment B) |
| `04_results.tex` §4.4 | Section 5.3, Section 6.3 (curves/timing) |
| `05_discussion.tex` | The five questions at the end of Section 6 |
| `04_results.tex` §4.4 + `07_appendix.tex` | Section 6.4 (implementation evidence) |
| `07_appendix.tex` | Full candidate results + reproducibility |

## Current state

The checked-in skeleton compiles with `latexmk -pdf main.tex` to **6 pages of
body text** (title through conclusion), followed by references and the
appendix. The abstract still contains one visible `\todo{...}` placeholder, and
the author line in `main.tex` must be filled in.

## Before submitting

- Replace every visible `\todo{...}` placeholder with real prose.
- Copy the final numbers from `../src/results/experiment_c_table.csv` into
  `tables/results_table.tex` (values currently reflect the recorded run).
- Confirm the figure PDFs are the latest output of the scripts.
- Check the PDF is 4–6 pages **including figures and tables**; references and
  the appendix may follow.
- If the draft is too long, combine the three decision-region figures into a
  single multi-panel figure and reduce the results table to the selected models
  only. Do not drop the implementation checks or the training curves: both are
  required evidence.
- Update the author/date in `main.tex`.
