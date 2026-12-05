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
| `03_implementation_checks.tex` | Section 4 and Section 6.4 (checks before experiments; implementation evidence) |
| `04_results.tex` §4.1 + `tables/results_table.tex` | Section 5.1, Section 6.1 |
| `04_results.tex` §4.2 | Section 6.2 (decision regions) |
| `04_results.tex` §4.3 | Section 5.2 (Experiment B) |
| `04_results.tex` §4.4 | Section 5.3, Section 6.3 (curves/timing) |
| `05_discussion.tex` | The five questions at the end of Section 6 |
| `07_appendix.tex` | Full candidate results + reproducibility |

## Current state

The report compiles with `latexmk -pdf main.tex` to **six pages of body text**
(title through conclusion), followed by references and the appendix on page 7.
All content is final: the abstract and author line are filled in, the results
table matches `../src/results/experiment_c_table.csv`, and the figures are the
latest output of the scripts.

## Before submitting

- Re-run the pipeline and `latexmk -pdf main.tex` so the figures, table, and
  PDF match the recorded run.
- Check the PDF is 4–6 pages **including figures and tables**; references and
  the appendix may follow. The current body ends on page 6.
- Do not drop the implementation checks or the training curves: both are
  required evidence.
