# Reliability of stochastic flow networks with fuzzy cost and fuzzy carbon emission: Monte Carlo alpha-cut approach

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25739685.svg)](https://doi.org/10.5281/zenodo.25739685)

Code, input data and raw results for the manuscript
*Reliability Evaluation of Stochastic Flow Networks with Fuzzy Cost and Fuzzy
Carbon Emission Constraints: A Monte Carlo alpha-Cut Approach*.

Authors: Ding-Hsiang Huang, Chih-Yuan Chu and Ping-Chen Chang.
The manuscript was submitted to *Computer Modeling in Engineering & Sciences* (CMES).

## Contents

| Path | Content |
|---|---|
| `code/network.py` | Triangular and trapezoidal fuzzy numbers, the network class (probability tables), and all networks: bridge, grid, the example of Section 5 and the corridor of Section 6 (which can be lengthened to any number of legs). All input data of the example and of the case study are defined here. |
| `code/fuzzy.py` | Alpha-cuts and defuzzification (GMIR; centre of area and unweighted mean for comparison) |
| `code/exact.py` | Enumeration of d-MPs, RSDP, exact reliability bounds at every alpha-cut level |
| `code/mc.py` | Monte Carlo alpha-cut algorithm (integer feasibility programs solved with Gurobi): path-based and arc-based programs, dependent capacity sampling, non-fuzzy Monte Carlo |
| `code/demo_example.py` | All numbers, tables and figures of Section 5 |
| `code/check_consistency.py` | Independent recomputation of the example by enumerating all 240,000 capacity states |
| `code/case_study.py` | All numbers, tables and figures of Section 6 |
| `code/revision_experiments.py` | Experiments of Section 7 and of Remark 1 (dependence, spreads and shapes, grids and defuzzification, scalability, non-fuzzy comparison) |
| `code/revision_tables.py` | Turns `results/r1_*.csv` into the table rows and number macros of the manuscript |
| `code/revision2_experiments.py` | Run time of the path-based and the arc-based program on the base corridor, the 6-leg corridor and two grids with 112 arcs each (Section 7.3, Table 19) |
| `code/revision2_tables.py` | Turns `results/r2_*.csv` into the rows and number macros of Table 19 |
| `code/smoke_test.py` | 15 tests on small networks |
| `code/academic_plots_style.py` | Matplotlib style of the figures |
| `results/` | Raw results written by the scripts (`demo_*.csv`: Section 5; `case_*.csv`: Section 6; `r1_*.csv`: Section 7 and Remark 1; `r2_*.csv`: Table 19) |

## Requirements

Python 3.13 with the packages in `requirements.txt`. The feasibility programs
are solved with Gurobi (tested with version 13.0), which requires a licence;
a free academic licence is sufficient.

```bash
pip install -r requirements.txt
```

## Citation

If you use this code, please cite:

> Ding-Hsiang Huang, Chih-Yuan Chu and Ping-Chen Chang. Reliability Evaluation of
> Stochastic Flow Networks with Fuzzy Cost and Fuzzy Carbon Emission Constraints:
> A Monte Carlo alpha-Cut Approach. *Computer Modeling in Engineering & Sciences*
> (under final review).

## Licence

The code and the results are released under the MIT License (see `LICENSE`).

## How to reproduce

Run all commands from the repository root.

```bash
python code/smoke_test.py                 # 15 tests on small networks
python code/demo_example.py               # Section 5 (about 30 s)
python code/case_study.py                 # Section 6 (uses 6 parallel processes)
python code/revision_experiments.py all   # Section 7 and Remark 1 (the scalability part takes longest)
python code/revision_tables.py            # tables and macros of Section 7
python code/revision2_experiments.py      # Table 19 (about 8 minutes; run without other load)
python code/revision2_tables.py           # rows and macros of Table 19
python code/check_consistency.py          # recomputes the example by full enumeration (about 2 s)
```

The scripts write the raw results to `results/` and the table rows, number
macros and figures of the manuscript to `paper/tables/` and `paper/figures/`.
These two folders are not stored in the repository; they are created by
`demo_example.py` and `case_study.py`. `check_consistency.py` compares the
generated tables with an independent recomputation, so it must be run after
these two scripts.

The Monte Carlo runs are seeded (replication `r` uses `seed + r`), so the
reliability estimates are reproduced exactly. Run times depend on the machine
and differ between runs.

## Which script produces which part of the manuscript

| Manuscript | Script | Output |
|---|---|---|
| Section 4.2, number of states accepted by the linear relaxation only | `demo_example.py` | `results/demo_macros.csv` |
| Section 5, tables and figures of the example | `demo_example.py` | `results/demo_*.csv`, `paper/tables/demo_*.tex`, `paper/figures/demo_*.pdf` |
| Section 5, verification by enumeration | `check_consistency.py` | console output |
| Section 6, base case, effect of the caps, policy analysis, improvement options, run time | `case_study.py` | `results/case_*.csv`, `paper/tables/case_*.tex`, `paper/figures/case_*.pdf` |
| Remark 1, two-arc example | `revision_experiments.py remark` | `results/r1_remark.csv` |
| Section 7.1, dependent barge capacities | `revision_experiments.py e4` | `results/r1_e4*.csv` |
| Section 7.2, spreads, trapezoidal numbers, grids and defuzzification | `revision_experiments.py e5demo e5case e1demo e1case` | `results/r1_e5_*.csv`, `results/r1_e1_*.csv` |
| Section 7.3, scalability and non-fuzzy comparison | `revision_experiments.py e3` | `results/r1_e3_*.csv` |
| Section 7.3, Table 19, run time of the path-based and the arc-based program | `revision2_experiments.py` | `results/r2_timing*.csv` |
| Section 4.2, agreement of the path-based and arc-based programs on the example | `revision_experiments.py e2` | `results/r1_e2.csv` |
