# Multiobjective optimization of dish solar concentrator field layouts

Data, code and computational results accompanying the paper

> E. Y. González López and D. J. Fiorotto. *Multiobjective Optimization Approach for the Design of Dish Solar Concentrator Fields.* Submitted to the Central European Journal of Operations Research.

The paper studies a bi-objective circle packing problem for the preliminary layout of fields of dish solar concentrators: concentrators with different radii and heights are placed in a circular field of variable radius, avoiding circular forbidden zones, while minimizing (1) the field radius and (2) a geometric proxy of shading. The problem is solved by NSGA-II and SPEA2 coupled with a permutation-based geometric decoder, and the model is also solved with Gurobi by the ε-constraint method.

## Repository structure

```
data/
  instances/              instance data (radii and heights of concentrators; centers and radii of forbidden zones)
  solar_scenarios.csv     the 12 solar scenarios (elevation, azimuth) used in the shading proxy
src/                      decoder, NSGA-II, SPEA2 and the Gurobi ε-constraint model
results/
  metaheuristics/
    NSGA-II/<instance>/run_XX.xlsx    one workbook per execution (20 per instance)
    SPEA2/<instance>/run_XX.xlsx
  exact/<instance>/       Gurobi ε-constraint results (CSV) and solver log
analysis/
  reproduce_analysis.py   recomputes all indicators, tests, tables and figures of Section 5
  shading_eval.py         independent annual shading evaluator for tracking dishes (validation)
  tables/                 outputs of reproduce_analysis.py
  figures/                outputs of reproduce_analysis.py
```

## Instances

Eleven instances with 15 to 100 concentrators: four synthetic control instances (`Inst2_15`, `Inst3_30`, `Inst4_50`, `Inst5_100`) and seven instances whose dimensions are inspired by dish-type concentrators (`Inst6_20`, `Inst7_30`, `Inst8_40`, `Inst10_60`, `Inst11_70`, `Inst12_80`, `Inst13_100`). In `InstN_M`, `M` is the number of concentrators. Lengths are in meters and angles in degrees. Azimuth angles are measured clockwise from North (positive y-axis).

## Results of the metaheuristics

Each algorithm was executed 20 times on each instance with independent random seeds (population size 150, 100 generations, crossover probability 0.90, mutation probability 0.20, SPEA2 archive size 100). Each workbook `run_XX.xlsx` contains the following sheets (sheet names as written by the original code):

| Sheet | Content |
|---|---|
| `poputation` | final population: one permutation of the concentrators per row |
| `objetives` | objective values of the final population: field radius (m), shading proxy |
| `angles` | initial sweep angle of each individual of the final population (degrees, not reduced modulo 360) |
| `arch_poputation`, `arch_objetives`, `arch_angles`, `arch_fitness` | SPEA2 only: external archive |
| `generation` | index of the last generation saved (99 = all 100 generations completed) |
| `start_time` | start and end time stamps, total time (`time_total`, seconds), mean time per generation, random seed (`semilla`) |

The final non-dominated set of an execution is formed by the non-dominated points of `objetives` (NSGA-II) or `arch_objetives` (SPEA2).

## Results of the exact solver

For each instance, `results/exact/<instance>/resultados_completos.csv` lists the anchor problems (`min_radio`, `min_sombra`) and the ε-constraint subproblems (`epsilon_k`), with solver status, time, field radius, shading value, objective, best bound and gap. Where a feasible solution was found, `*_coordenadas.csv` gives the coordinates and radius of each concentrator. Solver: Gurobi 13.0.3 with `NonConvex=2`, time limit of 2100 s per subproblem.

## Reproducing the analysis

```
pip install -r requirements.txt
python analysis/reproduce_analysis.py
```

The script reads the workbooks in `results/metaheuristics`, builds for each instance a reference front from the non-dominated points of all 40 executions, normalizes both objectives by the minimum and maximum over that union, and computes for each execution the normalized hypervolume (reference point (1.1, 1.1), divided by 1.21), IGD, additive epsilon, spacing, spread and number of non-dominated solutions. The two algorithms are compared per instance and indicator by the two-sided Mann–Whitney test with Holm's correction over the 66 comparisons and Cliff's delta, and across instances by the Wilcoxon signed-rank test on the per-instance medians. Tables are written to `analysis/tables` and figures to `analysis/figures`.

## License

Code: MIT License (see `LICENSE`). Data and results: CC BY 4.0.

## Contact

Diego Jacinto Fiorotto, Departamento de Matemática, UNESP, São José do Rio Preto, Brazil — diego.fiorotto@unesp.br
