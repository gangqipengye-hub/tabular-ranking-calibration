# What happened on ACSIncome?

The constraint selected **LightGBM**. Selection by log loss alone selected **GPR-Net**. On the separate evaluation sample both exceeded the 20-bin calibration limit of 0.004. LightGBM's lower ECE cost 0.000473 in mean log loss. The option to rescale TabularResNet changed neither full-sample choice.

[Local protocol](ACS_PROTOCOL.md) · [CPU reproduction](ACS_REPLAY.md) · [All fixed choices](results/acs/full_choices.csv) · [All subset results](results/acs/paired.csv) · [Numerical audit](results/acs/audit.json)

## What was fixed in advance?

We chose the limit after inspecting the earlier benchmarks. Before obtaining these survey records we specified the ACS protocol locally, without external registration. We trained new models on the [2018 national person file](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/) using the [ACSIncome task](https://proceedings.neurips.cc/paper/2021/hash/32e54441e6382a7fbacbbbaf3c450059-Abstract.html). The five [disjoint partitions](results/acs/split.json) cover 1,659,616 people and 1,005,002 survey serials.

The primary comparison uses seven raw classifiers, 20 equal-width bins and mean scores from seeds 42, 102 and 202. C minimizes log loss among eligible candidates. L minimizes log loss over the entire candidate set. We [locked every choice](results/acs/choice_lock.json) before scoring against evaluation outcomes. The planned addition to the seven raw outputs was temperature-scaled TabularResNet.

## One evaluation of the full selection

Each sample contains 350,000 people. The selection and evaluation samples contain 211,976 and 211,652 distinct serials. No serial occurs in both. Each person counts once.

| Output | Selection loss | Selection ECE20 | Evaluation loss | Evaluation ECE20 | Evaluation ECE15 |
|:---|---:|---:|---:|---:|---:|
| LightGBM, raw (C) | 0.385433 | 0.003498 | 0.385693 | 0.004188 | 0.003938 |
| GPR-Net, raw (L) | 0.384842 | 0.005470 | 0.385219 | 0.005187 | 0.005143 |
| TabularResNet, scaled | 0.387981 | 0.003846 | 0.388458 | 0.003163 | 0.003013 |

The paired C minus L loss was 0.000473, with a conditional 95% interval from 0.000181 to 0.000765. Differences use the [unrounded scores](results/acs/full_scores.csv). The interval treats serials as independent and fixes training, maps and choices. It addresses loss only. Each selected output has one observed pass or failure.

The scaled network met the selection limit but had higher loss than LightGBM. It would also have met the evaluation limit. Switching to the secondary 15-bin grid left the choices unchanged and LightGBM passed. With 21 outputs C selected temperature-scaled LightGBM and L selected temperature-scaled GPR-Net. Both missed the 20-bin evaluation limit.

## When does a rule return a choice?

We independently permuted serials in each sample 1,000 times. Each row below uses the same paired 250,000-person targets, including the complete final serial. The subset counts can overshoot the target by up to six people. The absolute pass rates and loss contrasts use the matched pairs. L also failed on all 1,000 attempts in each row.

| Candidates | Bins | No choice | Pairs | C passes | C rate | L rate | Difference in pp (MCSE) | Extra loss |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seven raw | 20 | 279 | 721 | 30 | 4.16% | 0% | 4.16 (0.74) | 0.000468 |
| Raw plus scaled TabularResNet | 20 | 160 | 840 | 147 | 17.50% | 0% | 17.50 (1.31) | 0.000860 |
| All 21 | 20 | 0 | 1,000 | 560 | 56.00% | 0% | 56.00 (1.57) | 0.000512 |
| All except scaled TabularResNet | 20 | 0 | 1,000 | 556 | 55.60% | 0% | 55.60 (1.57) | 0.000516 |
| Temperature scaling only | 20 | 3 | 997 | 490 | 49.15% | 0% | 49.15 (1.58) | 0.002153 |
| Seven raw | 15 | 224 | 776 | 218 | 28.09% | 0% | 28.09 (1.61) | 0.000468 |

**Post hoc breakdown of the planned addition.** The increase from 30 to 147 passes came entirely from subsets for which none of the seven raw classifiers qualified. The two denominators differ. [Accounting by eligibility](results/acs/feasibility.csv) uses the same frozen choices.

| Feasibility at 20 bins | Attempts | C with seven raw | C with the eighth option | C passes with that option available | Added loss vs L in that group |
|:---|---:|:---|:---|---:|---:|
| Both pools | 721 | LightGBM | LightGBM | 30 | 0.000468 |
| Newly eligible | 119 | No choice | Scaled TabularResNet | 117 | 0.003237 |
| Neither pool | 160 | No choice | No choice | — | — |

On the 721 shared pairs neither rule changed its choice. L always chose raw GPR-Net. In the 119 newly eligible comparisons the mean C and L losses were 0.388397 and 0.385161. The paired difference uses the unrounded values. The study specifies no fallback and assigns no loss to making no choice.

## Secondary checks

- **Size.** With 20 bins and raw candidates, reducing the evaluation target to 200,000 kept the same 721 pairs. C passed 15 times instead of 30. Reducing only the selection target left 378 pairs and 17 C passes. See [size changes](results/acs/size_change.csv).
- **Limit.** At 250,000 per sample, the two ends of the [41-limit sweep](results/acs/limits.csv) gave 0 passes in 448 pairs at 0.00380 and 148 in 903 at 0.00420 for C on the raw 20-bin grid. L never passed in this sweep. Eligibility changes along with the limit.
- **Seed.** With single fits on those 20-bin subsets, the C and L counts were 513 and 0 in 925 pairs at seed 42, 23 and 0 in 743 at seed 102, and 611 and 689 in 1,000 at seed 202. The [choice frequencies](results/acs/choice_counts.csv) include attempts with no choice.
- **Candidates.** Omitting the scaled residual network from the 21 outputs changed six of the 1,000 constrained choices. This comparison uses a common denominator.

All repeated results describe overlapping subsets of two fixed pools. The Monte Carlo errors quantify simulation precision conditional on those pools. The new task tests the selection procedure with fresh CPU fits. It cannot establish a pass probability in another year, performance for the US population or suitability for decisions about individuals.
