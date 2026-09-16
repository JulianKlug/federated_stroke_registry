# HPO: recommended ranges and what is worth tuning

Durable record of what the 1.1.a sweep actually taught us. `out/hpo/` is gitignored, so the
generated `narrowed_ranges.md` / `tuned_bagging.toml` do not survive a clean checkout — the
numbers that matter are reproduced here.

**Source:** 1.1.a real sweep, bagging, `data-provenance = real-frozen-schema`, 324 trials ×
3 search seeds = 972 federated runs, 0 degenerate. Ran 2026-09-08 → 2026-09-16 from a worktree
pinned at `a9c65ab`. Geneva frozen halves (frozen-v2/anon-v1): ~1710 rows / 1609 patients per
node, label `death_3m` (~15.6% positive). Full history: docs/logbook.md 2026-09-16.

**Scope:** Geneva-only, bagging, 41-feature schema. Provisional by construction — the roadmap
re-tunes cross-site in 1.3.b′. If the feature set changes (e.g. the `nlr` derived feature), the
effect sizes below are stale; re-measure.

---

## 1. The one-line recommendation

Tune **`eta` jointly with `total-trees`**. Pin everything else at the defaults. No other knob
has an effect distinguishable from noise on this cohort.

## 2. The noise floor — read this before using any number below

| quantity | value |
|---|---|
| median within-trial SD across the 3 search seeds | **0.0226** |
| SD of the objective across all 324 trials | 0.0103 |
| largest single-knob effect (`eta`) | 0.0118 |
| best − median trial objective | 0.0162 |

The seed-to-seed noise on one configuration is **larger than the spread across the entire
grid**. The harness flags this itself (`winner_vs_runnerup_ci_overlap = true`, NOISE-TIER
banner). Consequence: a "winner" is a draw from a flat top, not an optimum. Report tuned
hyperparameters as *a reasonable choice*, never as *the best*.

Related: the validation split seed alone moved per-site AUC by up to 0.066 (seed 3 versus
seeds 1 and 2) — several times any hyperparameter effect. Site-stratified AUC at n≈265
validation rows / 34–45 positives is a noisy instrument.

## 3. Knob effect sizes (marginal means over 324 trials, max − min)

| knob | effect | verdict |
|---|---|---|
| `params.eta` | **0.0118** | tune — the only knob above the grid's own SD |
| `params.colsample-bytree` | 0.0033 | pin at 0.8 |
| `params.subsample` | 0.0030 | pin at 0.8 (forced to 1.0 under DP anyway) |
| `params.min-child-weight` | 0.0021 | pin at 5 |
| `params.max-depth` | 0.0020 | pin at 4 |
| `total-trees` | 0.0018 alone | tune *only* jointly with `eta` — see §4 |

`total-trees` looks inert marginally (0.8552 / 0.8570 / 0.8562 at 40 / 80 / 160) because
averaging over `eta` cancels opposite trends. It is not inert; it is conditional.

## 4. The interaction that matters: eta × total-trees

Mean objective:

| `eta` \ `total-trees` | 40 | 80 | 160 |
|---|---|---|---|
| **0.05** | 0.8548 | 0.8592 | **0.8634** |
| **0.1** | 0.8570 | **0.8627** | 0.8618 |
| **0.3** | 0.8538 | 0.8490 | 0.8434 |

Two readings, both actionable:

1. **`eta = 0.3` is dominated at every budget**, and gets worse as trees are added
   (0.8538 → 0.8434) — the signature of overfitting with steps too coarse. Exclude it.
2. **What matters is effective learning, `eta × total-trees`.** The two best cells,
   (0.05, 160) and (0.1, 80), have the same product of 8.0 and land within 0.0007 of each
   other. The response rises to a product of ≈8, plateaus through ≈16, then falls. Buying more
   trees at a lower `eta` and buying fewer at a higher one are near-substitutes — so spend the
   round budget on whichever is cheaper.

Given a federated round costs wall-clock, **prefer `eta = 0.1` with 80 trees over
`eta = 0.05` with 160**: statistically indistinguishable, half the trees, half the runtime.
(The 1.1.a winner picked the expensive twin — a coin flip inside the noise, not a finding.)

## 5. Recommended ranges for future runs

For a *fresh* search on a comparable cohort:

| knob | search | rationale |
|---|---|---|
| `params.eta` | {0.05, 0.1} | 0.3 excluded on evidence |
| `total-trees` | {80, 160} | jointly with `eta`; target `eta × trees` ≈ 8–16 |
| `params.max-depth` | pin 4 | effect 0.0020, ≈10× below noise |
| `params.min-child-weight` | pin 5 | effect 0.0021 |
| `params.subsample` | pin 0.8 | effect 0.0030; DP forces 1.0 regardless |
| `params.colsample-bytree` | pin 0.8 | effect 0.0033 |

That is 4 cells, not 324 — a ~99% cut in round budget for a search whose discarded axes were
all provably inside the noise.

**Reference config** (1.1.a winner, HELD per-site AUC-ROC 0.8515 / 0.8378):

```toml
[tool.flwr.app.config]
total-trees = 160
params.max-depth = 6
params.eta = 0.05
params.min-child-weight = 1
params.subsample = 0.8
params.colsample-bytree = 0.8
```

The cheaper near-equivalent is the same block with `total-trees = 80`, `params.eta = 0.1`,
`max-depth = 4`, `min-child-weight = 5`.

## 6. Guidance for 1.3.b′ (cross-site re-tune)

1.3.b′ drives real rounds over the international link with the partner's node in the loop, so
the budget is small by design. Spend it as:

- Search **only `eta` × `total-trees`**, the 4 cells in §5. Pin the other four knobs.
- Expect Shenzhen's ~40k cohort to shift the optimum toward **lower `eta` / more trees** — more
  data supports finer steps. Do not assume the Geneva plateau transfers; re-read the §4 table
  shape, not its absolute values.
- Budget ≥ 3 search seeds again. With a within-trial SD of 0.0226, fewer seeds cannot separate
  cells whose true gap is ~0.01. If seeds must be cut, cut *cells* instead.
- If the cross-site top-decile again spans the grid, say so and stop tuning. More search does
  not buy signal that the sample size cannot support.

## 7. Raising signal, if hyperparameters ever need to matter

The binding constraint is sample size, not search strategy. Options, best first:

- **Paired bootstrap over shared validation rows** (already named in spec 1.1.b §8) — compares
  configurations on the same patients, cancelling most split noise. Cheapest real improvement.
- **More search seeds** — noise falls as 1/√k; going 3 → 12 roughly halves it.
- **Repeated / cross-validated splits** instead of one hold-out per seed.
- Adaptive search (Optuna/TPE, roadmap 1.1.c) is **not** the answer here: TPE optimises a
  response surface that this cohort cannot resolve. Adopt it only after the noise floor drops.

## 8. Regenerating

```
cd <pinned checkout>/architecture
python scripts/run_hpo.py --strategy bagging --data-provenance real-frozen-schema \
    --grid <4-cell grid.json> --run-timeout 2400
```

Run any multi-day driver from an immutable checkout (detached git worktree), never the shared
working tree: a mid-run edit to `fed_stroke/schema.py` killed the first attempt at 71%
(docs/logbook.md 2026-09-16).
