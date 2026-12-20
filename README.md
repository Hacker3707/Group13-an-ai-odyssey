# an-ai-odyssey
## Introduction
Uhh gonna call it the Whale Backsack Solver!

## This group contains 4 hazardous members:
1. Võ Nguyễn Ngọc Hà - 31241021281 - Hacker3707
2. Mai Ngọc Ánh - 31241022888 - Meringoc
3. Hồ Minh Khang - 31241023603 - khangho31241023603-star
4. Lam Chí Hiển - 31241024729 - HeinCheese

## Running the desktop UI

Run `python -m pip install -r requirements.txt`, then launch the app with
`python main.py`. On the **Algorithms** page, choose **WOA**, select a dataset
and one or more variants, set the run count and seed, then select **Run WOA
Experiment**. Population size and maximum iterations are shared experiment
settings applied equally to every selected variant. Runs execute in a
background thread; the Results tab shows
per-algorithm comparison statistics and separate tabs with that variant's
configuration and individual runs. The Overview page's **Run Full Benchmark**
button runs Original Backtracking and Binary WOA across the standard datasets
up to 200 items; it asks for confirmation and reports progress and per-dataset
results. IBWOA variants 1–10 are available in the variant list.

On the **Algorithms** page, choosing **Hybrid Backtracking + WOA** shows four
hybrid variants: Sequential or Adaptive mode, each using IBWOA-9 or IBWOA-5.
Select one or more variants and run them with the shared population size,
iteration count, run count and seed. Each hybrid run has a 30-second time
limit; results, convergence graphs and experiment records are displayed in the
same tabs as the other algorithm families.

### Running several families together

Variants ticked in one family stay ticked when you switch to another. The
row next to **Algorithm variants** lists what is ticked in the other
families (for example `Backtracking: Original BT, Branch & Bound` while the
WOA presets are on screen), and **Run Experiment (3 WOA + 2 Backtracking)**
runs all of them on the same dataset with the same run count and seed.
Backtracking runs once per variant because it is deterministic. Results,
the comparison table and the Graphs tab show every family together.
**Clear** unticks the other families.

### Experiments, History and Reports

Every experiment (WOA, Backtracking, Hybrid or combined) is saved to
`data/experiment_logs/EXP-*.json` with its configuration and every run.

- **Experiments** lists the saved experiments. **Open Results** shows them
  again in the Results and Graphs tabs, **Use Configuration** puts the same
  dataset, run count, seed, population, iterations and ticked variants back
  on the Algorithms page, and **Delete** removes the files.
- **History** lists every run of every saved experiment with its gap to the
  optimum, with search, a family filter, **Export CSV** for the visible rows
  and **Delete Selected**. Run Full Benchmark results appear here for the
  current session.
- **Reports** previews a summary per experiment and algorithm for the
  selected experiment, a dataset or all experiments, and exports it as CSV
  (plus `*_runs.csv`), Excel (Summary and Runs sheets, needs `openpyxl`) or
  PDF (summary table, convergence and runtime charts per experiment).

### Graphs

After every experiment the **Graphs** tab redraws four charts for the
selected variants: convergence curve (line), time vs quality (scatter, one
point per run), quality distribution (box plot) and mean runtime (bar).
Quality is the gap to the optimum when it is known (from the dataset or from
a Backtracking variant that finished its search), otherwise the best value.
Tick series on the left to show or hide them (up to 8 WOA variants; colours
stay fixed per variant), use **Log scale** for small gaps, and **Save PNG**
to export the current chart.

Turn on **Compare with Backtracking**, tick the Backtracking variants and
press the run button to solve the same dataset with them; their results are
drawn next to the WOA variants and cached per dataset. Selecting the
**Backtracking** family on the Algorithms page now runs every ticked
Backtracking variant (30 s timeout each) instead of only the original one.

### Presets and Mechanism Profile (WOA)

With the **WOA** family selected, the variant area has two panels:

- **Preset List** (left): built-in presets (Original Binary WOA, Binary Vector
  WOA, IBWOA-1 to IBWOA-10) and custom presets. Tick presets to run them in
  the same experiment; click a name to inspect it. Changing the inspected
  preset never clears the ticks.
- **Mechanism Profile** (right): ON/OFF state of the mechanisms for the
  inspected preset, read from the real solver configuration, plus badges that
  show which presets use each mechanism (inherited mechanisms included).

**Create New Preset** starts from the inspected preset (or a blank
configuration), lets you toggle mechanisms and set parameters, and saves the
result to `data/custom_presets.json`. This file is local to each machine and is
not tracked by git, so saving a preset never blocks `git pull`. Built-in presets are read-only; custom
presets can be edited or deleted. Presets store mechanisms and algorithm-specific
parameters; population size, maximum iterations, run count and seed belong to the
shared experiment settings. Custom presets always run through
`ImprovedBinaryWOASolver`; run *k* uses seed `seed + k - 1`.

Each WOA experiment is saved to `data/experiment_logs/EXP-*.json` (ignored by
git) with the preset name, type, mechanism profile, population size, maximum
iterations, `b` and seed of every run, so editing or deleting a preset later
does not change past records.

