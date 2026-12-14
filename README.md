# an-ai-odyssey
## Introduction
Uhh gonna call it the Whale Backsack Solver!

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
result to `data/custom_presets.json`. Built-in presets are read-only; custom
presets can be edited or deleted. Presets store mechanisms and algorithm-specific
parameters; population size, maximum iterations, run count and seed belong to the
shared experiment settings. Custom presets always run through
`ImprovedBinaryWOASolver`; run *k* uses seed `seed + k - 1`.

Each WOA experiment is saved to `data/experiment_logs/EXP-*.json` (ignored by
git) with the preset name, type, mechanism profile, population size, maximum
iterations, `b` and seed of every run, so editing or deleting a preset later
does not change past records.

## This group contains 4 hazardous members:
1. Võ Nguyễn Ngọc Hà - 31241021281 - Hacker3707
2. Mai Ngọc Ánh - 31241022888 - Meringoc
3. Hồ Minh Khang - 312410
4. Lam Chí Hiển - - HeinCheese
