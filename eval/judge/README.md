# The judge and its calibration

Status: **labels missing (0 of 30).**
The tone labels are the owner's alone; no model, and no implementer, drafts one (phase-07, gold source 4).

The judge (`src/fashioncs/eval/judge.py`, rubric `src/fashioncs/llm/prompts/judge.md`) scores six dimensions from 1 to 5: tone, warmth, address_register, helpfulness, resolution and upsell.
It never grades facts and never changes a code grader's verdict; its scores are reported apart and never gated.

## The owner's steps (each one with a key spends credit)

1. `uv run fashioncs eval transcripts --yes` plays the coverage set once and writes its conversations to `eval/judge/transcripts/labels.yaml` (gitignored).
   The conversations are simulated customers on synthetic data; it refuses any database but the local `*_eval_test` one, and it never overwrites the file.
2. Pick at least 30 transcripts across journeys and writing styles.
   For each, set `labelled_by: owner` and every label to an integer from 1 to 5, by the descriptions in the rubric; leave the others empty.
   A transcript with some labels set but not all does not load.
3. `uv run fashioncs eval judge-calibrate --yes` scores the labelled transcripts with the judge and writes the agreement per dimension (exact, within one, mean distance, quadratic weighted kappa) to `eval/judge/calibration-result.json`, stamped with the judge's digest (prompt, schema and model).
   No agreement threshold is set: the owner reads the numbers and decides.
4. `uv run fashioncs eval local --yes --judge` then also scores every Tier 2 conversation and writes `tier2-<date>-judge.json` beside the report.
   It refuses until a calibration result exists for the current judge prompt and model, so a changed rubric or model needs step 3 again.
