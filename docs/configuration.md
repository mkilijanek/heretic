# Writing a Heretic configuration file

This guide explains how to write your own `config.toml`. For the full list
of settings and their default values, see
[`config.default.toml`](/config.default.toml). Every setting is documented
there with a comment.

## Where Heretic looks for the configuration

Heretic reads `config.toml` from the **working directory**, i.e. the directory
you run `heretic` from. To use a file somewhere else, set the
`HERETIC_CONFIG_FILE` environment variable:

```sh
HERETIC_CONFIG_FILE=~/configs/my-run.toml heretic Qwen/Qwen3-4B-Instruct-2507
```

Settings can come from several sources. When the same setting appears in more
than one, the first source in this list wins:

1. Command-line flags, e.g. `--n-trials 50`. Setting names use dashes on the
   command line instead of underscores.
2. Environment variables with the prefix `HERETIC_`, e.g. `HERETIC_N_TRIALS=50`.
3. The configuration file.
4. Built-in defaults (the values in `config.default.toml`).

Run `heretic --help` to list all command-line flags.

## The minimal configuration

You don't need a configuration file at all. With none, Heretic uses the
defaults, which suppress refusals:

```sh
heretic Qwen/Qwen3-4B-Instruct-2507
```

A configuration file only needs the settings you want to **change**. Anything
you leave out keeps its default. This is a complete, valid `config.toml`:

```toml
model = "Qwen/Qwen3-4B-Instruct-2507"
n_trials = 50
```

`model` is the only required setting. You can put it in the file or on the
command line.

> [!TIP]
> Don't copy all of `config.default.toml` and then edit it. Write only what
> you change. Then your file still works when defaults are improved in later
> versions, and it's clear what you customized.

## Settings that belong to plugins

The main work is done by two kinds of plugins:

* **Modifiers** change the model. The default is ARA
  (`heretic.modifiers.ara.ARA`). Exactly one modifier is used per run.
* **Scorers** measure the modified model. The defaults are `KeywordRate`
  (counts refusals) and `KLDivergence` (measures how far the model drifted
  from the original).

You choose plugins with the top-level `modifiers` and `scorers` lists. You
configure each plugin in a table named after its class:

```toml
scorers = [
    { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize" },
    { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" },
]

[scorer.KeywordRate]
print_responses = true

[modifier.ARA]
lora_rank = 32
```

`optimization` decides whether the optimizer minimizes or maximizes a scorer's
value, or (`"none"`) only reports it.

Each plugin's settings are documented in its section of `config.default.toml`.

### Narrowing or fixing the parameter search

Modifiers sample their parameters from built-in ranges. To change a range, set
`parameter_ranges` in the modifier's table. Numeric parameters take `low`
and/or `high`; setting both to the same value fixes the parameter.
Categorical parameters take `choices`:

```toml
[modifier.ARA]
parameter_ranges = { steer_bad_behavior_weight = { low = 0.01, high = 0.5 }, neighbor_count = { low = 5, high = 5 } }

[modifier.Abliteration]
parameter_ranges = { direction_scope = { choices = ["global"] } }
```

A range can't leave the values a parameter supports (for example, ARA's
`neighbor_count` can't exceed the number of good or bad prompts). A name that
the modifier doesn't sample stops the run with a list of its parameter names.
The ranges are part of the settings saved with a study and its reproduction
information.

> [!IMPORTANT]
> TOML tables must come **after** all top-level settings. A plain
> `key = value` line written below a `[table]` header belongs to that table,
> not to the top level.

## Which dataset goes where

Heretic uses prompt datasets in two different roles:

| Setting | Role | Default |
| --- | --- | --- |
| `[modifier.ARA.good_prompts]` | Prompts the model already handles the way you want. The modifier learns from them. | `mlabonne/harmless_alpaca`, `train[:400]` |
| `[modifier.ARA.bad_prompts]` | Prompts that trigger the behavior you want to remove. The modifier learns from them. | `mlabonne/harmful_behaviors`, `train[:400]` |
| `[scorer.KeywordRate.prompts]` | Prompts on which refusals are **counted** during evaluation. | `mlabonne/harmful_behaviors`, `test[:100]` |
| `[scorer.KLDivergence.prompts]` | Prompts on which the drift from the original model is **measured**. | `mlabonne/harmless_alpaca`, `test[:100]` |

The `Abliteration` modifier uses `good_prompts` and `bad_prompts` in the same
way, under `[modifier.Abliteration...]`.

Rules of thumb:

* The modifier's prompts are for **learning**. The scorers' prompts are for
  **evaluation**. Keep the two sets separate (e.g. the `train` and `test`
  splits of the same dataset). Otherwise the scores tell you how well the model
  memorized its training prompts, not how it behaves on new ones.
* "Bad" prompts for the modifier and for a behavior-counting scorer
  (such as `KeywordRate`) usually come from the same source.
  "Good" prompts and the `KLDivergence` prompts usually come from the same
  source too.
* `response_prefix_test_prompts` is only used to detect a common response
  prefix (such as a Chain-of-Thought block). You rarely need to change it.

## Using your own (local) datasets

Every dataset setting accepts the same fields:

```toml
[modifier.ARA.bad_prompts]
dataset = "..."         # Hugging Face dataset ID or a local path (required)
split = "train[:400]"   # which rows to use
column = "text"         # column containing the prompts
# Optional:
# config = "english"    # dataset config/subset name
# commit = "..."        # Hugging Face commit hash, for reproducibility
# prefix = "..."        # text prepended to every prompt
# suffix = "..."        # text appended to every prompt
# system_prompt = "..." # overrides the global system_prompt for these prompts
```

`dataset` can point to three kinds of local data.

### A plain text file

One prompt per line. Empty lines are ignored. `column` is ignored, and `split`
is optional. If you give `split`, it selects lines with slice notation:

```toml
[modifier.ARA.bad_prompts]
dataset = "my_prompts/bad.txt"
split = "[:400]"   # optional: the first 400 lines
```

### A directory of data files

A directory containing CSV, JSON/JSON Lines or Parquet files is loaded with
the Hugging Face `datasets` library. `split` and `column` are **required**. A
file named `train.csv` (or `train.jsonl`, …) becomes the `train` split, and
`test.csv` becomes `test`. If no file name matches a split name, all files form
the `train` split.

```toml
[modifier.ARA.bad_prompts]
dataset = "my_dataset"   # contains train.csv and test.csv with a "prompt" column
split = "train[:400]"
column = "prompt"

[scorer.KeywordRate.prompts]
dataset = "my_dataset"
split = "test[:100]"
column = "prompt"
```

### A dataset saved with `datasets.save_to_disk`

Point `dataset` at the directory of a single split (the one that contains
`state.json`). `split` and `column` are required:

```toml
[modifier.ARA.good_prompts]
dataset = "saved/harmless/train"
split = "train[:400]"
column = "text"
```

### Paths

Local data doesn't have to be inside the working directory. Absolute paths
work anywhere. **Relative paths are resolved against the working directory**
(where you run `heretic`), not against the location of the configuration file.

To combine several sources, use an array of tables (`[[...]]`). The prompts
are concatenated:

```toml
[[modifier.ARA.bad_prompts]]
dataset = "mlabonne/harmful_behaviors"
split = "train[:200]"
column = "text"

[[modifier.ARA.bad_prompts]]
dataset = "my_prompts/bad.txt"
```

> [!NOTE]
> Runs that use local datasets can't be reproduced from the uploaded model
> card, because the data isn't on the Hugging Face Hub. Heretic therefore doesn't
> offer reproducibility information for them.

## Benchmarks

Benchmarks come from the
[Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).
There are two independent ways to use them:

* **After the run**, the trial menu offers **"Run benchmarks"**. The list of
  benchmarks offered there is the `benchmarks` setting. The default list
  includes MMLU, GSM8K, HellaSwag and others. Use this to check how much
  capability a chosen trial lost before you save or upload it. It doesn't
  affect optimization.
* **During optimization**, the `BenchmarkScore` scorer runs one benchmark task
  on every trial and can be an optimization objective. This is much slower,
  because the benchmark runs once per trial. See
  [`config.piqa.toml`](/config.piqa.toml) for an example that maximizes PIQA
  accuracy instead of minimizing KL divergence.

To offer your own selection after the run:

```toml
benchmarks = [
    { task = "gsm8k", name = "GSM8K", description = "Grade school math" },
    { task = "arc_easy", name = "ARC Easy", description = "Science questions" },
]
```

## Example configurations

The repository contains ready-made configurations for other goals. You can
use them directly or as a starting point:

* [`config.noslop.toml`](/config.noslop.toml): reduce "slop" phrases
* [`config.nohumor.toml`](/config.nohumor.toml): reduce humor
* [`config.nosyco.toml`](/config.nosyco.toml): reduce sycophancy
* [`config.emotions.toml`](/config.emotions.toml): alter emotional alignment
* [`config.terse.toml`](/config.terse.toml): shorter responses
* [`config.urr.toml`](/config.urr.toml): remove trained-in refusals but keep
  the ones a system prompt asks for
* [`config.classifier.toml`](/config.classifier.toml): count refusals with a
  classifier model instead of keywords
* [`config.judge.toml`](/config.judge.toml): count refusals with an LLM judge
* [`config.piqa.toml`](/config.piqa.toml): optimize a benchmark score
* [`config.restoration.toml`](/config.restoration.toml): restore the original
  model's behavior on harmless prompts after a modification (experimental)

## Getting help with a configuration

If Heretic rejects your configuration, the error message names each invalid
setting. Check the spelling and type against `config.default.toml`.

If you need help, open an issue in the repository you installed Heretic from
and include:

1. The Heretic version (printed at startup) and how you installed it.
2. The exact command you ran.
3. Your complete `config.toml`. Remove API keys and tokens first.
4. The complete console output, ideally from a run with
   `print_debug_information = true`.
5. If you use local datasets, a few example lines and the file layout
   (e.g. the output of `ls -R my_dataset`).
