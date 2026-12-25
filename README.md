<div align="center">

<img src="https://raw.githubusercontent.com/SofianeOuaari/insightsmith/main/assets/logo.png" alt="insightsmith" width="160">

# insightsmith

**An agentic data consultant that runs on your own machine.**

[![PyPI](https://img.shields.io/pypi/v/insightsmith.svg)](https://pypi.org/project/insightsmith/)
[![Python](https://img.shields.io/pypi/pyversions/insightsmith.svg)](https://pypi.org/project/insightsmith/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Point it at a data file. It detects the real format, profiles the data, proposes
analyses, writes and sandbox-executes the code, critiques the statistics, and
forges a report.

</div>

<img src="https://raw.githubusercontent.com/SofianeOuaari/insightsmith/main/assets/report_generation_example_1.png" alt="An insightsmith report: 14 findings from a 510-row loan file" width="100%">

## Features

- **Local-first.** A local model on your hardware is the default, not a degraded
  fallback. Set `local_only = true` and a remote model becomes a hard error.
- **Your rows never reach the model.** Every agent sees a *dataset card*: a 2 to
  5 KB JSON summary with PII masked. Token cost is flat whether the file is 600 KB
  or 40 GB.
- **A statistical critic.** Every answer is checked against a fixed list of
  computable problems (tiny groups, skewed means, silent nulls, outlier-driven
  correlations) and carries the caveats that fired.
- **Auditable by construction.** Every result ships with the code that produced
  it, the hash of the card the model saw, and a notebook that re-runs it.
- **Conversational.** `ismith chat` keeps the profile, the card and the
  frame in memory, so a follow-up refers to the turn before it.
- **Hardware-aware.** `ismith doctor` reads your GPU and RAM and tells you which
  models actually fit, with the KV-cache maths done properly.
- **Format sniffing that works on messy files.** Semicolon CSVs, decimal commas,
  cp1252, ambiguous dates. It says what it assumed and how sure it is.

## Install

```bash
pip install insightsmith              # csv, tsv, parquet, arrow, json, jsonl
pip install insightsmith[excel]       # + xlsx / xls
pip install insightsmith[viz]         # + charts (matplotlib, plotly)
pip install insightsmith[pandas]      # + a .to_pandas() escape hatch
pip install insightsmith[stats]       # + scipy / statsmodels / scikit-learn
pip install insightsmith[fireducks]   # + the pandas-compatible engine
pip install insightsmith[pdf]         # + printing a report to PDF
```

Base install is eight dependencies: polars, typer, rich, charset-normalizer,
psutil, httpx, jinja2 and prompt_toolkit. No torch, no pandas, no agent
framework.

You also need [Ollama](https://ollama.com) with a model pulled, for everything
except `ismith look`.

```bash
ismith init      # writes the config, checks Ollama, offers to pull a model that fits
```

## Usage

| Command | What it does |
|---|---|
| `ismith look` | Detect the format, profile the data. No LLM. |
| `ismith ask` | Answer one question by writing and running code. |
| `ismith chat` | Ask many, in a conversation that remembers. |
| `ismith forge` | Full autonomous pass, written up as a report. |
| `ismith doctor` | Probe the machine, recommend models that fit. |
| `ismith models` | Show which model each role resolves to. |
| `ismith init` | Set up config and a local model. |

### Profile a file

```bash
ismith look data/sales.csv
ismith look data/sales.csv --json     # machine-readable
ismith look data/sales.csv --card     # exactly what a model would be shown
```

Prints the detected format with a confidence score and what was assumed, then a
column table (dtype, semantic type, nulls, cardinality, distribution) and any
quality notes. Works with no model installed.

### Ask a question

```bash
ismith ask data/sales.csv "which region grew fastest last quarter?"
ismith ask data/sales.csv "correlation between discount and churn" --chart
ismith ask data/sales.csv "average order value by segment" --engine pandas
```

The code is generated, checked by an AST gate, run in a sandboxed subprocess, and
printed alongside the answer. On Linux with bubblewrap installed, that subprocess
also gets no network and can't see any of your files beyond its own copy of the
data. If it crashes, the traceback is fed back and it tries again, up to three
times.

<img src="https://raw.githubusercontent.com/SofianeOuaari/insightsmith/main/assets/chart-example.png" alt="A bar chart produced by ismith ask --chart" width="620">

Useful flags: `--approve` (see the code before it runs; `chat` and `forge` take it
too), `--no-code`, `--critique/--no-critique`, `--engine polars|pandas|fireducks`,
`--chart`, `--dark`, `--json`.

### Hold a conversation

```bash
ismith chat data/sales.csv
ismith chat data/sales.csv --engine pandas
```

`ask` pays for sniffing, loading and profiling on every question and forgets the
answer. `chat` keeps all three, so a follow-up can refer to what came before.

```
> what is the total revenue by region?
> now show only the top 2 of those        <- it remembers what "those" were
```

<img src="https://raw.githubusercontent.com/SofianeOuaari/insightsmith/main/assets/repl_screenshot.png" alt="The insightsmith REPL, showing the banner and the command list" width="760">

Tab completes on your file's own column names, which is where a question most
often goes wrong. History persists between sessions.

| Command | |
|---|---|
| `/columns` `/card` `/ideas` | what is in the file, and what is worth asking |
| `/code` `/chart` `/critique` | toggle what each answer shows |
| `/engine pandas` | switch the API the generated code targets |
| `/save out/` | forge the conversation into a report and a notebook |
| `/undo` `/clear` | forget the last turn, or all of them |

What a later turn is shown is the question, the code and the *shape* of each
earlier result: column names and a row count, never the rows themselves. The
rule that keeps raw records off the wire matters more here than anywhere, since
a transcript is resent on every turn.

### See what is worth analysing

```bash
ismith look data/sales.csv --ideas
```

<img src="https://raw.githubusercontent.com/SofianeOuaari/insightsmith/main/assets/ideas-example.png" alt="Eight ranked analysis ideas, each naming the columns it needs" width="720">

Ideas come back ranked, each naming the columns it needs. **Any idea referencing a
column the card does not contain is discarded before you see it**, which removes
most hallucination for the price of a set-membership test.

### Forge a report

```bash
ismith forge data/sales.csv -o out/                        # propose analyses, answer them, write it up
ismith forge data/sales.csv "which region grew?" -o out/   # or ask your own
ismith forge data/sales.csv -o out/ -n 15 --pdf
```

Four files land in the output directory:

| File | What it is |
|---|---|
| `report.html` | The report, with figures inline, a contents rail, light and dark |
| `report.md` | The same content as Markdown, for a repo or a wiki |
| `report.ipynb` | The run rebuilt as a notebook that executes |
| `report.pdf` | With `--pdf`, and the `pdf` extra installed |

Every finding carries the code that produced it, the caveats the critic raised, a
confidence index and how many attempts it took. A question that fails is listed
under "Not answered" rather than dropped.

<img src="https://raw.githubusercontent.com/SofianeOuaari/insightsmith/main/assets/report_generation_example_2.png" alt="One finding: the narrative, the result table and the chart behind it" width="680">

The notebook is not a transcript. Its first cell rebuilds the dataframe from the
original file so every later cell runs, and it says so when the run was on a
sample and re-running will not reproduce the numbers.

### Pick a model for your machine

```bash
ismith doctor        # GPU, RAM, and the models that fit
ismith models        # which model answers as coder, critic, narrator
```

Both also show how much memory each model you configured needs. Before the
first question, `ask`, `chat` and `forge` check that number against what is
free. If the model won't fit they stop and say so, because Ollama would load it
anyway and swap until the machine freezes. `--force` loads it regardless.

## Configuration

`~/.insightsmith/config.toml`, written on first run and commented.

```toml
engine = "polars"          # polars | pandas | fireducks

[roles]
planner = "ollama/qwen3:8b"   # ideas and plans
coder   = "ollama/qwen3:8b"
critic  = "ollama/qwen3:8b"
cheap   = "ollama/qwen3:8b"   # the narrator and other short replies

[budget]
local_only = true          # a remote model becomes a hard error

[ollama]
num_ctx = 8192             # less saves memory on a small machine
timeout = 300              # seconds per reply; raise it if your machine is slow

[sandbox]
isolation = "auto"         # auto | required | off; bubblewrap, Linux only
```

Top-level keys come before the first `[table]`, as TOML requires. A key
insightsmith doesn't know is an error that lists the keys it does, so a typo
can't be silently ignored. `INSIGHTSMITH_LOCAL_ONLY=1` turns `local_only` on
from the environment.

## As a library

```python
from insightsmith import sniff, load, profile

spec = sniff("data/sales.csv")
print(spec.format, spec.encoding, spec.confidence, spec.warnings)

frame = load(spec)  # a Polars LazyFrame; nothing read yet
result = profile(spec)
print(result.summary())
```

What `insightsmith` exports at the top level (its `__all__`) is the public API,
and it follows semantic versioning. The submodules are internal and can change
in any release.

## JSON output

`look`, `ask`, `doctor` and `models` take `--json`. Stdout then carries one JSON
object and nothing else, so it pipes straight into `jq`; progress and warnings
go to stderr. When a command fails, stdout stays empty, the exit code is 1 and
the error is on stderr.

Every object starts with `schema_version`, which is `1` for now. It goes up
only when a field is removed, renamed or changes meaning. New fields can appear
without it changing, so skip any key you don't recognise. Sizes ending in `_gb`
are decimal gigabytes, and rates are fractions from 0 to 1.

**`ismith look --json`**

| Field | What it holds |
|---|---|
| `source` | What the file turned out to be: `path`, `format`, `encoding`, `compression` (`none`, `gzip`, `zstd` or `zip`), `confidence`, and `warnings`, which say what was assumed when confidence is below 0.8. `dialect` is null except for delimited text, where it has `delimiter`, `quotechar`, `doublequote`, `escapechar`, `has_header`, `decimal`, `thousands`, `comment_prefix` and `line_terminator`. |
| `n_rows`, `n_columns` | The size of the table. |
| `estimated` | True when the file was large enough to profile from a sample. |
| `sampled_rows` | How many rows the statistics were computed on. |
| `columns` | One object per column, below. |
| `issues` | Quality problems, each with `kind`, `message`, `severity` (`info` or `warning`) and `column`, which is null for a problem with the whole table. |
| `candidate_keys` | Columns that are unique and never null, so could serve as a key. |
| `card`, `card_hash` | Only with `--card` or `--ideas`: the dataset card exactly as a model receives it, and the hash runs are cached by. The card's layout follows the prompts rather than this schema, and can change in any release. |
| `ideas` | Only with `--ideas`: each idea has `rank`, `question`, `rationale`, `method`, `columns`, `expected_artifact` and `effort`. |

Each column has:

| Field | What it holds |
|---|---|
| `schema` | `name`, `dtype` (the Polars type), `semantic` (`numeric`, `boolean`, `temporal`, `categorical`, `text`, `identifier` or `empty`) and `nullable`. A text column read as dates also has `temporal_format`, a strptime pattern, and `temporal_ambiguous`, true when day-first and month-first fit equally well. |
| `null_count`, `null_rate`, `n_unique` | Missing values, as a count and as a fraction, and how many distinct values there are. |
| `estimated` | Whether these figures come from a sample. |
| `numeric` | For numbers: `minimum`, `maximum`, `mean`, `median`, `std`, `q1`, `q3`, `zeros`, `negatives` and `skew`. |
| `categorical` | `n_unique`, `top` as `[value, count]` pairs, and `imbalance_ratio`, the most common value's count over the least common's. |
| `temporal` | `earliest`, `latest` and `n_unique`. |
| `text` | `n_unique`, `min_length`, `max_length`, `mean_length` and `empty_strings`. |
| `iqr_outliers`, `modified_z_outliers` | Outliers counted two ways: outside the IQR fences, and by the median-based modified z-score. |
| `numeric_text` | True for a text column where every value parses as a number. |

Of `numeric`, `categorical`, `temporal` and `text`, the ones that don't apply
are null.

**`ismith ask --json`**

| Field | What it holds |
|---|---|
| `question` | The question as asked. |
| `code` | The code that produced the answer. |
| `explanation` | The model's short account of that code. |
| `kind` | `frame` for a table, `value` for a single value, `repr` for something that isn't JSON, or `none`. |
| `value` | The value, or its Python repr (up to 2000 characters) when `kind` is `repr`. Null for a table. |
| `rows` | The table as a list of row objects when `kind` is `frame`, otherwise null. |
| `attempts` | How many tries it took, at most 3. |
| `narrative` | What the result means, in words. Empty with `--no-narrate`. |
| `artifacts` | Paths of the figures saved with `--chart`. |
| `critique` | Null with `--no-critique`. Otherwise `verdict` (`sound`, `qualified` or `unsound`); `confidence`, an index from 0 to 1 computed from the caveats, not a probability; `answered`, the critic model's call on whether the answer addresses the question, null when it wasn't asked; and `caveats`, each with `code`, `severity` (`note`, `warning` or `serious`) and `message`. |

**`ismith doctor --json`**

| Field | What it holds |
|---|---|
| `system` | `os_name`, `os_release` and `arch`; `cpu` with `model`, `physical_cores`, `logical_cores` and `max_mhz`; `memory` with `total_gb` and `available_gb`; `disk_free_gb`; and the probe's `warnings`. |
| `accelerators` | One per GPU: `vendor` (`nvidia`, `amd`, `apple`, `intel` or `unknown`), `name`, `memory_total_gb`, `memory_free_gb`, `compute_capability`, `unified` (memory shared with the CPU, as on Apple silicon) and `confidence`, below 1 when the figures came from a weak source such as lspci. |
| `context` | The context length the KV cache was sized for, set by `--context`. |
| `installed` | The models Ollama already has. |
| `recommendations` | The best fit for each role: `role`, `installed`, the catalog's `model` (`tag`, `params_b`, `n_layers`, `n_kv_heads`, `head_dim`, `context_length`, `default_quant`, `roles`, `architecture`, `license`, `tier`, `source` and `note`), and its `fit`, below. |
| `configured` | The Ollama models your config names and Ollama has: `role`, `model`, `num_ctx`, then `memory_gb`, `placement`, `free_gb` and `fits_free_memory` as `models` gives them. |

A `fit` has `weights_gb`, `kv_cache_gb` and `total_gb`; the `context` it was
sized for; `placement` (`gpu`, `unified`, `partial` for split between GPU and
CPU, or `cpu`); the `device`; `n_gpu_layers` when the model is split;
`tokens_per_second`, estimated from published memory bandwidth and null when
that is unknown; a `reason` in words; and `tight`, true when the model fits the
machine but not the memory free right now.

**`ismith models --json`**

| Field | What it holds |
|---|---|
| `config_path` | The config file that was read, or null when none could be written. |
| `local_only` | Whether remote models are refused. |
| `roles` | One per role, with `role`, `model` as configured and `reachable`. A reachable role adds `local`, `strategy` (how structured output is asked for: `tool_calling`, `json_mode` or `prompted_json`), `context_window` and `tool_calling`, and for an Ollama model whose size is known, `memory_gb`, `placement`, `free_gb` and `fits_free_memory` (false when loading it now would swap). An unreachable role adds `detail`, saying why. |

## How it works

```text
sniff -> load -> profile -> card -+- ideation -> ranked ideas
                                  |
                                  +- question -> coder -> sandbox -> critic
                                                   ^        |
                                                   +- retry -+   (max 3, traceback fed back)
                                                            |
                                                            +-> viz -> narrator -> report
```

Polars `LazyFrame` is the internal representation, so Parquet, Arrow, NDJSON and
UTF-8 CSV are scanned rather than loaded. `--engine` picks the API the *generated
snippet* is written against; Parquet is the handover, so a result is a Polars
frame whichever engine ran.

The coder is given worked examples from a bundled recipe book matched to the
shape of your question. Measured on qwen3:8b across 15 questions, that took
answered-on-first-attempt from 13/15 to 15/15 and halved the median time.

**Formats loadable today:** csv, tsv, xlsx/xlsm (`[excel]`), xls, parquet,
feather/arrow, json, jsonl/ndjson. Formats that are detected but not yet loadable
say so rather than failing obscurely.

## Limits

Worth stating plainly, in advance.

- **LLMs write wrong code confidently.** `ismith ask` prints the code for exactly
  that reason. The retry loop fixes code that *crashes*; it cannot tell that a
  snippet ran cleanly and answered the wrong question.
- **The critic reduces statistical nonsense; it does not remove it.** It checks a
  fixed list of computable things, so it cannot catch a confounder, survivorship
  bias, or a question that was the wrong question. A clean verdict means nothing
  on the list fired, not that the analysis is sound. Confidence is an index
  computed from the caveats, not a probability that the answer is right.
- **Without bubblewrap, the sandbox is defence in depth, not a security
  boundary.** On Linux with bubblewrap installed it is a real wall, shared kernel
  aside. On macOS and Windows it is filters only. See [SECURITY.md](SECURITY.md).
  Resource limits are POSIX-only; on Windows the AST gate and the timeout are all
  there is.
- **Large files are profiled on a sample.** Above a size threshold every affected
  statistic is marked `estimated`. Row counts stay exact, distributions are
  approximate, and an answer computed on such a file carries a caveat.
- **PII masking is best-effort.** It catches values that look like contact details
  or identifiers, but it can't recognise a name. That's why free-text columns,
  like notes or descriptions, show only their length on the card and never their
  values. A name in a short category column, or an identifier in a format it
  hasn't seen, still gets through. If data must not leave the machine, set
  `local_only`.
- **`--chart` often has nothing to draw.** Roughly two answers in five are a
  single number, and the chart is skipped with the reason given rather than a
  meaningless figure produced.
- **Dates are inferred, and `04/01/10` is genuinely ambiguous.** Where day-first
  and month-first both fit, the chosen format is reported as a quality note
  rather than picked silently.
- **Throughput figures are estimates, not benchmarks.** `ismith doctor` derives
  tok/s from published peak memory bandwidth, which no real decode loop reaches.
  Devices missing from that table report `unknown`.
- **FireDucks does not run everywhere.** Linux x86_64 and macOS arm64 only, which
  is why Polars is the default.

## Contributing

```bash
uv sync --all-extras
uv run pytest
uv run ruff check --fix && uv run ruff format
uv run mypy src
```

Conventional Commits. One feature, one branch, one squashed PR.

## License

Apache-2.0. See [LICENSE](LICENSE).
