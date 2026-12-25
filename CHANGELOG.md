# Changelog

All notable changes to this project are documented here. This file is generated
by [git-cliff](https://github.com/orhun/git-cliff) from the commit history.

## [1.0.0] - 2026-12-25

### Bug fixes

- **privacy**: Keep free-text values off the dataset card by default
- **sandbox**: Bind every site-packages on sys.path under bubblewrap
- **cli**: Say what ismith does in --help, and what is wrong with a bad path
- **io**: Stop telling SPSS, Stata and SAS users support arrives in 0.9.0
- **sandbox**: Bind the link a uv venv's python points through under bubblewrap

### Documentation

- **readme**: Drop the PyPI version badge

### Features

- **sandbox**: Run generated code under bubblewrap on Linux, set by [sandbox] isolation
- **config**: Freeze config keys and --json output for 1.0

## [0.10.0] - 2026-12-25

### Bug fixes

- **critic**: Flag a Pearson correlation that disagrees with Spearman
- **critic**: Flag nulls filled with a constant
- **critic**: Flag drop_nulls() over the whole frame
- **critic**: Stop flagging rankings, null listings and pandas null handling
- **narrator**: Say a refused question was not answered instead of reading an empty result
- **privacy**: Keep personal values out of the card, chat history and retry prompts
- **viz**: Skip one-row charts and give each key combination its own series
- **cli**: Rank forge findings on tiny groups after the rest
- **profiling**: Show a text date column's range in the file's own format
- **io**: Read grouped numbers, 3-decimal prices and late or cp1250 encodings correctly
- **critic**: Retry a NaN result and put an unsound verdict before the answer
- **critic**: Recognise a mean written as a sum over a count
- **hardware**: Convert nvidia-smi MiB correctly and list more GPUs' bandwidth

### Continuous integration

- Run the macOS tests on Python 3.13 only

### Documentation

- **readme**: Drop the CI status badge
- **readme**: Mention the memory check, --approve on chat and forge, and [ollama]

### Features

- **llm**: Load the Ollama model before the first question, with a configurable timeout
- **cli**: Add --approve to chat and forge
- **cli**: Warn before loading a configured model that does not fit in free memory

### Testing

- **viz**: Accept either JSON spelling of a combined series name

## [0.9.3] - 2026-12-24

### Bug fixes

- **knowledge**: Make three recipes run on data loaded from a CSV

### Continuous integration

- Run the macOS tests on Python 3.10 and 3.13 only

### Testing

- **knowledge**: Guard recipe routing with labelled questions

## [0.9.2] - 2026-12-24

### Bug fixes

- **llm**: Re-ask a model that skipped the tool call with the schema, in JSON mode
- **llm**: Keep Ollama's num_ctx fixed per session
- **coder**: Ask for pandas, not Polars, in pandas and FireDucks mode

## [0.9.1] - 2026-12-24

### Bug fixes

- **sandbox**: Run snippets in a fresh namespace with guarded builtins
- **gate**: Refuse banned names anywhere, private from-imports and module attributes
- **gate**: Refuse file I/O through library functions
- **sandbox**: Add a runtime audit hook to the runner
- **llm**: Read OLLAMA_HOST without a scheme or port the way Ollama does
- **config**: Honour local_only at the top level, and fix the README's config
- **config**: Decide local_only by the address a provider uses, not its name
- **profiling**: Mask the card's top values, and redact them when they hold contact data
- **sandbox**: Evaluate a bare Polars expression against df
- **ideation**: Read an idea's columns from other keys or its text
- **profiling**: Stop the PII masker turning dates into <phone>
- **sandbox**: Keep the key columns of a pandas result with a MultiIndex
- **sandbox**: Cap BLAS and OpenMP threads alongside polars
- **config**: Refuse unknown roles, and warn about keys that load but do nothing
- **cli**: Keep ask --json output to the JSON alone
- **cli**: Make look -n 8 ask for ideas
- **repl**: Draw the chart after each answer when /chart is on
- **report**: Tell failed questions apart from ideas forge never tried
- **llm**: Retry an Ollama chat once after a server error
- **io**: Say a file is empty instead of that its format is unknown
- **hardware**: Leave memory headroom and warn when a model will swap
- **sandbox**: Let installed packages load their own native libraries

### Documentation

- **security**: Describe the namespace, guarded import, gate rules and audit hook

### Testing

- **coder**: Assert the exception class survives, whatever polars names it

## [0.9.0] - 2026-10-04

### Features

- **repl**: Ismith chat, a conversation that remembers

## [0.8.5] - 2026-09-20

### Features

- **report**: Forge a run into HTML, Markdown, PDF and a notebook

## [0.8.4] - 2026-09-16

### Features

- **knowledge**: Recipe books of worked answers, one per engine

## [0.8.3] - 2026-09-15

### Features

- **cli**: Write the config on first run, and add ismith init

## [0.8.2] - 2026-09-13

### Features

- **engine**: Add pandas, and fix what a synthetic corpus found

## [0.8.1] - 2026-09-08

### Bug fixes

- **coder,ci**: Keep the snippet frame when a traceback is truncated

### Features

- **narrator**: Say what the result means, and round it first

## [0.8.0] - 2026-09-07

### Features

- **engine**: Choose between Polars and FireDucks for generated code

## [0.7.3] - 2026-09-02

### Bug fixes

- **coder, critique, viz**: What a 45-question sweep turned up. Corrections now answer the pandas habits that dominated the failures, groupby, wort values, GroupBy.mean("col"). Expr namespaces. Each is probed against the installed polas so a suggestion cannot name a missing method. Double-escaped replies are repaired rather than retried three times.A breakdown answered with a single row is measured rather than asked. 'per year' against a Year column with one row cannot be answering it, and that finding overrules a model that called it sound seven times running. Numbers stored as text are flagged on the card, and folding an oversized bar chart no longer puts the string 'other' into a numeric axis. README documents all of it. Numps to 0.7.3.

## [0.7.2] - 2026-09-01

### Bug fixes

- **coder,critique**: Say what to use, and catch counts that became floats

## [0.7.1] - 2026-09-01

### Bug fixes

- **io,profiling**: Read keyed JSON as rows, and keep the card inside its budget

## [0.7.0] - 2026-09-01

### Features

- **critique**: Measure what can be measured, ask only what cannot

## [0.6.3] - 2026-08-30

### Bug fixes

- **viz,execution**: Stop charts and results asserting what the data does not say

## [0.6.2] - 2026-08-29

### Bug fixes

- **viz,coder**: Say what actually went wrong

## [0.6.1] - 2026-08-29

### Bug fixes

- **llm**: Size num_ctx to the prompt so ollama stops truncating it

### Features

- **knowledge**: Give the coder a Polars reference to retrieve from

### Testing

- **cli**: Assert the guide flag exists, not how ric renders it

## [0.6.0] - 2026-08-27

### Continuous integration

- Let mypy resvole without the viz extra installed

### Features

- **viz**: Add the chart theme and render
- **execution**: Add the artifact store Every figure records the question, the code and the card has that produced it
- **agents**: Add the viz agent. It picks a form and the column roles: it never writes plotting code, so a chart cannot be malformed by a bad snippet
- **cli**: Add --chart to ismith ask, and bump to 0.6.0

### Chrore

- **release**: V0.6.0

## [0.5.1] - 2026-08-23

### Documentation

- Add the logo and an ideation screenshot to the README

## [0.5.0] - 2026-08-23

### Bug fixes

- **execution**: Making the sandbox work
- **execution**: Stop scrubbing the child environment into uselessness polars probes the CPU via CPUID at import

### Documentation

- Add SECURITY.md and document the sandbox States plainly that this defense in depth against a model erring by accident

### Features

- **execution**: Add the AST gate and subprocess sandbox
- **agents**: Add the coder agent with a retyr-on-traceback loop
- **cli**: Add `ismith ask`, and name the config path, ask writes a snippet, runs it sandoxed, and prints the answer with the code tahat produced it

## [0.4.2] - 2026-08-23

### Bug fixes

- **agents**: Retry once when every idea names a bac column

### Continuous integration

- Stop installing optional extras in the lint job

### Features

- **cli**: Let --ideas take a counter

## [0.4.1] - 2026-08-23

### Bug fixes

- **llm**: Stop reasonings model timing out on structured output

### Build and packaging

- Bump to 0.4.1

## [0.4.0] - 2026-08-09

### Build and packaging

- Bump to 0.4.0 and document the the dataset card

### Features

- **profiling**: Add the dataset card and best-effort PII masking.
- **cli**: Add `ismith look --ideas` and --card
- **agents**: Add the ideation agents

## [0.3.0] - 2026-08-03

### Build and packaging

- Add httpx and tomli, bump to 0.3.0, document the provider layer

### Features

- **llm**: Add the provider layer, config and capability-aware router
- **cli**: Add `ismith models`

### Housekeeping

- Ignore the local example dataset

### Testing

- Fail any test that opens a real HTTP connection

### Chorse

- **release**: V0.3.0

## [0.2.0] - 2026-07-29

### Build and packaging

- Add psutil, bump to 0.2.0, document ismith doctor

### Features

- **hardware**: Probe the machine and size models against it
- **cli**: Add `ismith doctor`

## [0.1.1] - 2026-07-29

### Bug fixes

- **profiling**: Infer date formats after loading so a bad date cannot fail the read

### Build and packaging

- Bump version to 0.1.1

### Documentation

- Note that date formats are inferred and may be ambiguous

## [0.1.0] - 2026-07-27

### Bug fixes

- **sniff**: Read sparse non-ASCII as cp1252 and find headers after comments

### Build and packaging

- Add packaging, tooling, CI and release workflows
- Configure git-cliff and package the changelog

### Documentation

- Add initial README
- Add design specification
- Add CLAUDE.md engineering rules
- Rewrite the README for the 0.1.0 foundation

### Features

- **sniff**: Detect source format via extension, magic bytes and dialect probe
- **io**: Load csv, excel, parquet, arrow and json behind one interface
- **profiling**: Add schema, statistics and quality checks
- **cli**: Add `ismith look` with rich tables and --json

### Housekeeping

- Stop tracking docs/ in git
- Stop tracking CLAUDE.md in git
- Ignore local-only CLAUDE.md and docs/

### Testing

- Close the sqlite fixture connection explicitly
