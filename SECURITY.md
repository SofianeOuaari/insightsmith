# Security

insightsmith runs code written by a language model against your data, on your
machine, at your request. That is the product. This document says what the
sandbox around it does and — more importantly — what it does not do.

## Reporting a vulnerability

Open a [security advisory](https://github.com/SofianeOuaari/insightsmith/security/advisories/new)
rather than a public issue. Include the version, your platform, and a snippet
that reproduces the behaviour.

## The threat model, stated plainly

The sandbox is built on the assumption that **a model may produce dangerous code
by accident**: a stray `import os`, a path that walks out of the working
directory, a loop that never ends, an allocation that takes the machine down.
That is the realistic failure, and the layers below address it.

**On Linux with bubblewrap installed, there is also a wall.** The generated
code runs in namespaces of its own, the mechanism Flatpak uses: no network, a
read-only view of the system libraries and the Python installation, and a
scratch folder holding the copy of your data it was handed. That folder is the
only place it can write anything that outlasts the run. Your home directory,
`/etc` and the rest of your files are not there to be reached.
It shares your kernel, so it is container-grade rather than a VM, and a kernel
exploit would get out.

**Everywhere else, the layers are filters, not a boundary.** On macOS, on
Windows, and on Linux without bubblewrap, if someone can choose the text sent to
your model, treat anything it writes as hostile and do not rely on the sandbox
to contain it. Python is not a language in which untrusted code can be contained
by inspection; a sufficiently determined bypass of an AST filter always exists.
Run the whole tool in a container, a VM or as a separate unprivileged user if
that is your situation.

## What is actually enforced

| Layer | What it does | Where it fails |
|---|---|---|
| **AST gate** | Allowlists imports and refuses `_`-prefixed names in `from … import`. Refuses `eval`, `exec`, `compile`, `__import__`, `open`, `getattr`, `globals` and the other dynamic builtins wherever their name appears, not only where they are called. Refuses any `_`-prefixed attribute, and any attribute named after a module that leads out of the sandbox (`os`, `sys`, `subprocess`, `pathlib`, …). Refuses library calls that read a file (`read_*`, `scan_*`) or write one to a named target (`write_*`, `sink_*`, `to_csv`, `savefig`, …) | Static analysis only. It cannot reason about values, and a novel route through an allowed library is not covered |
| **Fresh namespace** | The snippet runs in a namespace of its own holding `df`, the engine's alias (`pl` or `pd`), `result` and `fig`, with builtins that omit everything the gate refuses. The runner's own modules and variables are not in it | Every object the snippet can reach is still a Python object, and objects lead to other objects |
| **Guarded import** | `import` inside the snippet applies the gate's allowlist at runtime: no relative imports, no private names, and no disallowed module reached through an allowed one | It guards the import statement. A module that is already loaded can still be reachable through attributes the gate did not refuse |
| **Audit hook** | `sys.addaudithook`, installed just before the snippet runs and impossible to remove: refuses starting processes, opening network connections, and loading a native library through `ctypes` unless it is a file inside the Python installation (packages such as scipy and scikit-learn load their own that way on Windows). File writes and filesystem changes are confined to the scratch directory; reads to the scratch directory, the Python installation and `sys.path` | It only sees what Python audits. Native code is invisible to it: polars reads and writes files in Rust and numpy in C, which is why the gate refuses library I/O by name |
| **Separate process** | `sys.executable -I`, fresh temp directory, scrubbed environment (no credentials, no proxies, no `PYTHON*`), stdin closed | Same user, same filesystem permissions as you, unless OS isolation applies |
| **OS isolation** | On Linux, bubblewrap: its own namespaces, no network, the system and Python read-only, the scratch directory the only writable place, nothing else of your files visible, killed with its parent. See below | **Linux only**, and only where bubblewrap is installed and can start. Shares your kernel |
| **Wall-clock timeout** | Kills after 60s by default | — |
| **`RLIMIT_CPU`** | Terminates a looping snippet | **POSIX only** |
| **`RLIMIT_AS`** | Caps address space at 4 GB | **Linux only** — see below |
| **`RLIMIT_FSIZE`** | Caps written file size at 256 MB | **POSIX only** |
| **Data staging** | The snippet gets a Parquet copy in a scratch directory, never a path into your tree | Without OS isolation, native code the gate does not recognise can still reach any file your user can |
| **`--approve`** | Prints the code and waits for you | Off by default for `ask`, `chat` and `forge` |

### Where it fails

- **Native code is not seen by the audit hook.** The hook is called for what the
  Python runtime audits. A library that does its work in Rust or C (polars file
  I/O, numpy) bypasses it entirely, and the gate catching such calls by name is
  the only thing that stops them.
- **Python cannot be contained by inspection.** Every layer above is a filter.
  Together they stop a model's accidents, and a deliberately crafted bypass of
  all of them is still to be expected.
- **Untrusted prompts need OS-level isolation.** insightsmith provides it on
  Linux with bubblewrap. Anywhere else, if someone else can choose the text sent
  to your model, run the whole tool inside a container, a VM or under a separate
  unprivileged user.

### OS isolation is Linux-only

On Linux, insightsmith runs the child under [bubblewrap](https://github.com/containers/bubblewrap)
when it is installed (`sudo apt install bubblewrap`, `sudo dnf install bubblewrap`).
It is set in `~/.insightsmith/config.toml`:

```toml
[sandbox]
isolation = "auto"      # the default
```

- `auto` isolates wherever bubblewrap works. Where it does not, the code runs
  with the filters alone, and on Linux `ismith` says so once per command.
- `required` refuses to run generated code without isolation. `ismith` stops
  before asking the model anything.
- `off` never isolates.

bubblewrap being installed is not enough on its own. Inside most containers,
and on systems that restrict unprivileged user namespaces (recent Ubuntu
releases can, through AppArmor), it cannot start. insightsmith runs
Python under it once per process to find out, rather than trusting that the
binary exists. `SandboxResult.isolated` reports whether a given run was isolated.

macOS has `sandbox-exec`, which Apple has deprecated and which could not be
tested for this release, and Windows has nothing comparable that works without
administrator rights. On both, the filters above are all there is.

### The memory cap is Linux-only

`RLIMIT_AS` caps *virtual* address space, not memory actually touched, and Rust
allocators reserve virtual space far in excess of what they use. On Linux a
polars import peaks around 400 MB and a 4 GB cap leaves real work alone. On
macOS the reservation is large enough that the same cap kills the import before
any snippet runs, so it is not applied there. `SandboxResult.memory_capped`
reports whether it was, and a snippet that allocates without bound on macOS will
be stopped by the CPU limit or the timeout rather than by a memory ceiling.

### On Windows, the resource limits do not exist

`resource.setrlimit` is POSIX-only. On Windows the gate, the fresh namespace,
the guarded import, the audit hook and the wall-clock timeout still apply, and
no resource limit does: a snippet that allocates without bound can exhaust
memory, and one that writes without bound can fill the disk.
`SandboxResult.limits_enforced` reports which situation you are in.

### The process runs as you

There is no separate user. Without OS isolation the child has your user's
permissions and can reach anything you can: the gate and the audit hook are
what stand between a generated snippet and your home directory, and both are
filters, not a jail. Under bubblewrap it still runs as you, but your files are
simply not in the filesystem it can see.

## Deliberate deviations from the design document

**`-I` without `-S`.** §7 specifies both. `-S` skips `site`, which removes
`site-packages` and makes `import polars` fail, so the snippet could not do its
job. `-I` alone still discards `PYTHONPATH`, other `PYTHON*` variables and user
site-packages, which is the injection route that matters. The cost is that `.pth`
files already installed in the environment still execute.

**Results are JSON or Parquet, never pickle.** §7 suggests returning results in a
pickle file. Unpickling is arbitrary code execution *in the parent process*,
which would hand back everything the sandbox had just taken away. Scalars come
back as JSON, frames as Parquet.

**`RLIMIT_NPROC` is not set by default.** §7 lists it. It is per-UID rather than
per-process — it counts every process your user already has — so any workable cap
is either far beyond anything a snippet could reach or immediately fatal. It also
caps threads, and polars spawns them at import, so a low value kills the process
before the snippet runs. Process spawning is refused by the gate, which does not
allow `os`, `subprocess` or `multiprocessing`, and by the audit hook instead.
`Limits(processes=…)` sets it if you want it.

## What you can do

- On Linux, install bubblewrap. Set `isolation = "required"` under `[sandbox]`
  if code should never run without it.
- Run `ismith ask --approve` (or `chat` and `forge` with `--approve`) to see
  every snippet before it executes.
- Set `local_only = true` in `~/.insightsmith/config.toml` so no data leaves the
  machine.
- Work on a copy of sensitive data, in a directory containing nothing else.
- On untrusted input without bubblewrap, run the whole tool inside a container.
