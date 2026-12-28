# TESTING.md

How the Tree* packages are tested: which tests run where, when, and
within what budget. The rules live here, in TreeAMR, and hold for every
Tree* repository; each repository's `CLAUDE.md` links to this file and
states only what is its own (see [What each repository
records](#what-each-repository-records)).

**In force in every Tree* repository** since 2026-12-09; how each
changed over is in [HISTORY.md](HISTORY.md), "Development environment
and CI", *Test tiers and budgets*, which also has what Erik decided
and when; he accepted these rules as a whole on 2026-12-09. The rules
for GitHub's caches ([Quick, on GitHub](#quick-on-github)) are newer,
and so far only TreeAMR and TreeGRRMHD follow them.

**Contents**

- [Principles](#principles)
- [Tiers and runs](#tiers-and-runs)
  - [The three tiers](#the-three-tiers)
  - [The five runs](#the-five-runs)
- [The runs](#the-runs)
  - [Quick, on GitHub](#quick-on-github)
  - [Local, on the laptop](#local-on-the-laptop)
  - [Gate, on a cluster](#gate-on-a-cluster)
  - [Scheduled, on GitHub](#scheduled-on-github)
  - [Full, on a cluster](#full-on-a-cluster)
- [Assigning a test to a tier](#assigning-a-test-to-a-tier)
- [Shared test code](#shared-test-code)
- [Budgets](#budgets)
- [Keeping every tier green](#keeping-every-tier-green)
- [What each repository records](#what-each-repository-records)

## Principles

1. **Each run checks what only it can check.** GitHub has a clean
   environment and forced bounds checks; a cluster has cores, CUDA and
   the site's MPI; the laptop has arm64, macOS and Metal. A suite is not
   run in full in three places.
2. **A budget is a limit, not a hope.** A run that exceeds its budget is
   fixed by moving tests to a later tier, never by waiting longer
   ([Budgets](#budgets)).
3. **Safe by default.** A bare `Pkg.test()`, on any machine, runs the
   quick tier on a budget of three cores. Anything larger is asked for
   by name. A run sizes itself by its budget, never by the machine it
   finds itself on.
4. **A green tick claims no more than it ran.** A test that a tier
   leaves out is reported as skipped, by name.
5. **No test goes unrun for long.** Every test belongs to a tier that
   runs at least once a week, so that a failure is found near the change
   that caused it.
6. **The release is the hard gate.** Downstreams take a package from the
   registry, so a fault on `main` reaches them only through a release.

## Tiers and runs

A **tier** is a set of tests. A **run** is a tier in a configuration
(backend, threads, ranks, bounds checks) at a place.

### The three tiers

The tiers are nested, `quick ⊆ gate ⊆ full`, and a test carries the
smallest tier that includes it.

| Tier | Sized for | Holds |
|---|---|---|
| `quick` | one job on a GitHub runner | every claim at its cheapest instantiation |
| `gate` | ten minutes on one cluster node | everything a merge must not break |
| `full` | a cluster job of up to two hours | every test the repository has |

A repository defines only the tiers it needs. A suite that fits the
quick budget is all `quick`, and its other tiers are the same set.

### The five runs

| Run | Tier | Where | When | Budget |
|---|---|---|---|---|
| quick | `quick` | GitHub, Linux x86-64 | every push to a pull request and to `main` | 10 min a job, at most 4 jobs |
| local | `quick` | the laptop, CPU and Metal | before a pull request is opened | 5 min, 3 cores, 8 GB |
| gate | `gate` | a cluster, CPU and CUDA | on the head commit, before a merge | 10 min a job, at most 2 jobs |
| scheduled | `gate` | GitHub, Linux and macOS | daily if `main` changed, weekly always | 60 min a job |
| full | `full` | a cluster | before a milestone or a breaking release | 2 h a job |

A merge needs the quick run and the gate run green on the pull request's
head commit. The local run comes before both, since it is the only one
that costs no waiting.

## The runs

### Quick, on GitHub

What it adds is a clean environment resolved from the registry, x86-64
Linux, and `--check-bounds=yes`, which is the only place a stencil that
walks out of its block is caught.

- Julia 1.13, `ubuntu-latest`, bounds checks forced, no coverage, and
  the default budget of three cores, as on the laptop: the suites are
  bound by compilation, so three processes of one thread finish sooner
  than one of four. The suite on threads is the gate's and the scheduled
  run's.
- Every job ends within 10 minutes of its start, setup included (about
  2 minutes). Where a suite allows 5, it stays at 5.
- At most four jobs on a pull request, the documentation build among
  them. A repository splits them as it needs: an MPI job, or the quick
  tier in shards.
- A push to `main` runs the same jobs. They confirm the merged commit
  and keep the caches that pull requests restore from.
- Precompiled code is built for one fixed CPU, not the runner's own:
  `JULIA_CPU_TARGET` is `x86-64-v3` on Linux (AVX2 and FMA, which every
  runner has) and `apple-m1` on macOS, and the cache's key names it.
  GitHub's runners of one label have different CPUs, and a cache built
  for one of them is rebuilt on another, which costs a suite one to two
  of its ten minutes. Each job prints its runner's CPU, so that a slow
  run or a rebuilt cache can be matched to it. The same holds for the
  scheduled run and the documentation build.
- PoCL compiles the CPU kernels for one fixed CPU too:
  `POCL_KERNELLIB_NAME` is `avx2` in the x86-64 jobs, so that one kernel
  cache serves runners with and without AVX-512. `POCL_LLVM_CPU_NAME`
  does nothing on x86-64.
- **One Julia cache per set of Julia options** (CPU target, bounds
  checks, coverage), not one per job: `julia-actions/cache` with
  `include-matrix: false` and those options in `cache-name`, the same
  name in the quick and the scheduled run. The first job of a run to
  finish saves it, and the others log "Unable to reserve cache", which
  is no fault. Threads and test arguments do not change what is
  precompiled. A job with another environment
  (the documentation, a companion suite) has a cache of its own. A
  repository has 10 GB, and GitHub drops the caches that were not read
  for longest, so a cache per scheduled job can push out the ones that
  pull requests restore from.
- **A cache's key names the run** (`github.run_id` and
  `github.run_attempt`), not the commit. A cache is never overwritten,
  so under a key made of the commit a second scheduled run of one
  commit cannot save the kernels it compiled for a dependency that
  changed. `restore-keys` holds the key without the run, and finds the
  newest.
- No macOS job: the laptop covers macOS, and macOS runners are often
  not assigned at all.
- No viewer or figure job: those are the scheduled run's.
- Markdown and `docs/` changes run nothing, as now.

### Local, on the laptop

What it adds is arm64, macOS and Metal, and an answer in minutes before
anything is pushed or queued.

- The quick tier on the CPU, then the device tests on Metal in
  `Float32`.
- **A budget of three cores** (`TREE_TEST_CORES`, 3 unless set): at most
  three Julia processes working at any time, MPI ranks and spawned
  subprocesses counted, and at most three threads among them. A process
  that only waits for its children does not count. Precompilation is
  outside the runner's reach: set `JULIA_NUM_PRECOMPILE_TASKS=3` for it.
- **At most 8 GB resident in total.** macOS enforces no memory limit,
  so the limit is kept by the process count: a test process holds 1 to
  3 GB, most of it compiled code (TreeAMR's quick tier 1.4 GB a process,
  an MPI rank of its full workload 2 GB).
- **One test run at a time on the machine**, across every session and
  every repository. The runner takes a machine-wide lock,
  `~/.julia/tree-tests.lock`, and waits for it, saying which process
  holds it. A CI runner and a Slurm job take none (`TREE_TEST_LOCK=0`
  elsewhere).
- Five minutes from start to finish, for the quick tier on the CPU. The
  device tests on Metal come after it and do not count against the five
  minutes (Erik, 2026-12-09), though they run under the same budget of
  cores and the same lock.
- During development a session runs the test files of what it changed,
  under the same budget and the same lock.
- Not on the laptop: the gate and full tiers, downstream suites, and
  benchmarks. Those are cluster jobs.

### Gate, on a cluster

The main check before a merge. A node has the cores to run in ten
minutes what a GitHub runner needs an hour for, and it is the only
pre-merge place with a GPU and the site's MPI.

- On the head commit of the pull request, on any one of Symmetry, Fir,
  Nibi, Rorqual or Trillium. Two SimLaunch specs, a job each, since a job
  is either CPU nodes or GPUs. `jobs/gate.toml`, on one CPU node, with its
  runs side by side (`mode = "parallel"`), each given its share of the
  node's cores as its budget:
  - the gate tier at one thread with `--check-bounds=yes`;
  - the gate tier on threads;
  - the MPI tests under the site's MPI.

  `jobs/gate-gpu.toml`, on one GPU: the device tests on CUDA, in
  `Float64` and `Float32`, and the device MPI test where the repository
  has one.
- **Ten minutes of elapsed run time a job.** The wait in the queue and
  the preparation of the environment on the site do not count. The spec
  asks for 20 minutes, since a short job is backfilled sooner.
- If the queue is slow, the job goes to several sites and the others are
  cancelled once one starts.
- A TreeAMR pull request that changes an exported or `public` name also
  runs the gate tiers of TreeWave and TreeHydro against the commit, each
  as a job of its own from a scratch copy (`jobs/downstream.toml`), since
  a study holds one project.
- **The result is a commit status**, context `gate`, on the head commit:
  pending when submitted, then success or failure with the site and each
  run's time. `ci/gate.sh` submits the jobs and posts it; the session
  that opened the pull request runs it. A status belongs to a commit, so
  a new push needs a new gate run.
- This rule is the standing answer to "may the clusters be used" for
  gate and full jobs. Every other job still needs Erik's answer first
  (`CLAUDE.md`, "Commands").
- **`main` requires the `gate` status**, through branch protection.
  Branches need not be up to date with `main` before a merge, since a
  gate run per update of `main` would cost more than the quick run on
  the merged commit gives back. Administrators may bypass the
  requirement, and that is the waiver.
- Only Erik waives the gate, by merging past the requirement and saying
  why on the pull request.
- A pull request that changes only Markdown or `docs/` needs no gate;
  Erik merges it past the requirement.

### Scheduled, on GitHub

What it adds is the gate tier under bounds checks in a clean
environment, macOS, coverage, and whatever changed without a push: the
registry, and dependencies taken from `main` through `[sources]`.

- **Daily when `main` changed since the last scheduled run, and once a
  week regardless.** The repositories stay staggered, by 20 minutes
  from 17:00 UTC. GitHub starts a scheduled run hours late (5 to 11 in
  the second half of December 2026), and between 10:00 and 19:00 UTC it
  left half of the macOS jobs without a runner (70 of 131, against 4 of
  42 at the other hours that had any), so the times are chosen to start
  after that window at any delay from 2 to 14 hours. A run that late
  may start on the next day, so the weekly run is a cron line of its
  own, not a check of the date.
- The gate tier on the CPU, bounds checks forced, at one and at four
  threads, in as many jobs as it needs. Every job ends within 60
  minutes.
- One macOS configuration, at one thread, split into jobs only as the
  time budget and the runner's 7 GB need it, and into five at most: the
  account runs five macOS jobs at once, across all the repositories, and
  every further job is one more that may get no runner. A macOS job that
  was never assigned a runner (it ends cancelled with no steps) is
  rerun, and is not a failure.
- Coverage on one Linux cell that does not force bounds checks.
- The viewer and figure jobs.

### Full, on a cluster

Everything, where it is cheap: the long evolutions, every backend,
multi-node MPI where a repository has it.

- A SimLaunch spec, `jobs/full.toml`. Every job ends within two hours.
- **Before the pull request that lands a milestone is merged, and before
  a release that breaks the API.**
- **Once in any week in which `main` changed**, so that a failure before
  a release is the release's and not a month's drift. A scheduled
  session on the laptop submits it: a cluster job needs SimLaunch and
  the cluster logins, which neither GitHub nor a cloud session has.
- Reported as a commit status, context `full`, where the commit is the
  head of a pull request the session opened. Otherwise the session
  reports the result to Erik.
- **The weekly run** is the app's scheduled task `tree-weekly-full-run`
  (`~/.claude/scheduled-tasks/tree-weekly-full-run/SKILL.md`) on the
  laptop, set up 2026-12-09 with Erik's choices: all ten repositories,
  each once in a week in which its `main` changed;
  `jobs/full.toml` where there is one, the gate's specs otherwise, the
  device specs beside them (TreeGRRMHD's `jobs/device-tests.toml` and
  `jobs/device-mpi.toml`, TreeAMR's `jobs/mpi-gpu.toml`); TreeAMR's
  downstream suites left to the checks before a release.
  It runs on `main`, so it reports to Erik and posts no status, and it
  deletes the studies whose runs all passed and keeps the others. It
  keeps its record in `~/.local/share/tree-full-runs/`: the commit
  each repository last ran, and a report each run. A login to a
  cluster that has expired needs Erik's second factor, and the logins
  are often down: the task starts daily at 8:00, does nothing once the
  week's runs are done, and when a site is unreachable it tells Erik at
  once and waits up to six hours for the reconnect before leaving the
  rest to the next day.

## Assigning a test to a tier

- **One variable per package**, `<PACKAGE>_TEST_TIER` (`TREEAMR_TEST_TIER`,
  `TREEGH_TEST_TIER`, …), with the values `quick`, `gate` and `full`.
  Unset, it is `quick`.
- A test file or a testset is marked with its tier. Unmarked is `quick`,
  so that a new test is in every run until someone measures that it does
  not fit.
- A testset left out by the running tier is still a testset there,
  holding one skipped test, and the run lists the names it left out.
- **The quick tier keeps claims and drops instantiations.** The suites
  are compilation-bound, so a smaller mesh saves nothing; one dimension,
  one centering and one float type per claim does. A claim leaves the
  quick tier only when its cheapest instantiation does not fit.
- The quick tier holds at least: loading the package, each layer's main
  path once, one run from initial data through a regrid and a step, the
  thread-independence comparison at its smallest size, and a two-rank
  MPI comparison where the package has one.
- The gate tier holds everything whose failure would be a bug on `main`:
  every claim in `D = 1, 2, 3`, every centering, both float types. What
  is left for the full tier is long because it runs long, not because
  it compiles much: evolutions, convergence studies at high resolution,
  multi-node cases.
- **Every test file runs on its own after the helper files**, in any
  tier, so that a suite splits over processes and over jobs. A
  definition that a second test file uses lives in a helper file, never
  in a test file. A suite that is one list of includes in a required
  order is split this way before it gets its tiers: on a budget of
  three cores one process compiles a third of what three do.

## Shared test code

The tier markers, the core budget, the machine-wide lock, the layout of
a suite over processes and the timing report are the same in every
repository, and live in TreeAMR, in `test/shared/TreeTests.jl`. A registered package ships its `test/`
directory, so another repository's `runtests.jl` includes the module
from there:

```julia
include(joinpath(pkgdir(TreeAMR), "test", "shared", "TreeTests.jl"))
using .TreeTests
```

- It gives `set_tier!` and `tier_runs` (the run's tier, from
  `<PACKAGE>_TEST_TIER`), `@tier` (a testset's tier) and `@tier_each` (a
  tier per iteration of a `for` testset, which is how the quick tier
  keeps one instantiation of a claim), `core_budget` and `split_budget`
  (`TREE_TEST_CORES`), `with_test_lock`, and `timed`, `report_times`,
  `report_left_out` and `report_outcome` (what a run prints).
- It gives the suite's layout: `testfile` (a file's name, weight and
  tier, and whether it starts subprocesses), `tier_files`,
  `left_out_files`, `unlisted_test_files` and `selected_test_files` over
  a list of them, `suite_plan` (the files in groups within the core
  budget, `<PACKAGE>_TEST_GROUPS` to set their number) and `run_suite`
  (a process a group). A repository keeps its list of files, its helper
  files and the cores its subprocesses use; it copies none of the
  layout.
- **The gate script is shared too**: TreeAMR's `ci/gate.sh` works on the
  repository it is called in, naming the study after the package in
  that repository's `Project.toml` and submitting its `jobs/gate.toml`
  and, where there is one, its `jobs/gate-gpu.toml`. Another
  repository's `ci/gate.sh` only finds it, in the TreeAMR its test
  environment has, which must be instantiated:

  ```bash
  #!/bin/bash
  # The gate (TreeAMR's TESTING.md): TreeAMR's script, on this repository.
  here=$(cd "$(dirname "$0")/.." && pwd)
  exec bash "$(julia --startup-file=no --project="$here/test" -e \
      'print(dirname(dirname(Base.find_package("TreeAMR"))))')/ci/gate.sh" "$@"
  ```
- It uses Base and `Test` only, so that every test environment can load
  it.
- Their names are an interface to the other repositories' tests. A
  change to one is a change for every Tree* repository, made as a change
  to the public API is, and it reaches them with the next TreeAMR
  release.
- TreeAMR's own suite uses them the same way, so that they are tested
  where they live.

## Budgets

- Every run prints the wall time of each test file, the total, the
  process count it used, and as its last line whether it passed and in
  how many seconds (`TreeAMR tests, gate tier: passed in 412 s`). The
  processes a run starts print theirs under their group's label
  (`Group 3 of 5: passed in 98 s`), so that the run's line is the only
  one that starts with the package, and a run killed before it has none.
  `TREE_TEST_VERBOSE=1` prints every testset's time, which says what to
  move.
- A job's timeout is one and a half times its budget: 15 minutes for a
  quick job, 90 for a scheduled one, 15 of run time for the gate.
- A run over its budget twice in a row is over budget. The next pull
  request to that repository moves tests to the next tier, and its
  commit message says which and why.
- A budget's number changes only by Erik's decision, recorded in
  `HISTORY.md`.
- A new test that does not fit its tier goes to the next one in the pull
  request that adds it.

## Keeping every tier green

- `main` is green in the quick run. A red quick run on `main` is fixed
  before anything else is merged.
- **A red scheduled or full run blocks releases, not merges.** No
  release is made while the repository's last scheduled run or last
  full run is red. A macOS job that was never assigned a runner does
  not make a run red for this purpose: the laptop covers macOS.
- A session starting work in a repository looks at its last scheduled
  run first, and says so if it is red.
- A release is made from a commit whose quick and gate runs are green.
  A release that breaks the API also needs the full run on that commit.
- A failure that a rerun cures is still recorded, with what it was, in
  the repository's `HISTORY.md`: a test that fails one time in ten is a
  bug.

## What each repository records

In its `CLAUDE.md`, under "Commands", linking here for the rest:

- the name of its tier variable, and the command for each run;
- its gate and full job specs, and its `ci/gate.sh`;
- what it does with its subprocesses (MPI jobs, thread workloads), which
  count against the core budget.

In its `CODE.md`, under "Tests": which tests are in which tier and why,
and the measured time of each run.

The header comment of each `CI.yml` says which runs the workflow holds
and points here.
