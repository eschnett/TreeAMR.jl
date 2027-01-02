# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Contents**

- [Read first, and where things go](#read-first-and-where-things-go)
- [What this is](#what-this-is)
- [Commands](#commands)
- [Rules and sharp edges](#rules-and-sharp-edges)
- [Conventions](#conventions)
- [Repository facts](#repository-facts)

## Read first, and where things go

Read `CODE.md` before changing anything non-trivial: it states *why*
things are the way they are, and it is kept in sync with the code. Its
"Code structure" section has the layer table and the rules that span
several files, and its "Tests" section the test files and their
helpers. The markdown files and what goes in each:

- `README.md` — for users: what the package does, installation, a short
  example, the status, and a pointer to `CODE.md`.
- `CLAUDE.md` — this file: what to read, the commands, short rules
  pointing at `CODE.md`, and the repository facts. Keep it short; no
  status narrative, file inventory, release history or detailed
  measurements.
- `CODE.md` — the current design and the reasons for it: the method, the
  code and its structure, the interfaces and their contracts, the tests,
  current measurements that support a current decision, known
  limitations, and open questions. Present tense, no dates or step
  numbers on decisions; mark only what is not settled, as **(open)** or
  **(proposed)**.
- `PLAN.md` — the concrete plan: milestones, each with what it delivers
  and how one knows it is done. A finished milestone is one line saying
  it is done and where its results went; keep the numbering, since other
  documents cite it.
- `HISTORY.md` — how the package got where it is: who decided what and
  when, alternatives tried or rejected and why, measurements of code
  that no longer exists or that later measurements replaced, the
  milestone records with their steps, the downstream checks, and the
  release history. Ordered by topic, following `CODE.md`'s sections.
- `TESTING.md` — the rules for testing every Tree* package: the tiers,
  the five runs (quick on GitHub, local, the gate and the full run on a
  cluster, scheduled), their budgets, and the shared test code. The
  other repositories link to it. What TreeAMR puts in which tier is in
  `CODE.md`, "Tests".
- `TODO.md` is Erik's personal to-do list. **Do not modify it**, do not
  move its content elsewhere, and do not move content into it.

The test between `CODE.md` and `HISTORY.md`: would someone changing the
code today need this? Then it belongs in `CODE.md`, rationale included;
where a reason lives in `HISTORY.md`, `CODE.md` links to it. Every fact
lives in one file; elsewhere, link to it.

**When an implementation shows the design was wrong or incomplete**,
fix `CODE.md` to describe the current state, and record in `HISTORY.md`
what changed, when and why. Do not leave amendment markers ("amended in
step N", "(decided)") in `CODE.md`. The commit history follows a
pattern: implement → measure → record what was learned, often as its
own commit ("Record the measured buffer-width lower bound in the
specification"), with the measured numbers in the commit body. When a
milestone lands, update the status in `README.md`, in
`docs/src/index.md` and at the top of `CODE.md`, and replace the
milestone in `PLAN.md` by its one-line done entry, its record going to
`HISTORY.md`.

**Keep the tables of contents current**: `README.md`, `CLAUDE.md`,
`CODE.md`, `PLAN.md`, `HISTORY.md` and `TESTING.md` each have one near
the top, as links (`##` and `###` headings for `CODE.md`, `PLAN.md`,
`HISTORY.md` and `TESTING.md`, `##` only for `README.md` and
`CLAUDE.md`). A heading
added, renamed or removed changes it, and a renamed or moved heading
needs every reference to it updated — docstrings, comments, tests and
the other documents cite sections by heading.

## What this is

TreeAMR.jl is a Julia package: a tree-based (octree-style) block-structured
AMR mesh — storage, ghost exchange, inter-grid operators, regridding — with
**no physics**. `CODE.md` is the authoritative design document; the status
is at its top, in `README.md` and in `docs/src/index.md`, and the next
milestone in `PLAN.md`. Checkpoints are TreeAMR's HDF5 extension
(`CODE.md`, "Checkpoint and restart"); from 0.2.0 to 0.4.1 they were
the companion package TreeIOHDF5 (`~/src/jl/TreeIOHDF5`), which M26
brought back (`HISTORY.md`, "Code structure").

## Commands

The tests run in tiers, each run within a budget: `TESTING.md` has the
rules, which hold for every Tree* repository, and `CODE.md`, "Tests",
what TreeAMR puts in which tier. A run sizes itself by its core budget
(`TREE_TEST_CORES`, three unless set), never by the machine, and takes
the machine-wide test lock, so that one test run is active on the laptop
at a time; it waits for the lock and says who holds it.

**Before opening a pull request, run the local run**: the quick tier, in
three processes of one thread, then the thread-independence and MPI
comparisons (5 min 7 s measured while the laptop was busy with other
work; the budget is 5). `JULIA_NUM_PRECOMPILE_TASKS=3` keeps
precompilation, which the runner cannot bound, to the same three cores:

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

The local run's device half is `gpu_tests.jl` and the checkpoint round
trip through the device on Metal, on the device only, in a scratch
environment that has Metal beside the test dependencies (the file's
header says how to make one; the test environment must not gain a
device package). It does not count against the local run's five
minutes (TESTING.md):

```bash
TREEAMR_TEST_BACKEND=metal TREEAMR_TEST_DEVICE_ONLY=1 julia --project=<env> test/runtests.jl gpu_tests checkpoint_device_tests
```

**Not on the laptop**: the gate tier, a downstream's suite, and
benchmarks. They are cluster jobs. While developing, run the
test files of what you changed, by name (below), under the same budget
and lock.

**Before a merge, the gate**: the gate tier on a cluster, on the pull
request's head commit, as `jobs/gate.toml` (a CPU node: bounds-checked,
on threads, and under the site's MPI) and `jobs/gate-gpu.toml` (CUDA).
`ci/gate.sh` snapshots the commit, submits both and reports; with
`--post` it sets the commit status `gate`, which a session may do on the
head commit of a pull request it opened and nowhere else. TESTING.md is
the standing answer for these jobs; no other job is:

```bash
ci/gate.sh submit --site symmetry --post
```

```bash
ci/gate.sh collect --site symmetry --post
```

GitHub runs the quick tier on a pull request and on `main`, and the gate
tier on a schedule (`CODE.md`, "Tests", *CI and coverage*). TreeAMR has
no test that only the full tier holds; its full run is the gate's two
jobs, `jobs/mpi-gpu.toml`'s device tests on four GPUs, and the
downstream suites below.

**The suite is compilation-bound, not kernel-bound**, so do not try to
shorten it by making the kernels faster (`CODE.md`, "Tests", has the
measurement). A run that is over its budget is brought back by moving
tests to the gate tier (`test/test_groups.jl` for a file, `@tier :gate`
for a testset; `TREE_TEST_VERBOSE=1` prints every testset's time).

A tier by name, and a larger budget where the machine is not the laptop
(`TREEAMR_TEST_TIER` is `quick`, `gate` or `full`). The children get the
caller's thread count, up to the budget; `Pkg.test` does not propagate
`-t`, so pass it explicitly:

```bash
TREEAMR_TEST_TIER=gate TREE_TEST_CORES=16 julia --project=. -e 'using Pkg; Pkg.test(; julia_args = ["--threads=4"])'
```

A single test file, or several: `runtests.jl` runs the files it is
given, in its own process, after the helper files, whatever their tier;
testsets marked for a later tier are still left out, and listed. Every
test file runs on its own, so a definition that another test file calls
belongs in `test/helpers/` (`CODE.md`, "Tests"). `test/Project.toml` locates
TreeAMR (`..`) and the unregistered IMEXRungeKutta (GitHub `main`)
through `[sources]`:

```bash
julia --project=test test/runtests.jl regrid_tests
```

TreeAMR as a WebAssembly module, a job of CI.yml's schedule of its own
(`CODE.md`, "Tests", *CI and coverage*), on x86-64 Linux with the Julia
that job names:

```bash
julia +1.13.5 -t 4 --project=test/wasm test/wasm/runtests.jl
```

The MPI tests (M7) are part of `Pkg.test`: `test/mpi_tests.jl` launches
`test/mpi_workload.jl` under `MPI.mpiexec()` — the launcher of the MPI
binary MPIPreferences selects for the load path: MPICH_jll by default
(CI), MPIABI_jll here, which a `LocalPreferences.toml` in the global
v1.13 environment selects — with
`setenv(cmd, mpiexec().env)`, since interpolating `mpiexec()` into a
larger command drops its library paths. The serial reference runs in a
process of its own too (`CODE.md`, "Tests"). On its own, in the quick
tier, it compares the workload's quick cases serially and at two ranks
(about a minute); the whole workload at two and three ranks is the gate
tier's (`TREEAMR_TEST_TIER=gate`, and `TREE_TEST_CORES=6` or more to
start the jobs at once):

```bash
julia --project=test test/runtests.jl mpi_tests
```

The workload by hand, serially and at three ranks; every line but the
`#` lines and the last digits of the `sum` lines must agree:

```bash
julia --project=test test/mpi_workload.jl > /tmp/serial.txt
julia --project=test -e 'using MPI; m = MPI.mpiexec(); run(pipeline(setenv(`$m -n 3 $(Base.julia_cmd()) --threads=1 --project=test test/mpi_workload.jl mpi`, m.env); stdout = "/tmp/n3.txt"))'
diff /tmp/serial.txt /tmp/n3.txt
```

On a cluster the MPI tests run against the cluster's own MPI through
mpi_abi_wrapper, with the preference in a stacked environment
(`docs/src/index.md`, "A cluster's own MPI"; `HISTORY.md`, "Distributed
meshes", has the Symmetry, Nibi, Trillium, Fir and Rorqual installs, the
Alliance loader problem, and why Alliance jobs load `StdEnv/2023` at run
time).

The device counterpart, `test/mpi_device_tests.jl`, is not in
`Pkg.test` (the test environment has no device package and must not
gain one). It runs in a scratch environment that develops this checkout
and adds the device package, MPI, KernelAbstractions, SHA and Test
(`TREEAMR_TEST_RANKS`, default `"2 3"`; `TREEAMR_TEST_T`;
`TREEAMR_TEST_DEVICEAWARE=1` for the direct path):

```bash
TREEAMR_TEST_BACKEND=metal julia --project=<env> test/mpi_device_tests.jl
```

On a fresh clone the test environment has no Manifest; run this once
first (`Pkg.test` needs nothing, it resolves an environment of its own).
The same line with `docs` sets up the docs environment, which locates
TreeAMR the same way:

```bash
julia --project=test -e 'using Pkg; Pkg.instantiate()'
```

Coverage is measured by the scheduled run's Linux cell, over the gate
tier (`CODE.md`, "Tests", says what CI covers and what instrumentation
costs). By hand, over the quick tier. The `.cov` files scattered through
`src/` are gitignored; delete them before the next run, because counts
from separate runs accumulate:

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test(; coverage=true)'
```

```bash
find src -name '*.cov' -delete
```

Docs build. This is also the **only place doctests run** — `Pkg.test` does
not run the `jldoctest` blocks in docstrings and `docs/src/`:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=docs docs/make.jl
```

Downstream checks, as cluster jobs, never on the laptop (TESTING.md). A
pull request that changes an exported or `public` name runs the
downstream suites against its head commit before it is merged, and so
does a release that touches the API before it is tagged:
`jobs/downstream.toml` runs a suite on one of Symmetry's AMD nodes, a
study per downstream, from a scratch copy of the downstream whose
`[sources]` name this checkout; its header has the steps. Never
`Pkg.develop` this worktree into the real downstream checkout, whose
manifest would keep pointing at it until someone runs `Pkg.free`.
TreeWave is the cheap check; TreeHydro is the thorough one, worth it for
anything that touches the exchange, the interface restriction or the
operators, because it is the only place conservation at coarse-fine
faces is exercised by a real scheme rather than by Burgers in `test/`.
Each downstream runs its gate tier, which the spec names. What each
downstream calls is under "Downstream applications" in `CODE.md`.

Thread scaling (`bench/threads.jl`, driven by `bench/scan.sh`, which
takes a list of thread counts and prints a speedup table). Sizes come
from `TREEAMR_BENCH_{D,N,ROOTS,REPS}`. On a NUMA node, pin the threads
(`JULIA_EXCLUSIVE=1`) and leave placement to first touch, which the
block-ownership policy makes domain-local. Unpinned, run it under
`numactl --interleave=all` instead, which is what the M5 numbers in
`CODE.md` were taken with (`CODE.md`, "Parallelism"). `bench/threads.jl`
also prints allocation and GC cost per call for the per-evaluation path:

```bash
TREEAMR_BENCH_N=32 TREEAMR_BENCH_ROOTS=8 bench/scan.sh 1 2 4 8
```

`TREEAMR_BENCH_KERNELS=julia` has `bench/threads.jl` run the kernels as
plain Julia loops in place of PoCL (`bench/julia_kernels.jl`, a
demonstration); `jobs/julia-kernels.toml` compares the two ("The CPU
backend" in `CODE.md`).

`bench/symmetry_numa.sh` is the SLURM job behind the NUMA measurement in
`CODE.md` ("Where the 64-thread efficiency goes"): the same benchmark as
one 64-thread process against eight domain-bound 8-thread processes,
plus placement and thread-count controls and the stream microbenchmark
`bench/stream.jl`; anyone working on CPU thread scaling should read that
paragraph first. `bench/symmetry_affinity.sh` is the same-day follow-up,
and `CODE.md`'s "What one process loses" records it;
`bench/affinity_mesh.jl` compares the block-ownership policy against a
`spawn` control. Compare processes only in synchronized wall-clock
windows (`bench/affinity.jl` explains why). Best-of timings of
independent processes overstate what they get together.

`bench/interpolate.jl` times point interpolation (M11) on the horizon
finder's batch and larger ones, on any backend; `jobs/interpolate.toml`
runs it on Symmetry across thread counts and NUMA placements,
`jobs/interpolate-cuda.toml` on an H200. `HISTORY.md`'s M11 entry has the
numbers.

`bench/copies.jl` times `scatter!`, `gather!` and `fill_ghosts!` per
owned point and in TB/s against a linear copy, at the downstream
TreeGeneralizedHarmonic's sizes by default (uniform, 20 variables, `G =
3`, vertex-centered); `bench/copy_index.jl` prices seven ways of forming
the scatter's index; `bench/copy_groups.jl` times the fill group by
group, flat against shaped. `jobs/copies.toml` runs all three on an
H200 for a baseline (a variant of the study) and this checkout, then the
suite on CUDA. `CODE.md`'s "The copy kernels on a device" has the
numbers.

`bench/fold.jl` times the folds over points (M15) against the one-number
reductions they replace, at TreeGeneralizedHarmonic's analysis sizes by
default (its quadrant refined about the origin, 22 variables, `32³`,
vertex-centered); `jobs/fold.toml` runs it, then the suite, on an H200,
or on the laptop's Metal. `HISTORY.md`'s M15 entry has the numbers.
`jobs/pocl-forms.toml` runs `bench/copies.jl`, `bench/copy_groups.jl`
and `bench/fold.jl` on one of Symmetry's AMD nodes in the CPU's form and
the device's (`TREEAMR_BENCH_CPU_FLAT`, `TREEAMR_BENCH_CPU_LANES`), which
is how the CPU's forms were checked under PoCL.

`bench/coupling/` is M20's prototype of the coupling across a glue,
on plain arrays and without TreeAMR, standard library only: `torus.jl`,
two patches on a torus whose map kinks at the glue, and `sphere.jl`, the
cubed sphere's surface, each with the scripts behind the tables of M20
in `HISTORY.md` (`*_checks.jl` verify the operators and the fill):

```bash
julia --startup-file=no -t 12 bench/coupling/sphere_study.jl
```

`bench/nested.jl` times the ghost fill of the downstream's nested mesh
(eschnett/TreeGeneralizedHarmonic.jl#11) stage by stage and rank by
rank, serially or under `MPI.mpiexec()`, and counts each prolongation
message's coarse footprint; `jobs/nested.toml` runs it for a baseline
and this checkout in one job, on an AMD node with the compile-timing
comparison of `test/mpi_workload.jl`, and `jobs/nested-gpu.toml` on
H200s, both printing their tables through `bench/nested_tables.sh`.
`bench/partition_cost.jl`
counts what candidate ownership rules would cost the fill, timing
nothing. `HISTORY.md`'s M13 entry has the numbers.

Cluster jobs are SimLaunch job specs in `jobs/` (`~/src/jl/SimLaunch`:
its `SPEC.md` has every key, its `CONVERTING.md` the way from a batch
script). SimLaunch snapshots the checkout, builds and precompiles the
environments on the site (`env = "test+cuda"` and the like; a baseline
checkout is a variant), writes the batch script with a SimWatch file per
run, and prints the tables of a spec's `[after]` command into the job's
log.

The jobs run on shared systems, so using them is visible to others:
Symmetry at Perimeter, and the Alliance's Fir, Nibi, Rorqual and
Trillium. **Before the first job of a piece of work, ask Erik whether
these systems may be used for it**, naming the systems and whether it is for
tests, for benchmarks or for both. His answer holds for that work,
sub-agents briefed on it included, with no further asking per job; if
he has given a standing answer, it says what it covers. Without an
answer, submit nothing. Cancel only a job of your own, and with
`simlaunch cancel`, never a plain `scancel`, which leaves SimWatch
showing its runs as lost; a job that is not yours is Erik's to cancel.

```bash
simlaunch snapshot . --study <study> --variant base=<baseline checkout>
simlaunch prepare <study> --site symmetry --spec jobs/nested.toml
simlaunch submit <study> jobs/nested.toml --site symmetry --dry-run
simlaunch cancel <study> jobs/nested.toml --site symmetry --message "<why>"
```

`bench/symmetry_numa.sh` and `bench/symmetry_affinity.sh` are the only
hand-written batch scripts left; they have no spec (`HISTORY.md`,
"Development environment and CI", *Cluster jobs*, says why and has the
retired scripts). A new cluster job is a spec.

`bench/mpi.jl` is M7's weak-scaling smoke test: a fixed number of blocks
per rank (`TILES` stacked tiles, one a rank), timed in synchronized
windows, minimum and median; `bench/mpiscan.sh P…` launches each rank
count through `MPI.mpiexec()` at `TREEAMR_BENCH_THREADS` threads a rank
and prints the table through `bench/mpitable.awk`
(`TREEAMR_BENCH_BACKEND`, `TREEAMR_BENCH_DEVICEAWARE`,
`TREEAMR_BENCH_TILES` for a serial control). `bench/replicated.jl` needs
no MPI: it simulates rank `P÷2` of `P` in one process to price the
replicated `O(nleaves)` passes at large leaf counts. `HISTORY.md`'s M7
step 7 has both tables (laptop only):

```bash
TREEAMR_BENCH_N=8 bench/mpiscan.sh 1 2 4
julia -t 4 --project=test bench/replicated.jl 8 64 512
```

Two jobs hold the M7 measurements, both first run on 2026-10-02 as
hand-written scripts:
`jobs/mpi.toml` (weak scaling, one rank per NUMA domain at 8 threads,
1–4 nodes, plus single-process controls, under SimLaunch's default MPI,
HPC-X through mpi_abi_wrapper; `mpi = "jll"` takes MPICH_jll) and
`jobs/mpi-gpu.toml` (`mpi_device_tests.jl` and `bench/mpi.jl` on four
GPUs, staged and direct, under the default MPI only, so that it runs on
Symmetry's H200s and on Trillium's H100s alike). A spec names a recipe
only to compare MPI libraries.

The checkpoint benchmarks are `bench/checkpoint/`, in an environment of
their own (its `Project.toml` adds MPI and the HDF5 filter packages to
this checkout): `checkpoint.jl` times a save and a load per filter
setting, serially or under MPI ("Throughput and filters" in `CODE.md`),
`checkpoint_inspect.jl` and `checkpoint_layout.jl` read a file it
wrote, and `checkpoint_stress.jl` holds the MPI-IO reproducers of M7
step 6's loss and the regression job of the part files. Their jobs,
`jobs/checkpoint-smoke.toml` (seconds, any site), `checkpoint-mpi.jl`,
`checkpoint-stress.jl` and `checkpoint-stress-hpcx.jl` (Symmetry), take
`bench/checkpoint` as the study's project:

```bash
simlaunch snapshot bench/checkpoint --study <study>
simlaunch prepare <study> --site local --spec jobs/checkpoint-smoke.toml
simlaunch submit <study> jobs/checkpoint-smoke.toml --site local --wait
```

Frontier (OLCF) is reached only through Erik, who carries SimLaunch's
bundles over with Globus and submits them there: `jobs/gpu-frontier.toml`
(the device tests on two GCDs) and `jobs/mpi-gpu-frontier.toml` (the
MPI+GPU run on a node's eight GCDs, each rank count a run, compared by
`test/mpi_device_tests.jl` from the runs' files). Check a Frontier spec
with `simlaunch submit <study> <spec> --site frontier --dry-run`, and
leave `prepare` and the real `submit` for Frontier to Erik: `prepare`
writes a bundle into the relay.

`bench/collectives.jl` times the collectives `interpolate!` makes, at its
sizes, in synchronized windows with percentiles; `jobs/collectives.toml`
runs it on four of Symmetry's nodes under each MPI and collective
setting, then `bench/mpi.jl` at 32 ranks (`HISTORY.md`, *Cluster jobs*,
the fifth run).

`bench/schedule_build.jl` times a schedule's build, cell- and
vertex-centered, on a uniform and a nested mesh; `bench/firstcall.jl`
times each step's first call in a fresh process, on the API every
TreeAMR since 0.2 has, so that a half-open baseline runs it too (the
`compile-` runs of `jobs/nested.toml`); `bench/rhs.jl` times a
right-hand side at every own point, behind `isprimary`, and over the
primaries' boxes, each with `unify!` (`jobs/rhs.toml`,
`jobs/rhs-gpu.toml`). `HISTORY.md`'s M22 step 5 and step 9 have the
numbers.

`bench/stepping.jl` times one time step by integrator — OrdinaryDiffEq's
RK4 and SSPRK33 against IMEXRungeKutta's, broadcast and by owner — and
runs in the test environment, which has both:

```bash
TREEAMR_BENCH_ROOTS=8 TREEAMR_BENCH_SCRIPT=bench/stepping.jl TREEAMR_BENCH_PROJECT=test bench/scan.sh 1 8
```

`bench/subcycle.jl` times one slow step on two clocks, each stage on its
part of the mesh, against two steps of `H/2` on the whole mesh: the kernel,
the fill and the rest, beside what `subcycle_work` predicts, on the nested
mesh or one refined box, for the wave equation or a stand-in with an
Einstein right-hand side's cost (`TREEAMR_BENCH_{MESH,KERNEL,N}`). It checks
the result against the reference step first. `jobs/subcycle.toml` runs it on
an AMD node at 1 to 64 threads, `jobs/subcycle-gpu.toml` on an H200 after
the device tests; "Two clocks" in `CODE.md` has the numbers.
`bench/subcycle_range.jl` is the study of such a step's stability and
accuracy against global stepping, and `jobs/subcycle-range.toml` its job.

There is no formatter or linter configured.

## Rules and sharp edges

Each rule is explained in `CODE.md`, mostly under "Rules that span
several files" in "Code structure"; the section named after a rule is
the one that says why.

- **Leaf-only data, local block indices.** `forest.leaves` *is* the
  tree. Every block index is local to the rank, while tree queries stay
  global: walk `blockrange` and size by `nblocks`, never index
  `forest.leaves` by a block index or size a per-block array by
  `nleaves` — that passes every serial test and is wrong under MPI.
- **Staleness is by generation, not size**; a count check is not
  enough.
- **Two time scales.** Tree queries must never appear in the
  per-evaluation path ("Ghost filling").
- **One kernel for every transfer.** Keep the CPU launch path of cell
  and vertex sets type-stable, and hide unavoidable unions behind
  `Base.inferencebarrier` on the device path only. Element-only code is
  the exception: it sits behind a barrier on every path, and a
  schedule's type must not depend on `P`, so that cell and vertex sets
  compile none of it. Compare `--trace-compile-timing` of
  `test/mpi_workload.jl` against `main` for any change to a launch path
  ("The copy kernels on a device"). A rotating seam's axis projection
  (M22) is the one fill kernel that is not `transfer_kernel!`, behind a
  barrier ("Seams" under "Closed blocks").
- **The copy kernels launch flat on a device, shaped on the CPU**; a new
  copy-like kernel goes the same way.
- **Kernel code is device code on the CPU too** (KernelAbstractions
  0.10's CPU is PoCL): every function a kernel calls, the tests' and
  benches' included, compiles under GPUCompiler — no reduction over a
  range, no capture of a non-bits value, no allocation — and an explicit
  CPU workgroup goes through `launch_by_slab!`, which retries under a
  kernel's own cap ("The CPU backend" in `CODE.md`).
- **A kernel that calls an application's function is launched through
  `launch_by_owner!`**, whose workgroup tiles the block: under PoCL the
  last bit of a `cos` depends on the workgroup, and a bare launch's
  follows the thread count ("The CPU backend").
- **A method that passes on `args...` or a callback is specialized on
  it** (`Vararg{Any,N}`, `f::F`, `@noinline` for a check that asks
  `promote_op`): a program compiled ahead of time has no compiler
  ("Rules that span several files").
- **Phased ghost fill**: the boundary hook runs *between* the phases,
  not last; the relative hook's regions run after the stage that fills
  what they read ("Ghost filling"). Prolongation levels run as groups
  of stages where `stage_groups` finds no conflict in the boxes they
  write and read: a new write or read in phase 2 must be among them.
- **Element sets are filled on faces only.** Their edge and corner
  ghosts are never written, so nothing may read them. An element set
  stores as a cell-centered one, so only `P` tells them apart: pass `P`
  explicitly to whatever builds a stencil or a position, and form every
  position through `nodeposition` ("Centerings", *The element
  centering*).
- **Closed blocks (M22).** A vertex-like dimension owns its closed
  range, `G+1 … G+N+1`; the state holds every copy of a shared point,
  `∏(N + c_d)` per block. The fill's stages run A → W → P → 0 → 1 → hook
  → glue → 2. Stage 0 gives every secondary its primary's value (finest
  level, then lowest patch, then greatest position, then greatest class
  tuple: a local rule, no index) by a copy or the set's restriction,
  keyed by `GroupKey.span`, merged only in `merged_transfers`; stage 0
  is a stage of its own (Erik's decision), and `map_blocks!` does not
  skip secondaries. The search for stage 0's transfers is memoised by
  neighbourhood (`neighbourhood_signature`): anything new it reads must
  enter the key, or be a reason to search. The interface restriction is
  `unify!` with a `UnifySchedule`. A reflecting wall plane is projected
  by stage P; a seam's axis and a kinked glue's copies are averaged in
  the one kernel that is not `transfer_kernel!` (`mean_gather_kernel!`).
  A group key carries a glue's axis map (`axes_code`), never its table
  slot. `N ≥ 2G` in every dimension. A sum or a count over such a set
  takes `primaries = true`. An asymmetric set on a quarter turn is
  filled and unified as a `RotationPair`, both members' stage P before
  either's stage 0. Read the seam through `seam_plane`, `ishalfturn` and
  `seam_keywords`, never `forest.rotating` raw. **Every stored state is
  unified** ("Copies in a state"): a right-hand side in `test/` or
  `bench/` ends with `unify!(du, …)`, every other writer of a state
  unifies after it writes, and `unify!` stays idempotent, since
  `isunified` checks with zero tolerance. The [migration
  note](docs/src/migration.md) and [docs/src/unified.md](docs/src/unified.md)
  list what changed for downstreams.
- **Reflecting and outflow faces are transfers, not hooks**, and
  **rotating seams are oriented transfers**; the boundary hook sees only
  outer faces ("Domain and boundaries", "Ghost filling"). The face kinds
  live in `forest.faces`; inside the package read them through
  `reflecting_faces`, `outflow_faces` and `facekind`, and a forest's
  patches through `patch_conn` and `ispatched`, never `forest.conn`
  tested against `Patches`, which costs 100 ns a read ("Domain and
  boundaries"). `forest.reflecting`
  stays a property, through `getproperty`, because physics packages
  read it.
- **Neighbor finding is asymmetric across levels**: ghost filling is
  each block asking for its own sources, never a reversed neighbor
  lookup ("Tree structure").
- **`Operators` has no default order.** Do not add one ("Operators").
- **Interiors-only state vector**, and deliberately no
  `semidiscretize`-style wrapper ("Time integration").
- **No subcycling by default**: two clocks are an experimental option for
  vertex-centered sets, run by methods that take a stage `on`, and the
  global path must not learn of them ("Two clocks"). **A regrid moves a
  block by at most one level**; after `regrid!` callers rebuild the schedule and `reinit!`
  ("Regridding").
- **Only stored values are in a set's element type `T`** (M28): weights,
  factors, positions and points are in `floattype(T)`, buffers and
  accumulators in `T` ("Precision").
- **KernelAbstractions from the start.** Don't write plain nested loops
  for cell work in `src/`; host-side driver logic stays ordinary Julia,
  threaded via `threading.jl`.
- **Bit-identical across thread counts, except floating-point sums.** A
  new parallel loop must not race on a slot ("Parallelism").
- **Every per-block pass runs a block on its owner's thread.** A new
  block-shaped CPU launch in `src/` goes through `launch_by_owner!`, and
  a new host loop over blocks through `threaded_chunks` ("What one
  process loses").
- **Physics packages use the exported and `public` names only**, which
  semantic versioning covers ("Downstream applications"). There is no
  companion package any more: the checkpoints, the one that used
  internals, are TreeAMR's own again (M26).
- **Every forest mutation is collective.** Any new check that can fire
  on some ranks only goes through `collective_checks`. Do not add a
  field to `Forest`: put mutable state in `ForestState` ("Distributed
  meshes").
- **The sender computes.** `Dict` order must never reach a message
  layout, and MPI is called from the calling task only.
- **Reductions are an allgather of per-rank partials**, folded in
  `combine_blocks` (the only site); a number combined from
  `block_mapreduce` or `block_fold` is rank-local.
- **MPI is a weak dependency.** Do not make it a hard dependency, do not
  call MPI from `src/`, and do not use `MPI.Comm_dup` ("Distributed
  meshes"). **So is HDF5** (M26): the checkpoints are the extension
  `ext/TreeAMRHDF5Ext.jl`, declared with their docstrings in
  `src/checkpoint.jl`; do not call HDF5 from `src/`, and send a
  checkpoint's messages through the `Communicator` verbs, never MPI.
- **Index conventions**: `coordinates` takes *stored* indices, and a
  `map_blocks!` kernel written for the owned form is wrong under
  `stored = true`, and still in bounds ("Index conventions").
- **A seeded RNG stream can differ across Julia versions**, so a test
  whose *assertions* depend on a particular random draw can pass locally
  and fail on the next Julia release: use a seeded RNG for the inputs, but make what
  the test asserts follow deterministically from the setup.
- **Mesh machinery belongs here; physics belongs downstream.** If a
  downstream change turns out to be about trees, ghosts, or
  interpolation, it comes upstream.

## Conventions

- 4-space indent, wrap at about 90 columns.
- Explicit `return` on the last line of any non-trivial function.
- `ntuple(d -> …, D)` / `ntuple(d -> …, Val(D))` and `Base.setindex` on
  tuples rather than comprehensions or arrays in kernel-adjacent code.
- Unicode in mathematical contexts (`δ`, `φ`, `ω`, `∂ₜ`, `≈`).
- Keyword-heavy constructor and driver signatures, with **no default for
  anything the caller must think about** (`N`, `G`, both operator orders).
- `ArgumentError`s say *why*, not just what — see `Operators()` or
  `check_operators` for the tone. Tests assert on the reason with
  `@test_throws "substring"`.
- Docstrings and file-header comments are prose-first: what it is, then why
  it is that way, pointing at CODE.md for the argument. Internal helpers get
  `#` comments in the same voice.
- `D` is a type parameter everywhere; `N`, `G`, and the operator orders are
  runtime values. Test in `D = 1, 2, 3` (3D with smaller sizes where speed
  matters).
- Testset names are claims ("Coarsening conserves any field exactly", not
  "coarsening test"), and each opens with a comment naming the failure mode it
  guards. Convergence rates and conservation are asserted as numbers with
  tolerances; when a measured number changes, `CODE.md` is updated too.
- Every test file runs on its own after the helper files, since the
  suite splits them over processes: a definition that a second test
  file calls goes in `test/helpers/`, and a new test file goes in
  `TEST_FILES` in `test/test_groups.jl` (`CODE.md`, "Tests"), in the
  quick tier until the quick run is measured over its budget; a testset
  that belongs to a later tier is marked `@tier :gate`, and a `for`
  testset whose later iterations do with `@tier_each`.
- Keep `thread_workload.jl` and `mpi_workload.jl` self-contained, and
  everything they print deterministic (`CODE.md`, "Tests").
- Documenter is strict: every docstring in the module must appear in a
  `@docs` block, and every `` [`name`](@ref) `` must resolve, or the build
  errors out. **Adding a documented function means adding it to the API
  page of its layer**, `docs/src/api/{tree,storage,exchange,ode,regrid,interpolate,io,distributed,internals}.md`;
  `docs/src/index.md` holds no `@docs` blocks. Keep a section heading
  from spelling an exported name exactly (`## Forest` made
  `` [`Forest`](@ref) `` link to the heading, not the docstring).

## Repository facts

- Remote: `github.com/eschnett/TreeAMR.jl`, branches `main` and `gh-pages`
  only. **Registered in General**. TagBot (`.github/workflows/TagBot.yml`)
  creates the tag and the GitHub release for each registered version, and
  needs the write deploy key behind `DOCUMENTER_KEY` to push them — the
  file says why. The downstreams bound TreeAMR by `[compat]` within the
  `0.4` series, so a `0.4.x` release lands on their next resolve, and an
  API break has to go to `0.5`.
- CI (`.github/workflows/CI.yml`) tests on Julia **1.13** only. `Project.toml`
  says `julia = "1.13"`, the floor of every Tree* package, so 1.13
  features are fine and no 1.14 ones. A pull request and a push to
  `main` run the quick tier on Linux, bounds checks forced, in two jobs;
  the gate tier and coverage run on a schedule, on Linux too, daily when
  `main` changed and every Monday, and Markdown-only changes run nothing
  (`CODE.md`, "Tests"). So **run the local run before opening a pull
  request**, which is the only arm64 and macOS run there is,
  **and the gate before it is merged** ("Commands").
- The `[sources]` entries in `test/Project.toml` and `docs/Project.toml`
  are committed and meant to be. Do not `Pkg.develop` TreeAMR into
  either any more: that is what they replace. IMEXRungeKutta is taken
  from `main`, so its next push reaches the next resolve here;
  `Pkg.update` in `test/` picks it up locally.
- All `Manifest.toml` files (root, `test/`, `docs/`) and `docs/build/` are
  gitignored.
- `.claude/worktrees/` holds a leftover git worktree from an earlier session.
  Git ignores it; you should too when searching — it is a stale copy of the
  tree and will produce duplicate grep hits.
- `TODO.md` is Erik's: do not modify it.
