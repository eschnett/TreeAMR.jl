# Subcycling for vertex-centered finite differences

**(proposed)** An implementation of the finite-difference part of
[M27](PLAN.md#m27--time-subcycling-for-finite-differences-and-hydro),
its steps 1, 2 and 5. The numerical method is the one M27 chose, in
[SUBCYCLING.md](SUBCYCLING.md#finite-difference-waves): two complete
Runge–Kutta calculations from one synchronized state, overlapping at the
change of clock. This document says how TreeAMR runs them on parts of a
mesh, what the application writes, and in which steps to build it. Hydro
(M27's steps 3 and 4) is not covered.

**Contents**

- [Summary](#summary)
- [The method in TreeAMR's terms](#the-method-in-treeamrs-terms)
  - [Clocks](#clocks)
  - [Which calculation a point keeps](#which-calculation-a-point-keeps)
  - [One slow step](#one-slow-step)
- [Which points each stage needs](#which-points-each-stage-needs)
- [Running a stage on part of the mesh](#running-a-stage-on-part-of-the-mesh)
  - [Filling part of the ghosts](#filling-part-of-the-ghosts)
  - [Launching a kernel on part of the points](#launching-a-kernel-on-part-of-the-points)
  - [Poisoning](#poisoning)
- [Interface](#interface)
- [What is refused at first](#what-is-refused-at-first)
- [Evidence so far](#evidence-so-far)
  - [Work](#work)
  - [Accuracy](#accuracy)
  - [Stability](#stability)
- [Alternatives](#alternatives)
  - [Three couplings compared](#three-couplings-compared)
- [Milestones](#milestones)
- [Open questions](#open-questions)

## Summary

- A block has a **clock**, slow (step `H`) or fast (two steps of `H/2`).
  The usual choice is a refinement level: blocks at that level or finer
  are fast. Two clocks serve a hierarchy of any depth.
- A slow step is eleven right-hand sides, the first on the whole mesh
  and ten on parts of it, against eight whole ones with global stepping.
- The parts are found once per regrid, by following each stage's needed
  points **backwards through the schedule's own transfers**. No tree
  query enters the time step, and corners, reflecting walls and several
  spatial levels need no code of their own.
- A partial ghost fill is an ordinary `GhostSchedule` holding fewer
  transfers. The exchange code does not change.
- The application keeps its right-hand side and its time integrator. Its
  kernel gains one line, which turns the launch index into a point.
- The state between slow steps is today's unified state vector.
  Regridding, output and checkpoints happen there, as they do now.

On the downstream's nested mesh this is 0.70 of the point evaluations of
global stepping, where perfect subcycling gives 0.64 ([Work](#work)). On
a small refined box it saves nothing, so the plan reports its cost before
anyone runs it.

## The method in TreeAMR's terms

### Clocks

Two rules make a choice of clocks valid. Both are checked when it is
built.

1. *A block is never slower than a coarser block it touches*, across
   faces, edges and corners. So the finest holder of a shared point is
   also one of its fastest.
2. *The application chooses `H`.* TreeAMR reports the smallest spacing on
   each clock. `H` must satisfy the CFL condition on the slow blocks and
   `H/2` on the fast ones, so it is set by the smaller of the slow spacing
   and twice the fast one.

A uniform mesh may have two clocks. M27 asks for that test, since it
separates the effect of the clock change from that of the spatial
interface.

### Which calculation a point keeps

Call the slow calculation `C` (one step of `H`) and the fast one `F` (two
steps of `H/2`). `C` and `F` start from the same state and use the same
spatial operator. At the end a point keeps the result of `F` if **any
block holding it is fast**, and of `C` otherwise, for all its variables
together.

This is not the same as asking the block that holds the primary. Where a
slow and a fast block of one level meet, the
[primary](CODE.md#closed-blocks) is chosen by position and can lie on the
slow block, while the point must keep `F`. So the choice needs a mask of
its own, one bit per piece of a block's closed box, as `PrimaryMask` has.
One bit is enough at a primary: no finer block holds it, a same-level
neighbor covers the whole piece, and by rule 1 a coarser fast holder
implies that this block is fast.

Only primaries are advanced. Their neighbors' copies are filled at every
stage by the fill's stage 0, which never trusts the state, and one
`unify!` at the end of the slow step gives every copy its primary's
value. The rule that [every stored state is
unified](CODE.md#closed-blocks) therefore holds at each synchronized time
and at no time in between.

### One slow step

For classical RK4, with `a = (0, 1/2, 1/2, 1)` and `b = (1, 2, 2, 1)/6`:

| Right-hand sides | Calculation | Stage times | Where |
|---|---|---|---|
| 1 | shared by `C` and the first half of `F` | `t` | whole mesh |
| 2–4 | `C` | `t+H/2, t+H/2, t+H` | slow points, and fast ones near the change of clock |
| 5–7 | `F`, first half | `t+H/4, t+H/4, t+H/2` | fast points, and slow ones near it |
| 8–11 | `F`, second half | `t+H/2, t+3H/4, t+3H/4, t+H` | the same, on a narrower strip |

The fast calculation evaluates slow points inside the overlap at its own
stage times, and the slow one evaluates fast points at its own. Neither
interpolates in time. Results outside a calculation's retained points are
discarded.

RK4 needs six state vectors: `u`, the shared derivative, the current
derivative, the stage value, and the accumulated results of `C` and of
the first half of `F`. The second half accumulates into `u`, which
nothing reads by then. SSPRK33 needs six too and the 3/8 rule seven.
IMEXRungeKutta's `RK4` holds six today. Keeping
`u` for a rollback, which M27's step 4 needs for hydro, makes it seven.

Other explicit tableaus work the same way. The plan reads only which
coefficients are nonzero and the abscissae.

## Which points each stage needs

Let `K_s` be the points where stage `s` evaluates the right-hand side,
and `reads(K)` the primaries that an evaluation on `K` depends on. Going
backwards from the retained points `R`,

    K_last = R
    K_s    = K_{s+1} ∪ reads(K_{s+1})

for RK4. For another tableau, `K_j` contains `K_s ∪ reads(K_s)` for every
later stage `s` that uses the derivative of stage `j`. For `F` the chain
runs through both half steps, eight stages long. The stage value is
needed on `reads(K_s)`.

`reads` runs the fill backwards:

1. Widen `K` by the stencil's reach inside each block's stored array.
   This marks own points and ghosts.
2. Go through the schedule's stages in reverse: phase 2 from the finest
   level down, the relative hook's regions at their slots, phase 1,
   stage 0. Where a transfer writes a marked point, mark the points it
   reads.
3. Keep the marked primaries.

Three points matter for correctness.

- **The whole stencil window is read**, zero weights included. A device
  sums every weight, and `0 · NaN` is `NaN`
  ([one tap](CODE.md#what-the-ghost-fill-costs)).
- **The application declares the reach**, per dimension, with no default.
  Too small a value would give wrong numbers silently, so there is a
  [check for it](#poisoning). It is at most `G`.
- **Every variable has the same reach.** For `u_t = v, v_t = ∇²u` a reach
  per variable would shrink the overlap, but in the Einstein equations
  advection and dissipation make every variable read its neighbors.

The sets are short lists of boxes per block. A transfer maps a box to a
box, dimension by dimension, which is the analysis `stage_groups` already
makes with `read_box` and `write_box`. A list is made disjoint only when
it becomes a launch. Blocks wholly inside or outside a set are kept as a
flag, so the cost follows the area of the change of clock.

## Running a stage on part of the mesh

### Filling part of the ghosts

For each stage, keep the transfers whose target box holds a marked ghost.
A `TransferGroup` is a set of stencils and two block lists, so its part is
the same stencils with shorter lists, still sorted by target block. The
result is another `GhostSchedule` value of the **same type**:

- `exchange_ghosts!`, `run_phase!` and the kernels compile nothing new,
  and the fill of a global step is untouched;
- the stage groups stay valid, since fewer transfers cannot conflict
  where more did not;
- hook regions, stage W and stage P are filtered in the same way.

A kept transfer fills its whole target box, so it may also read points
that this stage did not compute. Those values go only to ghosts that
nothing marked reads.

### Launching a kernel on part of the points

The points of a stage are boxes of primaries. The plan, not the kernel,
decides which points are evaluated, so a kernel never sees inputs that
were not filled at this stage. An Einstein kernel taking the square root
of a stale metric would otherwise fail.

- **On the CPU the threads share a stage.** The blocks of one clock are
  consecutive on the curve, so by owner a fast stage belongs to few
  threads, and subcycling loses from 32 threads on. So a stage's boxes are
  cut into pieces, split evenly, and a thread that is done takes over
  another's. That gives up first touch, so pages should be interleaved
  from 16 threads on.
- **On a device a stage is one launch over a list of points.** One launch
  per box shape, up to 87 a stage, took 1.6 times global stepping's kernel
  time at `N = 16`, and the list takes 0.57 times.
- **The workgroup is a row of the box**, or a divisor of it. It tiles the
  box, as a kernel that calls an application's function needs, and is
  never two rows deep. PoCL compiles a kernel again for every workgroup
  size, and the nested mesh's 190 box shapes need 10 sizes by rows against
  54 by slabs. A box and a whole block have different workgroups, so a
  `cos` may differ in its last bit between a partial and a global
  right-hand side. Results stay bit-identical across thread counts.
- **Rounding boxes up to whole blocks is not good enough.** It gives 0.76
  instead of 0.70 on the nested mesh and 1.24 instead of 1.04 on the
  small box.

### Poisoning

`poison!(du, fs)` sets the working array and the derivative to `NaN`
before a stage, which then writes what it needs. The integrator calls it. A retained
point then becomes `NaN` if a set is too small or the declared reach is
wrong. Tests run with it on. An application turns it on for one step
after changing its stencil.

## Interface

Names are provisional. Everything here is new. No existing function
changes its behavior or its compiled code.

```julia
clocks = BlockClocks(forest; fast = key -> level(key) >= 3)   # checks rule 1
plan   = SubcyclePlan(fs, schedule, clocks; tableau, reach = (3, 3, 3))
work(plan)            # points evaluated, ghosts filled, launches; against global
stages(plan)          # the eleven stages in order, each a `StageWork`
isstale(plan)         # after a regrid, as for a schedule
```

A `StageWork` says which calculation and stage it is and its time as an
exact fraction of `H`, and holds the points and the partial schedule. The
application's right-hand side takes one more argument, `on`: a
`StageWork`, or `nothing` for the whole mesh.

```julia
function wave_rhs!(du, u, p, t, on = nothing)
    scatter!(p.fs, u, on)
    fill_ghosts!(p.fs, p.schedule, on)
    map_points!(wave_rhs_kernel!, p.fs, on, statearray(du, p.fs), p.fs.work, …)
    unify!(du, p.fs, p.schedule, on)          # does nothing on part of the mesh
end

@kernel function wave_rhs_kernel!(at, du, @Const(work), …)
    I = own_index(at, @index(Global, NTuple))       # (i1, …, iD, b), as before
    …                                               # the body is unchanged
end
```

`own_index` works as `kernel_position` does: `at` is `nothing` on a whole
launch, where the index already is the point, and the batch's blocks and
first points on a partial one. `map_points!` is separate from
`map_blocks!`, so existing kernels keep their arguments.

The integrator stays outside the package, as [the interface
decided](CODE.md#application-interface-sketch). The mesh supplies the one
operation that needs its boxes, `combine_points!(y, fs, on, x, (a, k), …)`,
for `y = x + Σ a k` on a set of the plan's points. The loop over the stages begins
as a test application, `test/subcycle.jl`, beside `test/wave.jl`. Where it
should live later is [open](#open-questions).

New code goes in `src/clocks.jl` (clocks, the retained mask, the backward
pass, the plan) and `src/points.jl` (partial launches, copies and
combinations). `unify!` and the exchange are reused.

## What is refused at first

Each with an `ArgumentError` that gives the reason, as elsewhere:

- a centering that is not vertex-like in every dimension, and element
  sets;
- rotating seams, patches and glues, `RotationPair` and `SetGroup`;
- a distributed forest, until [FD8](#fd8--mpi);
- more than two clocks, until [FD7](#fd7--more-than-two-clocks).

Periodic, reflecting, outflow and outer faces are supported from the
start, since the downstream's mesh has them. A hook receives its stage's
time from the application, as it does now.

## Evidence so far

Measured on 2026-12-31 with throwaway scripts on real TreeAMR meshes and
schedules (`main` at 0.4.5). In the accuracy and stability tests both
calculations ran on the whole mesh and the retained points were selected
at the end. FD1 turns these into tests.

**The backward pass works.** The scripts also ran one step on the needed
points only, with `NaN` everywhere else. In 2D (28 blocks, reach 2) and
3D (120 blocks, reach 1) no retained point was `NaN`, and all agreed with
the whole-mesh calculation bit for bit. With the reach declared one too
small, 60 of 3,648 and 47,968 of 127,584 values were `NaN`.

### Work

Relative to global stepping, counting primaries evaluated and ghost
points filled. A reach of `r` is `r` points along the axes and `r − 1` for
mixed derivatives. "Nested" is the mesh of `bench/nested.jl`: 232 blocks on
four levels, the 64 finest fast. "Box" is a periodic `4³` brick with its
central `2³` roots refined, 120 blocks, 64 fast. "Ideal" has no overlap.

| Mesh | `N` | Reach, prolongation order | Ideal | Evaluated | Filled |
|---|---:|---|---:|---:|---:|
| nested | 16 | 1, 4 | 0.64 | 0.66 | 0.73 |
| nested | 16 | 2, 6 | 0.64 | 0.68 | 0.73 |
| nested | 16 | 3, 6 (Einstein, `q = 4`) | 0.64 | **0.70** | **0.76** |
| nested | 32 | 3, 6 | 0.64 | 0.67 | 0.74 |
| box | 16 | 1, 4 | 0.77 | 0.85 | 1.15 |
| box | 16 | 3, 6 | 0.77 | 1.04 | 1.19 |
| box | 32 | 3, 6 | 0.77 | 0.89 | 1.16 |

- **The nested hierarchy is where this pays**, even with the widest
  stencil. There all the levels below the finest are slow, and their
  volume is large compared with the one interface.
- **A cheap kernel can lose.** On the box more ghosts are filled than
  with global stepping, because both calculations fill the same faces.
- **Where to change clocks matters.** On the nested mesh with reach 3,
  making the two finest levels fast gives 0.82, and the three finest
  0.94.
- **More clocks would help further.** Without overlap the same mesh needs
  0.64 with two clocks, 0.52 with three and 0.49 with four.

FD2's plan reproduces the evaluated column within 0.007 (it widens by the
full box of the reach). Its filled ratios agree at reach 3. At reach 1
they are lower, since it divides by the global fill as it runs, corners a
star stencil never reads included.

On the downstream's own meshes, reach 3 and order 6, finest level fast:

| Mesh | Blocks | `N` | Evaluated | Filled |
|---|---:|---:|---:|---:|
| Pair, radii 8, 4, 2, 1, 3/4 | 3928 | 24 | 0.65 | 0.70 |
| Pair, radii 16, 8, 4, 2 | 4600 | 24 | 0.70 | 0.76 |
| Octant hole, `bench/nested.jl`'s mesh | 232 | 32 | 0.67 | 0.73 |
| Hole fixture | 512 | 16 | 0.92 | 1.08 |

Two finest levels fast is worse on every one. The orbit runs use the
13-patch ball, which a plan refuses so far.

**Measured times** (FD5; `CODE.md`, "Two clocks", has the tables). On the
nested mesh a step is 1.5 to 1.6 times as fast as global stepping up to 16
threads of an EPYC node, 1.27 to 1.47 at 32 and 64 with interleaved pages,
and 1.3 to 1.4 on an H200, with a stand-in for an Einstein kernel. Part of
that is that partial stages skip the secondary copies, which a global
right-hand side computes: 0.62 of the evaluations and not 0.70. On the box
there is no gain at `N = 16` and a tenth at best at `N = 32`.

### Accuracy

A travelling sine wave, one refined box, `H = h/2` with `h` the slow
spacing, to `t = 0.55`, along `x` in 1D and along the diagonal in 2D,
where the box has corners. Maximum error in `u`:

| Problem | `N` | Global stepping | Subcycled | Last rate |
|---|---|---:|---:|---:|
| 2nd-order Laplacian, 1D | 128 | 2.232e-5 | 2.232e-5 | 2.00 |
| 2nd-order Laplacian, 2D | 32 | 5.493e-4 | 5.493e-4 | 1.98 |
| 4th-order Laplacian, 1D | 128 | 4.69e-10 | 4.99e-10 | 4.00 |
| 4th-order Laplacian, 2D | 32 | 1.82e-7 | 2.36e-7 | 3.96 |

`v` converges at the same orders. The fourth-order case is the useful
one: at second order the spatial error hides everything, so FD4 must test
both. On a fixed mesh the step is of fourth order against an accurate
solution of the same semidiscrete equations: rates of 3.89 to 4.06 at
`H/h` of 0.2 to 0.05, on either side of the change of clock
(`test/subcycle_tests.jl`). The control, slow points held still during
the fast steps, drops to first order.

### Stability

Measured in FD4 with `bench/subcycle_range.jl`, against global stepping at
`H/2` on the same mesh. `CODE.md`, "Two clocks", has the tested range and
its tables. In short, for the wave equation with RK4:

- Up to the uniform limit subcycling makes no mesh unstable, with and
  without dissipation, in 1D and 2D spectra and in long 3D runs. The one
  exception is a growth of at most 5e-6 a light-crossing on 3 of 942 random
  meshes, without dissipation.
- Stay below about 0.8 of the limit. Nearer to it short waves are amplified
  for a while, by up to 1.7 at the limit itself.
- With the fourth-order Laplacian the error is 1.0 to 1.2 times global
  stepping's at half the limit and 1.4 to 2.7 times at 0.9. It is the slow
  blocks' own time error, that of a step of `H`.
- **Global stepping itself grows at refined corners without dissipation**, at
  both orders, in 2D and 3D, at a rate that does not fall with `N`.
  Kreiss–Oliger dissipation of `ε = 0.01` removes it.

Not tested in this study: nonlinear equations (FD6 has the Einstein
equations), variable coefficients, other tableaus,
faces that are not periodic, several levels in 3D.

## Alternatives

- **Rebuilding the fast stages from the slow step.** Run `C` first, then
  give the fast calculation its slow neighbors from `C`'s four
  derivatives, by the stage expansions that
  [SUBCYCLING.md](SUBCYCLING.md#why-a-value-at-the-right-time-can-still-be-wrong)
  cites. Nothing is evaluated outward from the fast region, so bands never
  meet, and the memory stays near that of one clock. **(proposed)** for
  many clocks; see [the comparison](#three-couplings-compared).
- **Sharing powers of the operator.** [The cost
  estimate](SUBCYCLING-COSTS.md#finite-difference-waves) shows that a
  fixed linear operator needs almost no extra work. Nonlinear equations
  cannot use this, and they are the goal.
- **Coarse blocks beneath the refined region**, as in Berger–Oliger codes,
  with the fast stages rebuilt as above. It needs data where the tree has
  no leaf, and costs only a few percent less than rebuilding on the
  leaves; see [the comparison](#three-couplings-compared).
- **Recomputing whole blocks** instead of boxes: too much work, as
  [above](#launching-a-kernel-on-part-of-the-points).

### Three couplings compared

V1 is the overlap, V2 rebuilds the fast stages, V3 rebuilds them from a
coarse layer under the fine mesh's edge. Prototypes in
TreeGeneralizedHarmonic, 2027-01-02; `HISTORY.md`, M27, has the jobs. Errors
are over global stepping's on the same mesh, and costs are counts.

| | V1 | V2 | V3 |
|---|---:|---:|---:|
| Gauge wave, `N = 24`, `cfl` 1/2: error, L2 | 1.008 | 1.004 | 1.004 |
| the same, Hamiltonian constraint, maximum | 1.00 | 1.59 | 1.59 |
| `cfl` 1: error, L2 | 1.12 | 1.08 | 1.08 |
| `cfl` 1: Hamiltonian constraint, maximum | 1.06 | 10.3 | 10.3 |
| Moving hole, `cfl` 1/2: largest change near the change of clock, L2 | 2e-5 | 2e-4 | 9e-3 |
| Two clocks, octant, `N = 16`: points evaluated | 0.70 | 0.66 | 0.65 |
| A clock per level, 9 levels, `N = 8` | 0.36 | 0.26 | 0.24 |
| the same, `N = 16` | 0.29 | 0.25 | 0.24 |
| the same, `N = 32` | 0.26 | 0.24 | 0.24 |
| State memory over one clock, a clock per level | 1.5–3.3 | 1.01–1.05 | 1.08–1.15 |

- **Stability is the same** with dissipation: one limit, and no growth in
  long runs. Without it V3 grows weakly on thin refined regions.
- **V2 and V3 lose order in the constraint** at the change of clock, not
  visibly in the solution. The excess falls about as `cfl⁴`: 4 % at `cfl`
  1/4. It did not show on the hole.
- **The stage corrections are needed.** Plain dense output at the stage's
  time leaves a constraint error that does not converge.
- **At `N = 8` V1's bands cross a whole level** two blocks thick, and the
  recursion has to follow them. From `N = 16` on they barely meet.
- V1's memory assumes whole vectors. Vectors of the bands alone would be
  far smaller.

Accuracy was measured with two clocks only.

## Milestones

Each ends in something testable, and the global-step tests pass
throughout. FD1–FD5 complete M27's steps 1, 2 and 5 for finite
differences. FD6–FD8 are what a production run needs. FD1 and FD2 are
independent of each other.

### FD1 — Reference step

*Done.* `test/subcycle.jl` and `test/subcycle_tests.jl`; `CODE.md`,
"Tests". What it set out to do:

`test/subcycle.jl`: the slow step with both calculations on the whole
mesh, for any explicit tableau, using today's API only. Also a
fourth-order Laplacian beside `test/wave.jl`'s, and the retained-point
selection written independently of FD2. Nothing in `src/` changes.

*Done when*

- with every block fast, the step equals two global RK4 steps, and with
  every block slow, one;
- a fixed mesh gives fourth order in time against the accurate
  semidiscrete solution;
- joint refinement gives order 2 and order 4 with the two Laplacians, in
  1D and 2D, for waves crossing the interface both ways;
- the same holds on a uniform mesh with two clocks;
- `isunified` is true after every slow step.

### FD2 — Clocks and the plan

*Done.* `src/clocks.jl`; `CODE.md`, "Two clocks". The counts on the
downstream's meshes ([Work](#work)) say to go on. What it set out to do:

`src/clocks.jl`: `BlockClocks`, the retained mask, the backward pass, and
`SubcyclePlan` with its boxes and its `work` report. It runs nothing.

*Done when*

- the boxes contain the exact dependence set, found point by point from
  the schedule by a brute-force oracle, in 1D, 2D and 3D, for periodic,
  reflecting, outflow and outer faces, with three spatial levels and with
  the clock change off the spatial interface;
- the boxes of one stage are disjoint;
- a case where the primary of a shared point lies on the slow block
  keeps `F` there;
- clocks breaking rule 1 are refused, and the plan of one clock is the
  whole mesh;
- the counts under [Work](#work) are reproduced, and building the plan
  costs less than building the schedule on the nested mesh.

*Decision point.* Run `work` on the downstream's real meshes before FD3.
If evaluations are not clearly below global stepping there, stop.

### FD3 — Partial stages

*Done.* `src/points.jl` and `partial_step!` in `test/subcycle.jl`;
`CODE.md`, "Two clocks". The partial step equals the reference bit for bit
on every mesh tested, on the CPU and on Metal. What it set out to do:

`src/points.jl`, the partial schedules and `poison`. `test/subcycle.jl`
runs the plan. CPU, one process.

*Done when*

- the partial step agrees with FD1's reference at every retained point to
  roundoff, with unused inputs poisoned, on all of FD2's meshes;
- a reach declared one too small is caught by poisoning;
- a hook and a source that depend on time give the reference's result, so
  each stage gets the right time;
- results are bit-identical at one, two and four threads;
- `--trace-compile-timing` of `test/mpi_workload.jl` shows nothing new
  compiled on the global path.

### FD4 — Accuracy and stability range

*Done.* `bench/subcycle_range.jl`; `CODE.md`, "Two clocks". `BlockClocks`
refuses nothing for stability. What it set out to do:

The numerical part of M27's step 5, with both Laplacians and with
Kreiss–Oliger dissipation on and off.

*Done when*

- spectra and long products are scanned from `H/h` near zero to the
  uniform limit, in 1D and 2D with corners, and in 3D by long runs or an
  iterative eigenvalue solver;
- the scan includes refined regions one block wide, slow regions between
  two fast ones, two levels on one clock, and changing clocks between
  steps;
- reflection, phase error and the error near the interface are compared
  with global stepping for packets at normal, oblique and grazing
  incidence;
- `CODE.md` gives the tested range, and `BlockClocks` refuses or
  documents every configuration with a reproducible unstable mode that
  global stepping does not have.

The small cases join the quick tier, the scans the gate tier.

### FD5 — Cost

*Done.* `bench/subcycle.jl`; `CODE.md`, "Two clocks". The overlap costs 7 %
of a step at `N = 32` and 13 % at 16 on the nested mesh, more than half of it
in the fill, which rebuilding the fast stages would hardly lower, so the
overlap stays. What it set out to do:

`bench/subcycle.jl` and `jobs/subcycle.toml`: elapsed time per unit of
simulated time and at equal error, against global stepping, on the nested
mesh and the box. Kernels: the wave equation, and a stand-in with the
cost of an Einstein right-hand side. Cluster jobs only, on an EPYC node
and an H200, where the partial launches run for the first time.

*Done when*

- measured time is explained by the counts, with launches and fills
  separated from kernels;
- by-owner launches are confirmed or replaced, and box shapes are merged
  if launch latency dominates on the device;
- `CODE.md` says for which meshes and kernels subcycling is faster, and
  `work` predicts it.

*Decision point.* If the overlap costs more than about a tenth of a step
in the downstream's setting, try [rebuilding the fast
stages](#alternatives) before going on.

### FD6 — A nonlinear application

*Done*, on local branches `two-clocks` of TreeWave and
TreeGeneralizedHarmonic, which need a TreeAMR release before they can be
merged. The gauge wave keeps fourth order through an interface, a
Kerr–Schild hole's constraints, error and mass are global stepping's, and a
step is 1.2 to 1.5 times as fast; `HISTORY.md`, M27, has the numbers. The
last item below is open: the names are not settled and nothing is released
([Open questions](#open-questions)). What it set out to do:

TreeWave first, through exported names only. Then
TreeGeneralizedHarmonic, on a gauge wave and on a black hole on its nested
mesh. Regridding and checkpoints happen at synchronized times: rebuild
the schedule, the clocks and the plan, then continue.

*Done when*

- the gauge wave converges at the global-step order through an interface;
- the black hole run keeps its constraint norms and horizon mass within
  the global run's error, for the length of an existing test;
- a run with regrids passes `isunified` at every synchronized time, and a
  restart reproduces the uninterrupted run;
- the names are settled, documented and released.

### FD7 — More than two clocks

Design for eight or more step sizes from the start, not for three.
**(proposed)** Couple them by rebuilding the fast stages (V2 in [the
comparison](#three-couplings-compared)) and keep the overlap as the
reference to test against.
The same rule applied recursively, as in
[SUBCYCLING.md](SUBCYCLING.md#one-coarse-step-on-the-leaves): each half of
a fast step is itself a slow step of the next clock, and must also supply
the points its second half needs. The plan stays a flat list of stages, so
the driver changes little. Each clock adds about two state vectors.

*Done when* three and four clocks repeat FD3's comparison and FD4's
convergence tests, and `work` shows a gain on the downstream's mesh after
the extra overlap.

### FD8 — MPI

Correctness first, then balance.

- *The plan* needs marked boxes to cross ranks. Send them along the
  schedule's own messages in reverse, once per stage, when the plan is
  built. Partial schedules then have shorter messages that both ends
  agree on, with the same tags.
- *Balance* is the harder part. Ranks own equal stretches of the Morton
  curve, so a rank with only slow blocks waits during the fast stages.
  Balance needs each clock's blocks spread over all ranks, which changes
  how the forest is partitioned and deserves a design of its own.

*Done when* two and three ranks reproduce the serial result bit for bit in
the quick and gate workloads, and strong scaling on the nested mesh is
measured with today's partition, so that a decision on balance has
numbers.

## Open questions

- **Patches.** The downstream's orbits run on a 13-patch ball, and most of
  its spinning holes across a rotating seam. A plan would
  have to follow turned and interpolated glues and stage A backwards.
  Undecided whether that comes before more clocks.
- **Where the step lives.** Outside TreeAMR for now (Erik's decision).
  `two_clock_step!` is written for two step sizes, and deep hierarchies may
  end up with eight or more. Each application keeps its copy until FD7 has
  settled what a step on many clocks looks like.
- **What a plan for many clocks looks like.** The same holds for what
  TreeAMR exports already: `BlockClocks`' `fast`, which is true or false,
  `plan.slow`, `plan.half` and `plan.fast`, and a stage's `calculation` and
  `half` all say "two". They stay experimental, and FD7 should settle them
  before a release that applications build on.
- **Names, before a release. (proposed)** `StageWork` becomes
  `SubcycleStage`, `public` and not exported, since no application spells
  it. `poison!` is not exported, since only the step calls it.
- **Whether to choose the clocks automatically**, by minimizing `work`
  over the possible levels with measured costs per evaluation and per
  filled ghost. So far the finest level alone was best, and the
  applications decide only whether two clocks pay: TreeWave asks for a tenth
  less of both counts, TreeGeneralizedHarmonic for a tenth less of their
  mean. The `busiest_*` counts must not decide, since they depend on the
  thread count and a run's results would too.
- **Compile time on the CPU.** TreeGeneralizedHarmonic's first step on two
  clocks takes 80 to 98 s against 24 to 32 s, since PoCL compiles the
  kernel once per row length.
