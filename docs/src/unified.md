# Keeping every state unified

*For the maintainers of applications and companion packages: TreeWave,
TreeHydro, TreeGRRMHD, TreeBSSN, TreeWaveGR, TreeWaveOLDG,
TreeGeneralizedHarmonic and the others. This is Erik's decision of
2026-12-01. It replaces the decision of 2026-11-27, which the [migration
note](migration.md) used to record: "TreeAMR does not unify a state for
you … one `unify!` per read is the cheapest".*

## The rule

**Every state an application stores is unified at all times.** Every
copy of a shared point holds the value the fill would give it. Until
now, a state was unified only if someone remembered to call
[`unify!`](@ref) on it, or to settle it, before reading it.

One call at the end of every right-hand side keeps the rule, plus one
call after every other write of the state. [`isunified`](@ref) checks
it, with zero tolerance, and needs no second state vector.

## Why

Under closed blocks (0.3) a point on a block face is a *shared point*. It
has a copy on every block that holds it, and the state vector stores
every copy. Such points lie:

- at a coarse-fine face;
- at a same-level face, a periodic wrap included;
- on a wall;
- across a seam or a glue.

An integrator moves each copy with its own block's right-hand side. The
fill makes the copies one number in the working array (`fs.work`), but
never in the state vector `u`. So the copies in `u` drift apart:

- **At a coarse-fine face** they drift by the coarse grid's truncation
  error. On TreeWave's sine wave the drift was π/2 at `p = 2`.
- **Across an interpolated glue** they drift by the scheme's error.
- **On a reflecting wall** an odd variable drifts away from zero.

A right-hand side never sees the drift, because it reads the filled
working array. Everything that reads `u` directly does see it:

- an error norm or an L∞;
- a validity check or a limiter;
- an output or a checkpoint;
- a comparison of two states;
- an observer.

The old rule, "settle or `unify!` a state before reading it", was a
convention that nothing enforced, and it failed. In
TreeGeneralizedHarmonic, `evolve!` on the ball recorded copies that had
never been settled. On a refined brick with a black hole, the two copies
of `du` at a coarse-fine face differ by as much as `du` itself: `2.9·10³`
in the hole's damping layer and `1.4·10⁻²` far from it.

## What every repository changes

1. **End every right-hand side with `unify!`.**

   ```julia
   unify!(du, fs, schedule)              # one set
   unify!(du, sets, schedules)           # a state of several sets, as stateview lays it out
   unify!(du, pair, (sa, sb))            # a RotationPair
   ```

   `schedule` is the set's [`GhostSchedule`](@ref), or a
   [`UnifySchedule`](@ref) for a set without ghosts. A right-hand side
   that skips secondaries already had to make this call. Over MPI the
   call is collective and costs one message round. On a cell-centered or
   element set it does nothing, so a right-hand side that is generic in
   the centering can always make it.

2. **At a prescribed wall** (`CellBoundary(g; wall = :prescribed)`),
   first set `du` there to the hook's time derivative, which is zero for
   constant data. Do this *before* the `unify!`, so that copies whose
   positions differ in the last bit (across a glue) become one number.
   [`CellBoundary`](@ref)'s docstring has always said this `du` is the
   application's to write. If the evolved value is left there, `u` at
   the wall drifts away from the hook, since `unify!` runs no hook.

3. **Unify after every other write of the state.** Call
   `unify!(u, fs, schedule)` once after each of these:

   - initial data, after `gather!` (a point's copies across a periodic
     wrap are at different positions, so even data written from
     positions disagree there);
   - a perturbation, or noise drawn per entry;
   - a limiter, range projection or atmosphere reset, **only when it
     wrote**, so that a run in which it never fires stays bit for bit
     the run without it;
   - a restart from a checkpoint written before this rule (an extra call
     does no harm).

   A writer that is a pointwise function of the point's own value and
   its `nodeposition` on one patch keeps the copies equal by itself.
   Across a glue the positions of a point's copies differ in the last
   bit, so unify after such a writer there too.

   Two of TreeAMR's own entry points keep the rule:

   - [`adapt_to_initial_data!`](@ref) ends with a fill of the final mesh,
     with the hook, so a `gather!` after it gives a unified state.
   - [`regrid!`](@ref) does not unify by itself. It holds no schedule
     for the new mesh, and building one inside it would double the most
     expensive part of a regrid. Its recipe does the unifying: rebuild
     the schedule, `fill_ghosts!` with the hook, then `gather!`. Where no
     hook prescribes a wall, `unify!(fs, schedule)` on the working array
     does as well as the fill.

     ```julia
     if regrid!(forest, fs => schedule; flags, boundary = hook)
         schedule = GhostSchedule(fs, operators)
         fill_ghosts!(fs, schedule; boundary = hook)
         u = statevector(fs); gather!(u, fs)      # unified; reinit! the integrator
     end
     ```

4. **Stop settling before reads.** A state the integrator returns is
   already unified, so a `unify!(copy(u))` or a settle before a norm or
   an output is redundant. Remove it, or turn it into a check.

5. **Check the rule.** After every step of a short integration, on every
   kind of face your repository uses (a refined mesh, walls, reflecting
   faces, seams, glues, ranks), assert:

   ```julia
   @test isunified(u, fs, schedule)      # isequal(u, unify!(copy(u), fs, schedule))
   ```

   [`isunified`](@ref) saves the face planes `unify!` writes, unifies in
   place, compares and restores. It allocates no second state vector, so
   a production run can afford it every chunk, on a device too.
   [`unified_deviation`](@ref) returns the largest difference instead,
   which is the number to record. A new code path that writes the state
   without unifying fails this at once.

## Why the check can use zero tolerance

An explicit Runge–Kutta step, and a linear multistep method, only form
linear combinations of states and right-hand sides, point by point. If
the copies of a point agree in `u` and in every `du`, they agree bit for
bit in every stage vector and in the result.

`unify!` is linear: a copy, an injection or restriction, a parity
projection, a mean. It is also idempotent: unifying a unified state
changes no bit. The right-hand side reads only the unified working
array. So unifying `du` gives the same trajectory as settling at the
end, to rounding, and changes only the copies nobody should read.

There is one exception. Along a cell-like dimension of a set at a
coarse-fine face (a face-centered set, say), a coarse copy is not a copy
of one value: it is the restriction `R` of fine values, and `R(u + dt k)`
rounds differently from `R(u) + dt R(k)`. There the state stays unified
only to rounding: 0.4–0.7 ulp of `u` over 40 RK4 steps in TreeAMR's
tests. Check such a set with `unified_deviation` against a few ulp. A
vertex-centered set is exact, since a vertex-like dimension restricts by
injection.

An implicit stage whose solve couples points must keep the copies equal
too, or unify after it. An adaptive integrator's error estimate is not
affected.

## What it costs

`unify!(du)` against the fill and the kernel of one right-hand side
evaluation:

| Mesh | Fill + kernel | `unify!(du)` | Share |
|---|---|---|---|
| TreeGeneralizedHarmonic: thirteen-patch ball, `N = 8`, 4 threads | 68 ms | 1.2 ms | 1.8 % |
| TreeGeneralizedHarmonic: thirteen-patch ball, `N = 16`, 4 threads | 201 ms | 6.6 ms | 3.3 % |
| TreeGeneralizedHarmonic: refined brick with a hole, 4 threads | 29.5 ms | 0.6 ms | 2.0 % |
| TreeAMR's Laplacian, seven-patch ball, 20 variables, 4 threads | 156 ms | 6.0 ms | 3.8 % |
| TreeAMR's Laplacian, refined brick, 20 variables, 4 threads | 54.0 ms | 4.7 ms | 8.7 % |

The call touches only the shared planes, while a fill moves `G` ghost
layers and also prolongates and interpolates. Against a cheap kernel
(TreeAMR's five-point Laplacian) the share is the largest it gets;
against a real application's kernel it is a few percent. `CODE.md`, "Copies
in a state", has every row.

## What changes in your numbers

- **Bits change** wherever the copies used to drift: at coarse-fine
  faces, walls, seams and glues, and across a periodic wrap for initial
  data.
- **Anything computed from the filled working array** changes only by
  rounding: norms of filled data, a horizon find, the constraints.
- **Anything that read `u` directly** can change by the coarse grid's
  truncation error: a pointwise L∞ of `u`, an output, a validity row.
  Those numbers used to read stale copies.

Re-record stored numbers with that explanation, and run the full suite.

## A fix that came with the rule

Across a glue that a set is interpolated at, every patch holding a point
keeps a primary of its own. Before this change, on a mirror plane where
it meets such a glue, stage P projected an odd variable only at the
lowest patch's copy. Stage A then averaged that zero with the other
patches' copies, so every fill and every `unify!` halved the value there
instead of zeroing it, and `unify!` was not idempotent.
TreeGeneralizedHarmonic found this on a thirteen-patch ball reduced by a
mirror. Stage P now projects every patch's copy. An odd variable is
exactly zero on a mirror plane after a fill and after `unify!`, and the
zero-tolerance check holds there.
