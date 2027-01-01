# ODE coupling

The flat interiors-only state vector, per-block kernels over it, and the
reductions.

```@docs
statelength
staterange
statevector
stateview
statearray
scatter!
gather!
map_blocks!
block_mapreduce
mesh_mapreduce
volume_weighted_norm
PrimaryMask
primary_mask
isprimary
```

A fold over points yields many results from one sweep: its callback sees
a whole point — the variables, the position, the block's spacing, level
and tag — and folds it into any `isbits` accumulator, such as bins of
norms by region.

```@docs
mesh_fold
block_fold
TreeAMR.FoldPoint
Sum
Max
Min
TreeAMR.combine
addto
```

## Two clocks (experimental)

With two clocks the slow blocks of a mesh take one Runge–Kutta step of `H`
where the fast ones take two of `H/2`. The mesh says which blocks may be on
which clock, plans where every stage of such a step has to run and what that
costs, and runs the parts of a right-hand side on a stage's points. The loop
over the stages is the integrator's. The names may change.

```julia
clocks = BlockClocks(forest; fast = key -> level(key) >= 3)
rk4 = (; A = [0 0 0 0; 1//2 0 0 0; 0 1//2 0 0; 0 0 1 0],
       b = [1//6, 1//3, 1//3, 1//6], c = [0, 1//2, 1//2, 1])
plan = SubcyclePlan(fs, schedule, clocks; tableau = rk4, reach = 3)
subcycle_work(plan)          # what a step costs, against global stepping
h = minimum_spacing(clocks)
H = cfl * min(h.slow, 2h.fast)
```

```@docs
BlockClocks
SubcyclePlan
StageWork
subcycle_work
TreeAMR.PointSet
TreeAMR.PointBatch
```

An application's right-hand side takes one more argument, a stage of the
plan or `nothing` for the whole mesh, and hands it on to
[`scatter!`](@ref), [`fill_ghosts!`](@ref), [`map_points!`](@ref), which has
an example, and [`unify!`](@ref). The integrator takes its coefficients from
`plan.tableau` and goes through `plan.stages` in order. For
each it forms the stage's state at the points `stage.value`, calls the
right-hand side at the time `t + stage.time * H`, and adds the derivative
to the result of the calculation the stage belongs to: of the slow step at
`plan.slow`, of the first fast step at `plan.half`, or of the second at
`plan.fast`. At the end `plan.slow` and `plan.fast` together are the new
state, and `unify!` gives the copies of shared points their values.
`partial_step!` in `test/subcycle.jl` is such an integrator.

```@docs
map_points!
own_index
own_row
combine_points!
poison!
TreeAMR.BoxPoints
TreeAMR.ListedPoints
```
