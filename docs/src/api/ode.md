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
which clock, and plans where every stage of such a step has to run and what
that costs. Nothing here runs a step yet, and the names may change.

```julia
clocks = BlockClocks(forest; fast = key -> level(key) >= 3)
rk4 = (; A = [0 0 0 0; 1//2 0 0 0; 0 1//2 0 0; 0 0 1 0],
       b = [1//6, 1//3, 1//3, 1//6], c = [0, 1//2, 1//2, 1])
plan = SubcyclePlan(fs, schedule, clocks; tableau = rk4, reach = 3)
subcycle_work(plan)          # what a step costs, against global stepping
```

```@docs
BlockClocks
SubcyclePlan
StageWork
subcycle_work
TreeAMR.PointSet
TreeAMR.PointBatch
```
