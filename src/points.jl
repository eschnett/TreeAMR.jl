# Running a stage on part of the mesh: the steps of a right-hand side, and
# the integrator's linear combinations, on the points a stage names.
#
# Experimental, as the plan is (`clocks.jl`; "Two clocks" in CODE.md). An
# application's right-hand side takes one more argument, `on`: a
# `StageWork`, or `nothing` for the whole mesh. Each function here has a
# method for `nothing` that is the ordinary function, so one right-hand
# side serves both, and nothing on the ordinary path knows of this file.
#
# A stage's points are boxes (`PointSet`). A launch covers a box or some
# layers of one on the CPU, and all of them on a device, as a list of points.
# The set decides which points are computed and not the kernel, so a kernel
# never sees an input that this stage did not fill.

"""
    ListedPoints

The points of a [`PointSet`](@ref TreeAMR.PointSet) one by one, which a
device covers in one launch: the launch index is a place in `list`, whose
entry is the point's linear index, and `shape` turns that into the point
without a division. [`own_index`](@ref) reads it.
"""
struct ListedPoints{V,S<:LinearShape}
    list::V
    shape::S
end
ListedPoints(points::PointSet) =
    ListedPoints(points.list, LinearShape((points.extents..., nleaves(points.forest))))
Adapt.adapt_structure(to, at::ListedPoints) =
    ListedPoints(Adapt.adapt(to, at.list), at.shape)

"""
    own_index(at, I) -> (i1, …, iD, b)

**Experimental.** The own point a [`map_points!`](@ref) kernel is at: `at`
is the kernel's first argument, `I` its `@index(Global, NTuple)`, and the
result is what [`map_blocks!`](@ref) gives a kernel as its index, the point
`i1, …, iD` of block `b`'s own range. On the whole mesh `at` is `nothing`
and `I` is that already.
"""
@inline own_index(::Nothing, I::Tuple) = I
@inline own_index(at::BoxPoints{D}, I::Tuple) where {D} =
    (ntuple(d -> at.first[d] + Int(I[d]) - 1, Val(D))..., at.block)
@inline own_index(at::ListedPoints, I::Tuple{Integer}) =
    linear_position(at.shape, @inbounds at.list[I[1]])

"""
    own_row(at, I, n) -> UnitRange

**Experimental.** The own indices along the first dimension that the launch
covers in the row of the point a [`map_points!`](@ref) kernel is at: `1:n` on
the whole mesh, `n` being the points of a block's whole row, and the box's
part of it on a stage's. `at` and `I` are as for [`own_index`](@ref).

It is for a kernel that evaluates several neighboring points at once, in
SIMD lanes. Such a kernel works at the first point of each group only, so
the groups have to be counted from the start of this row, and a row can be
shorter than a group:

```julia
J = @index(Global, NTuple)
I, row = own_index(at, J), own_row(at, J, size(du, 1))
i = I[1] - first(row)                       # 0 at the row's first point
```

Counted from the block's first point, a group whose leader lies outside the
box would be left out, and `du` there would keep an earlier stage's value
without an error. On a device a launch is a list of points, in which no
neighbor follows a point for sure: a row is the point itself.
"""
@inline own_row(::Nothing, I::Tuple, n::Integer) = 1:Int(n)
@inline own_row(at::BoxPoints, I::Tuple, n::Integer) =
    at.first[1]:(at.first[1] + at.len[1] - 1)
@inline function own_row(at::ListedPoints, I::Tuple, n::Integer)
    i = Int(own_index(at, I)[1])
    return i:i
end

# --- Checks -------------------------------------------------------------------

# The points a right-hand side is evaluated at, which is what a stage stands
# for wherever one set of points is meant.
evaluated(on::StageWork) = on.evaluate
evaluated(points::PointSet) = points

# That `points` are points of `fs`: they are block indices and own indices,
# used unchecked in the kernels. Returns the backend.
function check_points(fs::FieldSet{T,D}, points::PointSet{D}) where {T,D}
    points.forest === fs.forest || throw(ArgumentError(
        "these points were planned on a different forest than the field set's"))
    generation(fs.forest) == points.generation || throw(ArgumentError(
        "the forest changed since these points were planned (generation " *
        "$(points.generation) -> $(generation(fs.forest))): their block numbers name " *
        "other blocks now. Rebuild the schedule, the clocks and the plan."))
    nblocks(fs) == nleaves(fs.forest) || throw(ArgumentError(
        "the field set has $(nblocks(fs)) blocks but its forest has " *
        "$(nleaves(fs.forest)); rebuild it"))
    fs.P == 0 && all(==(:vertex), fs.centering) || throw(ArgumentError(
        "these points are those of a set that is vertex-centered in every dimension, " *
        "and this one has centering $(fs.centering): its blocks own other points."))
    backend = get_backend(fs.work)
    samebackend(backend, get_backend(points.list)) ||
        throw(ArgumentError(
            "the field set lives on $(nameof(typeof(backend))) but these points were " *
            "planned for another backend, whose memory their lists are in. Plan with a " *
            "field set on the backend you mean to run on."))
    return backend
end
check_points(fs::FieldSet{T,D}, points::PointSet{E}) where {T,D,E} = throw(ArgumentError(
    "these are points in $E dimensions and the field set has $D"))

# That `on` is a stage of a plan made from `schedule`: a part of it shares
# the state's stage 0 with the whole, whatever else it leaves out.
check_planned(on::StageWork, schedule::GhostSchedule) =
    on.schedule.stateunify === schedule.stateunify || throw(ArgumentError(
        "this stage was planned from another schedule than the one given, so the " *
        "ghosts it leaves out may be others than those it does not read. Build the " *
        "plan from the schedule the right-hand side uses."))

# --- Launches -----------------------------------------------------------------

# `kernel` over `points`, its arguments `lead`, where the launch is, and
# `args`. `mid` are axes of the launch that the points do not have: the
# variables, for a copy.
#
# On the CPU every thread launches its share of the pieces, one after the
# other, and then what is left of the others' shares. Inside the loop's
# threaded region a launch runs on the launching task ("The CPU backend" in
# CODE.md). Which thread computes a piece therefore depends on the run, and
# no result on that: the pieces are made of whole rows and a row is a
# workgroup. Ownership, which every other pass keeps to, would leave most
# threads idle in a fast stage, and a share fixed beforehand leaves them
# waiting for the slowest one ("Two clocks" in CODE.md).
launch_points!(kernel, points::PointSet, backend::CPU, mid::Tuple, lead::Tuple,
               args::Tuple) = share_pieces!(kernel(backend), points, mid, lead, args)

function share_pieces!(k::K, points::PointSet, mid::M, lead::L,
                       args::A) where {K,M<:Tuple,L<:Tuple,A<:Tuple}
    pieces, shares = points.pieces, points.shares
    n = length(shares)
    next = [Threads.Atomic{Int}(first(r)) for r in shares]
    owner_foreach(n) do c, _
        for o in 0:(n - 1)
            s = mod1(c + o, n)
            while (i = Threads.atomic_add!(next[s], 1)) <= last(shares[s])
                at = pieces[i]
                launch_by_row!(k, (at.len..., mid..., 1), (lead..., at, args...))
            end
        end
    end
    return nothing
end

# On a device one launch over the list of the points.
function launch_points!(kernel, points::PointSet, backend::Backend, mid::Tuple, lead::Tuple,
                        args::Tuple)
    length(points) == 0 && return nothing
    kernel(backend)(lead..., ListedPoints(points), args...; ndrange=(length(points), mid...))
    return nothing
end

# A CPU launch of `k` whose workgroup is a row of the box along its first
# dimension, or the largest divisor of it under the kernel's cap: like
# `launch_by_slab!`'s it tiles the box and is never two rows deep, so that a
# value depends neither on the thread count nor on what was launched before.
#
# One row, where a whole block gets as many as fit. PoCL compiles a kernel
# anew for every workgroup size, and a plan has boxes of many shapes: on
# `bench/nested.jl`'s mesh at `N = 16` slabs would come in 54 sizes and rows
# come in 10. For an application's kernel that takes minutes to compile
# ("The CPU backend") that decides it. Rows also change size seldom from one
# piece to the next, each change taking a lock all threads share.
function launch_by_row!(k::K, ndrange::R, args::A) where {K,R<:Tuple,A<:Tuple}
    row = owner_workgroup((first(ndrange),), kernel_cap(k), true)
    wg = (row..., map(_ -> 1, Base.tail(ndrange))...)
    try
        k(args...; ndrange=ndrange, workgroupsize=wg)
    catch err
        (err isa ArgumentError && occursin("Work-group size", err.msg) && prod(wg) > 1) ||
            rethrow()
        remember_cap!(k, prod(wg) ÷ 2)
        launch_by_row!(k, ndrange, args)
    end
    return nothing
end

# The package's own copies on a point set, whose kernels take their position
# through `kernel_position`: flat on a device and shaped on the CPU, as every
# copy kernel ("The copy kernels on a device" in CODE.md), and in one launch
# where the points are the whole mesh. The arguments are the shape, `at` and
# `args`; the variables are an axis of the launch. `flat` takes the points from
# their list, which a set on the CPU has only if a test gave it one.
function copy_points!(kernel, fs::FieldSet, points::Union{Nothing,PointSet}, backend,
                      args...; flat::Bool=flatlaunch(backend))
    if points === nothing || points.whole
        launch_positional!(kernel, backend, nothing, args...; flat=flat,
                           extents=(ownextents(fs)..., fs.nvars, nblocks(fs)))
    elseif flat
        launch_positional!(kernel, backend, ListedPoints(points), args...; flat=true,
                           extents=(length(points), fs.nvars))
    else
        launch_points!(kernel, points, backend, (fs.nvars,), (nothing,), args)
    end
    synchronize(backend)
    return nothing
end

# Where a copy kernel's launch index is in a state array, `(i1..iD, var,
# block)`: that index itself, `(i1..iD, var, 1)` in a box, or `(n, var)` in a
# list.
@inline state_position(::Nothing, I::Tuple, ::Val) = I
@inline function state_position(at::BoxPoints, I::Tuple, ::Val{D}) where {D}
    p = own_index(at, I)
    return (ntuple(d -> p[d], Val(D))..., I[D + 1], p[D + 1])
end
@inline function state_position(at::ListedPoints, (n, v)::NTuple{2,Integer},
                                ::Val{D}) where {D}
    p = own_index(at, (n,))
    return (ntuple(d -> p[d], Val(D))..., v, p[D + 1])
end

@kernel function scatter_points_kernel!(shape, at, work, @Const(state), ::Val{D},
                                        ::Val{G}) where {D,G}
    J = @index(Global, NTuple)
    p = state_position(at, kernel_position(shape, J), Val(D))
    @inbounds work[ntuple(d -> p[d] + G[d], Val(D))..., p[D + 1], p[D + 2]] = state[p...]
end

# `x` and the terms are not `@Const`, since the result may be one of them.
@kernel function combine_points_kernel!(shape, at, y, x, coefficients, terms,
                                        ::Val{D}) where {D}
    J = @index(Global, NTuple)
    p = state_position(at, kernel_position(shape, J), Val(D))
    @inbounds y[p...] = combined(x[p...], coefficients, terms, p)
end

# `x + a₁ k₁ + a₂ k₂ + …` from the left, one term after the other.
@inline combined(sum, ::Tuple{}, ::Tuple{}, p) = sum
@inline combined(sum, a::Tuple, k::Tuple, p) =
    combined((@inbounds sum + first(a) * first(k)[p...]), Base.tail(a), Base.tail(k), p)

# --- The steps of a right-hand side ---------------------------------------------

"""
    scatter!(fs::FieldSet, u::AbstractVector, on)

**Experimental.** [`scatter!`](@ref) for a stage `on` of a
[`SubcyclePlan`](@ref): copies `u` into the working array at the points
where the stage's state has to be known, `on.value`, and leaves every other
point as it was. With `on = nothing` it is `scatter!(fs, u)`.
"""
scatter!(fs, u::AbstractVector, ::Nothing) = scatter!(fs, u)
function scatter!(fs::FieldSet{T,D}, u::AbstractVector, on::StageWork) where {T,D}
    backend = check_points(fs, on.value)
    copy_points!(scatter_points_kernel!, fs, on.value, backend, fs.work, statearray(u, fs),
                 Val(D), Val(fs.G))
    return fs
end

"""
    fill_ghosts!(fs::FieldSet, schedule::GhostSchedule, on; boundary=nothing)

**Experimental.** [`fill_ghosts!`](@ref) for a stage `on` of a plan made
from `schedule`: replays `on.schedule`, the transfers and hook regions that
fill what the stage's evaluations read, and few others. Every other ghost
keeps the value of an earlier stage, or takes one made from such values: a
kernel run by [`map_points!`](@ref) on the same stage reads none of them,
and nothing else may. With `on = nothing` it is
`fill_ghosts!(fs, schedule; boundary)`.
"""
fill_ghosts!(fs, schedule, ::Nothing; boundary=nothing) =
    fill_ghosts!(fs, schedule; boundary=boundary)
function fill_ghosts!(fs::FieldSet, schedule::GhostSchedule, on::StageWork; boundary=nothing)
    check_points(fs, on.evaluate)
    check_planned(on, schedule)
    return fill_ghosts!(fs, on.schedule; boundary=boundary)
end

"""
    map_points!(kernel!, fs::FieldSet, on, args...; workgroupsize=nothing)

**Experimental.** Launch `kernel!` over the points a stage `on` of a
[`SubcyclePlan`](@ref) evaluates the right-hand side at, or, with `on =
nothing`, over every own point of every block as [`map_blocks!`](@ref)
does. `on` may also be a [`PointSet`](@ref TreeAMR.PointSet), such as
`plan.fast`.

The kernel's first argument is not in `args`: it says which points the
launch covers, and [`own_index`](@ref) turns it and the launch index into
the point. That line is all that sets such a kernel apart from one for
`map_blocks!`:

```julia
@kernel function rhs!(at, du, @Const(work), @Const(h), ::Val{D}, ::Val{G}) where {D,G}
    I = own_index(at, @index(Global, NTuple))  # (i1, …, iD, b)
    b = I[D + 1]
    c = ntuple(d -> I[d] + G[d], Val(D))       # stored (ghosted) index
    du[ntuple(d -> I[d], Val(D))..., 1, b] = work[c..., 2, b]
end

function f!(du, u, p, t, on=nothing)
    scatter!(p.fs, u, on)
    fill_ghosts!(p.fs, p.schedule, on)
    map_points!(rhs!, p.fs, on, statearray(du, p.fs), p.fs.work, p.h, p.valD, p.valG)
    unify!(du, p.fs, p.schedule, on)
end
```

A kernel that takes several points of a row at once also needs
[`own_row`](@ref).

A stage of the whole mesh is the launch `map_blocks!` makes, and
`workgroupsize` is for it alone. Any other is one launch over a list of the
points on a device. On the CPU the points are boxes, in pieces that the
threads share, each launched in workgroups of one row, so the result does
not depend on the thread count or on which thread ran a piece.
A box and a whole block differ in their workgroups, so a `cos` in the kernel
may differ in its last bit between a stage on part of the mesh and one on
all of it ("The CPU backend" in `CODE.md`).
"""
map_points!(kernel!, fs, ::Nothing, args::Vararg{Any,N}; workgroupsize=nothing) where {N} =
    map_blocks!(kernel!, fs, nothing, args...; workgroupsize=workgroupsize)
function map_points!(kernel!, fs::FieldSet, on::Union{StageWork,PointSet},
                     args::Vararg{Any,N}; workgroupsize=nothing) where {N}
    points = evaluated(on)
    backend = check_points(fs, points)
    points.whole &&
        return map_points!(kernel!, fs, nothing, args...; workgroupsize=workgroupsize)
    launch_points!(kernel!, points, backend, (), (), args)
    synchronize(backend)
    return nothing
end

"""
    unify!(du::AbstractVector, fs::FieldSet, schedule, on)

**Experimental.** The end of a right-hand side that may run on a stage `on`
of a [`SubcyclePlan`](@ref): nothing on a stage, whose derivative is read at
primaries only, and `unify!(du, fs, schedule)` with `on = nothing`. The step
unifies its result once, when both calculations are done.
"""
unify!(du::AbstractVector, fs, schedule, ::Nothing) = unify!(du, fs, schedule)
unify!(du::AbstractVector, fs::FieldSet, schedule, ::StageWork) = du

# --- The integrator's part ------------------------------------------------------

"""
    combine_points!(y, fs::FieldSet, on, x, (a, k)...)

**Experimental.** `y = x + Σ a k` at the points `on`, for state vectors `y`,
`x` and `k` of `fs` and numbers `a`: what an explicit Runge–Kutta step does
between its right-hand sides. Without a pair it copies `x`. The terms are
added from the left, and `y` may be `x` or a `k`. Every other entry of `y`
is left alone, the secondary copies of shared points included, except where
`on` is the whole mesh, which is every own point.

`on` is a set of points of a [`SubcyclePlan`](@ref) — a stage's state is
formed on `stage.value`, a step's result on `plan.slow`, `plan.half` or
`plan.fast` — or a [`StageWork`](@ref), for the points it evaluates the
right-hand side at, so that a right-hand side can add a term to `du` where
[`map_points!`](@ref) wrote it, or `nothing` for the whole mesh.
"""
combine_points!(y::AbstractVector, fs::FieldSet, on::Union{StageWork,PointSet},
                x::AbstractVector, terms::Vararg{Tuple{Number,AbstractVector},M}) where {M} =
    run_combination!(y, fs, evaluated(on), check_points(fs, evaluated(on)), x, terms)
combine_points!(y::AbstractVector, fs::FieldSet, ::Nothing, x::AbstractVector,
                terms::Vararg{Tuple{Number,AbstractVector},M}) where {M} =
    run_combination!(y, fs, nothing, get_backend(fs.work), x, terms)

# A number as it multiplies a set's values of type `T`: a real one in their real
# type, which a static vector needs (M28).
coefficient(::Type{T}, a::Real) where {T} = convert(floattype(T), a)
coefficient(::Type{T}, a::Number) where {T} = convert(T, a)

function run_combination!(y, fs::FieldSet{T,D}, points, backend, x, terms::Tuple;
                  flat::Bool=flatlaunch(backend)) where {T,D}
    copy_points!(combine_points_kernel!, fs, points, backend, statearray(y, fs),
                 statearray(x, fs), map(t -> coefficient(T, first(t)), terms),
                 map(t -> statearray(last(t), fs), terms), Val(D); flat=flat)
    return y
end

"""
    poison!(du::AbstractVector, fs::FieldSet)

**Experimental.** Set `fs`'s working array and `du` to `NaN`, before a
right-hand side that runs on a stage of a [`SubcyclePlan`](@ref). The stage
then writes the values it needs, the ghosts it reads and the derivative
where it evaluates it, and everything else stays `NaN`, so that a point the
plan left out, or a stencil that reaches further than the plan was told,
gives `NaN` in the step's result instead of a plausible number. Transfers
that a stage keeps for part of what they write carry `NaN` into the rest,
which nothing reads.

It is a call of the integrator's, which leaves it out when it is not asked
for, so that a step without it pays nothing. Turn it on for a step after
changing a stencil.
"""
function poison!(du::AbstractVector{T}, fs::FieldSet{T}) where {T}
    check_statelength(du, fs)
    fill!(fs.work, undefined(T))
    fill!(du, undefined(T))
    return nothing
end
