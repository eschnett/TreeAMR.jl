# Two clocks on one mesh, as an application of it: the reference for time
# subcycling (M27, SUBCYCLING-FD.md). Like `wave.jl` this lives in the
# tests: TreeAMR supplies the mesh, the application its right-hand side
# and its time integrator.
#
# One slow step of size `H` makes two complete Runge–Kutta calculations
# from one unified state, with one spatial operator:
#
#     C   one step of `H`          (the slow candidate)
#     F   two steps of `H/2`       (the fast candidate)
#
# and keeps `F` at every point that any fast block holds and `C`
# elsewhere, for all variables together. Here **both calculations run on
# the whole mesh** and the choice is made at the end, so nothing depends
# on which points a stage needs: that makes this the reference which a
# step computing each stage on part of the mesh must reproduce, and it
# makes it slow, 12 right-hand sides where such a step takes 11 partial
# ones and global stepping 8. Nothing here is subcycling's speed.
#
# The pieces are separate so that such a step can stand beside
# `reference_step`: `retained_fast` (which points keep `F`),
# `ExplicitTableau` and the stage times as exact fractions of `H`,
# `two_clock_step`, which takes the two candidates from functions, and
# `evolve`, which takes the step.

"""
    ExplicitTableau(A, b, c)

An explicit Runge–Kutta method: `A` strictly lower triangular, the
weights `b`, the abscissae `c`. Rational, so that a stage's time is an
exact fraction of the slow step and the coefficients are rounded once, in
the state's own type.
"""
struct ExplicitTableau
    A::Matrix{Rational{Int}}
    b::Vector{Rational{Int}}
    c::Vector{Rational{Int}}
    function ExplicitTableau(A, b, c)
        s = length(b)
        size(A) == (s, s) && length(c) == s ||
            throw(ArgumentError("a tableau of $s weights needs an $s×$s matrix and $s " *
                                "abscissae, got $(size(A)) and $(length(c))"))
        all(iszero(A[i, j]) for i in 1:s for j in i:s) ||
            throw(ArgumentError("the tableau is implicit: a stage reads itself or a " *
                                "later one, and `rk_step` forms the stages in order"))
        all(sum(A[i, :]) == c[i] for i in 1:s) && sum(b) == 1 ||
            throw(ArgumentError("the tableau is inconsistent: a stage's time is not " *
                                "the sum of its row, or the weights do not sum to 1"))
        return new(A, b, c)
    end
end

const RK4_TABLEAU = ExplicitTableau([0 0 0 0; 1//2 0 0 0; 0 1//2 0 0; 0 0 1 0],
                                    [1//6, 1//3, 1//3, 1//6], [0, 1//2, 1//2, 1])
# Kutta's 3/8 rule, fourth order: every entry below the diagonal of `A`
# is nonzero, where the classical method has only the subdiagonal.
const RK38_TABLEAU = ExplicitTableau([0 0 0 0; 1//3 0 0 0; -1//3 1 0 0; 1 -1 1 0],
                                     [1//8, 3//8, 3//8, 1//8], [0, 1//3, 2//3, 1])
# Shu and Osher's third-order method.
const SSPRK33_TABLEAU = ExplicitTableau([0 0 0; 1 0 0; 1//4 1//4 0],
                                        [1//6, 1//6, 2//3], [0, 1, 1//2])

"""
    stage_fractions(tab; from=0, size=1)

The times of a step's stages, as exact fractions of the slow step `H`:
the step starts at `from` and has length `size`.
"""
stage_fractions(tab::ExplicitTableau; from=0//1, size=1//1) = from .+ size .* tab.c

"""
    rk_step(f!, u, p, t, H, tab; from=0, size=1)

One step of length `size * H` from the state `u` at `t + from * H`. `t`
and `H` are the slow step's, whichever clock the step is on, so that both
calculations form a stage's time in the same way from an exact fraction.
"""
function rk_step(f!, u, p, t, H, tab::ExplicitTableau; from=0//1, size=1//1)
    T = eltype(u)
    θ = stage_fractions(tab; from=from, size=size)
    ks = typeof(u)[]
    y = similar(u)
    # The stage value, and with the weights in place of a row the result.
    combine!(y, row) = begin
        y .= u
        for (a, k) in zip(row, ks)
            iszero(a) || (y .+= (T(size * a) * H) .* k)
        end
        y
    end
    for s in eachindex(tab.b)
        combine!(y, view(tab.A, s, :))
        k = similar(u)
        f!(k, y, p, t + T(θ[s]) * H)
        push!(ks, k)
    end
    return combine!(y, tab.b)
end

"""The slow candidate: one step of `H`."""
slow_candidate(f!, u, p, t, H, tab) = rk_step(f!, u, p, t, H, tab)

"""
The fast candidate: two steps of `H/2`. Its first right-hand side is the
slow candidate's, evaluated again: sharing it is an economy, and this is
the reference.
"""
function fast_candidate(f!, u, p, t, H, tab)
    half = rk_step(f!, u, p, t, H, tab; from=0//1, size=1//2)
    return rk_step(f!, half, p, t, H, tab; from=1//2, size=1//2)
end

"""
    retained_fast(fs, fast) -> Array{Bool}

Which own points of `fs` keep the fast calculation: `true` at every copy
of a point that **any** block `b` with `fast[b]` holds. Indexed as a
state array is, with one variable: `(i₁, …, i_D, 1, b)`.

An oracle, for vertex-centered sets on one brick: it lists the points of
every fast block's closed box by their exact integer place, periodic
images made one, and looks every own point up. It shares nothing with the
package's own search (stage 0, the primary mask). In particular it is not
"the block holding the primary is fast": where a slow and a fast block of
one level meet, the primary may be the slow block's.
"""
function retained_fast(fs::FieldSet{T,D}, fast) where {T,D}
    forest = fs.forest
    N = forest.N
    all(==(1), staggers(fs)) ||
        throw(ArgumentError("the points are looked up as vertices, which this set's " *
                            "are not in every dimension"))
    TreeAMR.npatches(forest) == 1 && TreeAMR.seam_plane(forest) == (0, 0) ||
        throw(ArgumentError("a point's place on one brick is not enough to find its " *
                            "copies across a glue or a rotating seam"))
    length(fast) == nblocks(fs) ||
        throw(ArgumentError("one clock per block: got $(length(fast)) for " *
                            "$(nblocks(fs)) blocks"))
    # Integer coordinates in units of the finest level's spacing.
    unit = N << maxlevel(forest)
    boxes = [leafbox(forest, blockkey(fs, b)) for b in 1:nblocks(fs)]
    place(b, I) = ntuple(D) do d
        lo, hi = boxes[b][1][d], boxes[b][2][d]
        x = Int((lo + (hi - lo) * (I[d] - 1) // N) * unit)
        forest.periodic[d] ? mod(x, forest.roots[d] * unit) : x
    end
    own = CartesianIndices(ntuple(_ -> N + 1, D))
    held = Set{NTuple{D,Int}}()
    for b in 1:nblocks(fs), I in own
        fast[b] && push!(held, place(b, I))
    end
    return [place(b, I) in held for I in own, _ in 1:1, b in 1:nblocks(fs)]
end

"""
    TwoClocks(f!, p, keepfast, tab)

What a slow step needs beside the state: the right-hand side `f!(du, u,
p, t)`, whose `p` has a field set `fs` and its `schedule` as a
`WaveProblem` does, the points that keep the fast calculation
(`retained_fast`), and the tableau both calculations use.
"""
struct TwoClocks{F,P,A}
    f!::F
    p::P
    keepfast::A
    tab::ExplicitTableau
end

TwoClocks(f!, p, fast::AbstractVector{Bool}, tab::ExplicitTableau=RK4_TABLEAU) =
    TwoClocks(f!, p, to_backend(get_backend(p.fs.work), retained_fast(p.fs, fast)), tab)

"""
    select!(u, clocks, C, F)

`F` where the point keeps the fast calculation, else `C`, every variable
of the point alike; then `unify!`, as every writer of a state ends.
"""
function select!(u, c::TwoClocks, C, F)
    fs = c.p.fs
    statearray(u, fs) .= ifelse.(c.keepfast, statearray(F, fs), statearray(C, fs))
    unify!(u, fs, c.p.schedule)
    return u
end

"""
    two_clock_step(slow, fast, clocks, u, t, H)

One slow step from the unified state `u` at `t`, given the two
calculations as functions `(f!, u, p, t, H, tab) -> state`. Only their
retained points are read. Returns a new state.
"""
function two_clock_step(slow, fast, c::TwoClocks, u, t, H)
    C = slow(c.f!, u, c.p, t, H, c.tab)
    F = fast(c.f!, u, c.p, t, H, c.tab)
    return select!(similar(u), c, C, F)
end

"""The reference: both calculations on the whole mesh."""
reference_step(c::TwoClocks, u, t, H) =
    two_clock_step(slow_candidate, fast_candidate, c, u, t, H)

"""
    evolve(step, clocks, u0, t0, t1, nsteps; check=u -> nothing)

`nsteps` slow steps `step(clocks, u, t, H)` from `t0` to `t1`, calling
`check` on the state after each: a synchronized time, where the state is
one an application may store.
"""
function evolve(step, c, u0, t0, t1, nsteps; check=u -> nothing)
    H = (t1 - t0) / nsteps
    u = u0
    for n in 0:(nsteps - 1)
        u = step(c, u, t0 + n * H, H)
        check(u)
    end
    return u
end

# --- the wave problem on two clocks ------------------------------------------

# The two Laplacians with the ghost width and the prolongation order each
# needs to keep its order at a coarse-fine face.
const WAVE_ORDERS = Dict(2 => (rhs=wave_rhs!, G=1, p=4), 4 => (rhs=wave_rhs4!, G=2, p=6))

"""
    clock_forest(Val(D), N; refined, region) -> (forest, fast)

A periodic unit box of four roots a side, and the clock of each block.
The blocks whose root's center satisfies `region` are fast. With
`refined` they are also one level finer, so that the change of clock lies
on the coarse-fine face; without, the mesh is uniform and only the clock
changes.
"""
function clock_forest(::Val{D}, N; refined, region) where {D}
    forest = Forest(ntuple(_ -> 4, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    inside(k) = region(ntuple(d -> sum(block_extent(forest, k)[d]) / 2, D))
    refined && refine!(forest, filter(inside, forest.leaves))
    return forest, [inside(k) for k in forest.leaves]
end

"""The central box, half the domain along each dimension."""
central_box(x) = all(xd -> 0.25 < xd < 0.75, x)
"""The central box without its high corner root: in 2D an L, which has an
inner corner beside the outer ones and is its own image under no
reflection of an axis."""
central_ell(x) = central_box(x) && !all(>(0.5), x)

"""
A smooth periodic plane packet travelling along the integer wave vector
`n` at unit speed, for the unit box: `exp(κ (cos φ - 1))` with `φ = 2π (n
⋅ x - |n| t - s0)`, a peak of relative width `1 / 2π√κ` at phase `s0`. As
`(x, v) -> value`, the time derivative as the second variable.
"""
function packet_exact(n::NTuple{D}, κ, s0, t) where {D}
    ω = 2π * sqrt(sum(abs2, n))
    return function (x, var)
        φ = 2π * (sum(ntuple(d -> n[d] * x[d], Val(D))) - s0) - ω * t
        g = exp(κ * (cos(φ) - 1))
        return var == 1 ? g : κ * ω * sin(φ) * g
    end
end

"""A unified state vector holding `f(x, v)`."""
function unified_state(f, fs, schedule)
    fill_by_coordinates!(f, fs)
    u = statevector(fs)
    gather!(u, fs)
    unify!(u, fs, schedule)
    return u
end

"""
The largest absolute value of each variable over the own points where
`mask`, indexed as `retained_fast` returns it, is true; over all of them
without one.
"""
function variable_maxima(e, fs::FieldSet{T,D}, mask=true) where {T,D}
    a = ifelse.(mask, abs.(statearray(e, fs)), zero(T))
    return Tuple(maximum(selectdim(a, D + 1, v)) for v in 1:fs.nvars)
end

"""
A wave problem of spatial order `order` on two clocks: the
[`TwoClocks`](@ref) and its field set.
"""
function wave_clocks(forest, fast; order, tab=RK4_TABLEAU)
    D = length(forest.roots)
    s = WAVE_ORDERS[order]
    fs = FieldSet(forest, 2; G=s.G, centering=vertexcentered(D))
    ops = Operators(prolongation=s.p, restriction=s.p)
    return TwoClocks(s.rhs, WaveProblem(fs, GhostSchedule(fs, ops)), fast, tab)
end

"""
A wave problem with the source `sin(γ t) source` added to its derivative,
where `source` is a unified state: a right-hand side that depends on
time, so that a stage evaluated at the wrong time shows.
"""
struct ForcedWave{P,F,S,W,V,T}
    wave::P
    rhs!::F
    fs::S
    schedule::W
    source::V
    γ::T
end

function forced_wave_rhs!(du, u, p, t)
    p.rhs!(du, u, p.wave, t)
    du .+= sin(p.γ * t) .* p.source
    return nothing
end

"""
The [`TwoClocks`](@ref) of `wave_clocks` with a source of amplitude 10 in
`v` alone, one wave across the box along the diagonal.
"""
function forced_clocks(forest, fast; order, tab=RK4_TABLEAU, γ=7.0)
    c = wave_clocks(forest, fast; order=order)
    fs, schedule = c.p.fs, c.p.schedule
    source = unified_state((x, v) -> v == 1 ? zero(x[1]) : 10 * sinpi(2 * sum(x) + 0.13),
                           fs, schedule)
    p = ForcedWave(c.p, c.f!, fs, schedule, source, γ)
    return TwoClocks(forced_wave_rhs!, p, fast, tab)
end

"""
Evolve a packet on two clocks and return the maximum-norm errors `(u,
v)`, `v` relative to the frequency, against the exact wave, and whether
the state was unified after every slow step. `cfl` is `H` over the
spacing of a root's block, which is the slow spacing.
"""
function packet_errors(::Val{D}, N; order, refined, n, κ, s0=0.0, t_end,
                       cfl=0.5, region=central_box, step=reference_step) where {D}
    forest, fast = clock_forest(Val(D), N; refined=refined, region=region)
    c = wave_clocks(forest, fast; order=order)
    fs, schedule = c.p.fs, c.p.schedule
    nsteps = ceil(Int, t_end / (cfl / (4N)))
    unified = Ref(true)
    u = evolve(step, c, unified_state(packet_exact(n, κ, s0, 0.0), fs, schedule),
               0.0, t_end, nsteps;
               check=u -> (unified[] &= isunified(u, fs, schedule)))
    exact = unified_state(packet_exact(n, κ, s0, t_end), fs, schedule)
    e = variable_maxima(u .- exact, fs)
    return (u=e[1], v=e[2] / (2π * sqrt(sum(abs2, n))), unified=unified[])
end

"""The rate between each error and the next, the resolution doubling."""
halving_rates(errs) = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
