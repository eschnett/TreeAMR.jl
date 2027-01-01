# Where a slow step on two clocks is stable and accurate: the study behind
# "The tested range" in CODE.md ("Two clocks"). The question is never
# whether a mode grows but whether it grows more than under **global
# stepping at `H/2` on the same mesh**, which has growing modes of its own
# at refined corners.
#
#     julia -t 1 --project=test bench/subcycle_range.jl <study>
#
# Studies, each printing tab-separated lines under a `#` header:
#
#     spectra    the complete step's matrix in 1D and 2D: spectral radii and
#                the energy norm of long products, subcycled and global,
#                from `H/h` near zero to beyond the uniform limit
#     semi       the spatial operator alone: the growth that global stepping
#                has as `H -> 0`, by mesh, `N`, order and dissipation
#     random     spectra over random refined regions and random clocks;
#                `inspect` scans `H` for single samples of it
#     switching  clocks that change from step to step: products of
#                different steps' matrices
#     runs       the partial step itself, without its matrix, in 3D and at
#                large `N`: Arnoldi's iteration after many steps
#     packets    wave packets at normal, oblique and grazing incidence:
#                reflection, phase, and the error near the interface
#
# It runs in the test environment and takes the problem, the meshes and the
# steps from `test/subcycle.jl` and `test/helpers/range.jl`. The matrices
# are made from the semidiscrete equations' sparse matrix, which is found
# column by column from the right-hand side; each step's matrix is compared
# with `partial_step` on random states before it is used, so the step on
# parts of the mesh is what is under test. Everything is deterministic.
#
# What to run comes from the environment, comma-separated:
#
#     TREEAMR_RANGE_D       dimensions            (each study's own default)
#     TREEAMR_RANGE_CASES   `range_case` names
#     TREEAMR_RANGE_N       points per block edge
#     TREEAMR_RANGE_ROOTS   roots per edge (4)
#     TREEAMR_RANGE_ORDERS  of the Laplacian (2,4)
#     TREEAMR_RANGE_EPS     dissipation strengths (0,0.1,0.25,0.5)
#     TREEAMR_RANGE_STEPS   `H` as fractions of the uniform limit
#     TREEAMR_RANGE_SHARD   k/n: every nth configuration, from the kth
#     TREEAMR_RANGE_PROCESSES, TREEAMR_RANGE_SHARDS
#                           start so many processes, each with one of so many shares
#     TREEAMR_RANGE_BLAS    BLAS threads (1)
#     TREEAMR_RANGE_SAMPLES random patterns or sequences (20)
#     TREEAMR_RANGE_DENSE, _BAND, _WINDOWS  `semi`: the largest dense matrix, and
#                           where to look for modes of a larger one
#     TREEAMR_RANGE_TIME, _DIM   `runs`: how long, and Arnoldi's vectors
#     TREEAMR_RANGE_ANGLES, _POINTS  `packets`: degrees, points a wavelength
#
# `jobs/subcycle-range.toml` runs the large scans on a Symmetry node.

using TreeAMR
using KernelAbstractions
using LinearAlgebra, SparseArrays, Random
using Printf: @printf, @sprintf

const TESTS = joinpath(@__DIR__, "..", "test")
include(joinpath(TESTS, "oracles.jl"))
include(joinpath(TESTS, "wave.jl"))
include(joinpath(TESTS, "subcycle.jl"))
include(joinpath(TESTS, "helpers", "range.jl"))

setting(name, default) = get(ENV, "TREEAMR_RANGE_" * name, default)
list(::Type{Symbol}, s) = Symbol.(split(s, ','))
list(T, s) = parse.(T, split(s, ','))
const ROOTS = parse(Int, setting("ROOTS", "4"))
const ORDERS = list(Int, setting("ORDERS", "2,4"))
const EPSILONS = list(Float64, setting("EPS", "0,0.1,0.25,0.5"))
const SAMPLES = parse(Int, setting("SAMPLES", "20"))
const SHARD = Tuple(list(Int, replace(setting("SHARD", "1/1"), '/' => ',')))

# This process's share of a list of configurations.
share(configurations) = configurations[SHARD[1]:SHARD[2]:end]

# --- matrices -------------------------------------------------------------------

"""
A semidiscrete problem as matrices on the primaries' values, `u` then `v`:
`A`, and the factors `S`, `Sinv` that turn a state into one whose Euclidean
norm is the wave's energy norm, drift removed.
"""
struct Semidiscrete
    clocks::TwoClocks
    reach::Int
    fast::Any
    points::Vector{Int}                  # the primaries' places in a state
    scales::Vector{Float64}
    A::SparseMatrixCSC{Float64,Int}
    drift::Matrix{Float64}               # `S` after the means are taken out
    Sinv::Matrix{Float64}
end

function semidiscrete(forest, fast; order, ε)
    A, fs, points, scales, c, reach = semidiscrete_matrix(forest, fast; order=order, ε=ε)
    s, sinv = energy_factors(fs, c.p.schedule, points)
    return Semidiscrete(c, reach, fast, points, scales, A, s, sinv)
end

function semidiscrete_matrix(forest, fast; order, ε)
    c, reach = damped_clocks(forest, fast.(forest.leaves); order=order, ε=ε)
    fs, schedule = c.p.fs, c.p.schedule
    points, scales = primary_points(fs)
    n = length(points) ÷ 2
    w, du = statevector(fs), statevector(fs)
    # A unit `u` gives the Laplacian and the dissipation; `v` has the same
    # dissipation, and is itself `∂ₜu`.
    Is, Js, Vs = Int[], Int[], Float64[]
    for j in 1:n
        fill!(w, 0)
        w[points[j]] = 1
        unify!(w, fs, schedule)
        c.f!(du, w, c.p, 0.0)
        for i in 1:n
            q, l = du[points[i]], du[points[n + i]]
            iszero(q) || (append!(Is, (i, n + i)); append!(Js, (j, n + j)); append!(Vs, (q, q)))
            iszero(l) || (push!(Is, n + i); push!(Js, j); push!(Vs, l))
        end
        push!(Is, j); push!(Js, n + j); push!(Vs, 1.0)
    end
    return sparse(Is, Js, Vs, 2n, 2n), fs, points, scales, c, reach
end

# The energy's quadratic form on the primaries, `wave_energy` as matrices, and
# its factors. Constants have none, so the mean of `u` is added before
# factoring and taken out of every state.
function energy_factors(fs::FieldSet{T,D}, schedule, points) where {T,D}
    n, m = length(points) ÷ 2, fs.forest.N + 1
    # Which primary every own point of a state copies.
    numbered = statevector(fs)
    numbered[points[1:n]] .= 1:n
    unify!(numbered, fs, schedule)
    number = selectdim(statearray(numbered, fs), D + 1, 1)
    hs = block_spacings(fs.forest)
    weight(i) = i == 1 || i == m ? 0.5 : 1.0
    M, Is, Js, Vs = zeros(n), Int[], Int[], Float64[]
    for b in 1:nblocks(fs), I in CartesianIndices(ntuple(_ -> m, D))
        i, h = Int(number[I, b]), hs[b]
        M[i] += h^D * prod(weight, Tuple(I))
        for d in 1:D
            I[d] < m || continue
            j = Int(number[CartesianIndex(Base.setindex(Tuple(I), I[d] + 1, d)), b])
            k = h^(D - 2) * prod(weight, Base.setindex(Tuple(I), 2, d))
            append!(Is, (i, j, i, j)); append!(Js, (i, j, j, i)); append!(Vs, (k, k, -k, -k))
        end
    end
    K = Matrix(sparse(Is, Js, Vs, n, n))
    mean = M ./ sum(M)
    R = cholesky(Symmetric(K .+ sum(M) .* mean .* mean')).U
    out = Matrix(1.0I, n, n) .- ones(n) .* mean'
    S = [Matrix(R)*out zeros(n, n); zeros(n, n) sqrt.(M) .* out]
    Sinv = [inv(R) zeros(n, n); zeros(n, n) Diagonal(1 ./ sqrt.(M))]
    x = randn(MersenneTwister(1), 2n)
    w = statevector(fs)
    w[points] .= x
    unify!(w, fs, schedule)
    @assert sum(wave_energy(remove_drift!(w, fs), fs)) ≈ sum(abs2, S * x)
    return S, Sinv
end

# RK4's polynomial of a matrix.
function amplification(A, H)
    Z = H .* A
    Z2 = Z * Z
    return I + Z + Z2 ./ 2 + (Z2 * Z) ./ 6 + (Z2 * Z2) ./ 24
end

# Which primaries keep the fast calculation, `u` and `v` alike.
fast_points(p::Semidiscrete, fast) =
    let fs = p.clocks.p.fs, D = ndims(fs.work) - 2
        keep = retained_fast(fs, fast)
        repeat(dropdims(keep; dims=D + 1)[dropdims(primaries(fs); dims=D + 1)], 2)
    end

"""The matrices of the subcycled step and of two global steps of `H/2`."""
function step_matrices(p::Semidiscrete, H,
                       keeps=(fast_points(p, p.fast.(p.clocks.p.fs.forest.leaves)),))
    half = amplification(p.A, H / 2)
    global_ = half * half
    slow = amplification(p.A, H)
    return [Diagonal(k) * global_ + Diagonal(.!k) * slow for k in keeps], global_
end

in_energy(p::Semidiscrete, G) = p.drift * (G * p.Sinv)

# The matrix against the step on parts of the mesh, on random states.
function check_step(p::Semidiscrete, G, H; fast=p.fast, samples=2)
    fs, schedule = p.clocks.p.fs, p.clocks.p.schedule
    c = TwoClocks(p.clocks.f!, p.clocks.p, fast.(fs.forest.leaves), p.clocks.tab)
    partial = PartialClocks(c, fast; reach=p.reach)
    rng = MersenneTwister(2)
    worst = 0.0
    for _ in 1:samples
        x = randn(rng, length(p.points)) .* p.scales
        w = statevector(fs)
        w[p.points] .= x
        unify!(w, fs, schedule)
        y = partial_step!(w, partial, 0.0, H)[p.points]
        worst = max(worst, norm((y .- G * x) ./ p.scales) / norm(y ./ p.scales))
    end
    worst < 1e-11 || error("the matrix is not the partial step's: they differ by $worst")
    return worst
end

# The 2-norm of a matrix by the power method, to three digits or so.
function spectral_norm(P; iterations=40)
    x = randn(MersenneTwister(3), size(P, 2))
    s = 0.0
    for _ in 1:iterations
        y = P * (x ./ norm(x))
        x = P' * y
        s = norm(y)
    end
    return s
end

# The energy norms of `Ĝ^n` for the powers of two up to `2^doublings`.
function product_norms(G, doublings)
    P, norms = Matrix(G), Float64[spectral_norm(G)]
    for _ in 1:doublings
        P = P * P
        push!(norms, spectral_norm(P))
    end
    return norms
end

radius(G) = maximum(abs, eigvals(G))

# The eigenvector of `G` for its eigenvalue `μ`, by inverse iteration.
function eigenmode(G, μ)
    F = lu(G - (μ * (1 + 1e-10)) * I)
    x = complex(randn(MersenneTwister(4), size(G, 1)))
    for _ in 1:3
        x = F \ x
        x ./= norm(x)
    end
    return x
end

# The eigenvalues of a sparse matrix nearest to `σ`, with their vectors, by
# Arnoldi's iteration with its inverse, kept where converged.
function nearest_modes(A, σ; dim=60)
    F = lu(A - σ * I)
    V = [normalize(randn(MersenneTwister(5), typeof(float(σ)), size(A, 1)))]
    R = zeros(typeof(float(σ)), dim + 1, dim)
    for j in 1:dim
        y = F \ V[j]
        for _ in 1:2, i in 1:j
            r = dot(V[i], y)
            R[i, j] += r
            y .-= r .* V[i]
        end
        R[j + 1, j] = norm(y)
        push!(V, y ./ norm(y))
    end
    E = eigen(R[1:dim, 1:dim])
    good = [i for i in 1:dim if abs(R[dim + 1, dim] * E.vectors[dim, i]) < 1e-9 * abs(E.values[i])]
    return [(σ + 1 / E.values[i], sum(E.vectors[j, i] .* V[j] for j in 1:dim)) for i in good]
end

# --- where a mode is ------------------------------------------------------------------

"""
The primaries' distances, in the largest spacing of the mesh and in the
maximum norm, from the nearest point where the clock changes and from the
nearest corner or edge of a refined region.
"""
function distances(fs::FieldSet{T,D}, fast) where {T,D}
    forest = fs.forest
    unit = forest.N << maxlevel(forest)
    points, _ = primary_points(fs)
    n = length(points) ÷ 2
    size_ = size(statearray(statevector(fs), fs))
    boxes = [leafbox(forest, k) for k in forest.leaves]
    place(b, i) = ntuple(D) do d
        lo, hi = boxes[b][1][d], boxes[b][2][d]
        mod(Int((lo + (hi - lo) * (i[d] - 1) // forest.N) * unit), forest.roots[d] * unit)
    end
    held = Dict{NTuple{D,Int},Vector{Int}}()
    for b in 1:nblocks(fs), I in CartesianIndices(ntuple(_ -> forest.N + 1, D))
        push!(get!(held, place(b, Tuple(I)), Int[]), b)
    end
    # The blocks in the 2^D directions from a point, and whether `one` of
    # them form a half space: they do where the surface is flat.
    function corner(q, one)
        inside = Set{NTuple{D,Int}}()
        for s in Iterators.product(ntuple(_ -> (-1, 1), D)...)
            x = ntuple(d -> mod(2q[d] + s[d], 2forest.roots[d] * unit) // (2unit), D)
            b = findfirst(box -> all(d -> box[1][d] < x[d] < box[2][d], 1:D), boxes)
            one(b) && push!(inside, s)
        end
        isempty(inside) || length(inside) == 2^D && return false
        return !any(d -> length(inside) == 2^(D - 1) && allequal(s[d] for s in inside), 1:D)
    end
    change = [q for (q, bs) in held if !allequal(fast[b] for b in bs)]
    levels = [q for (q, bs) in held if !allequal(level(forest.leaves[b]) for b in bs)]
    isfine(q) = (m = maximum(level(forest.leaves[b]) for b in held[q]);
                 b -> level(forest.leaves[b]) == m)
    corners = [q for q in levels if corner(q, isfine(q))]
    h = 1 << maxlevel(forest)
    apart(p, q) = maximum(d -> (x = abs(p[d] - q[d]); min(x, forest.roots[d] * unit - x)),
                          1:D) / h
    nearest(p, qs) = isempty(qs) ? Inf : minimum(q -> apart(p, q), qs)
    ps = [place(I[D + 2], Tuple(I)) for I in CartesianIndices(size_)[points[1:n]]]
    return ps, [nearest(p, change) for p in ps], [nearest(p, corners) for p in ps]
end

# A mode in one line: the fractions of it within two coarse spacings of the
# change of clock and of the corners, and where its largest value is, in roots.
function describe(x, fs, fast)
    ps, dclock, dcorner = distances(fs, fast)
    n = length(ps)
    density = sum(abs2, reshape(x, n, :); dims=2)[:]           # `u` alone, or both
    total = sum(density)
    i = argmax(density)
    unit = fs.forest.N << maxlevel(fs.forest)
    return (; clock=sum(density[dclock .<= 2]) / total,
            corner=sum(density[dcorner .<= 2]) / total,
            peak=round.(ps[i] ./ unit; digits=3))
end

# --- the studies ------------------------------------------------------------------------

const FRACTIONS = list(Float64, setting("STEPS",
                                        "0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,1,1.05"))

configurations(Ds, cases, Ns) =
    [(D, name, N, order, ε) for D in Ds for name in cases for N in Ns for order in ORDERS
     for ε in EPSILONS if N >= 2 * (order ÷ 2 + (ε > 0))]

# The spacing that limits `H`: the finest slow block's, or twice the finest
# fast one's where two levels share the fast clock.
function limiting_spacing(forest, fast)
    h = minimum_spacing(BlockClocks(forest; fast=fast))
    return min(h.slow, 2 * h.fast)
end

function spectra()
    Ds = list(Int, setting("D", "2"))
    cases = list(Symbol, setting("CASES", "box,ell,root,stripe,gap,checker,levels,top," *
                                          "apart,uniform,one,even"))
    Ns = list(Int, setting("N", "6"))
    println("# spectra: rho-1 of the step, |G^n| in the energy norm for n = 2^8 and 2^12, ",
            "and the largest over n = 2^k")
    println("# D\tcase\tN\torder\teps\tunknowns\tH/Hlim\tH/h\tsub\tglobal\tsub256\tglob256\t",
            "sub4096\tglob4096\tsubmax\tglobmax\tcheck")
    for (D, name, N, order, ε) in share(configurations(Ds, cases, Ns))
        forest, fast = range_case(Val(D), name; N=N, roots=ROOTS)
        p = semidiscrete(forest, fast; order=order, ε=ε)
        h, limit = limiting_spacing(forest, fast), uniform_limit(D; order=order, ε=ε)
        # Without the drift, which the projection leaves as two zeros.
        λ = sort(eigvals(in_energy(p, p.A)); by=abs)[3:end]
        for x in FRACTIONS
            H = x * limit * h
            (sub,), glob = step_matrices(p, H)
            check = check_step(p, sub, H)
            Gs, Gg = in_energy(p, sub), in_energy(p, glob)
            ρg = maximum(z -> abs(1 + z * (1 + z / 2 * (1 + z / 3 * (1 + z / 4))))^2, λ .* (H / 2))
            values = eigvals(Gs)
            μ = values[argmax(abs.(values))]
            ρs = abs(μ)
            ns, ng = product_norms(Gs, 12), product_norms(Gg, 12)
            @printf("S\t%d\t%s\t%d\t%d\t%g\t%d\t%.2f\t%.3f\t%.2e\t%.2e\t%.3g\t%.3g\t%.3g\t%.3g\t%.3g\t%.3g\t%.0e",
                    D, name, N, order, ε, length(p.points), x, x * limit, ρs - 1, ρg - 1,
                    ns[9], ng[9], ns[13], ng[13], maximum(ns), maximum(ng), check)
            if ρs - 1 > 1.01 * max(0, ρg - 1) + 1e-9
                m = describe(eigenmode(Gs, μ), p.clocks.p.fs, fast.(forest.leaves))
                @printf("\tGROWS angle=%.2f clock=%.2f corner=%.2f peak=%s", abs(angle(μ)),
                        m.clock, m.corner, m.peak)
            end
            println()
            flush(stdout)
        end
    end
end

# The growth rate of the semidiscrete equations, per unit time of the unit
# box (light crosses it in 1), by the dense matrix up to 4000 unknowns and
# otherwise by the modes near points of the imaginary axis, between the
# fractions `TREEAMR_RANGE_BAND` of the largest frequency, which finds not
# all: the last two columns say how many.
function semi()
    Ds = list(Int, setting("D", "2"))
    cases = list(Symbol, setting("CASES", "box"))
    Ns = list(Int, setting("N", "4,6,8"))
    dense = parse(Int, setting("DENSE", "4000"))
    windows = parse(Int, setting("WINDOWS", "80"))
    band = Tuple(list(Float64, setting("BAND", "0,1")))
    println("# semi: the largest real part of the semidiscrete equations' eigenvalues, ",
            "its imaginary part in units of 1/h, the pairs with a real part above 1e-6, ",
            "and how many of all pairs were found")
    println("# D\tcase\tN\torder\teps\tunknowns\tgrowth\tomega*h\tcount\tfound\tof")
    for (D, name, N, order, ε) in share(configurations(Ds, cases, Ns))
        forest, fast = range_case(Val(D), name; N=N, roots=ROOTS)
        A, fs, points, scales = semidiscrete_matrix(forest, fast; order=order, ε=ε)
        A = Diagonal(1 ./ scales) * A * Diagonal(scales)
        h = 1 / (ROOTS * N)
        n = size(A, 1) ÷ 2
        small = (iszero(ε) ? n : 2n) <= dense
        modes = if small && iszero(ε)
            # `∂ₜ²u = L u`: half the matrix, and both roots of its eigenvalues.
            E = eigen(Matrix(A[(n + 1):end, 1:n]) ./ scales[1])
            [(sqrt(complex(μ)), view(E.vectors, :, i)) for (i, μ) in enumerate(E.values)]
        elseif small
            E = eigen(Matrix(A))
            [(E.values[i], view(E.vectors, :, i)) for i in eachindex(E.values)
             if imag(E.values[i]) >= 0]
        else
            top = sqrt(D * (order == 2 ? 4 : 16 / 3)) / minimum_spacing(forest)
            ωs = [top * (band[1] + (w - 0.5) / windows * (band[2] - band[1])) for w in 1:windows]
            L = A[(n + 1):end, 1:n] ./ scales[1]
            reduce(vcat, [iszero(ε) ? [(sqrt(complex(μ)), x) for (μ, x) in nearest_modes(L, -ω^2)] :
                          nearest_modes(A, im * ω) for ω in ωs])
        end
        filter!(m -> abs(m[1]) > 1e-3, modes)                # the drift
        small || unique!(m -> round(m[1]; digits=7), modes)  # found in two windows
        i = argmax(real(m[1]) for m in modes)
        λ, x = modes[i]
        m = describe(x, fs, fast.(forest.leaves))
        @printf("A\t%d\t%s\t%d\t%d\t%g\t%d\t%.3e\t%.3f\t%d\t%d\t%d\tclock=%.2f corner=%.2f peak=%s\n",
                D, name, N, order, ε, size(A, 1), real(λ), abs(imag(λ)) * h,
                count(m -> real(m[1]) > 1e-6, modes), length(modes), n - 1, m.clock,
                m.corner, m.peak)
        flush(stdout)
    end
end

# A difficult mesh drawn at random: roots refined with probability 0.4, a
# quarter of the refined blocks again, `balance!`. The blocks at level `l` and
# finer are fast, and every second one of the level below as well, which is
# as free as the clocks' rule allows clocks above a level to be.
function random_case(::Val{D}, rng; N, roots=ROOTS) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    deep = rand(rng) < 0.3
    refine!(forest, [k for k in forest.leaves if rand(rng) < 0.4])
    if deep && any(k -> level(k) == 1, forest.leaves)
        again = [k for k in forest.leaves if level(k) == 1 && rand(rng) < 0.25]
        refine!(forest, again)
        balance!(forest)
    end
    l = rand(rng, 1:max(1, maxlevel(forest)))
    fast = random_clocks(forest, rng, l)
    return forest, fast, l
end

# The clocks of level `l` and finer, and some of the level below.
function random_clocks(forest, rng, l)
    some = Set(k for k in forest.leaves if level(k) >= l || level(k) == l - 1 && rand(rng, Bool))
    return in(some)
end

two_clocks(forest, fast) = !allequal(fast.(forest.leaves))

# A step's or product's spectral radius and largest norm of a power of two.
measures(G, doublings=12) = (radius(G), maximum(product_norms(G, doublings)))

# One of the random meshes: its order and dissipation, `H`, the mesh, the clocks.
function random_sample(sample; D, N)
    rng = MersenneTwister(1000 + sample)
    order = rand(rng, ORDERS)
    ε = rand(rng, filter(e -> N >= 2 * (order ÷ 2 + (e > 0)), EPSILONS))
    x = rand(rng, filter(<(1), FRACTIONS))
    forest, fast, _ = random_case(Val(D), rng; N=N)
    return (; order, ε, x, forest, fast)
end

function random()
    D = parse(Int, setting("D", "2"))
    N = parse(Int, setting("N", "4"))
    println("# random: one step on a random mesh with random clocks")
    println("# sample\tN\torder\teps\tblocks\tfast\tlevels\tH/Hlim\tsub\tglobal\tsubmax\tglobmax")
    for sample in share(1:SAMPLES)
        (; order, ε, x, forest, fast) = random_sample(sample; D=D, N=N)
        two_clocks(forest, fast) || continue
        p = semidiscrete(forest, fast; order=order, ε=ε)
        H = x * uniform_limit(D; order=order, ε=ε) * limiting_spacing(forest, fast)
        (sub,), glob = step_matrices(p, H)
        check_step(p, sub, H)
        report_pair(p, "R\t$sample\t$N\t$order\t$ε\t$(nleaves(forest))\t" *
                       "$(count(fast, forest.leaves))\t$(maxlevel(forest))\t$x", sub, glob, 1)
    end
end

# Single samples of `random` by number (`TREEAMR_RANGE_CASES`), at every `H` and
# every dissipation given: growth rates per unit time of the subcycled step, of
# global stepping and of the semidiscrete equations, and where the mode is.
function inspect()
    D, N = parse(Int, setting("D", "2")), parse(Int, setting("N", "4"))
    println("# inspect: growth per unit time, drift left out")
    println("# sample\tN\tblocks\torder\teps\tH/Hlim\tsub\tglobal\tsemidiscrete\tomega*h")
    for sample in list(Int, setting("CASES", "1")), ε in EPSILONS
        (; order, forest, fast) = random_sample(sample; D=D, N=N)
        N >= 2 * (order ÷ 2 + (ε > 0)) || continue
        p = semidiscrete(forest, fast; order=order, ε=ε)
        λ = sort(eigvals(in_energy(p, p.A)); by=abs)[3:end]
        for x in FRACTIONS
            H = x * uniform_limit(D; order=order, ε=ε) * limiting_spacing(forest, fast)
            (sub,), glob = step_matrices(p, H)
            Gs = in_energy(p, sub)
            values = eigvals(Gs)
            μ = values[argmax(abs.(values))]
            m = describe(eigenmode(Gs, μ), p.clocks.p.fs, fast.(forest.leaves))
            @printf("I\t%d\t%d\t%d\t%d\t%g\t%g\t%.2e\t%.2e\t%.2e\t%.2f\tclock=%.2f corner=%.2f peak=%s\n",
                    sample, N, nleaves(forest), order, ε, x, log(abs(μ)) / H, log(radius(in_energy(p, glob))) / H,
                    maximum(real, λ), abs(angle(μ)) / H / (ROOTS * N), m.clock, m.corner, m.peak)
            flush(stdout)
        end
    end
end

# A line with the spectral radii of a product of `m` steps, per step, and the
# largest norms of its powers, subcycled and global.
function report_pair(p, label, sub, glob, m)
    Gs, Gg = in_energy(p, sub), in_energy(p, glob)
    (ρs, ms), (ρg, mg) = measures(Gs), measures(Gg)
    rs, rg = ρs^(1 / m) - 1, ρg^(1 / m) - 1
    @printf("%s\t%.2e\t%.2e\t%.3g\t%.3g", label, rs, rg, ms, mg)
    rs > 1.01 * max(0, rg) + 1e-9 && print("\tGROWS")
    println()
    flush(stdout)
end

# Clocks that change between steps, on one mesh: products over a period of
# `m` random clocks, and the energy norm gained in 4096 steps by the choice at
# every step of the clocks that make it largest, which no regridding would do,
# beside global stepping's from the same noise.
function switching()
    D = parse(Int, setting("D", "2"))
    N = parse(Int, setting("N", "4"))
    cases = list(Symbol, setting("CASES", "box,root,uniform"))
    nsteps = 4096
    println("# switching: the product of a period of m steps with different clocks")
    println("# sample\tcase\tN\torder\teps\tm\tH/Hlim\tgreedy\tglobgreedy\tsub\tglobal\tsubmax\tglobmax")
    for sample in share(1:SAMPLES)
        rng = MersenneTwister(2000 + sample)
        name, order, x = rand(rng, cases), rand(rng, ORDERS), rand(rng, filter(<(1), FRACTIONS))
        ε = rand(rng, filter(e -> N >= 2 * (order ÷ 2 + (e > 0)), EPSILONS))
        m = rand(rng, (2, 3, 4, 8, 16))
        forest, first_ = range_case(Val(D), name; N=N, roots=ROOTS)
        p = semidiscrete(forest, first_; order=order, ε=ε)
        H = x * uniform_limit(D; order=order, ε=ε) / (ROOTS * N)
        clocks = [random_clocks(forest, rng, 1) for _ in 1:m]
        Gs, glob = step_matrices(p, H, [fast_points(p, f.(forest.leaves)) for f in clocks])
        check_step(p, Gs[1], H; fast=clocks[1])
        sub, whole = Gs[1], glob
        for G in Gs[2:end]
            sub, whole = G * sub, glob * whole
        end
        # The greedy choice, in the energy norm, over `nsteps` steps, and global
        # stepping from the same state.
        function gain(Ĝs)
            y, logs = normalize(randn(MersenneTwister(7), size(sub, 1))), 0.0
            for _ in 1:nsteps
                z = argmax(norm, (Ĝ * y for Ĝ in Ĝs))
                logs += log(norm(z))
                y = z ./ norm(z)
            end
            return exp(logs)
        end
        greedy, same = gain(in_energy.(Ref(p), Gs)), gain([in_energy(p, glob)])
        report_pair(p, @sprintf("C\t%d\t%s\t%d\t%d\t%g\t%d\t%g\t%.3g\t%.3g", sample, name,
                                N, order, ε, m, x, greedy, same),
                    sub, whole, m)
    end
end

# The partial step itself, where its matrix is too large: 3D, and large `N`.
# `growth` of the subcycled step and of global stepping, which is the same
# code with every block fast, from the same noise over the same time.
function runs()
    Ds = list(Int, setting("D", "3"))
    cases = list(Symbol, setting("CASES", "box"))
    Ns = list(Int, setting("N", "6"))
    time_ = parse(Float64, setting("TIME", "20"))
    dim = parse(Int, setting("DIM", "40"))
    println("# runs: growth per unit time of the fastest-growing mode, log(rho)/H, after t = ",
            time_, " and by Arnoldi's iteration, and the energy norm's over the run")
    println("# D\tcase\tN\torder\teps\tunknowns\tH/Hlim\tH/h\tstepping\trate\tresidual\t",
            "norm\tseconds")
    work = [(c..., x) for c in configurations(Ds, cases, Ns) for x in FRACTIONS]
    for (D, name, N, order, ε, x) in share(work)
        forest, fast = range_case(Val(D), name; N=N, roots=ROOTS)
        c, reach = damped_clocks(forest, fast.(forest.leaves); order=order, ε=ε)
        fs, schedule = c.p.fs, c.p.schedule
        limit = uniform_limit(D; order=order, ε=ε)
        H = x * limit * limiting_spacing(forest, fast)
        points, scales = primary_points(fs)
        w = statevector(fs)
        w[points] .= randn(MersenneTwister(6), length(points)) .* scales
        unify!(w, fs, schedule)
        for (stepping, f) in (("sub", fast), ("global", _ -> true))
            clocks = PartialClocks(TwoClocks(c.f!, c.p, f.(forest.leaves), c.tab), f; reach=reach)
            step!(w) = partial_step!(w, clocks, 0.0, H)
            filter, power = ceil(Int, time_ / H), max(1, ceil(Int, 0.02time_ / H))
            gain = Ref(1.0)
            s = @elapsed rate, residual, mode = growth(step!, w, fs, schedule; filter=filter,
                                                       power=power, dim=dim, gain=gain)
            m = describe(mode, fs, fast.(forest.leaves))
            @printf("L\t%d\t%s\t%d\t%d\t%g\t%d\t%.2f\t%.3f\t%s\t%.3e\t%.0e\t%.3g\t%.0f\tclock=%.2f corner=%.2f peak=%s\n",
                    D, name, N, order, ε, length(points), x, x * limit, stepping, log(rate) / H,
                    residual, gain[], s, m.clock, m.corner, m.peak)
            flush(stdout)
        end
    end
end

# --- packets ----------------------------------------------------------------------------

# A packet in a channel of `32 × 4` unit roots, periodic both ways, that
# travels along `x` through a region of fast roots and out again, from `x = 6`
# to 24: a Gaussian in `x` times one wave across the channel, so that the
# angle of incidence is exact. The exact solution is a sum over the
# channel's modes.
struct Packet
    k::Vector{Float64}                            # along x
    a::Vector{Float64}
    ky::Float64
    x0::Float64
end

# About ten points a wavelength on the coarse blocks, at `angle` degrees
# from the interface's normal as near as the channel's modes allow.
function packet(angle; N, length_x, length_y, points, width, x0)
    K = 2π * N / points
    ky = 2π / length_y * round(Int, K * sind(angle) * length_y / 2π)
    kx = iszero(ky) ? K : ky / tand(angle)
    ks = (2π / length_x) .* (-length_x * N ÷ 4):(2π / length_x):((2π / length_x) * (length_x * N ÷ 4))
    a = @. exp(-(ks - kx)^2 * width^2 / 2)
    return Packet(ks, a ./ sum(a), ky, x0), kx
end

# `u` or `v` along `x` at `y = 0`, complex: the channel's wave is a factor.
function along_x(p::Packet, xs, t, v)
    ω(k) = hypot(k, p.ky)
    return [sum((v == 1 ? 1 : -im * ω(k)) * a * cis(k * (x - p.x0) - ω(k) * t)
                for (k, a) in zip(p.k, p.a)) for x in xs]
end

function packet_state(p::Packet, fs, schedule, t)
    forest, w = fs.forest, statevector(fs)
    a = statearray(w, fs)
    finest = minimum_spacing(forest)
    xs = 0:finest:forest.extents[1][2]
    for v in 1:2
        line = along_x(p, xs, t, v)
        for b in 1:nblocks(fs)
            (x, _), (y, _) = block_extent(forest, blockkey(fs, b))
            h = spacing(forest, level(blockkey(fs, b)))
            for j in axes(a, 2), i in axes(a, 1)
                n = round(Int, (x + (i - 1) * h) / finest) + 1
                a[i, j, v, b] = real(line[n] * cis(p.ky * (y + (j - 1) * h)))
            end
        end
    end
    return unify!(w, fs, schedule)
end

# The amplitudes of the modes `e^{i(k x + ky y - ω t)}` in a state, from its
# values on the coarse lattice, which every block holds: by `k`, for the
# packet's own modes and their mirror images, the reflected ones. A mode's `v`
# is `-iω u` with the frequency the scheme gives it, not the exact one, or a
# wave's dispersion error would pass for a reflection at normal incidence.
function mode_amplitudes(w, p::Packet, fs, order)
    forest, N = fs.forest, fs.forest.N
    a = statearray(w, fs)
    lengths = [e[2] for e in forest.extents]
    sums = zeros(ComplexF64, round(Int, lengths[1]) * N, 2)      # along y
    for b in 1:nblocks(fs)
        k = blockkey(fs, b)
        step = 1 << level(k)
        (x, _), (y, _) = block_extent(forest, k)
        h = spacing(forest, level(k))
        for j in 1:step:N, i in 1:step:N                      # low planes alone
            row = round(Int, (x + (i - 1) * h) * N) + 1
            for v in 1:2
                sums[row, v] += a[i, j, v, b] * cis(-p.ky * (y + (j - 1) * h))
            end
        end
    end
    sums .*= (iszero(p.ky) ? 1 : 2) / (lengths[2] * N)
    return map(p.k) do k
        ω = N * sqrt(max(0.0, -laplace_symbol(k / N, order) - laplace_symbol(p.ky / N, order)))
        û, v̂ = (sum(sums[n, v] * cis(-k * ((n - 1) / N - p.x0)) for n in axes(sums, 1)) /
                size(sums, 1) for v in 1:2)
        iszero(ω) ? zero(û) : iszero(p.ky) ? û + im * v̂ / ω : (û + im * v̂ / ω) / 2
    end
end

# Largest errors in `u`, in `v / ω` and in the gradient of `u` over the wave
# number, over the primaries where `mask`, and the energy norm's.
function packet_error(w, exact, fs, K, near)
    a = statearray(w .- exact, fs)
    gradient = 0.0
    hs, m = block_spacings(fs.forest), fs.forest.N + 1
    for b in 1:nblocks(fs), d in 1:2
        ahead = d == 1 ? (2:m, 1:m) : (1:m, 2:m)
        behind = d == 1 ? (1:(m - 1), 1:m) : (1:m, 1:(m - 1))
        δ = abs.(a[ahead..., 1, b] .- a[behind..., 1, b]) ./ hs[b] .* near[behind..., 1, b]
        gradient = max(gradient, maximum(δ) / K)
    end
    u, v = variable_maxima(vec(a), fs, near)
    return [u, v / K, gradient, sqrt(sum(wave_energy(vec(a), fs)) / sum(wave_energy(exact, fs)))]
end

function packets()
    angles = list(Float64, setting("ANGLES", "0,45,75"))
    points = parse(Float64, setting("POINTS", "10"))
    coarse = parse(Int, setting("N", "16"))
    length_x, length_y = 32, 4
    meshes = list(Symbol, setting("CASES", "stripe,box,uniform"))
    println("# packets: a packet through fast blocks, a refined stripe across the channel, a ",
            "refined box in it, or a stripe that is not refined, and out again: ",
            "the reflected amplitude, the transmitted one's error and phase (radians), and ",
            "the largest error within four coarse spacings of the change of clock, at any ",
            "time, in u, v/w, grad u/k, and the energy norm's at the end, over the packet's")
    println("# mesh\torder\teps\tangle\tH/Hlim\tstepping\treflected\tamplitude\tphase\tu\t",
            "v\tgrad\tenergy")
    work = [(mesh, order, ε, angle, x) for mesh in meshes for order in ORDERS
            for ε in EPSILONS for angle in angles for x in FRACTIONS]
    for (mesh, order, ε, angle, x) in share(work)
        refined = mesh !== :uniform
        # The second-order Laplacian gets twice the points for the same packet.
        scale = order == 2 ? 2 : 1
        N = scale * coarse
        forest = Forest((length_x, length_y); N=N, periodic=(true, true),
                        extents=((0.0, Float64(length_x)), (0.0, Float64(length_y))))
        function stripe(k)
            along, across = sum.(block_extent(forest, k)) ./ 2
            return 12 < along < 18 && (mesh !== :box || 1 < across < 3)
        end
        refined && refine!(forest, filter(stripe, forest.leaves))
        c, reach = damped_clocks(forest, stripe.(forest.leaves); order=order, ε=ε)
        fs, schedule = c.p.fs, c.p.schedule
        q, kx = packet(angle; N=N, length_x=length_x, length_y=length_y,
                       points=scale * points, width=1.5, x0=6.0)
        K = hypot(kx, q.ky)
        t_end = 18 / (kx / K)                          # from x = 6 to 24
        H = x * uniform_limit(2; order=order, ε=ε) / N
        nsteps = ceil(Int, t_end / H)
        H = t_end / nsteps
        # Four coarse spacings either side of the change of clock.
        near = falses(N + 1, N + 1, 1, nblocks(fs))
        for b in 1:nblocks(fs), j in 1:(N + 1), i in 1:(N + 1)
            key = blockkey(fs, b)
            px, py = first.(block_extent(forest, key)) .+
                     (i - 1, j - 1) .* (1 / (N << level(key)))
            outside = max(12 - px, px - 18, (mesh === :box ? (1 - py, py - 3) : ())...)
            near[i, j, 1, b] = abs(outside) <= 4.001 / N
        end
        before = mode_amplitudes(packet_state(q, fs, schedule, 0.0), q, fs, order)
        steppings = (("sub", stripe, H), ("global", _ -> true, H),
                     ("slow", _ -> false, H))[1:(refined ? 2 : 3)]
        for (name, f, dt) in steppings
            clocks = PartialClocks(TwoClocks(c.f!, c.p, f.(forest.leaves), c.tab), f; reach=reach)
            w = packet_state(q, fs, schedule, 0.0)
            worst = zeros(3)
            for n in 1:nsteps
                partial_step!(w, clocks, 0.0, dt)
                n % max(1, nsteps ÷ 24) == 0 || continue
                worst = max.(worst, packet_error(w, packet_state(q, fs, schedule, n * dt), fs, K, near)[1:3])
            end
            exact = packet_state(q, fs, schedule, t_end)
            e = packet_error(w, exact, fs, K, near)
            # The mode sum carries the phase `e^{-iωt}`; the reflected modes have `k < 0`.
            a = mode_amplitudes(w, q, fs, order)
            ae = [b * cis(-hypot(k, q.ky) * t_end) for (k, b) in zip(q.k, before)]
            R = norm((a .- ae)[q.k .* sign(kx) .< 0]) / norm(ae)
            T = dot(ae[q.k .> 0], a[q.k .> 0]) / sum(abs2, ae[q.k .> 0])
            @printf("P\t%s\t%d\t%g\t%.0f\t%g\t%s\t%.2e\t%.2e\t%.2e\t%.2e\t%.2e\t%.2e\t%.2e\n",
                    mesh, order, ε, atand(q.ky, kx), x, name, R,
                    abs(T) - 1, angle_of(T), worst..., e[4])
            flush(stdout)
        end
    end
end
angle_of(z) = atan(imag(z), real(z))

# One process for each of `SHARDS` shares of the work, `PROCESSES` at a time,
# the output in the order of the shares.
function launch(processes)
    shards = parse(Int, setting("SHARDS", string(4processes)))
    script = `$(Base.julia_cmd()) --threads=1 --project=$(Base.active_project()) $(@__FILE__) $ARGS`
    outputs = [Channel{String}(1) for _ in 1:shards]
    workers = Threads.@spawn asyncmap(1:shards; ntasks=processes) do k
        child = addenv(script, "TREEAMR_RANGE_PROCESSES" => "0",
                       "TREEAMR_RANGE_SHARD" => "$k/$shards")
        put!(outputs[k], read(ignorestatus(pipeline(child; stderr=stdout)), String))
    end
    for output in outputs
        print(take!(output))
        flush(stdout)
    end
    wait(workers)
end

function main()
    processes = parse(Int, setting("PROCESSES", "0"))
    processes > 0 && return launch(processes)
    BLAS.set_num_threads(parse(Int, setting("BLAS", "1")))
    studies = (; spectra, semi, random, inspect, switching, runs, packets)
    for s in ARGS
        t = @elapsed studies[Symbol(s)]()
        @printf("# %s took %.0f s\n", s, t)
    end
end
main()
