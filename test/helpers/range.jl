# The stability of a slow step on two clocks: the wave equation with
# Kreiss–Oliger dissipation, meshes chosen to be difficult, and the step
# as a linear map on the primaries, measured in the wave's energy. Shared
# by `subcycle_tests.jl`, which asserts a few small cases, and the study
# behind "The tested range" in CODE.md, `bench/subcycle_range.jl`.

using LinearAlgebra: BLAS, eigen, eigvals, norm, dot, opnorm

# --- the wave equation with dissipation ---------------------------------------

# Kreiss and Oliger's operator for a scheme of order `q`, along each
# dimension and in both variables: `-ε (-1)^r (δ²)^r / (2^{2r} h)`, `r = q/2
# + 1`, which reads one point further than the Laplacian and damps the
# shortest wave at the rate `ε/h` for each dimension it alternates in. The
# operator and its scaling are TreeGeneralizedHarmonic's.
@inline dissipation_sum(work, c, v, d, b, ::Val{2}) =
    @inbounds (-6 * work[c..., v, b] +
               4 * (work[Base.setindex(c, c[d] + 1, d)..., v, b] +
                    work[Base.setindex(c, c[d] - 1, d)..., v, b]) -
               (work[Base.setindex(c, c[d] + 2, d)..., v, b] +
                work[Base.setindex(c, c[d] - 2, d)..., v, b])) / 16
@inline dissipation_sum(work, c, v, d, b, ::Val{4}) =
    @inbounds (-20 * work[c..., v, b] +
               15 * (work[Base.setindex(c, c[d] + 1, d)..., v, b] +
                     work[Base.setindex(c, c[d] - 1, d)..., v, b]) -
               6 * (work[Base.setindex(c, c[d] + 2, d)..., v, b] +
                    work[Base.setindex(c, c[d] - 2, d)..., v, b]) +
               (work[Base.setindex(c, c[d] + 3, d)..., v, b] +
                work[Base.setindex(c, c[d] - 3, d)..., v, b])) / 64

@kernel function damped_wave_kernel!(at, du, @Const(work), @Const(spacings), ε, ::Val{D},
                                     ::Val{G}, order) where {D,G}
    I = own_index(at, @index(Global, NTuple))
    b = I[D + 1]
    inner = ntuple(d -> I[d], Val(D))
    c = ntuple(d -> I[d] + G[d], Val(D))
    @inbounds u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    Qu = zero(eltype(du))
    Qv = zero(eltype(du))
    for d in 1:D
        laplacian += second_sum(work, u0, c, d, b, order)
        Qu += dissipation_sum(work, c, 1, d, b, order)
        Qv += dissipation_sum(work, c, 2, d, b, order)
    end
    @inbounds h = spacings[b]
    @inbounds du[inner..., 1, b] = work[c..., 2, b] + ε * Qu / h
    @inbounds du[inner..., 2, b] = laplacian / (sum_scale(order) * h * h) + ε * Qv / h
end

"""A wave problem with Kreiss–Oliger dissipation of strength `ε`."""
struct DampedWave{P,F,S,T,O}
    wave::P
    fs::F
    schedule::S
    ε::T
    order::O
end

function damped_wave!(du, u, p, t, on=nothing)
    (; fs, schedule, wave) = p
    scatter!(fs, u, on)
    fill_ghosts!(fs, schedule, on)
    map_points!(damped_wave_kernel!, fs, on, statearray(du, fs), fs.work, wave.spacings,
                p.ε, wave.valD, wave.valG, p.order)
    unify!(du, fs, schedule, on)
    return nothing
end

"""
    damped_clocks(forest, fast; order, ε, tab) -> (clocks, reach)

The [`TwoClocks`](@ref) of the wave equation of spatial order `order` with
dissipation of strength `ε`, on the blocks' clocks `fast`, and the reach of
its stencils. Without dissipation the problem is `wave_clocks`'s; with it
the stencil and the ghosts are one point wider.
"""
function damped_clocks(forest, fast; order, ε=0.0, tab=RK4_TABLEAU)
    iszero(ε) && return wave_clocks(forest, fast; order=order, tab=tab), order ÷ 2
    D = length(forest.roots)
    reach, p = order ÷ 2 + 1, WAVE_ORDERS[order].p
    fs = FieldSet{Float64}(forest, 2; G=reach, centering=vertexcentered(D))
    wave = WaveProblem(fs, GhostSchedule(fs, Operators(prolongation=p, restriction=p)))
    return TwoClocks(damped_wave!, DampedWave(wave, fs, wave.schedule, ε, Val(order)),
                     fast, tab), reach
end

# The Laplacian's eigenvalue along one dimension, times `h²`, for the wave
# whose phase turns by `θ` a spacing.
laplace_symbol(θ, order) = order == 2 ? 2cos(θ) - 2 : (-2cos(2θ) + 32cos(θ) - 30) / 12

"""
    uniform_limit(D; order, ε=0) -> H/h

The largest step of classical RK4 that is stable on a uniform periodic mesh
of spacing `h`, from the symbol of the scheme: the limit of the slow blocks.
"""
function uniform_limit(D; order, ε=0.0)
    θs = range(0, π; length=D == 1 ? 129 : 33)
    damping(θ) = -ε * sin(θ / 2)^(order + 2)
    λs = unique(vec([complex(sum(damping, θ), sqrt(max(0.0, -sum(t -> laplace_symbol(t, order), θ))))
                     for θ in Iterators.product(ntuple(_ -> θs, D)...)]))
    amplification(z) = abs(1 + z * (1 + z / 2 * (1 + z / 3 * (1 + z / 4))))
    stable(x) = all(λ -> amplification(x * λ) <= 1 + 1e-12, λs)
    x = 0.0
    while stable(x + 1e-3)
        x += 1e-3
    end
    return x
end

# --- meshes ---------------------------------------------------------------------

"""
    range_case(Val(D), name; N, roots=4) -> (forest, fast)

A periodic unit box of `roots` roots a side with the refined region and the
clocks of `name`, and which keys are fast. Roots are numbered from zero;
the region's own are chosen along every dimension alike unless said.

- `:box`: the two central roots a side refined and fast, corners and all;
- `:ell`: that without its high corner root, so that it has a corner inward;
- `:root`: a single root refined, the thinnest region a tree can refine;
- `:stripe`: one root wide along `x`, across the whole box otherwise;
- `:gap`: two such regions with a single slow root between them (`:gaps` as
  stripes), and the wrap's between them on the other side;
- `:checker`: every other root, so that fast regions and slow ones one root
  wide meet at corners alone;
- `:levels`: refined twice, both levels fast; `:top` the finest alone;
- `:apart`: a single root refined and the roots around it fast as well, so
  that the clock changes a block away from the spacing; `:far` two blocks
  away, with at least six roots a side;
- `:uniform`: no refinement, the two central roots fast; `:one` a single
  one; `:even` every other one.
"""
function range_case(::Val{D}, name::Symbol; N, roots=4) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    # The root a key lies in.
    rootof(k) = ntuple(D) do d
        lo, hi = block_extent(forest, k)[d]
        clamp(floor(Int, (lo + hi) / 2 * roots), 0, roots - 1)
    end
    m = roots ÷ 2
    central(r) = all(i -> m - 1 <= i <= m, r)
    region = name in (:box, :uniform, :levels, :top) ? central :
             name === :ell ? (r -> central(r) && !all(==(m), r)) :
             name in (:root, :one, :apart, :far) ? (r -> all(==(1), r)) :
             name === :stripe ? (r -> r[1] == 1) :
             name === :gap ? (r -> r[1] in (1, 3) && all(==(1), Base.tail(r))) :
             name === :gaps ? (r -> r[1] in (1, 3)) :
             name in (:checker, :even) ? (r -> iseven(sum(r))) :
             throw(ArgumentError("no mesh is called $name"))
    uniform = name in (:uniform, :one, :even)
    uniform || refine!(forest, filter(k -> region(rootof(k)), forest.leaves))
    if name in (:levels, :top)
        # The blocks of level 1 about the centre, so that a ring of them stays.
        refine!(forest, filter(forest.leaves) do k
                    level(k) == 1 && all(e -> abs(sum(e) / 2 - 0.5) < 1 / 2roots,
                                         block_extent(forest, k))
                end)
        balance!(forest)
    end
    near(r, n) = all(i -> min(mod(i - 1, roots), mod(1 - i, roots)) <= n, r)
    fast(k) = name === :top ? level(k) > 1 :
              name === :apart ? near(rootof(k), 1) : name === :far ? near(rootof(k), 2) :
              uniform ? region(rootof(k)) : level(k) > 0
    return forest, fast
end

# --- the step as a linear map ------------------------------------------------------

"""
The wave's energy `∫ v² + |∇u|²` of a unified state, by the trapezoidal
rule on the points of every block and the differences between neighbors,
which are all inside the closed blocks: a quadratic form that vanishes for
constant `u` and `v = 0` only. As the pair `(∫ v², ∫ |∇u|²)`.
"""
function wave_energy(w, fs::FieldSet{T,D}) where {T,D}
    a, n = statearray(w, fs), fs.forest.N + 1
    hs = block_spacings(fs.forest, T)
    weight(i) = i == 1 || i == n ? T(1 // 2) : one(T)
    kinetic, potential = zero(T), zero(T)
    for b in 1:nblocks(fs), I in CartesianIndices(ntuple(_ -> n, D))
        h = hs[b]
        kinetic += h^D * prod(weight, Tuple(I)) * a[I, 2, b]^2
        for d in 1:D
            I[d] < n || continue
            J = CartesianIndex(Base.setindex(Tuple(I), I[d] + 1, d))
            across = prod(weight, Base.setindex(Tuple(I), 2, d))
            potential += h^(D - 2) * across * (a[J, 1, b] - a[I, 1, b])^2
        end
    end
    return kinetic, potential
end

"""
Take constants out of a unified state, `v`'s mean in the energy's weights
and a value of `u`: a wave on a periodic box drifts, `u = a + b t`, which is
no growth of the scheme, and every step maps constants to constants.
"""
function remove_drift!(w, fs::FieldSet{T,D}) where {T,D}
    a, n = statearray(w, fs), fs.forest.N + 1
    hs = block_spacings(fs.forest, T)
    weight(i) = i == 1 || i == n ? T(1 // 2) : one(T)
    for v in 1:2
        sum_, volume = zero(T), zero(T)
        for b in 1:nblocks(fs), I in CartesianIndices(ntuple(_ -> n, D))
            q = hs[b]^D * prod(weight, Tuple(I))
            sum_ += q * a[I, v, b]
            volume += q
        end
        selectdim(a, D + 1, v) .-= sum_ / volume
    end
    return w
end

"""
    step_matrix(step, fs, schedule) -> Matrix

The matrix of the linear map `step(w)`, from unified state to unified
state, on the primaries' values, `u` in units of the finest spacing so that
both variables' columns are of one size. Column by column, by the step
itself.
"""
function step_matrix(step, fs, schedule)
    points, scales = primary_points(fs)
    G = zeros(length(points), length(points))
    w = statevector(fs)
    for j in eachindex(points)
        fill!(w, 0)
        w[points[j]] = scales[j]
        unify!(w, fs, schedule)
        G[:, j] .= view(step(w), points) ./ scales
    end
    return G
end

# The places of the primaries' values in a state vector, `u`'s and then
# `v`'s, and the unit each is measured in.
function primary_points(fs::FieldSet{T,D}) where {T,D}
    places = reshape(1:statelength(fs), size(statearray(statevector(fs), fs)))
    mask = dropdims(primaries(fs); dims=D + 1)
    points = reduce(vcat, [selectdim(places, D + 1, v)[mask] for v in 1:2])
    n = length(points) ÷ 2
    return points, [fill(minimum_spacing(fs.forest), n); ones(n)]
end

"""
    growth(step!, w, fs, schedule; filter, power, dim) -> (rate, residual, mode)

The largest factor by which the linear map `step!(w)` multiplies a mode of
a unified state, drift left out, without its matrix: `filter` steps from `w`, after
which the fastest-growing modes lead, then Arnoldi's iteration on `power`
steps at a time in a space of `dim` vectors. The residual is that of the
`power` steps' eigenvalue. `gain` is set to the factor by which the norm of
the scaled primaries grew over the filter's steps.
"""
function growth(step!, w, fs, schedule; filter, power, dim, gain=Ref(1.0))
    clean!(w) = (remove_drift!(w, fs); w)
    # In the scaled primaries, where the plain scalar product is near the energy's.
    points, scales = primary_points(fs)
    pack(w) = view(w, points) ./ scales
    unpack!(w, x) = (w .= 0; w[points] .= x .* scales; w)
    w = clean!(copy(w))
    gain[] = 1 / norm(pack(w))
    for n in 1:filter
        step!(w)
        n % 32 == 0 || n == filter || continue
        size_ = norm(pack(clean!(w)))
        gain[] *= size_
        w ./= size_
    end
    x = pack(clean!(w))
    V = [x ./ norm(x)]
    R = zeros(dim + 1, dim)
    for j in 1:dim
        unpack!(w, V[j])
        unify!(w, fs, schedule)
        for _ in 1:power
            step!(w)
        end
        y = pack(clean!(w))
        for _ in 1:2, i in 1:j                    # twice, for orthogonality
            r = dot(V[i], y)
            R[i, j] += r
            y .-= r .* V[i]
        end
        R[j + 1, j] = norm(y)
        push!(V, y ./ R[j + 1, j])
    end
    values, vectors = eigen(R[1:dim, 1:dim])
    i = argmax(abs.(values))
    mode = sum(vectors[j, i] .* V[j] for j in 1:dim)
    return abs(values[i])^(1 / power), abs(R[dim + 1, dim] * vectors[dim, i]), mode
end
