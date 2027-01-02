# Point interpolation.
#
# `interpolate` answers "what is the field here" for points the mesh did
# not choose, so every claim is stated against something the package did
# not compute: exact rational leaf boxes for the location, analytic
# polynomials and their derivatives for the values, exact rational
# Lagrange weights over the block's own stored array for the stencil, and
# brute-force enumeration for the excluded-region test.
#
# This file's definitions are in `helpers/interpolate.jl`.

using TreeAMR: query_stencil, stencil_hits, lagrange_weights, PointGeometry
using InteractiveUtils: code_llvm

@testset "locate_point finds the finest leaf holding the point: D=$D" for
        D in (1, 2, 3)
    # A wrong covering leaf is a wrong value everywhere downstream, and
    # the single search depends on the curve order putting an ancestor
    # just before its subtree. The oracle is the exact rational leaf box:
    # among the leaves whose closed box holds `x` (across a periodic wrap
    # too), one of the finest; and the one with lo ≤ x < hi, the upper
    # domain face going to the last leaf there, where that one is among
    # the finest (M22 step 10c: a point on a coarse-fine face is read from
    # the fine side, whichever side that is).
    rng = Xoshiro(20260925 + D)
    for trial in 1:8
        forest = random_forest(rng, Val(D); nsteps=12 * D, maxlvl=3)
        balance!(forest)
        roots = forest.roots
        function finest(x)
            # A periodic dimension's upper face *is* its lower face.
            x = ntuple(d -> forest.periodic[d] && x[d] == roots[d] ? 0.0 : x[d], D)
            holds(k) = (b = leafbox(forest, k);
                        all(d -> b[1][d] <= x[d] <= b[2][d] ||
                                 (forest.periodic[d] && x[d] == 0 && b[2][d] == roots[d]), 1:D))
            cands = findall(holds, forest.leaves)
            top = maximum(j -> level(forest.leaves[j]), cands)
            return filter(j -> level(forest.leaves[j]) == top, cands)
        end
        function oracle(x)
            x = ntuple(d -> forest.periodic[d] && x[d] == roots[d] ? 0.0 : x[d], D)
            hits = findall(forest.leaves) do k
                lo, hi = leafbox(forest, k)
                all(d -> lo[d] <= x[d] < hi[d] || (x[d] == roots[d] == hi[d]), 1:D)
            end
            return only(hits)
        end
        # Random points, and points on the lattice of the finest level,
        # which sit exactly on leaf faces and corners.
        L = maxlevel(forest)
        pts = [ntuple(d -> roots[d] * rand(rng), D) for _ in 1:40]
        append!(pts, [ntuple(d -> rand(rng, 0:(roots[d] << L)) / (1 << L), D)
                      for _ in 1:40])
        for x in pts
            j, f = locate_point(forest, x), finest(x)
            @test j in f
            oracle(x) in f && @test j == oracle(x)
        end
        # Outside a non-periodic dimension there is nothing; a periodic
        # one wraps.
        for d in 1:D
            x = ntuple(e -> e == d ? roots[d] + 0.25 : 0.5, D)
            if forest.periodic[d]
                w = ntuple(e -> e == d ? 0.25 : 0.5, D)
                @test locate_point(forest, x) == locate_point(forest, w)
                @test locate_point(forest, w) in finest(w)
            else
                @test locate_point(forest, x) === nothing
            end
        end
    end
    @test_throws "has 2 coordinates" locate_point(Forest((1, 1); N=4), (0.5,))
end

@tier_each (D == 3 || n > 4 ? :gate : :quick) @testset "Interpolation is exact on polynomials of degree n − 1: D=$D, n=$n, C=$C" for
        (D, ns, Cs) in ((1, 2:6, (cellcentered(1), vertexcentered(1))),
                        (2, 2:6, (cellcentered(2), vertexcentered(2), facecentered(2, 1))),
                        (3, (3, 4), (cellcentered(3), vertexcentered(3)))),
        n in ns, C in Cs
    # The claim that makes the interpolant usable at all: through a
    # three-level mesh, at nodes, on block faces, at the domain's corners,
    # every value, first and second derivative of a degree-(n−1) tensor
    # polynomial is reproduced to roundoff. It holds only if the stencil
    # is inside one block's stored array, the weights are right, and the
    # ghosts the stencil reads are the exchange's. A second derivative
    # divides the roundoff by h², hence its looser bound.
    f, _, dm = tensorpoly(D, n - 1)
    p = n + isodd(n)                         # point-value orders are even
    forest = interp_forest(D; N=D == 3 ? 6 : 8)
    fs = interp_fieldset(forest, f, C, p)
    xs = probe_points(Xoshiro(n + 10D), fs)
    derivs = (gradient_derivs(D)..., hessian_derivs(D, n)...)
    r = interpolate(fs, xs, Lagrange(n); derivs=derivs)
    @test size(r.values) == (2, length(derivs), length(xs))
    @test !any(r.excluded)
    worst = errors_by_order(r.values, xs, derivs, dm)
    showerrors() && @info "exactness" D n C worst = Tuple(worst)
    @test worst[1] < 1e-11 && worst[2] < 1e-11
    @test worst[3] < 1e-9
    @test split_matches(fs, xs, Lagrange(n); derivs=derivs)
end

@testset "A stencil shifts inward and stays exact where ghosts are narrow: C=$C" for
        C in (cellcentered(2), vertexcentered(2), facecentered(2, 2))
    # With `G = 0` (a flux) or `G` below `n/2`, the centered stencil would
    # leave the stored array; clamping moves it inward instead of
    # extrapolating or reading another block, and polynomials stay exact.
    f, _, dm = tensorpoly(2, 3)
    forest = interp_forest(2)
    derivs = (gradient_derivs(2)..., hessian_derivs(2)...)
    for G in (0, 1)
        fs = FieldSet(forest, 2; G=G, centering=C)
        # Every stored point from the polynomial itself: no exchange of
        # order 4 fits in ghosts this narrow, and the claim is about the
        # stencil, not about the exchange.
        for b in 1:nblocks(fs), v in 1:2, idx in CartesianIndices(size(fs.work)[1:2])
            fs.work[idx, v, b] = f(coordinates(fs, b, Tuple(idx)), v)
        end
        xs = probe_points(Xoshiro(7 + G), fs)
        r = interpolate(fs, xs, Lagrange(4); derivs=derivs)
        worst = errors_by_order(r.values, xs, derivs, dm)
        showerrors() && @info "shifted" C G worst = Tuple(worst)
        @test worst[1] < 1e-11
        @test worst[2] < 1e-10
        @test worst[3] < 1e-9
    end
end

@testset "Interpolation of order n is not exact at degree n, and converges at rate n" begin
    # The order claim must be sharp: exactness one degree higher would
    # mean the test above proves less than it says. The rates are the
    # numbers a caller chooses `n` by — `n` for the value, `n − 1` for a
    # first derivative (measured 2026-09-25, recorded in CODE.md), `n − 2`
    # for a pure second derivative and `n − 1` for a mixed one, whose
    # error is that of one first derivative in each of two dimensions —
    # but no better than `p − |m|`, since the ghosts a stencil reads near
    # a coarse-fine face carry the exchange's `O(hᵖ)` error and an `m`-th
    # derivative divides it by `h^|m|`. So `p = 4` holds `∂ₓ∂ᵧ` through
    # `Lagrange(4)` to rate 2, and `p = 6` gives it back its 3 (measured
    # 2026-10-03).
    f, _ = tensorpoly(2, 4)
    fs = interp_fieldset(interp_forest(2), f, cellcentered(2), 6)
    xs = probe_points(Xoshiro(3), fs)
    r = interpolate(fs, xs, Lagrange(4))
    @test maximum(abs(r.values[1, 1, j] - f(xs[j], 1)) for j in eachindex(xs)) > 1e-6

    g(x, v) = sin(2x[1] + v) * cos(3x[2] - 0.5)
    gx(x, v) = 2cos(2x[1] + v) * cos(3x[2] - 0.5)
    gxx(x, v) = -4sin(2x[1] + v) * cos(3x[2] - 0.5)
    gxy(x, v) = -6cos(2x[1] + v) * sin(3x[2] - 0.5)
    rng = Xoshiro(11)
    xs = [(2rand(rng) - 1, 2rand(rng) - 1) for _ in 1:200]
    for (n, p) in ((3, 4), (4, 4), (4, 6), (5, 6)),
        C in (cellcentered(2), vertexcentered(2))
        errs = map((8, 16)) do N
            fs = interp_fieldset(interp_forest(2; N=N), g, C, p)
            r = interpolate(fs, xs, Lagrange(n); derivs=((0, 0), (1, 0), (2, 0), (1, 1)))
            map(enumerate((g, gx, gxx, gxy))) do (k, exact)
                maximum(abs(r.values[1, k, j] - exact(xs[j], 1)) for j in eachindex(xs))
            end
        end
        rv, rg, rxx, rxy = ntuple(k -> log2(errs[1][k] / errs[2][k]), 4)
        get(ENV, "TREEAMR_SHOW_RATES", "") == "1" && @info "rates" n p C rv rg rxx rxy
        @test rv > n - 0.4
        @test rg > n - 1 - 0.4
        @test rxx > n - 2 - 0.4
        @test rxy > min(n - 1, p - 2) - 0.4
    end
end

@testset "The interpolant is continuous inside a block: n=$n" for n in 2:5
    # Which stencil a query uses must change only at a stored point, where
    # every stencil agrees; a start that switched between nodes (the naive
    # centering for even n) makes the interpolant jump there. Random data,
    # so no polynomial hides a jump.
    forest = Forest((1, 1); N=8)
    fs = FieldSet(forest, 1; G=3)
    fs.work .= rand(Xoshiro(n), size(fs.work)...)
    h = spacing(forest, 0)
    ε = 1e-9 * h
    worst = 0.0
    for i in 2:6, frac in (0.0, 0.25, 0.5, 0.75)
        # Along x₁ across the node / midpoint at (i + frac)·h − h/2.
        x = (i + frac - 0.5) * h
        y = 0.37
        r = interpolate(fs, [(x - ε, y), (x + ε, y)], Lagrange(n))
        worst = max(worst, abs(r.values[1, 1, 1] - r.values[1, 1, 2]))
    end
    @test worst < 1e-6
end

@testset "A periodic point is interpolated where it wraps to: D=$D" for D in (1, 2)
    # A point one period away is the same point. The wrap is applied
    # before location and before the stencil (a stencil from the
    # unwrapped point would be clamped, and wrong); only the rounding of
    # the wrap itself may differ.
    g(x, v) = prod(sin(π * x[d] + 0.3v + d) for d in 1:D)
    forest = interp_forest(D; periodic=ntuple(_ -> true, D))
    fs = FieldSet(forest, 2; G=2)
    fill_by_coordinates!(g, fs)
    fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4)))
    rng = Xoshiro(5)
    xs = [ntuple(_ -> 2rand(rng) - 1, D) for _ in 1:50]
    shifted = [ntuple(d -> x[d] + 2 * rand(rng, (-2, -1, 1, 3)), D) for x in xs]
    derivs = (gradient_derivs(D)..., hessian_derivs(D)...)
    a = interpolate(fs, xs, Lagrange(4); derivs=derivs).values
    b = interpolate(fs, shifted, Lagrange(4); derivs=derivs).values
    @test maximum(abs, a[:, 1:(D + 1), :] - b[:, 1:(D + 1), :]) < 1e-11
    @test maximum(abs, a - b) < 1e-9
    @test split_matches(fs, shifted, Lagrange(4); derivs=derivs)
    # And it is the function, to the interpolation error.
    @test maximum(abs(a[v, 1, j] - g(xs[j], v)) for j in eachindex(xs), v in 1:2) < 1e-3
end

@testset "Beyond a reflecting face the value is the parity-signed mirror: kinds=$kinds, C=$C" for
        (kinds, C) in (((:reflect_lo,), cellcentered(1)),
                       ((:reflect_hi,), vertexcentered(1)),
                       ((:reflect_lo, :outer), cellcentered(2)),
                       ((:reflect_hi, :reflect_lo), vertexcentered(2)),
                       ((:outer, :reflect_hi), facecentered(2, 2)),
                       ((:reflect_lo, :periodic), cellcentered(2)))
    # A symmetric run's horizon finder asks for points across the wall.
    # The answer is the mirror image's value times the variable's parity,
    # and a derivative across the wall flips once more per order — so
    # `∂ₓ²` across a wall in x does not flip and `∂ₓ∂ᵧ` does; getting a
    # sign wrong gives a gradient pointing the wrong way at the wall, or a
    # curvature of the wrong sign.
    D = length(kinds)
    forest = faces_forest(kinds)
    roots = D == 1 ? 3 : 2
    walls = ntuple(d -> kinds[d] === :reflect_hi ? Float64(roots) : 0.0, D)
    # The kinds as codes and the products over tuples: `f` runs in a
    # kernel, which takes no `Symbol` and no reduction over a range (M18).
    codes = map(kindcode, kinds)
    fac(x, v, d) = parity_factor(codes[d], v, d, x[d], walls[d])
    f(x, v) = prod(ntuple(d -> fac(x, v, d)[1], Val(length(x))))
    dm(x, v, m) = prod(ntuple(d -> fac(x, v, d)[m[d] + 1], Val(length(x))))
    single(k) = k === :reflect_lo || k === :reflect_hi
    parity = [ntuple(d -> single(kinds[d]) ? (v == 1 ? EvenParity : OddParity) :
                          kinds[d] === :reflect_both ? EvenParity : NoParity, D)
              for v in 1:2]
    fs = FieldSet(forest, 2; G=ghosts_for(C, 4), centering=C, parity=parity)
    fill_by_coordinates!(f, fs)
    fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                 boundary=boundary_by_coordinates(f))
    rng = Xoshiro(17 + D)
    xs = map(1:80) do _
        ntuple(D) do d
            k = kinds[d]
            k === :reflect_lo ? -roots / 2 + (3roots / 2) * rand(rng) :
            k === :reflect_hi ? (3roots / 2) * rand(rng) :
            k === :periodic ? -roots + 3roots * rand(rng) : roots * rand(rng)
        end
    end
    push!(xs, ntuple(d -> walls[d] + (single(kinds[d]) ? (walls[d] > 0 ? 0.3 : -0.3) : 0.7), D))
    derivs = (gradient_derivs(D)..., hessian_derivs(D)...)
    r = interpolate(fs, xs, Lagrange(4); derivs=derivs)
    worst = errors_by_order(r.values, xs, derivs, dm)
    showerrors() && @info "reflecting" kinds C worst = Tuple(worst)
    @test worst[1] < 1e-11
    @test worst[2] < 1e-10
    @test worst[3] < 1e-9
    @test split_matches(fs, xs, Lagrange(4); derivs=derivs)
    # A point beyond the wall by more than the domain is still outside.
    far = ntuple(d -> single(kinds[d]) ? (walls[d] > 0 ? 3roots + 0.5 : -2roots - 0.5) :
                                         0.5, D)
    @test_throws "outside the domain" interpolate(fs, [far], Lagrange(4))
end

@testset "An excluded region flags exactly the stencils that reach into it" begin
    # The guard a caller builds on: a stencil point inside the region
    # must never go unflagged, and one outside must never be flagged. The
    # separable ellipsoid test is compared against enumerating every
    # stencil point with the region's own `inside`, bit for bit.
    rng = Xoshiro(99)
    sig = Tuple{Region,NTuple{3,Float64},Any,Any,Any,Val{4}}
    mismatches, hits = 0, 0
    for _ in 1:2000
        e = Ellipsoid(ntuple(_ -> 2rand(rng) - 1, 3), ntuple(_ -> 0.05 + 0.5rand(rng), 3))
        h = 0.02 + 0.2rand(rng)
        # Near the center, so that both answers are common.
        origin = ntuple(d -> e.center[d] - 4h + 2h * rand(rng) - 0.3rand(rng), 3)
        base = ntuple(_ -> rand(rng, -3:3), 3)
        off = ntuple(_ -> rand(rng, (0.5, 1.0)), 3)
        fast = stencil_hits(e, origin, h, base, off, Val(4))
        slow = invoke(stencil_hits, sig, e, origin, h, base, off, Val(4))
        mismatches += fast != slow
        hits += fast
    end
    @test mismatches == 0
    @test 0 < hits < 2000                    # both answers were exercised
    # And one of each by construction: a stencil point at the center, and
    # a stencil whose nearest point is just outside along one axis.
    e = Ellipsoid((0.0, 0.0, 0.0), (0.5, 0.3, 0.2))
    @test stencil_hits(e, (-0.1, -0.1, -0.1), 0.1, (0, 0, 0), (0.0, 0.0, 0.0), Val(4))
    @test !stencil_hits(e, (0.5, -0.1, -0.1), 0.1, (0, 0, 0), (0.0, 0.0, 0.0), Val(4))

    # Through `interpolate`: the flag is the oracle's, the values are not
    # changed by asking, and a query far from the region is not flagged.
    f, _ = tensorpoly(3, 2)
    fs = interp_fieldset(interp_forest(3; N=6), f, vertexcentered(3), 4)
    xs = probe_points(Xoshiro(4), fs; nrandom=200)
    ball = Ellipsoid((-0.4, -0.3, -0.2), (0.3, 0.2, 0.25))
    plain = interpolate(fs, xs, Lagrange(4))
    r = interpolate(fs, xs, Lagrange(4); exclude=ball)
    @test r.values == plain.values
    @test !any(plain.excluded)
    g = PointGeometry(Float64, fs.forest)
    expected = map(xs) do x
        b = locate_point(fs.forest, x)
        k = blockkey(fs, b)
        first, _, _ = query_stencil(Lagrange(4), x, block_origin(fs.forest, k),
                                    spacing(fs.forest, k), Val(fs.G),
                                    Val(staggers(fs)), Val(size(fs.work)[1:3]))
        any(TreeAMR.inside(ball, coordinates(fs, b, Tuple(first) .+ Tuple(J) .- 1))
            for J in CartesianIndices((4, 4, 4)))
    end
    @test r.excluded == expected
    @test 0 < count(r.excluded) < length(xs)
    @test split_matches(fs, xs, Lagrange(4); exclude=ball)
    @test_throws "semiaxes must be positive" Ellipsoid((0, 0), (1, 0))
    @test_throws "one semiaxis per dimension" Ellipsoid((0, 0), (1, 1, 1))
end

@testset "The kernel reads the stencil query_stencil names, with exact weights" begin
    # Everything else checks the answer; this checks the mechanism. With
    # random data no polynomial can mask a stencil one point off: the
    # kernel's value and derivatives must be the contraction of *this*
    # block's stored points over the stencil, with exact rational Lagrange
    # weights and their exact derivatives, scaled by h^|m|.
    forest = interp_forest(2)
    derivs = ((0, 0), (0, 1), (1, 1), (0, 2))
    for (C, n) in ((cellcentered(2), 4), (vertexcentered(2), 3), (facecentered(2, 1), 5))
        fs = FieldSet(forest, 1; G=2, centering=C)
        fs.work .= rand(Xoshiro(n), size(fs.work)...)
        xs = probe_points(Xoshiro(n + 1), fs)
        r = interpolate(fs, xs, Lagrange(n); derivs=derivs)
        nodes = Rational{BigInt}.(0:(n - 1))
        worst = 0.0
        for (j, x) in enumerate(xs)
            b = locate_point(forest, x)
            k = blockkey(fs, b)
            h = spacing(forest, k)
            first, ξ, _ = query_stencil(Lagrange(n), x, block_origin(forest, k), h,
                                        Val(fs.G), Val(staggers(fs)),
                                        Val(size(fs.work)[1:2]))
            w = [[lagrange_derivative_weights(nodes, Rational{BigInt}(ξ[d]), o)
                  for o in 0:2] for d in 1:2]
            @test w[1][1] == lagrange_weights(nodes, Rational{BigInt}(ξ[1]))
            u = view(fs.work, first[1]:(first[1] + n - 1), first[2]:(first[2] + n - 1), 1, b)
            for (kd, m) in enumerate(derivs)
                exact = sum(w[1][m[1] + 1][i] * w[2][m[2] + 1][l] *
                            Rational{BigInt}(u[i, l]) for i in 1:n, l in 1:n)
                worst = max(worst, abs(h^sum(m) * r.values[1, kd, j] - Float64(exact)))
            end
        end
        @test worst < 1e-12
    end
end

# A region whose cheap test is its own override of the six-argument form,
# as TreeGeneralizedHarmonic's horizon guard is: it flags every stencil,
# and its `inside` none, so a flag says which method was called.
struct OverridingRegion <: Region end
TreeAMR.inside(::OverridingRegion, x) = false
TreeAMR.stencil_hits(::OverridingRegion, origin::NTuple, h, base, off, ::Val{n}) where {n} =
    true

@testset "A Region's override of the six-argument stencil_hits is the one called" begin
    # The documented extension point of `Region`: a downstream guard
    # overrides `stencil_hits(region, origin, h, base, off, Val(n))`, and a
    # change of the kernel's internal call would silently drop it for the
    # default, which tests every point through `inside`.
    f, _ = tensorpoly(2, 2)
    fs = interp_fieldset(interp_forest(2), f, cellcentered(2), 4)
    xs = [(0.1, 0.2), (-0.3, 0.4)]
    @test all(interpolate(fs, xs, Lagrange(4); exclude=OverridingRegion()).excluded)
    @test all(interpolate(fs, locate(fs.forest, xs), Lagrange(4);
                          exclude=OverridingRegion()).excluded)
    # Its arguments are `nodeposition`'s pieces (M22 step 1): the patch's
    # low corner, the spacing, the first point's integer coordinate and
    # the half a cell-like dimension adds.
    @test TreeAMR.stencil_position((1.0, 2.0), 0.5, (1, 2), (0.5, 0.0), 2, 3) ===
          TreeAMR.nodeposition(2.0, 0.5, 2, 4, 1, nothing)
    @test TreeAMR.stencil_position((1.0, 2.0), 0.5, (1, 2), (0.5, 0.0), 1, 3) ===
          TreeAMR.nodeposition(1.0, 0.5, 1, 4, 0, nothing)
end

@testset "One location serves every field set over the forest, bit for bit" begin
    # The point of splitting location from evaluation (M19): a horizon
    # finder reads several sets at one batch of points. If the stored
    # location carried anything of the set it was first used with, a
    # second set of another centering or ghost width would read the wrong
    # stencil; and a Float32 set must see the leaf its own conversion of
    # the point gives, which is why the type is the location's.
    f, _ = tensorpoly(2, 2)
    forest = interp_forest(2)
    cell = interp_fieldset(forest, f, cellcentered(2), 4)
    vert = interp_fieldset(forest, f, vertexcentered(2), 4; G=1)
    xs = probe_points(Xoshiro(31), cell)
    pts = locate(forest, xs)
    @test pts isa LocatedPoints{2,Float64}
    @test length(pts) == length(xs)
    derivs = (gradient_derivs(2)..., hessian_derivs(2)...)
    for fs in (cell, vert)
        a = interpolate(fs, xs, Lagrange(4); derivs=derivs)
        b = interpolate(fs, pts, Lagrange(4); derivs=derivs, vars=[2, 1])
        @test isequal(a.values[[2, 1], :, :], b.values)
        @test all(b.inside) && all(a.inside)
        v = similar(b.values)
        e = zeros(Bool, length(xs))
        interpolate!(v, e, fs, pts, Lagrange(4); derivs=derivs, vars=[2, 1])
        @test isequal(v, b.values)
    end
    f32 = FieldSet{Float32}(forest, 2; G=2)
    fill_by_coordinates!(f, f32)
    fill_ghosts!(f32, GhostSchedule(f32, Operators(prolongation=4, restriction=4));
                 boundary=boundary_by_coordinates(f))
    @test split_matches(f32, xs, Lagrange(4); derivs=derivs)
    @test_throws "locate(Float32, forest, xs)" interpolate(f32, pts, Lagrange(4))
end

@testset "Outside points are marked and filled, or refused at locate" begin
    # A viewer's grid has many points outside an annulus's hole or a
    # ball's bounding box, and each must come back marked, with a value
    # that draws transparent, without disturbing the others; under the
    # default the batch is refused at location, naming the point.
    f, _ = tensorpoly(2, 2)
    fs = interp_fieldset(interp_forest(2), f, cellcentered(2), 4)
    xs = [(0.1, 0.2), (1.5, 0.0), (-0.3, 0.4), (NaN, 0.0)]
    @test_throws "point 2, (1.5, 0.0), is outside the domain" locate(fs.forest, xs)
    pts = locate(fs.forest, xs; outside=:mark)
    @test pts.inside == [true, false, true, false]
    derivs = gradient_derivs(2)
    r = interpolate(fs, pts, Lagrange(4); derivs=derivs, exclude=Ellipsoid((0.0, 0.0),
                                                                            (5.0, 5.0)))
    @test r.inside == pts.inside
    @test all(isnan, r.values[:, :, [2, 4]])
    @test r.excluded == [true, false, true, false]
    inner = interpolate(fs, xs[[1, 3]], Lagrange(4); derivs=derivs).values
    @test isequal(r.values[:, :, [1, 3]], inner)
    z = interpolate(fs, pts, Lagrange(4); fill=0.0).values
    @test all(iszero, z[:, :, [2, 4]])
    m = interpolate(fs, xs, Lagrange(4); derivs=derivs, outside=:mark)
    @test isequal(m.values, r.values) && m.inside == pts.inside
    @test_throws "outside must be :error" locate(fs.forest, xs; outside=:clamp)
    @test_throws "has 2 coordinates" locate(fs.forest, [(0.1,)])
    @test length(locate(fs.forest, NTuple{2,Float64}[])) == 0
end

@testset "Located points are refused by another forest and after a regrid" begin
    # A leaf index names a block of one forest at one generation; read
    # from another forest, or after a regrid moved the leaves, it is a
    # wrong block and a silently wrong value.
    f, _ = tensorpoly(2, 2)
    forest = interp_forest(2)
    fs = interp_fieldset(forest, f, cellcentered(2), 4)
    other = interp_fieldset(interp_forest(2), f, cellcentered(2), 4)
    pts = locate(forest, [(0.1, 0.2)])
    @test_throws "located in another forest" interpolate(other, pts, Lagrange(4))
    refine!(forest, [forest.leaves[end]])
    @test_throws "Locate them again" interpolate(fs, pts, Lagrange(4))
end

@testset "Locating on patches compiles no read of a fold a table lacks: $name, $how" for
        (name, forest) in (("thirteen-patch ball", ball_forest(thirteen_ball(2, 1, 1); N=4)),
                           ("half seven-patch ball",
                            reduced_forest(reduced_ball(seven_ball(2, 1), :half)))),
        (how, atlas, xs) in (("PatchPoint", nothing, [PatchPoint((0.1, 0.2, 0.3), 1)]),
                             ("atlas", IdentityAtlas{3}(), [(0.1, 0.2, 0.3)]))
    # A forest of patches without a symmetry of its own patches (M21) has
    # a patch table of five-element entries, no face folds. Reading the
    # folds' sixth element anyway compiled, on the CPU, to a boxed tuple
    # and a checked field access that was never executed there, since
    # such a forest's points never take the fold path; a device cannot
    # compile it at all (`ijl_get_nth_field_checked`), so every location
    # on the full ball failed on CUDA while the reduced balls worked. The
    # LLVM code of the location kernel's body says so without a device:
    # no dynamic field access, no allocation and no dynamic call, with a
    # table of folds or without one.
    T = Float64
    table = TreeAMR.patch_table(T, forest)
    @test TreeAMR.has_folds(table) == TreeAMR.symmetric_patches(forest) ==
          (name != "thirteen-patch ball")
    g = PointGeometry(T, forest)
    leaves = TreeAMR.todevice(CPU(), forest.leaves)
    V = Vector{NTuple{3,T}}
    sigs = ((TreeAMR.patch_fold, (typeof(table), NTuple{3,T}, Int)),
            (TreeAMR.locate_one!, (Vector{Int32}, Vector{Int32}, V, V, Vector{UInt8},
                                   Vector{Bool}, typeof(xs), typeof(leaves), typeof(g),
                                   typeof(table), typeof(atlas), Int)))
    for (f, types) in sigs
        ir = sprint(io -> code_llvm(io, f, types; debuginfo=:none))
        @test !occursin("get_nth_field", ir)
        @test !occursin(r"gc_\w*alloc", ir)
        @test !occursin(r"apply_generic|jl_invoke", ir)
    end
end

@testset "The chain rule through an atlas compiles no dead order's MethodError: O=$O" for
        O in 0:2
    # A requested multi-index's order is known at run time only, so the
    # chain rule's kernel compiles the branch of every order. Its Hessian
    # was `nothing` below order 2, and the second-order branch indexed it:
    # a `MethodError` never thrown on the CPU, which no device compiles,
    # so a forest without folds (the full ball) failed to interpolate
    # first derivatives through an atlas on a device once its points were
    # located. The folded kernel's zero Hessian is now both kernels'.
    T = Float64
    ms = multi_indices(Val(3), O)
    for (f, types) in ((TreeAMR.chain_point!,
                        (Array{T,3}, Array{T,3}, Vector{NTuple{3,T}}, Vector{Int32},
                         Vector{Bool}, IdentityAtlas{3}, Val{ms}, Val{O}, T, Int)),
                       (TreeAMR.chain_folded_point!,
                        (Array{T,3}, Array{T,3}, Vector{NTuple{3,T}}, Vector{Int32},
                         Vector{UInt8}, Vector{Bool}, IdentityAtlas{3}, NTuple{2,Int},
                         Val{ms}, Val{O}, T, Int)))
        ir = sprint(io -> code_llvm(io, f, types; debuginfo=:none))
        @test !occursin("methoderror", ir)
        @test !occursin(r"gc_\w*alloc", ir)
        @test !occursin(r"apply_generic|jl_invoke", ir)
    end
end

@testset "A grid gives the values of its points passed as an array, bit for bit: $name" for
        (name, grid) in (("uniform 2D", UniformGrid((-1, -0.75), (1, 0.9), (17, 13))),
                         ("a line in 2D", AffineGrid((-0.9, -0.8), ((0.11, 0.07),), (16,))),
                         ("a plane in 3D", AffineGrid((-0.95, -0.9, 0.3),
                                                      ((0.1, 0.02, 0.0), (0.0, 0.08, -0.05)),
                                                      (19, 11))),
                         ("uniform 3D", UniformGrid((-1, -1, -1), (1, 1, 1), (5, 6, 7))),
                         ("one point", UniformGrid((0.3, 0.2), (0.3, 0.2), (1, 1))))
    # A viewer's grid reaches the kernel as one isbits value, computed
    # from the index; if that computation differed from the grid's own
    # `getindex`, or the grid's order from its linear order, the image
    # would be shifted or scrambled.
    D = length(first(grid))
    f, _ = tensorpoly(D, 2)
    fs = interp_fieldset(interp_forest(D; N=D == 3 ? 6 : 8), f, cellcentered(D), 4)
    @test isbits(grid)
    xs = collect(grid)
    @test size(xs) == size(grid) && vec(xs) == [grid[j] for j in 1:length(grid)]
    derivs = gradient_derivs(D)
    a = interpolate(fs, grid, Lagrange(4); derivs=derivs)
    b = interpolate(fs, xs, Lagrange(4); derivs=derivs)
    @test isequal(a.values, b.values)
    @test isequal(interpolate(fs, locate(fs.forest, grid), Lagrange(4); derivs=derivs).values,
                  b.values)
    m = interpolate(fs, grid, Lagrange(4); outside=:mark)
    @test isequal(m.values, interpolate(fs, xs, Lagrange(4)).values)
end

@testset "A grid's points are the ones its constructor describes" begin
    # The grid's own arithmetic, against the formula: both corners of a
    # uniform grid included, an affine grid stepping by its axes.
    g = UniformGrid((0, -1), (1, 1), (5, 3))
    @test g[1] == (0.0, -1.0) && g[5] == (1.0, -1.0) && g[15] == (1.0, 1.0)
    @test g[7] == (0.25, 0.0)
    a = AffineGrid((1, 2, 3), ((1, 0, 0), (0, 0, 2)), (2, 3))
    @test collect(a) == [(1.0 + i, 2.0, 3.0 + 2k) for i in 0:1, k in 0:2]
    @test_throws "between 1 and 2 axes" AffineGrid((0, 0), ((1, 0), (0, 1), (1, 1)),
                                                   (2, 2, 2))
    @test_throws "one positive point count per axis" AffineGrid((0, 0), ((1, 0),), (0,))
    @test_throws "at least one point" UniformGrid((0, 0), (1, 1), (3, 0))
    @test_throws BoundsError g[16]
end

@testset "interpolate refuses what it cannot answer, and says why" begin
    # Each of these would otherwise be a wrong number, a bounds error
    # deep in a kernel, or a silent extrapolation.
    f, _ = tensorpoly(2, 2)
    fs = interp_fieldset(interp_forest(2), f, cellcentered(2), 4)
    xs = [(0.1, 0.2), (0.3, -0.4)]
    @test_throws "outside the domain" interpolate(fs, [(0.1, 0.2), (1.5, 0.0)], Lagrange(4))
    @test_throws "point 2" interpolate(fs, [(0.1, 0.2), (1.5, 0.0)], Lagrange(4))
    @test_throws "outside the domain" interpolate(fs, [(NaN, 0.0)], Lagrange(4))
    @test_throws "stores only 12" interpolate(fs, xs, Lagrange(13))
    @test_throws "identically zero" interpolate(fs, xs, Lagrange(1); derivs=((1, 0),))
    @test_throws "up to second order" interpolate(fs, xs, Lagrange(4); derivs=((3, 0),))
    @test_throws "up to second order" interpolate(fs, xs, Lagrange(4); derivs=((2, 1),))
    @test_throws "identically zero" interpolate(fs, xs, Lagrange(2); derivs=((2, 0),))
    # A mixed second derivative is first order in each dimension, which
    # two points per dimension produce.
    @test size(interpolate(fs, xs, Lagrange(2); derivs=((1, 1),)).values) == (2, 1, 2)
    @test_throws "multi-index of 2" interpolate(fs, xs, Lagrange(4); derivs=((0, 0, 0),))
    @test_throws "nonempty tuple" interpolate(fs, xs, Lagrange(4); derivs=())
    @test_throws "vars must name" interpolate(fs, xs, Lagrange(4); vars=1:3)
    @test_throws "has 2 coordinates" interpolate(fs, [(0.1,)], Lagrange(4))
    @test_throws "at least one point" Lagrange(0)
    @test_throws "must have size" interpolate!(zeros(2, 2, 2), falses(2), fs, xs, Lagrange(4))
    @test_throws "one entry per point" interpolate!(zeros(2, 1, 2), falses(3), fs, xs,
                                                    Lagrange(4))
    @test_throws "element type" interpolate!(zeros(Float32, 2, 1, 2), falses(2), fs, xs,
                                             Lagrange(4))
    # A subset of the variables, in the order asked for, and an empty batch.
    r = interpolate(fs, xs, Lagrange(4); vars=[2, 1])
    @test r.values[1, 1, :] ≈ [f(x, 2) for x in xs]
    @test r.values[2, 1, :] ≈ [f(x, 1) for x in xs]
    @test size(interpolate(fs, NTuple{2,Float64}[], Lagrange(4)).values) == (2, 1, 0)
    @test sprint(show, Lagrange(4)) == "Lagrange(4)"
end

@tier_each (D == 3 ? :gate : :quick) @testset "Interpolation mirrors with the data, near a high face as near a low one: D=$D" for
        D in (1, 2, 3)
    # Guards the windows on closed blocks (M22): a vertex-like block's
    # stored array, `G | N + 1 | G`, is symmetric under reversal, so a
    # centered window near a block's high face is the mirror image of one
    # near a low face, and data symmetric under `x₁ → 4 − x₁` must
    # interpolate to the same value at a point and its mirror image, to
    # rounding (the weights sum in the other order), for an even number
    # of points, whose window is centered; an odd number's sits half a
    # node low by design. The mesh is refined symmetrically about the
    # mirror plane, so the points' blocks are each other's images, a point
    # on a coarse-fine face, `x₁ = 1` or `3`, included: it is read from the
    # finest block holding it on both sides (M22 step 10c), where a
    # half-open location read the fine block on one side and the coarse
    # one at the image. Cell-centered sets too: the location is the
    # forest's.
    forest = Forest(ntuple(d -> d == 1 ? 4 : 2, D); N=8,
                    extents=ntuple(d -> (0.0, d == 1 ? 4.0 : 2.0), D))
    refine!(forest, filter(k -> block_extent(forest, k)[1][1] in (1.0, 2.0), forest.leaves))
    balance!(forest)
    g(x, v) = exp(-(x[1] - 2)^2) *               # `Val`: `g` runs in a kernel (M18)
              prod(ntuple(d -> d == 1 ? 1.0 : cos(x[d]), Val(length(x)))) + v
    for C in (vertexcentered(D), facecentered(D, 1), cellcentered(D))
        fs = FieldSet(forest, 2; G=3, centering=C)
        fill_by_coordinates!(g, fs)
        fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=6, restriction=6));
                     boundary=boundary_by_coordinates(g))
        # Points on a grid of 1/256, so that the mirror image is exact,
        # near every block face along dimension 1 and between them.
        rng = Xoshiro(30 + D)
        xs = [ntuple(d -> d == 1 ? rand(rng, 1:1023) / 256 :
                          rand(rng, 1:511) / 256, D) for _ in 1:200]
        # And on the coarse-fine faces themselves, with every kind of
        # transverse position.
        append!(xs, [ntuple(d -> d == 1 ? x1 : rand(rng, 1:511) / 256, D)
                     for x1 in (1.0, 3.0) for _ in 1:20])
        mirrored = [Base.setindex(x, 4 - x[1], 1) for x in xs]
        for n in (2, 4, 6)
            a = interpolate(fs, xs, Lagrange(n)).values
            b = interpolate(fs, mirrored, Lagrange(n)).values
            scale = maximum(abs, a)
            @test maximum(abs, a .- b) <= 16 * eps() * scale
        end
    end
end

@testset "The highest derivative of a request is a loop, not a tuple fold" begin
    # Guards a program compiled ahead of time: Base folds a tuple through a
    # varargs method, and a WebAssembly module without the one for three
    # dimensions ended at its first interpolation (`test/wasm/`).
    for ms in (((0,),), ((2,), (1,)), ((0, 0), (1, 0), (0, 2)),
               ((0, 0, 0),), ((1, 1, 0), (0, 0, 3)))
        @test TreeAMR.highest_derivative(ms) == maximum(maximum, ms)
        code = string(only(code_typed(TreeAMR.highest_derivative, (typeof(ms),))))
        @test !occursin("afoldl", code)
    end
end
