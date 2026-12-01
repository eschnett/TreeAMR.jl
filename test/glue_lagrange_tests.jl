# `Lagrange` on a set interpolated across its glues (`glue = :interpolate`)
# over a forest of patches: its ghosts across a glue — faces, edges and
# patch corners — are interpolated onto each patch's own grid, so a
# stencil may read them, as it reads any filled ghost ("Interpolation on
# element sets and patches" in CODE.md). The forests and atlases are in
# `helpers/glue.jl` and `helpers/ball.jl`; the claims are the rates of a
# smooth field through an atlas, one value from either side of a glue, the
# full layout's answers past a symmetry plane, and the refusal of a set
# that copies across a kinked glue.

# The rate between two errors at spacings `h` and `h/2`.
rate(a, b) = log2(a / b)

# A smooth field on the kinked torus and its physical gradient.
torus_field(x) = kinked_wave(KINKED, x)
function torus_gradient(x)
    L = kinked_period(KINKED)
    c = 2π * cos(2π * (2x[1] / L + x[2]) + 0.3)
    return (2c / L, c)
end

# The torus's set of ghost width `G` at `roots` roots a patch, its own points
# the field's, its ghosts filled with the glue interpolated at order `k`.
function torus_lagrange_set(roots, G, k; glue=:interpolate)
    fs = kinked_set(kinked_forest(roots); G=G, glue=glue)
    sched = GhostSchedule(fs, Operators(prolongation=4, restriction=4, glue=k);
                          atlas=KINKED)
    fill_from_owned!(fs, sched, (ξ, p) -> torus_field(TreeAMR.chart_map(KINKED, ξ, p)))
    return fs
end

# The largest error of the value and of the gradient at the points `xs`,
# through the atlas `atlas`, against `f` and its gradient `g`.
function lagrange_errors(fs, xs, n, atlas, f, g)
    D = length(first(xs))
    r = interpolate(fs, xs, Lagrange(n); derivs=gradient_derivs(D), atlas=atlas)
    ev = maximum(abs(r.values[1, 1, j] - f(xs[j])) for j in eachindex(xs))
    eg = maximum(maximum(abs(r.values[1, 1 + d, j] - g(xs[j])[d]) for d in 1:D)
                 for j in eachindex(xs))
    return ev, eg
end

@testset "Lagrange(n) converges at n, its gradient at n − 1, across the kinked torus's glues" begin
    # Guards the stencil's read of the interpolated ghosts: a ghost across a
    # glue holding the neighbour patch's own point (the copy), or a stale
    # one, puts a kink in the patch's own coordinate, and the gradient
    # stops converging. Physical points within a quarter of the period of
    # both glues between the patches and of the wrap, so that stencils reach
    # across faces and across the patch corners where a glue meets the wrap;
    # `G = n/2` with the glue interpolated at order `n`, as TreeGH's
    # `G = q/2 + 1`, `Lagrange(q + 2)`.
    rng = Xoshiro(3)
    xs = [(x0 + 0.25 * (2rand(rng) - 1), mod(y0 + 0.25 * (2rand(rng) - 1), 1.0))
          for x0 in (0.0, -1.0) for y0 in (0.0, 0.37) for _ in 1:20]
    for (n, G) in ((4, 2), (6, 3))
        errs = [lagrange_errors(torus_lagrange_set(roots, G, n), xs, n, KINKED,
                                torus_field, torus_gradient) for roots in (2, 4)]
        @test rate(errs[1][1], errs[2][1]) > n - 0.2
        @test rate(errs[1][2], errs[2][2]) > n - 1 - 0.25
    end
    # A physical region near a glue flags the stencils whose image reaches
    # it, ghosts past the patch's box included, which the atlas's maps
    # take beyond it.
    fs = torus_lagrange_set(2, 3, 6)
    r = interpolate(fs, xs, Lagrange(6); atlas=KINKED,
                    exclude=Ellipsoid((0.02, 0.1), (0.05, 0.05)))
    @test 0 < count(r.excluded) < length(xs)
end

# The balls' smooth field, and its gradient.
ball_field(x) = sin(0.7x[1] + 0.3) * cos(0.5x[2] - 0.2) * exp(0.3x[3])
ball_gradient(x) = (0.7cos(0.7x[1] + 0.3) * cos(0.5x[2] - 0.2) * exp(0.3x[3]),
                    -0.5sin(0.7x[1] + 0.3) * sin(0.5x[2] - 0.2) * exp(0.3x[3]),
                    0.3ball_field(x))

function ball_lagrange_set(ball, atlas, N)
    fs = ball_set(ball_forest(ball; N=N))
    sched = GhostSchedule(fs, BALL_OPS; atlas=atlas)
    f(ξ, p) = ball_field(TreeAMR.chart_map(ball, ξ, p))
    fill_from_owned!(fs, sched, f; boundary=ball_hook(f))
    return fs
end

@testset "On the balls Lagrange(6) converges near every kind of glue: $name" for
        (name, ball, atlas) in (("seven patches", seven_ball(2, 1), seven_ball(2, 1)),
                                ("thirteen patches", thirteen_ball(2, 1, 1),
                                 AlignedBall(thirteen_ball(2, 1, 1))))
    # Guards the edges and patch corners a 2D layout does not have: the
    # cube's corner, where it meets three shells, its edge, where it meets
    # two, and its face; the shells' edges and corners, where two or three
    # shells meet; on the thirteen-patch ball the middle sphere and the
    # outer shells' edges, whose shared coordinates take a stencil of width
    # one. Points within 0.15 of each, inside the outer sphere, through the
    # atlas, `G = 3` and the glue at order 6. The rates are of the largest
    # error over all points, and, more loosely since ten random points give
    # a noisy maximum, of each kind's. At `N = 8` the thirteen-patch ball's
    # middle sphere is not yet asymptotic (5.6 and 4.6 from 8 to 16, 6.2
    # and 5.0 from 16 to 32; CODE.md has the table).
    sites = [(1.0, -1.0, 1.0), (1.0, 1.0, 0.3), (-0.2, 1.0, -0.4), (1.6, -1.6, 0.2),
             (1.4, 1.4, 1.4)]
    ball.m′ > 0 && append!(sites, [(0.3, 2.45, 0.2), (2.3, 0.4, 2.3)])
    rng = Xoshiro(5)
    inside(x) = sqrt(sum(abs2, x)) < ball.R1 - 0.05
    groups = [filter(inside, [c .+ 0.15 .* (2 .* (rand(rng), rand(rng), rand(rng)) .- 1)
                              for _ in 1:10]) for c in sites]
    @test all(g -> length(g) >= 5, groups)
    errs = Dict{Int,Any}()
    for N in (8, 16)
        fs = ball_lagrange_set(ball, atlas, N)
        errs[N] = [lagrange_errors(fs, xs, 6, atlas, ball_field, ball_gradient)
                   for xs in groups]
    end
    worst(N, i) = maximum(e -> e[i], errs[N])
    @test rate(worst(8, 1), worst(16, 1)) > 5.4
    @test rate(worst(8, 2), worst(16, 2)) > 4.4
    for g in eachindex(groups)
        @test rate(errs[8][g][1], errs[16][g][1]) > 5
        @test rate(errs[8][g][2], errs[16][g][2]) > 4.3
    end
end

# The torus's atlas locating a point on a glue in the other patch: the
# physical `x = 0` at patch 1's high face rather than patch 2's low one,
# and `x = -1` at patch 2's high face rather than patch 1's low one.
struct OtherSideTorus end
TreeAMR.chart_map(::OtherSideTorus, ξ, p) = TreeAMR.chart_map(KINKED, ξ, p)
TreeAMR.chart_jacobian(::OtherSideTorus, ξ, p) = TreeAMR.chart_jacobian(KINKED, ξ, p)
function TreeAMR.chart_locate(::OtherSideTorus, x)
    X = mod(x[1] + 1, kinked_period(KINKED)) - 1
    X == 0 && return ((1.0, mod(x[2], 1.0)), 1)
    X == -1 && return ((1.0, mod(x[2], 1.0)), 2)
    return TreeAMR.chart_locate(KINKED, x)
end

@testset "A point on a glue gets one value from either side, to the interpolation error" begin
    # Guards the two sides' ghosts against each other: each patch reads its
    # own points and its ghosts interpolated from the other, so the two
    # answers differ by the interpolation error and no more; a ghost on the
    # wrong grid differs by far more. On the torus, through atlases that
    # place the glue's points in either patch, the value and the physical
    # gradient; on the seven-patch ball, at points of the cube's faces,
    # edges and corners named in the cube and in each shell holding them,
    # the value.
    ys = [y for y in 0.03:0.07:0.99]
    xs = [[(0.0, y) for y in ys]; [(-1.0, y) for y in ys]]
    diffs = map((2, 4)) do roots
        fs = torus_lagrange_set(roots, 3, 6)
        a = interpolate(fs, xs, Lagrange(6); derivs=gradient_derivs(2), atlas=KINKED)
        b = interpolate(fs, xs, Lagrange(6); derivs=gradient_derivs(2),
                        atlas=OtherSideTorus())
        exact = [[torus_field(x); collect(torus_gradient(x))] for x in xs]
        err(r) = maximum(maximum(abs, r.values[1, :, j] - exact[j]) for j in eachindex(xs))
        diff = maximum(abs, a.values - b.values)
        @test 0 < diff <= err(a) + err(b)
        diff
    end
    # The difference is the gradient's error, and converges as it does.
    @test rate(diffs...) > 4.5
    ball = seven_ball(2, 1)
    fs = ball_lagrange_set(ball, ball, 8)
    n = ball.n
    shell(k) = ball_shell_index(k, 1)
    # Patch and logical position of each copy: the cube's high face along `k`
    # is the inner face of shell `(k, +1)`, the tangential coordinates shared.
    copies(ξ) = [[PatchPoint(ξ, 1)];
                 [PatchPoint(Base.setindex(ξ, 0.0, k), shell(k)) for k in 1:3 if ξ[k] == n]]
    rng = Xoshiro(11)
    points = [[(Float64(n), n * rand(rng), n * rand(rng)) for _ in 1:6];
              [(Float64(n), Float64(n), n * rand(rng)) for _ in 1:6];
              [(Float64(n), Float64(n), Float64(n))]]
    for ξ in points
        ps = copies(ξ)
        @test length(ps) == 1 + count(==(n), ξ)
        v = interpolate(fs, ps, Lagrange(6)).values[1, 1, :]
        x = TreeAMR.chart_map(ball, ξ, 1)
        @test maximum(abs, v .- ball_field(x)) < 1e-7
        @test maximum(v) - minimum(v) < 1e-7
    end
end

@testset "Past the kinked strip's symmetry planes Lagrange gives the full strip's answers: $sym" for
        sym in (:mirror, :ownmirror, :half)
    # Guards M21's fold with a stencil that reads ghosts: a point past the
    # mirror or the half turn's seam is folded into the reduced strip,
    # through the forest-wide mirror, a patch's own mirror face or the
    # turned glues, and its stencil there reads the ghosts the symmetry
    # fills beside the plane and the interpolated ones across the kinks.
    # The reduced strip's stored points are the full strip's to rounding,
    # so the value and its first and second physical derivatives must be
    # too, through the atlas that returns positions past the plane and
    # through the one that folds them itself. The points are off the
    # stored nodes: on a node along the plane's normal an even-`n`
    # stencil, which switches at the node, takes the upper side's points,
    # and its image the lower side's, so the derivatives along the normal
    # differ there by their interpolation error, as at a brick's mirror.
    fsr, _ = strip_set(strip_forest(sym), sym, vertexcentered(2))
    fsf, _ = strip_set(strip_forest(:full), sym, vertexcentered(2); full=true)
    xs = [(-1.9 + 3.8 * ((7j) % 31) / 31 + 0.0123,
           -0.75 + 1.5 * ((11j) % 29) / 29 + 0.0071) for j in 1:60]
    @test count(x -> x[2] < 0, xs) > 20
    @test count(x -> abs(x[1]) > 1, xs) > 20
    derivs = multi_indices(Val(2), 2)
    f = interpolate(fsf, xs, Lagrange(6); derivs=derivs, atlas=STRIP)
    atlases = sym === :mirror ? (STRIP,) : (STRIP, FoldingStrip(STRIP, sym === :half))
    for atlas in atlases
        r = interpolate(fsr, xs, Lagrange(6); derivs=derivs, atlas=atlas)
        @test maximum(abs, r.values - f.values) < 1e-10 * maximum(abs, f.values)
    end
end

@testset "A set that copies across a kinked glue refuses Lagrange, naming :interpolate" begin
    # Its ghosts across a glue are the neighbour patch's own points, off
    # this patch's grid where the maps kink: a stencil reading them would
    # differentiate a kink. The refusal must say so and name the remedy,
    # for physical points through an atlas and for `PatchPoint`s, located
    # or not; an element set's polynomial reads no ghosts and stays.
    fs = torus_lagrange_set(2, 3, 6; glue=:copy)
    @test_throws "glue = :interpolate" interpolate(fs, [(0.1, 0.2)], Lagrange(6);
                                                   atlas=KINKED)
    @test_throws "the neighbour patch's own points" interpolate(
        fs, [PatchPoint((0.5, 0.5), 2)], Lagrange(6))
    @test_throws "(glue = :copy)" interpolate(
        fs, locate(fs.forest, [PatchPoint((0.5, 0.5), 1)]), Lagrange(4))
    es = FieldSet(kinked_forest(2), 1; G=1, centering=elementcentered(2), P=3)
    @test size(interpolate(es, [(0.1, 0.2)], ElementPolynomial(); atlas=KINKED).values) ==
          (1, 1, 1)
end
