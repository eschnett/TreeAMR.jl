# Point interpolation over a distributed forest (M7, step 5).
#
# `interpolate` is collective there: each rank passes its own points,
# which are located on the host, routed to the rank that owns their
# block, evaluated by the serial kernel with the block offset, and routed
# back into the caller's order. The claim is that every value and flag is
# the serial one bit for bit, whatever the partition, so the reference is
# a serial `interpolate` over the whole point list, and each simulated
# rank must reproduce its own slice of it. The ranks run as tasks over
# `regrid_exchange_tests.jl`'s rendezvous communicator, whose `alltoallv`
# is defined there; the helpers come from `interpolate_tests.jl` and
# `exchange_tests.jl`.

# Points that probe what routing could get wrong: random ones over the
# domain and, along a periodic dimension, up to half a period beyond it
# (wrapped, perhaps onto another rank's block), and beyond a reflecting
# face (mirrored); every leaf's lower corner, which puts a point on the
# first block of every rank, i.e. on a rank boundary; and the domain's
# corners.
function routing_points(rng, forest::Forest{D}; nrandom=120) where {D}
    lo = ntuple(d -> Float64(forest.extents[d][1]), D)
    hi = ntuple(d -> Float64(forest.extents[d][2]), D)
    w = hi .- lo
    walls = TreeAMR.reflecting_faces(forest)
    below(d) = forest.periodic[d] || walls[d][1] ? w[d] / 2 : 0.0
    above(d) = forest.periodic[d] || walls[d][2] ? w[d] / 2 : 0.0
    xs = NTuple{D,Float64}[ntuple(d -> lo[d] - below(d) +
                                       (w[d] + below(d) + above(d)) * rand(rng), D)
                           for _ in 1:nrandom]
    for k in forest.leaves
        push!(xs, ntuple(d -> Float64(block_extent(forest, k)[d][1]), D))
    end
    push!(xs, hi, lo)
    return xs
end

# An uneven split of `1:n` over `P` ranks, rank 1 always empty.
function uneven_parts(n, P)
    weights = [(2, 0, 5, 1, 3)[r % 5 + 1] for r in 0:(P - 1)]
    cuts = [0; round.(Int, n .* cumsum(weights) ./ sum(weights))]
    return [(cuts[r] + 1):cuts[r + 1] for r in 1:P]
end

@testset "A distributed interpolate is the serial one, point for point: D=$D, $kinds, $(nameof(T))" for
        (D, kinds, C, T, Ps) in
        ((1, (:reflect_lo,), cellcentered(1), Float64, (2, 3)),
         (1, (:periodic,), vertexcentered(1), Float64, (:empty,)),
         (2, (:reflect_both, :periodic), vertexcentered(2), Float64, (3,)),
         (2, (:outer, :outer), cellcentered(2), Float64, (5,)),
         (2, (:reflect_hi, :outer), facecentered(2, 1), Float32, (3,)),
         (3, (:reflect_lo, :outer, :periodic), cellcentered(3), Float64, (4,)))
    # A point routed to the wrong rank, evaluated on the wrong local block,
    # or put back in the wrong slot gives a wrong value; one evaluated from
    # other inputs than the serial kernel's gives one that differs in the
    # last bit. Random data over every stored point, ghosts included, so
    # no smooth field hides either.
    serial = faces_forest(kinds; N=D == 3 ? 6 : 8)
    walls = any(d -> any(TreeAMR.reflecting_faces(serial)[d]), 1:D)
    parity = walls ? EXCHANGE_PARITY : nothing
    G = ghosts_for(C, 4)
    sfs = FieldSet{T}(serial, 3; G=G, centering=C, parity=parity)
    data = T.(rand(MersenneTwister(D), size(sfs.work)...) .- 0.5)
    copyto!(sfs.work, data)
    xs = routing_points(Xoshiro(30 + D), serial)
    mid = ntuple(d -> (serial.extents[d][1] + serial.extents[d][2]) / 2, D)
    ball = Ellipsoid(mid, ntuple(d -> 0.3, D))
    basis = Lagrange(4)
    derivs = (gradient_derivs(D)..., hessian_derivs(D)...)
    full = interpolate(sfs, xs, basis; derivs=derivs, vars=[3, 1], exclude=ball)
    plain = interpolate(sfs, xs, basis)
    @test 0 < count(full.excluded) < length(xs)
    for P in Ps
        P = P === :empty ? nleaves(serial) + 2 : P      # ranks without blocks
        parts = uneven_parts(length(xs), P)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            fs = FieldSet{T}(forest, 3; G=G, centering=C, parity=parity)
            copyto!(fs.work, data[ntuple(_ -> :, D + 1)..., blockrange(forest)])
            mine = xs[parts[r]]
            a = interpolate(fs, mine, basis; derivs=derivs, vars=[3, 1], exclude=ball)
            b = interpolate(fs, mine, basis)
            # Into caller-supplied outputs, over the points as SVector-like
            # vectors rather than tuples.
            vals = fill(T(NaN), 3, length(derivs), length(mine))
            exc = fill(true, length(mine))
            interpolate!(vals, exc, fs, [collect(x) for x in mine], basis; derivs=derivs,
                         vars=1:3)
            (a, b, vals, exc, nblocks(fs))
        end
        P > nleaves(serial) && @test any(res -> res[5] == 0, results)
        @test isempty(parts[2]) && size(results[2][1].values) == (2, length(derivs), 0)
        for (r, (a, b, vals, exc, _)) in enumerate(results)
            js = parts[r]
            @test bitwise_equal(a.values, full.values[:, :, js])
            @test a.excluded == full.excluded[js]
            @test bitwise_equal(b.values, plain.values[:, :, js])
            @test !any(b.excluded)
            ref = interpolate(sfs, xs[js], basis; derivs=derivs)
            @test bitwise_equal(vals, ref.values)
            @test !any(exc)
        end
    end
end

@testset "A distributed interpolate refuses on every rank what any rank refuses" begin
    # A rank that threw while the others went on would leave them waiting
    # in the routing: an outside point, an argument only some ranks' checks
    # refuse, arguments that differ between ranks, and a forest mutated on
    # one rank must each be refused on every rank, before anything is sent.
    f, _ = tensorpoly(2, 2)
    serial = interp_forest(2)
    P = 3
    function attempt(make; mutate=(forest, r) -> nothing)
        comms = gather_ranks(P)
        return on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, extents=serial.extents,
                            leaves=serial.leaves, comm=comms[r])
            mutate(forest, r)
            fs = FieldSet(forest, 2; G=2)
            try
                make(fs, r)
                ""
            catch err
                err isa ArgumentError || rethrow()
                err.msg
            end
        end
    end
    inside = [(0.1, 0.2), (-0.7, 0.4)]
    # An outside point on rank 1 only: it names its own point, the others
    # name rank 1's.
    msgs = attempt((fs, r) -> interpolate(fs, r == 2 ? [inside; [(1.5, 0.0)]] : inside,
                                          Lagrange(4)))
    @test all(!isempty, msgs)
    @test startswith(msgs[2], "point 3, (1.5, 0.0), is outside the domain")
    @test occursin("rank(s) 1 of 3 passed a point outside the domain, so it is refused " *
                   "on every rank", msgs[2])
    for r in (1, 3)
        @test occursin("this one (rank $(r - 1)) included", msgs[r])
        @test occursin("On rank 1, point 3, (1.5, 0.0), is outside the domain", msgs[r])
    end
    # Outside points on ranks 0 and 2, rank 1 passing none at all.
    points = ([(NaN, 0.0)], NTuple{2,Float64}[], [(0.1, 0.2), (0.0, -9.0)])
    msgs = attempt((fs, r) -> interpolate(fs, points[r], Lagrange(4)))
    @test startswith(msgs[1], "point 1, (NaN, 0.0)")
    @test startswith(msgs[3], "point 2, (0.0, -9.0)")
    @test occursin("rank(s) 0, 2 of 3", msgs[3])
    @test occursin("On rank 0, point 1, (NaN, 0.0)", msgs[2])
    # An argument only rank 0's checks refuse, through `interpolate`.
    msgs = attempt((fs, r) -> interpolate(fs, inside, Lagrange(4);
                                          derivs=r == 1 ? ((3, 0),) : ((0, 0),)))
    @test occursin("up to second order", msgs[1])
    @test all(r -> occursin("interpolate was refused on rank(s) 0 of 3", msgs[r]), 2:3)
    # Arguments that differ: the variables on rank 2, the region on rank 1.
    msgs = attempt((fs, r) -> interpolate(fs, inside, Lagrange(4); vars=r == 3 ? [2] : [1]))
    @test all(m -> occursin("different layout on rank(s) 2", m) &&
                   occursin("for interpolate, the basis", m), msgs)
    msgs = attempt((fs, r) -> interpolate(fs, inside, Lagrange(4);
                                          exclude=r == 2 ? Ellipsoid((0, 0), (1, 1)) :
                                                  nothing))
    @test all(m -> occursin("different layout on rank(s) 1", m), msgs)
    # A forest refined on rank 2 only.
    msgs = attempt((fs, r) -> interpolate(fs, inside, Lagrange(4));
                   mutate=(forest, r) -> r == 3 && (refine!(forest, [forest.leaves[end]]);
                                                    balance!(forest)))
    @test all(m -> startswith(m, "the forest differs between ranks, so interpolate is " *
                                 "refused on every rank"), msgs)
end

# --- Rotating seams (M12) ---------------------------------------------------

# Points over the whole plane of a quadrant `[0, 2]^2`, three quarters of
# them beyond the seam, turned back by one, two or three quarter turns;
# and the turned images of every leaf's lower corner, which put a point
# on the first block of every rank seen through each turn. The third
# dimension runs half its length beyond a reflecting or periodic face.
function seam_points(rng, forest::Forest{D}; nrandom=160) where {D}
    turn(x, r) = r == 0 ? x : turn(Base.setindex(Base.setindex(x, -x[2], 1), x[1], 2),
                                   r - 1)
    third(t) = D == 2 ? () :
               (forest.periodic[3] || TreeAMR.reflecting_faces(forest)[3][1] ?
                3.0 * t - 1.0 : 2.0 * t,)
    xs = NTuple{D,Float64}[(4.0 * rand(rng) - 2.0, 4.0 * rand(rng) - 2.0,
                            third(rand(rng))...) for _ in 1:nrandom]
    for (i, k) in enumerate(forest.leaves)
        corner = ntuple(d -> Float64(block_extent(forest, k)[d][1]), D)
        push!(xs, turn(corner, i % 4))
    end
    return xs
end

@testset "A distributed interpolate through a rotating seam is the serial one: D=$D" for
        D in (2, 3)
    # Routing turns a point beyond the seam back into the quadrant on the
    # host, to find its owner, and the owner's kernel turns it again to
    # evaluate it; a rank that turned it otherwise, or another rank's
    # point routed to the preimage's owner and answered unturned, gives a
    # wrong value or a wrong sign. Random data over every stored point;
    # every value and first derivative, bit for bit, over 3 ranks and
    # more ranks than leaves.
    other = D == 3 ? :reflect_lo : :outer
    serial = rotating_forest(Val(D); rotating=(1, 2), other=other, N=D == 3 ? 6 : 8)
    layout = rotating_exchange_layouts(D, other)[2]           # vertex-centered
    sfs = rotating_set(serial, layout)
    data = rand(MersenneTwister(40 + D), size(sfs.work)...) .- 0.5
    copyto!(sfs.work, data)
    xs = seam_points(Xoshiro(41 + D), serial)
    basis = Lagrange(4)
    derivs = gradient_derivs(D)
    full = interpolate(sfs, xs, basis; derivs=derivs, vars=[3, 1, 2])
    nturned = count(x -> x[1] < 0 || x[2] < 0, xs)
    @test nturned > length(xs) ÷ 2
    for P in (3, nleaves(serial) + 2)
        parts = uneven_parts(length(xs), P)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            fs = rotating_set(forest, layout)
            copyto!(fs.work, data[ntuple(_ -> :, D + 1)..., blockrange(forest)])
            (interpolate(fs, xs[parts[r]], basis; derivs=derivs, vars=[3, 1, 2]),
             nblocks(fs))
        end
        P > nleaves(serial) && @test any(res -> res[2] == 0, results)
        for (r, (a, _)) in enumerate(results)
            @test bitwise_equal(a.values, full.values[:, :, parts[r]])
            @test !any(a.excluded)
        end
    end
end

@testset "A point beyond the seam of a set that turns into its partner is refused on every rank" begin
    # The value there is the partner's, which `interpolate` does not read.
    # The host marks such a point when it locates it, before anything is
    # routed, so a point on one rank only must be refused on every rank
    # together — the others waiting in the routing would hang — the rank
    # that passed it with its own reason and the others naming it.
    serial = rotating_forest(Val(2); rotating=(1, 2))
    layout = rotating_exchange_layouts(2, :outer)[3]          # B_x, alone
    P = 3
    comms = gather_ranks(P)
    msgs = on_ranks(P) do r
        forest = Forest(serial.roots; N=serial.N, extents=serial.extents,
                        rotating=(1, 2), leaves=serial.leaves, comm=comms[r])
        fs = rotating_set(forest, layout)
        try
            interpolate(fs, r == 2 ? [(0.5, 0.5), (-0.5, 0.7)] : [(1.5, 0.25)],
                        Lagrange(4))
            ""
        catch err
            err isa ArgumentError || rethrow()
            err.msg
        end
    end
    @test startswith(msgs[2], "point 2, (-0.5, 0.7), lies 1 quarter turn(s) away across " *
                              "the rotating seam (1, 2)")
    @test occursin("rank(s) 1 of 3 passed a point outside the domain", msgs[2])
    for r in (1, 3)
        @test occursin("this one (rank $(r - 1)) included", msgs[r])
        @test occursin("On rank 1, point 2, (-0.5, 0.7), lies 1 quarter turn(s) away",
                       msgs[r])
    end
end

@testset "A distributed interpolate through a half-turn seam is the serial one: D=$D" for
        D in (2, 3)
    # Routing turns a point beyond the seam back about the centre line on
    # the host, to find its owner, and the owner's kernel turns it again;
    # a rank that turned it otherwise gives a wrong value or sign. Random
    # data over every stored point; every value and first derivative, bit
    # for bit, over 3 ranks and more ranks than leaves.
    other = D == 3 ? :reflect_lo : :outer
    serial = halfturn_forest(Val(D); plane=(1, 2), other=other, N=D == 3 ? 6 : 8)
    layout = halfturn_exchange_layouts(D, other)[2]           # vertex-centered
    sfs = halfturn_set(serial, layout)
    data = rand(MersenneTwister(50 + D), size(sfs.work)...) .- 0.5
    copyto!(sfs.work, data)
    rng = Xoshiro(51 + D)
    third(t) = D == 2 ? () : (3.0 * t - 1.0,)
    xs = NTuple{D,Float64}[(3.9 * rand(rng) - 1.95, 3.9 * rand(rng) - 1.95,
                            third(rand(rng))...) for _ in 1:200]
    basis = Lagrange(4)
    derivs = gradient_derivs(D)
    full = interpolate(sfs, xs, basis; derivs=derivs, vars=[3, 1, 2])
    @test count(x -> x[1] < 0, xs) > length(xs) ÷ 4
    for P in (3, nleaves(serial) + 2)
        parts = uneven_parts(length(xs), P)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            fs = halfturn_set(forest, layout)
            copyto!(fs.work, data[ntuple(_ -> :, D + 1)..., blockrange(forest)])
            (interpolate(fs, xs[parts[r]], basis; derivs=derivs, vars=[3, 1, 2]),
             nblocks(fs))
        end
        P > nleaves(serial) && @test any(res -> res[2] == 0, results)
        for (r, (a, _)) in enumerate(results)
            @test bitwise_equal(a.values, full.values[:, :, parts[r]])
            @test !any(a.excluded)
        end
    end
end

# --- M19: located batches over a distributed forest ---------------------------

# The forest `serial` as rank `r` holds it over `comms`, brick or patches.
function located_rank_forest(serial::Forest{D,T}, comms, r) where {D,T}
    kw = TreeAMR.patch_keywords(serial)
    kw === nothing && return Forest{T}(serial.roots; N=serial.N, periodic=serial.periodic,
                                       reflecting=TreeAMR.reflecting_faces(serial),
                                       outflow=TreeAMR.outflow_faces(serial),
                                       extents=serial.extents, leaves=serial.leaves,
                                       comm=comms[r])
    # A turn's plane (M21), beside the patches.
    turn = haskey(kw, :rotating) ? (rotating=kw.rotating,) :
           haskey(kw, :halfturn) ? (halfturn=kw.halfturn,) : (;)
    return Forest{T}(kw.patches; N=serial.N, glue=kw.glue,
                     reflecting=TreeAMR.reflecting_faces(serial),
                     outflow=TreeAMR.outflow_faces(serial), leaves=serial.leaves,
                     comm=comms[r], turn...)
end

@testset "A distributed located batch is the serial one, point for point: $name" for
        (name, serial, make, points, atlas, basis, Ps) in (
            ("element set, a wall, :mark", faces_forest((:reflect_lo, :outer); N=6),
             f -> FieldSet(f, 2; G=1, centering=elementcentered(2), P=2,
                           parity=[(EvenParity, NoParity), (OddParity, NoParity)]),
             rng -> [[(-1 + 3.5rand(rng), 2rand(rng)) for _ in 1:150]; [(9.0, 0.5)]],
             nothing, ElementPolynomial(), (2, 3)),
            ("Lagrange through locate", interp_forest(2),
             f -> FieldSet(f, 2; G=2),
             rng -> [(2rand(rng) - 1, 2rand(rng) - 1) for _ in 1:150],
             nothing, Lagrange(4), (3, 5)),
            ("PatchPoints on the annulus", patch_ring(4, (2, 1)),
             f -> FieldSet(f, 2; G=1, centering=elementcentered(2), P=1),
             rng -> [PatchPoint((2rand(rng), rand(rng)), rand(rng, 1:4)) for _ in 1:150],
             nothing, ElementPolynomial(), (3,)),
            ("an atlas on the annulus", patch_ring(4, (2, 1)),
             f -> FieldSet(f, 2; G=1, centering=elementcentered(2), P=1),
             rng -> [[TreeAMR.chart_map(PolarAtlas(), (2rand(rng), rand(rng)),
                                        rand(rng, 1:4)) for _ in 1:150]; [(0.1, 0.1)]],
             PolarAtlas(), ElementPolynomial(), (2, 3)),
            ("a sinh atlas, second derivatives", interp_forest(2; N=6),
             f -> FieldSet(f, 2; G=1, centering=elementcentered(2), P=2),
             rng -> [TreeAMR.chart_map(SinhAtlas{2}(), (2rand(rng) - 1, 2rand(rng) - 1), 1)
                     for _ in 1:150],
             SinhAtlas{2}(), ElementPolynomial(), (3,)),
            # M21: points past a symmetry plane, folded through the patches'
            # own faces and turned glues on every rank alike.
            ("past the strip's own mirror", strip_forest(:ownmirror),
             f -> FieldSet(f, 2; G=1, centering=elementcentered(2), P=3,
                           strip_keywords(Val(:mirror))...),
             rng -> [(3.8rand(rng) - 1.9, 1.5rand(rng) - 0.75) for _ in 1:150],
             STRIP, ElementPolynomial(), (2, 3)),
            ("past the strip's half turn", strip_forest(:half),
             f -> FieldSet(f, 3; G=1, centering=elementcentered(2), P=3,
                           strip_keywords(Val(:half))...),
             rng -> [(3.8rand(rng) - 1.9, 1.5rand(rng) - 0.75) for _ in 1:150],
             STRIP, ElementPolynomial(), (2, 3)))
    # A point routed to the wrong rank, evaluated on the wrong local block,
    # put back in the wrong slot, or mapped through the chain rule on the
    # wrong rank gives a wrong value; one evaluated from other inputs than
    # the serial kernel's differs in the last bit. Random data, so no
    # smooth field hides either.
    sfs = make(serial)
    data = rand(MersenneTwister(7), size(sfs.work)...) .- 0.5
    copyto!(sfs.work, data)
    xs = points(Xoshiro(41))
    D = length(serial.roots)
    derivs = TreeAMR.ispatched(serial) ? gradient_derivs(D) : multi_indices(Val(D), 2)
    # In the ring, not its hole, for the polar atlas, whose region is physical.
    mid = atlas isa PolarAtlas ? (1.3, 0.4) : ntuple(d -> 0.2, D)
    region = Ellipsoid(mid, ntuple(_ -> 0.4, D))
    kw = (; derivs=derivs, exclude=region)
    full = interpolate(sfs, locate(serial, xs; atlas=atlas, outside=:mark), basis; kw...)
    @test 0 < count(full.excluded) < length(xs)
    for P in Ps
        parts = uneven_parts(length(xs), P)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = located_rank_forest(serial, comms, r)
            fs = make(forest)
            copyto!(fs.work, data[ntuple(_ -> :, D + 1)..., blockrange(forest)])
            pts = locate(forest, xs[parts[r]]; atlas=atlas, outside=:mark)
            a = interpolate(fs, pts, basis; kw...)
            # Again at the same location, a value alone: the routing is kept.
            b = interpolate(fs, pts, basis; vars=[2])
            (a, b, Array(positions(pts)))
        end
        for (r, (a, b, xp)) in enumerate(results)
            js = parts[r]
            @test bitwise_equal(a.values, full.values[:, :, js])
            @test a.excluded == full.excluded[js]
            @test a.inside == full.inside[js]
            @test bitwise_equal(b.values, full.values[[2], 1:1, js])
        end
    end
end

@testset "Over simulated ranks Lagrange reads the ghosts the glue's fill left: $name" for
        (name, serial, atlas, makefilled, points, Ps) in (
            ("the kinked torus", kinked_forest(2), KINKED,
             forest -> begin
                 fs = kinked_set(forest)
                 sched = GhostSchedule(fs, KINKED_OPS; atlas=KINKED)
                 fill_from_owned!(fs, sched,
                                  (ξ, p) -> kinked_wave(KINKED, TreeAMR.chart_map(KINKED, ξ, p)))
             end,
             rng -> [(0.5 * (2rand(rng) - 1) + (rand(rng) < 0.5 ? 0.0 : -1.0), rand(rng))
                     for _ in 1:120], (2, 3)),
            ("the strip's own mirror", strip_forest(:ownmirror), STRIP,
             forest -> first(strip_set(forest, :ownmirror, vertexcentered(2))),
             rng -> [(3.8rand(rng) - 1.9, 1.5rand(rng) - 0.75) for _ in 1:120], (2, 3)),
            ("the strip's half turn", strip_forest(:half), STRIP,
             forest -> first(strip_set(forest, :half, vertexcentered(2))),
             rng -> [(3.8rand(rng) - 1.9, 1.5rand(rng) - 0.75) for _ in 1:120], (3,)),
            ("the seven-patch ball", ball_forest(seven_ball(2, 1)), seven_ball(2, 1),
             forest -> begin
                 ball = seven_ball(2, 1)
                 f(ξ, p) = sin(sum(TreeAMR.chart_map(ball, ξ, p)))
                 fs = ball_set(forest)
                 fill_from_owned!(fs, GhostSchedule(fs, BALL_OPS; atlas=ball), f;
                                  boundary=ball_hook(f))
             end,
             rng -> [(1.0, 1.0, 1.0) .+ 0.3 .* (2 .* (rand(rng), rand(rng), rand(rng)) .- 1)
                     for _ in 1:60], (3,)))
    # Guards the routed evaluation of a set interpolated across its glues
    # (M20): each rank fills its blocks' ghosts — the interpolated ones
    # across a glue, some evaluated on another rank, and those a symmetry
    # fills beside it — and a point's stencil, read on the rank that owns
    # its block, must see what the serial fill left there. A rank that read
    # a ghost before its glue round, or another rank's block, differs from
    # the serial answer; the value and the physical gradient, through the
    # atlas, must be the serial ones bit for bit.
    sfs = makefilled(serial)
    xs = points(Xoshiro(23))
    D = length(first(xs))
    derivs = gradient_derivs(D)
    full = interpolate(sfs, locate(serial, xs; atlas=atlas), Lagrange(6); derivs=derivs)
    for P in Ps
        parts = uneven_parts(length(xs), P)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = located_rank_forest(serial, comms, r)
            fs = makefilled(forest)
            interpolate(fs, locate(forest, xs[parts[r]]; atlas=atlas), Lagrange(6);
                        derivs=derivs)
        end
        for (r, a) in enumerate(results)
            @test bitwise_equal(a.values, full.values[:, :, parts[r]])
        end
    end
end

@testset "A distributed element lattice is each rank's own blocks', with no messages" begin
    # The lattice names this rank's blocks by global leaf; evaluated with
    # the wrong block offset it would read another block, or out of range.
    serial = faces_forest((:outer, :outer); N=6)
    sfs = FieldSet(serial, 1; G=1, centering=elementcentered(2), P=2)
    data = rand(MersenneTwister(9), size(sfs.work)...)
    copyto!(sfs.work, data)
    full = interpolate(sfs, element_lattice(sfs, 2), ElementPolynomial();
                       derivs=gradient_derivs(2))
    P = 3
    comms = gather_ranks(P)
    per = (serial.N ÷ 3 * 2)^2
    results = on_ranks(P) do r
        forest = located_rank_forest(serial, comms, r)
        fs = FieldSet(forest, 1; G=1, centering=elementcentered(2), P=2)
        copyto!(fs.work, data[:, :, :, blockrange(forest)])
        (interpolate(fs, element_lattice(fs, 2), ElementPolynomial();
                     derivs=gradient_derivs(2)), blockrange(forest))
    end
    for (a, range) in results
        js = ((first(range) - 1) * per + 1):(last(range) * per)
        @test bitwise_equal(a.values, full.values[:, :, js])
    end
end

@testset "A distributed locate refuses on every rank what any rank refuses" begin
    # A rank that threw while the others went on would leave them waiting
    # in the routing: an outside point, a broken atlas, an argument that
    # differs between ranks must each be refused everywhere, before
    # anything is sent.
    serial = interp_forest(2)
    P = 3
    function attempt(make)
        comms = gather_ranks(P)
        return on_ranks(P) do r
            forest = located_rank_forest(serial, comms, r)
            try
                make(forest, r)
                ""
            catch err
                err isa ArgumentError || rethrow()
                err.msg
            end
        end
    end
    msgs = attempt((f, r) -> locate(f, r == 2 ? [(0.1, 0.1), (5.0, 0.0)] : [(0.1, 0.2)]))
    @test occursin("point 2, (5.0, 0.0), is outside the domain", msgs[2])
    @test occursin("refused on every rank", msgs[2])
    @test all(m -> occursin("since rank(s) 1 of 3 refused a point", m), msgs[[1, 3]])
    msgs = attempt((f, r) -> locate(f, r == 3 ? [(5.0, 0.2)] : [(0.1, 0.2)];
                                    atlas=IdentityAtlas{2}()))
    @test occursin("broke its contract", msgs[3])
    @test all(m -> occursin("since rank(s) 2 of 3", m), msgs[1:2])
    msgs = attempt((f, r) -> locate(f, [(0.1, 0.2)]; outside=r == 1 ? :error : :mark))
    @test all(m -> occursin("locate was called for a different layout", m), msgs)
    msgs = attempt((f, r) -> locate(f, [(0.1, 0.2)]; outside=r == 1 ? :clamp : :mark))
    @test occursin("outside must be :error", msgs[1])
    @test all(m -> occursin("locate was refused on rank(s) 0", m), msgs[2:3])
    # And the evaluation refuses together too: a basis on one rank only.
    msgs = attempt() do f, r
        fs = FieldSet(f, 2; G=2)
        interpolate(fs, locate(f, [(0.1, 0.2)]), r == 2 ? Lagrange(2) : Lagrange(4))
    end
    @test all(m -> occursin("interpolate was called for a different layout", m), msgs)
end
