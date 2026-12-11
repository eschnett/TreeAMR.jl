# Closed blocks across a rotating seam (M22 step 7): the copies of a seam
# point are one number through the turn (rule 2, the primary the orbit's
# lexicographically greatest real position), a point on the axis is
# projected onto the turn's invariant part (rule 3), and a regrid keeps
# both.
#
# The forests and the field sets are `helpers/seam.jl`'s. What a stencil
# pass and the reductions make of a reduced domain is
# `seam_stencil_tests.jl`, split off so that each file fits the gate's
# budget in a process of its own.

@testset "Every stored copy across a seam is its level's own copy, turned: D=$D" for
        D in (2, 3)
    # Guards a seam copy filled from the wrong member of its orbit, a ghost
    # on the extension of a face plane turned the wrong way, a primary that
    # two ranks choose differently, and an axis left unprojected (M22 rules
    # 2 and 3): random data, filled, and every stored copy of a point at a
    # level that owns it is that own copy through the turn's map, `+0` for
    # a turned zero, bit for bit where the path is copies and injections:
    # a set vertex-like in the plane. A set cell-like in the plane (the
    # `z`-face) restricts a coarse copy across the seam with the turn
    # reversing its window, so there its copies agree to rounding, a few
    # ulp of the data. Quarter and half turns, refined about the axis with
    # concave corners, in 3D with the axis crossing two levels and a turned
    # face-plane row, over outer, reflecting and periodic `z`, every
    # centering symmetric in the plane, bounded and not, serially and over
    # 2 and 3 simulated ranks.
    nturned = 0
    for half in (false, true), other in (D == 2 ? (:outer,) : (:outer, :reflect_lo, :periodic)),
        C in seam_centerings(D), bounded in (false, true)
        ops = Operators(prolongation=4, restriction=4, bounded=bounded)
        forest = seam_forest(D; half=half, other=other)
        parity = other === :reflect_lo ?
                 [(EvenParity, EvenParity, EvenParity), (EvenParity, EvenParity, EvenParity),
                  (EvenParity, EvenParity, EvenParity), (EvenParity, EvenParity, OddParity)] :
                 nothing
        fs = seam_set(forest, C, half; parity=parity)
        data = randn(Xoshiro(30 + D), size(fs.work))
        fs.work .= data
        hook = boundary_by_coordinates((x, v) -> x[1] - x[2] + v)
        fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=hook)
        compared, differing, worst = seam_copies(fs, half)
        @test compared > 0
        C[1] === :vertex ? (@test differing == 0) :
                           (@test worst <= 16 * eps() * maximum(abs, fs.work))
        nturned += turned_splits(forest, staggers(fs))
        for P in (2, 3)
            sets = map(0:(P - 1)) do r
                g = seam_set(rank_forest(forest, r, P), C, half; parity=parity)
                g.work .= data[ntuple(_ -> :, D + 1)..., blockrange(g.forest)]
                g
            end
            scheds = [GhostSchedule(g, ops) for g in sets]
            bad = lockstep!(sets, scheds, CPU();
                            between=r -> apply_boundary!(sets[r], hook, scheds[r], CPU()))
            @test bad == 0
            @test all(r -> bitwise_equal(sets[r].work,
                                         fs.work[ntuple(_ -> :, D + 1)...,
                                                 blockrange(sets[r].forest)]), 1:P)
        end
    end
    D == 3 && @test nturned > 0
end

@testset "The axis is projected onto the turn's invariant part: D=$D" for D in (2, 3)
    # Guards rule 3: a point on the axis is its own image, so a scalar is
    # left alone, a turned vector's in-plane components vanish, and a
    # tensor's are averaged over the orbit, exactly and idempotently (the
    # orbit is summed in pairs a half turn apart). In 3D on a reflecting
    # `z` wall the mirror's projection and the axis's commute, bit for
    # bit, whichever runs first.
    for half in (false, true)
        forest = seam_forest(D; half=half, other=D == 3 ? :reflect_lo : :outer)
        # A scalar, a vector in the plane and the plane's symmetric tensor
        # `(Txx, Tyy, Txy)`: a quarter turn exchanges `Txx` and `Tyy` and
        # negates `Txy`; a half turn leaves all three alone.
        map_ = half ? [1, -2, -3, 4, 5, 6] : [1, -3, 2, 5, 4, -6]
        parity = D == 3 ? [ntuple(d -> d == 3 && v == 0 ? OddParity : EvenParity, 3)
                           for v in (1, 1, 1, 1, 1, 0)] : nothing
        kw = half ? (; halfturn=map_) : (; rotation=map_)
        fs = FieldSet(forest, 6; G=ghosts_for(vertexcentered(D), 4),
                      centering=vertexcentered(D), parity=parity, kw...)
        fs.work .= randn(Xoshiro(40 + D), size(fs.work))
        sched = GhostSchedule(fs, SEAM_OPS)
        hook = boundary_by_coordinates((x, v) -> 0.0)
        fill_ghosts!(fs, sched; boundary=hook)
        once = copy(fs.work)
        fill_ghosts!(fs, sched; boundary=hook)
        @test bitwise_equal(fs.work, once)
        axis = sched.axis
        @test axis !== nothing && length(axis.blocks) > 0
        ok = all(eachindex(Array(axis.blocks))) do i
            b, p = Int(axis.blocks[i]), Tuple(axis.points[i])
            u = fs.work[p..., :, b]
            half ? u[2] == 0 && u[3] == 0 :
                   u[2] == 0 && u[3] == 0 && u[4] == u[5] && u[6] == 0
        end
        @test ok
        # The projection's sum is step 7's, `(t₀ + t₂) + (t₁ + t₃)` over 4,
        # or `t₀ + t₂` over 2, bit for bit, now that the axis and stage A
        # share one kernel (M22 step 8): formed here as the step-7 kernel
        # formed it, on random data.
        A = randn(Xoshiro(42), size(fs.work))
        B = copy(A)
        run_axis!(B, fs, axis, CPU())
        col(r) = turncolumn(fs.forest, 0, r)
        @test all(eachindex(Array(axis.blocks))) do i
            b, p = Int(axis.blocks[i]), Tuple(axis.points[i])
            all(1:fs.nvars) do v
                t(r) = fs.tables.factors[v, col(r)] *
                       A[p..., r == 0 ? v : Int(fs.tables.vars[v, col(r)]), b]
                acc = t(0) + t(2)
                half || (acc += t(1) + t(3))
                isequal(B[p..., v, b], acc / (half ? 2 : 4))
            end
        end
        if D == 3
            # The two projections in either order.
            fs.work .= randn(Xoshiro(41), size(fs.work))
            start = copy(fs.work)
            TreeAMR.run_phase!(fs, sched.selfimage, CPU())
            run_axis!(fs.work, fs, axis, CPU())
            first_mirror = copy(fs.work)
            fs.work .= start
            run_axis!(fs.work, fs, axis, CPU())
            TreeAMR.run_phase!(fs, sched.selfimage, CPU())
            @test !isempty(sched.selfimage)
            @test bitwise_equal(fs.work, first_mirror)
        end
    end
    # A set whose map turns nothing (a scalar) launches no projection.
    forest = seam_forest(D)
    fs = FieldSet(forest, 1; G=1, centering=vertexcentered(D), rotation=[1])
    @test !TreeAMR.turns_variables(fs)
end

@testset "A regrid across a seam keeps the kept copies and the turn's symmetry: D=$D" for
        D in (2, 3)
    # Guards the kept-over-created pass through the turn (M22 steps 6 and
    # 7): after a regrid that refines blocks along the seam and leaves
    # their neighbours, before any fill, every created copy of a point a
    # kept block holds at the finest level equals the kept block's old
    # value through the turn, bit for bit; and a radially symmetric firing
    # pattern flags boxes whose forest is symmetric under exchanging the
    # plane's axes, for buffer 0, 1 and 2.
    for half in (false,)
        forest = seam_forest(D; half=half)
        C = vertexcentered(D)
        fs = seam_set(forest, C, half)
        fs.work .= randn(Xoshiro(50 + D), size(fs.work))
        hook = boundary_by_coordinates((x, v) -> 0.0)
        sched = GhostSchedule(fs, SEAM_OPS)
        fill_ghosts!(fs, sched; boundary=hook)
        oldfs = deepcopy(fs)
        oldleaves = copy(forest.leaves)
        # Refine the level-1 blocks on the seam faces next to the axis.
        flags = [level(k) == 1 && block_extent(forest, k)[1][1] == 0 &&
                 block_extent(forest, k)[2][2] <= 1.5 ? Refine : Keep for k in forest.leaves]
        @test regrid!(forest, fs => sched; flags=flags, boundary=hook)
        # Every own copy of a point against the old storage's copy at the
        # same real point and level, through the turn, where the old
        # copy's block is kept and is the finest holder.
        owners = Dict{Any,Dict{Int,Tuple{Int,Any}}}()
        for b in 1:nblocks(oldfs), I in CartesianIndices(ntuple(d -> 9, D))
            idx = Tuple(I) .+ oldfs.G
            x = seam_position(oldfs, b, idx)
            get!(get!(owners, x, Dict{Int,Tuple{Int,Any}}()), level(blockkey(oldfs, b)),
                 (b, idx))
        end
        ncreated = 0
        same = all(1:nblocks(fs)) do b
            k = blockkey(fs, b)
            k in oldleaves && return true
            all(CartesianIndices(ntuple(d -> 9, D))) do I
                idx = Tuple(I) .+ fs.G
                x = seam_position(fs, b, idx)
                # The point itself, and its image across the seam: a point
                # `(0, y)` is the turn of `(y, 0)`, `u(0, y) = Q u(y, 0)`,
                # and `(x, 0)` the inverse turn of `(0, x)`.
                images = [(x, 0)]
                x[1] == 0 && push!(images, (Base.setindex(Base.setindex(x, x[2], 1), 0, 2), 1))
                x[2] == 0 && push!(images, (Base.setindex(Base.setindex(x, 0, 1), x[1], 2), 3))
                all(images) do (y, r)
                    o = get(get(owners, y, Dict{Int,Tuple{Int,Any}}()), level(k), nothing)
                    o === nothing && return true
                    ob, oidx = o
                    blockkey(oldfs, ob) in forest.leaves || return true
                    ncreated += 1
                    all(1:fs.nvars) do v
                        c = turncolumn(fs.forest, 0, r)
                        σ = r == 0 ? v : Int(fs.tables.vars[v, c])
                        f = fs.tables.factors[v, c]
                        want = r == 0 ? oldfs.work[oidx..., v, ob] :
                               f * oldfs.work[oidx..., σ, ob] + 0.0
                        reinterpret(UInt64, fs.work[idx..., v, b]) == reinterpret(UInt64, want)
                    end
                end
            end
        end
        @test same && ncreated > 0
    end
    # The flags of a radially symmetric pattern, and the regridded forests.
    for buffer in (0, 1, 2)
        forest = Forest(ntuple(d -> d <= 2 ? 4 : 2, D); N=8, rotating=(1, 2),
                        extents=ntuple(d -> (0.0, d <= 2 ? 4.0 : 2.0), D))
        for round in 1:2
            fs = FieldSet(forest, 1; G=1, centering=vertexcentered(D), rotation=[1])
            fill_by_coordinates!((x, v) -> x[1]^2 + x[2]^2, fs)
            boxes = firing_boxes((w, idx, b, x) -> 1.5 < w[idx..., 1, b] < 4.5, fs)
            flags = [n == 0 ? Keep : (level(forest.leaves[b]) < 2 ? Refine : Keep, box)
                     for (b, (n, box)) in enumerate(boxes)]
            regrid!(forest, (fs => nothing,); flags=flags, buffer=buffer)
            swapped = Set(map(k -> (block_extent(forest, k)[2], block_extent(forest, k)[1],
                                    block_extent(forest, k)[3:end]...), forest.leaves))
            @test swapped == Set(map(k -> block_extent(forest, k), forest.leaves))
        end
        @test maxlevel(forest) == 2
    end
end

@testset "A pair's unify! projects the wall plane before the seam reads it, in either order" begin
    # Guards the order of a pair's stages in `unify!` (M22): a member's
    # seam copies on a reflecting wall plane take its partner's primaries
    # through the turn, so stage P must have projected both members before
    # stage 0 of either reads them, as the paired fill does; otherwise the
    # member unified first copies its partner's unprojected values, and
    # the result depends on which member is `a`. An edge-centered pair on
    # a quadrant with a reflecting low `z` wall, its variable odd in `z`,
    # with random values on the wall plane.
    forest = seam_forest(3; other=:reflect_lo)
    parity = [(EvenParity, EvenParity, OddParity)]
    fa = FieldSet(forest, 1; G=2, centering=(:vertex, :cell, :vertex), rotation=(-1,),
                  parity=parity)
    fb = FieldSet(forest, 1; G=2, centering=(:cell, :vertex, :vertex), rotation=(1,),
                  parity=parity)
    sa, sb = GhostSchedule(fa, SEAM_OPS), GhostSchedule(fb, SEAM_OPS)
    @test !isempty(sa.selfimage) && !isempty(sb.selfimage)
    start = (randn(Xoshiro(60), size(fa.work)), randn(Xoshiro(61), size(fb.work)))
    own(fs) = ntuple(d -> (fs.G[d] + 1):(fs.G[d] + forest.N + staggers(fs)[d]), 3)
    function onwall(fs)
        vals = Float64[]
        for b in 1:nblocks(fs), I in CartesianIndices(own(fs))
            coordinates(fs, b, Tuple(I))[3] == 0 && push!(vals, fs.work[I, 1, b])
        end
        return vals
    end
    reset!() = (fa.work .= start[1]; fb.work .= start[2])
    # Both orders of the pair, working arrays.
    reset!()
    unify!(RotationPair(fa, fb), (sa, sb))
    ab = (copy(fa.work), copy(fb.work))
    @test all(iszero, onwall(fa)) && all(iszero, onwall(fb))
    @test !isempty(onwall(fa))
    unify!(RotationPair(fa, fb), (sa, sb))
    @test bitwise_equal(fa.work, ab[1]) && bitwise_equal(fb.work, ab[2])
    reset!()
    unify!(RotationPair(fb, fa), (sb, sa))
    @test bitwise_equal(fa.work, ab[1]) && bitwise_equal(fb.work, ab[2])
    # The state form, both orders, against the working arrays' own points.
    ownof(fs, A) = [A[I, 1, b] for b in 1:nblocks(fs) for I in CartesianIndices(own(fs))]
    for (x, y, sx, sy) in ((fa, fb, sa, sb), (fb, fa, sb, sa))
        reset!()
        v = gather!(statevector((x, y)), (x, y))
        unify!(v, RotationPair(x, y), (sx, sy))
        scatter!((x, y), v)
        @test ownof(fa, fa.work) == ownof(fa, ab[1]) && ownof(fb, fb.work) == ownof(fb, ab[2])
    end
    # And the paired fill leaves the same own points.
    reset!()
    hook = boundary_by_coordinates((x, v) -> 0.0)
    fill_ghosts!(RotationPair(fa, fb), (sa, sb); boundary=hook)
    @test bitwise_equal(ownof(fa, fa.work), ownof(fa, ab[1]))
    @test bitwise_equal(ownof(fb, fb.work), ownof(fb, ab[2]))
end
