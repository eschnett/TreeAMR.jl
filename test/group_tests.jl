# Groups of field sets that the forest's maps carry onto each other (M25):
# the edge sets of a one-form along a patch's chart axes, the face sets of
# a flux, which a glue that exchanges two axes carries onto each other.
# This file checks what a group is — its refusals, its tables, its
# layouts, and a RotationPair as a group of two — and its fill: copied and
# interpolated on the brick cut in two with every axis map of
# PATCH_LAYOUTS, the first layout in the quick tier and the rest in the
# gate tier, and over simulated ranks in the gate tier.

# The two-patch forest "2D swapped" of PATCH_LAYOUTS: the second patch's
# axes are the first's exchanged, so the glue carries chart axis 1 onto
# chart axis 2, and an edge set staggered along one onto the other's.
function swapped_forest()
    forest, _ = laid_out((4, 3), ((1, 2), (2, 1)))
    return forest
end

# The edge sets of a chart one-form on `forest`, each its own component.
function chart_edges(forest; G=1, glue=:copy, T=Float64)
    A = TensorField(:A, 1; basis=:chart)
    wx = FieldSet{T}(forest, 1; G=G, centering=edgecentered(2, 1), components=[A[1]],
                     glue=glue)
    wy = FieldSet{T}(forest, 1; G=G, centering=edgecentered(2, 2), components=[A[2]],
                     glue=glue)
    return A, wx, wy
end

# The map a glue entry applies, and its column in the forest's catalogue.
function glue_column(forest, p, d, s)
    e = forest.conn.glue[TreeAMR.glue_slot(p, d, s, 2)]
    M = TreeAMR.MapPair(TreeAMR.gather_map(e.perm, e.flip),
                        TreeAMR.turn_map(forest, e.turn))
    return TreeAMR.mapindex(TreeAMR.map_catalogue(forest), M)
end

@testset "A glue that exchanges axes carries a chart edge set onto its partner" begin
    # Guards the group's tables and its schedules: a target of the x-edge
    # set across the glue must read the y-edge set, with the sign of the
    # axis map, or the one-form's ghosts there take the wrong component;
    # and a member's schedule must be built for the group, whose layouts
    # the glue carries onto each other, though the member's alone it does
    # not.
    forest = swapped_forest()
    A, wx, wy = chart_edges(forest)
    group = SetGroup(wx, wy)
    @test length(group) == 2 && group.sets === (wx, wy)
    col = glue_column(forest, 1, 1, 2)
    @test col != 1
    for (m, n) in ((1, 2), (2, 1))
        t = group.tables[m]
        @test t.member[col] == n
        @test t.vars[1, col] == 1
        @test abs(t.factors[1, col]) == 1
        @test t.scaled[col]
        @test t.member[1] == m && t.factors[1, 1] == 1 && !t.scaled[1]
    end
    # The x-edge set alone turns into nothing of its own across the glue.
    @test wx.tables.member[col] == 0
    @test_throws "SetGroup" GhostSchedule(wx, PATCH_OPS)
    schedules = GhostSchedule(group, PATCH_OPS)
    @test schedules isa Tuple{GhostSchedule,GhostSchedule}
    @test schedules[1].centering == wx.centering && schedules[2].centering == wy.centering
    # A cell-centered one-form holds both components and turns into itself,
    # alone, as before M25.
    v = FieldSet(forest, 2; G=1, components=[A[1], A[2]])
    @test v.tables.member[col] == 1
    @test GhostSchedule(v, PATCH_OPS) isa GhostSchedule
end

@testset "A SetGroup is refused where its members cannot be filled together, with the reason" begin
    # Guards every check of the constructor: each refusal names what is
    # wrong, so that a group that would fill wrongly, or not at all, never
    # reaches a schedule.
    forest = swapped_forest()
    A, wx, wy = chart_edges(forest)
    @test_throws "at least one field set" SetGroup()
    @test_throws "member 1 and member 2" SetGroup(wx, wx)
    _, ox, oy = chart_edges(swapped_forest())
    @test_throws "another forest" SetGroup(wx, oy)
    _, fx, fy = chart_edges(forest; T=Float32)
    @test_throws "stores Float32" SetGroup(wx, fy)
    _, ix, iy = chart_edges(forest; glue=:interpolate)
    @test_throws "fill across it the same way" SetGroup(wx, iy)
    S = TensorField(:S, 1)
    kx = FieldSet(forest, 1; G=1, centering=edgecentered(2, 1))
    @test_throws "only components name" SetGroup(kx, wy)
    twice = FieldSet(forest, 1; G=1, centering=edgecentered(2, 2), components=[A[1]])
    @test_throws "A[1] is held by members 1 and 2" SetGroup(wx, twice)
    # Not closed: the glue carries `A[1]` onto `A[2]`, which no member holds.
    @test_throws "which no member of the group holds" SetGroup(wx)
    # Not closed either: the images of one member's components in two.
    B = TensorField(:B, 1; basis=:chart)
    C = TensorField(:C, 1; basis=:chart)
    ab = FieldSet(forest, 2; G=1, centering=edgecentered(2, 1), components=[A[1], B[1]])
    ac = FieldSet(forest, 2; G=1, centering=edgecentered(2, 2), components=[A[2], C[1]])
    bc = FieldSet(forest, 2; G=1, centering=edgecentered(2, 2), components=[B[2], C[2]])
    @test_throws "which members 2 and 3 hold" SetGroup(ab, ac, bc)
    # Members of another count of variables.
    a2 = FieldSet(forest, 1; G=1, centering=edgecentered(2, 2), components=[A[2]])
    @test_throws "as many variables each" SetGroup(ab, a2)
    # Closed, but the y-edge member laid out as the x-edge one: the glue
    # carries the x-edge member's stagger along axis 1 onto axis 2, where
    # its partner is vertex-like.
    wrong = FieldSet(forest, 1; G=1, centering=edgecentered(2, 1), components=[A[2]])
    @test_throws "hold their points differently" SetGroup(wx, wrong)
    # And the ghost widths, carried along with the axes.
    gx = FieldSet(forest, 1; G=(1, 2), centering=edgecentered(2, 1), components=[A[1]])
    gy = FieldSet(forest, 1; G=(1, 2), centering=edgecentered(2, 2), components=[A[2]])
    @test_throws "hold their points differently" SetGroup(gx, gy)
    hy = FieldSet(forest, 1; G=(2, 1), centering=edgecentered(2, 2), components=[A[2]])
    @test SetGroup(gx, hy) isa SetGroup
end

@testset "A RotationPair is a group of two with the tables it had: D=$D" for D in 2:3
    # Guards the pair as a group: its sets and tables are the group's, and
    # the group of two sets declared by components, built by SetGroup, has
    # the tables the pair builds, so that filling a pair as a group (M25)
    # changes no number.
    q = Forest(ntuple(d -> d == 3 ? 1 : 2, D); N=4, rotating=(1, 2))
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    layout(d) = (; G=ntuple(e -> e == d ? 1 : 2, D), centering=facecentered(D, d))
    a = FieldSet(q, 1; layout(1)..., components=[B[2, 3]])
    b = FieldSet(q, 1; layout(2)..., components=[B[1, 3]])
    pair = RotationPair(a, b)
    @test pair.group isa SetGroup && pair.group.sets === (a, b)
    @test pair.a === a && pair.b === b
    @test pair.atables === pair.group.tables[1] && pair.btables === pair.group.tables[2]
    group = SetGroup(a, b)
    @test same_tables(group.tables[1], pair.atables)
    @test same_tables(group.tables[2], pair.btables)
    # The seam's quarter turn carries a layout onto its partner's, which
    # the group checks as the pair does.
    c = FieldSet(q, 1; layout(1)..., components=[B[1, 3]])
    @test_throws "dimensions exchanged" SetGroup(a, c)
end

@testset "A cyclic glue carries each chart edge set onto the next: $name" for (name, σ2) in
        (("3D cyclic", (2, 3, 1)), ("3D cyclic, two reversed", (-2, 3, -1)))
    # Guards the direction of the axis map in the layout check: a glue that
    # cycles three axes, `c`, is no involution. Edge sets staggered by `s`,
    # `A[d]` along axis `s(d)`, are consistent where `s ∘ c = c ∘ s`, as
    # the identity is; a check that read one side of the map backwards
    # would ask `s ∘ c = c⁻¹ ∘ s` instead, refuse the identity, and accept
    # a transposition, as `τ c τ = c⁻¹`.
    forest, _ = laid_out((4, 2, 3), ((1, 2, 3), σ2))
    A = TensorField(:A, 1; basis=:chart)
    edges(s) = [FieldSet(forest, 1; G=1, centering=edgecentered(3, s[d]),
                         components=[A[d]]) for d in 1:3]
    group = SetGroup(edges((1, 2, 3))...)
    e = forest.conn.glue[TreeAMR.glue_slot(1, 1, 2, 3)]
    col = TreeAMR.mapindex(TreeAMR.map_catalogue(forest),
                           TreeAMR.MapPair(TreeAMR.gather_map(e.perm, e.flip),
                                           TreeAMR.identity_map()))
    @test sort([group.tables[m].member[col] for m in 1:3]) == [1, 2, 3]
    @test all(m -> group.tables[m].member[col] != m, 1:3)
    @test_throws "hold their points differently" SetGroup(edges((1, 3, 2))...)
    @test_throws "hold their points differently" SetGroup(edges((2, 1, 3))...)
    @test length(GhostSchedule(group, PATCH_OPS)) == 3
end

# --- The group fill ---------------------------------------------------------------

# The value of member `mb`'s variable `v` at the brick point `X`: arbitrary,
# and a function of the point and the component alone, so that a copy is
# exact and a wrong source shows.
group_value(::Type{T}, X, mb, v) where {T} = arbitrary_value(T, X, 16mb + v)

# Every own point of every member of `sets`, over a forest of patches laid
# out in the brick by `place`, from the brick's component that `image(p, m)
# = (mb, σ)` names for member `m` on patch `p`, with its sign; with
# `perturb`, a term more on the second patch, a function of the point, so
# that the copies of a glued element differ, alike on every rank.
function fill_group_arbitrary!(sets, place, image; perturb::Bool=false)
    for (m, fs) in enumerate(sets)
        T, D = eltype(fs.work), length(fs.G)
        c = staggers(fs)
        owned = CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + fs.forest.N + c[d]), D))
        for b in 1:nblocks(fs)
            p = patch(fs.forest, blockkey(fs, b))
            mb, σ = image(p, m)
            for v in 1:fs.nvars, idx in owned
                X = place(p, exact_point(fs, b, Tuple(idx)))
                δ = perturb && p == 2 ? T(1e-3) * group_value(T, X, mb, v + 8) : zero(T)
                fs.work[Tuple(idx)..., v, b] = σ * (group_value(T, X, mb, v) + δ)
            end
        end
    end
    return sets
end

# The hook of member `m` writing the same.
group_hook(place, image, m) =
    function (fs::FieldSet{T}, b, key, δ, region) where {T}
        p = patch(fs.forest, key)
        mb, σ = image(p, m)
        for idx in region, v in 1:fs.nvars
            X = place(p, exact_point(fs, b, Tuple(idx)))
            fs.work[Tuple(idx)..., v, b] = σ * group_value(T, X, mb, v)
        end
        return nothing
    end

# Every stored point of every member over the patches against the brick's
# member and sign `image` names, at the point `place` carries it to, as
# `compare_through_layout` does for one set: `(worst, npoints)`, or
# `nothing` where a block or a point has no image in the brick.
function compare_group_through_layout(sets, bricksets, place, image)
    worst = 0.0
    npoints = 0
    for (m, fsp) in enumerate(sets)
        D = length(fsp.G)
        brick = first(bricksets).forest
        index = Dict((level(k), leafbox(brick, k)[1]) => b
                     for (b, k) in enumerate(brick.leaves))
        for b in 1:nblocks(fsp)
            k = blockkey(fsp, b)
            p = patch(fsp.forest, k)
            mb, σ = image(p, m)
            fsb = bricksets[mb]
            lo, hi = leafbox(fsp.forest, k)
            a, z = place(p, lo), place(p, hi)
            bb = get(index, (level(k), min.(a, z)), nothing)
            bb === nothing && return nothing
            blo = leafbox(brick, brick.leaves[bb])[1]
            n = fsp.forest.N * (1 << level(k))
            cb = staggers(fsb)
            for idx in CartesianIndices(size(fsp.work)[1:D])
                X = place(p, exact_point(fsp, b, Tuple(idx)))
                jdx = ntuple(d -> (X[d] - blo[d]) * n + fsb.G[d] + (cb[d] == 1 ? 1 : 1 // 2),
                             D)
                all(isinteger, jdx) || return nothing
                jdx = Int.(jdx)
                checkbounds(Bool, fsb.work, jdx..., 1, bb) || return nothing
                for v in 1:fsp.nvars
                    x, y = fsp.work[Tuple(idx)..., v, b], σ * fsb.work[jdx..., v, bb]
                    worst = isequal(x, y) ? worst : max(worst, Float64(abs(x - y)))
                    npoints += 1
                end
            end
        end
    end
    return worst, npoints
end

# The edge group of a chart one-form and the face group of a flux `(Fρ_a,
# FS_{ia})` over `forest`: member `a` staggered along chart axis `a`.
function chart_groups(forest, D; G=1, glue=:copy)
    A = TensorField(:A, 1; basis=:chart)
    Fρ = TensorField(:Fρ, 1; basis=:chart)
    FS = TensorField(:FS, 2; basis=(:cartesian, :chart))
    edges = [FieldSet(forest, 1; G=G, centering=edgecentered(D, a), components=[A[a]],
                      glue=glue) for a in 1:D]
    faces = [FieldSet(forest, 1 + D; G=G, centering=facecentered(D, a),
                      components=[Fρ[a]; [FS[i, a] for i in 1:D]], glue=glue)
             for a in 1:D]
    return [("edges of a one-form", edges), ("faces of a flux", faces)]
end

@tier_each (name == "2D swapped" ? :quick : :gate) @testset "A group across swapped and reversed axes fills as the brick: $name" for (name,
                                                                                   roots,
                                                                                   σs, _,
                                                                                   _) in
                                                                                  PATCH_LAYOUTS
    # The end-to-end test of the group fill: a brick cut in two and laid out
    # with its axes permuted and reversed, as for a set alone in
    # patch_tests, but holding the edge sets of a one-form and the face
    # sets of a flux by their chart components, which a glue that exchanges
    # axes carries from one member onto another. Every stored point of
    # member `a` on patch `p` must be the brick's component along the brick
    # axis that patch axis `a` runs along, with the sign of its direction,
    # at the point the layout carries it to: bit for bit unrefined, to
    # rounding refined beside the glue, where the turned prolongations sum
    # in the patch's order of dimensions. No `NaN` may reach a stored point,
    # and a second `unify!` changes no bit.
    D = length(roots)
    image(p, m) = (abs(σs[p][m]), sign(σs[p][m]))
    for refined in (false, true)
        patched, place = laid_out(roots, σs)
        refined && patch_refine_one!(patched, place)
        brick = Forest(roots; N=4, leaves=laid_out_leaves(patched, place, roots))
        for ((what, members), (_, bricksets)) in zip(chart_groups(patched, D),
                                                    chart_groups(brick, D))
            group = SetGroup(members...)
            foreach(fs -> fill!(fs.work, NaN), members)
            fill_group_arbitrary!(members, place, image)
            hooks = ntuple(m -> group_hook(place, image, m), D)
            fill_ghosts!(group, GhostSchedule(group, PATCH_OPS); boundary=hooks)
            identity_image(p, m) = (m, 1)
            fill_group_arbitrary!(bricksets, (p, x) -> x, identity_image)
            for (m, fs) in enumerate(bricksets)
                fill_ghosts!(fs, GhostSchedule(fs, PATCH_OPS);
                             boundary=group_hook((p, x) -> x, identity_image, m))
            end
            result = compare_group_through_layout(members, bricksets, place, image)
            @test result !== nothing
            result === nothing && continue
            worst, npoints = result
            @test refined ? worst < 1e-14 : worst == 0
            @test npoints > 0
            before = map(fs -> copy(fs.work), members)
            unify!(group, GhostSchedule(group, PATCH_OPS))
            @test all(m -> isequal(members[m].work, before[m]), 1:D)
        end
    end
end

@tier_each (D == 3 ? :gate : :quick) @testset "A RotationPair fills and unifies as the SetGroup of its sets: D=$D" for D in 2:3
    # Guards the pair's fill, which is the group's: two face sets declared
    # by components, filled and unified as a RotationPair and as the
    # SetGroup of copies of them, with the group's tables from the
    # components and the pair's from the derived keywords, must agree in
    # every stored bit, on a quadrant refined at both ends of the seam.
    q = Forest(ntuple(d -> d == 3 ? 1 : 2, D); N=4, rotating=(1, 2))
    refine!(q, q.leaves[1])
    balance!(q)
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    layout(d) = (; G=ntuple(e -> e == d ? 1 : 2, D), centering=facecentered(D, d))
    sets() = (FieldSet(q, 1; layout(1)..., components=[B[2, 3]]),
              FieldSet(q, 1; layout(2)..., components=[B[1, 3]]))
    f(x, v) = sin(3x[1] + 1) * cos(2x[2] - 0.5) + x[end]
    hook = boundary_by_coordinates(f)
    a, b = sets()
    c, d = sets()
    for fs in (a, b, c, d)
        fill!(fs.work, NaN)
        fill_by_coordinates!(f, fs)
    end
    pair = RotationPair(a, b)
    group = SetGroup(c, d)
    ps = (GhostSchedule(a, PATCH_OPS), GhostSchedule(b, PATCH_OPS))
    gs = GhostSchedule(group, PATCH_OPS)
    fill_ghosts!(pair, ps; boundary=hook)
    fill_ghosts!(group, gs; boundary=hook)
    @test isequal(a.work, c.work) && isequal(b.work, d.work)
    @test !any(isnan, a.work) && !any(isnan, b.work)
    v = gather!(statevector((a, b)), (a, b))
    w = copy(v)
    v .+= 1e-3 .* sin.(1:length(v))
    w .= v
    unify!(v, pair, ps)
    unify!(w, group, gs)
    @test isequal(v, w)
    @test isunified(v, pair, ps) && isunified(w, group, gs)
end

# The values of every own point of every member over the patches, in the
# brick's frame (the sign of `image` applied), keyed by the brick point and
# the brick's member, in the order of the patches: the copies of one
# element of the mesh under one key.
function copies_in_brick(sets, place, image)
    copies = Dict{Any,Vector{Tuple{Int,Float64}}}()
    for (m, fs) in enumerate(sets)
        D = length(fs.G)
        c = staggers(fs)
        owned = CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + fs.forest.N + c[d]), D))
        for b in 1:nblocks(fs)
            p = patch(fs.forest, blockkey(fs, b))
            mb, σ = image(p, m)
            for idx in owned, v in 1:fs.nvars
                X = place(p, exact_point(fs, b, Tuple(idx)))
                push!(get!(copies, (X, mb, v), Tuple{Int,Float64}[]),
                      (p, σ * fs.work[Tuple(idx)..., v, b]))
            end
        end
    end
    return copies
end

@tier_each (name == "2D swapped" ? :quick : :gate) @testset "A group interpolated across a kinked glue averages its copies across members: $name" for (name,
                                                                                                    roots,
                                                                                                    σs,
                                                                                                    _,
                                                                                                    _) in
                                                                                                   PATCH_LAYOUTS
    # Guards stage A of a group (M25): across a kinked glue that exchanges
    # axes, the copy of an edge or a face of one member lies in another
    # member, read through the glue's chart map, and the copies become
    # their mean, `x₁ + (x₂ − x₁)/2` with the lower patch's first, one
    # number up to the sign, bit for bit. Over data the brick gives
    # consistently, unify changes no bit; perturbed on one patch, it makes
    # every element's copies one number, which a second unify keeps, and
    # `isunified` says so, before and after. A sum over the primaries
    # counts every element once, as on the brick.
    D = length(roots)
    image(p, m) = (abs(σs[p][m]), sign(σs[p][m]))
    patched, place = laid_out(roots, σs)
    brick = Forest(roots; N=4, leaves=laid_out_leaves(patched, place, roots))
    for ((what, members), (_, bricksets)) in zip(chart_groups(patched, D; G=0,
                                                              glue=:interpolate),
                                                chart_groups(brick, D; G=0))
        group = SetGroup(members...)
        schedules = UnifySchedule(group)
        fill_group_arbitrary!(members, place, image)
        before = map(fs -> copy(fs.work), members)
        unify!(group, schedules)
        @test all(m -> isequal(members[m].work, before[m]), 1:D)
        # Perturb every own value on the second patch.
        for fs in members, b in 1:nblocks(fs)
            patch(fs.forest, blockkey(fs, b)) == 2 || continue
            w = view(fs.work, ntuple(_ -> Colon(), D)..., :, b)
            w .+= 1e-3 .* reshape(sin.(1:length(w)), size(w))
        end
        perturbed = copies_in_brick(members, place, image)
        shared = filter(kv -> length(kv[2]) > 1 &&
                              length(unique(first.(kv[2]))) > 1, perturbed)
        @test !isempty(shared)
        v = gather!(statevector(group.sets), group.sets)
        @test !isunified(v, group, schedules)
        unify!(group, schedules)
        after = copies_in_brick(members, place, image)
        ok = true
        for (key, list) in shared
            b1 = last(first(sort(list; by=first)))
            b2 = last(first(filter(x -> x[1] == 2, list)))
            expected = b1 + (b2 - b1) / 2
            ok &= all(x -> isequal(x[2], expected), after[key])
        end
        @test ok
        v = gather!(statevector(group.sets), group.sets)
        @test isunified(v, group, schedules)
        again = map(fs -> copy(fs.work), members)
        unify!(group, schedules)
        @test all(m -> isequal(members[m].work, again[m]), 1:D)
        # Every element once over the primaries, as on the brick.
        count_group = sum(fs -> mesh_mapreduce(x -> 1, +, 0, fs; vars=1, primaries=true),
                          members)
        count_brick = sum(fs -> mesh_mapreduce(x -> 1, +, 0, fs; vars=1, primaries=true),
                          bricksets)
        @test count_group == count_brick
    end
end

@tier_each (name == "2D swapped" ? :quick : :gate) @testset "A chart one-form alone, interpolated, averages its copies through the glue's map: $name" for (name,
                                                                                                       roots,
                                                                                                       σs,
                                                                                                       _,
                                                                                                       _) in
                                                                                                      PATCH_LAYOUTS
    # Guards stage A's members of a set alone with a chart index (M25): a
    # vertex-centered one-form holds every component, and its copy of
    # `A_a` across a glue that exchanges axes is the patch across's `±A_b`,
    # which stage A must read through the glue's chart map, not as stored.
    # Perturbed on one patch, every point on the glue becomes the mean of
    # its copies in the brick's frame, `x₁ + (x₂ − x₁)/2`, bit for bit.
    D = length(roots)
    patched, place = laid_out(roots, σs)
    A = TensorField(:A, 1; basis=:chart)
    fs = FieldSet(patched, D; G=0, centering=vertexcentered(D), components=[A[a] for a in 1:D],
                  glue=:interpolate)
    schedule = UnifySchedule(fs)
    # Variable `a` on patch `p` is the brick's component along the brick
    # axis patch axis `a` runs along, with its sign: as a group's member
    # `a` above, one variable a member.
    image(p, a) = (abs(σs[p][a]), sign(σs[p][a]))
    owned = CartesianIndices(ntuple(d -> 1:(patched.N + 1), D))
    function values()
        copies = Dict{Any,Vector{Tuple{Int,Float64}}}()
        for b in 1:nblocks(fs)
            p = patch(patched, blockkey(fs, b))
            for idx in owned, a in 1:D
                X = place(p, exact_point(fs, b, Tuple(idx)))
                mb, σ = image(p, a)
                push!(get!(copies, (X, mb), Tuple{Int,Float64}[]),
                      (p, σ * fs.work[Tuple(idx)..., a, b]))
            end
        end
        return copies
    end
    for b in 1:nblocks(fs)
        p = patch(patched, blockkey(fs, b))
        for idx in owned, a in 1:D
            X = place(p, exact_point(fs, b, Tuple(idx)))
            mb, σ = image(p, a)
            fs.work[Tuple(idx)..., a, b] = σ * group_value(Float64, X, mb, 1)
        end
    end
    before = copy(fs.work)
    unify!(fs, schedule)
    @test isequal(fs.work, before)
    for b in 1:nblocks(fs)
        patch(patched, blockkey(fs, b)) == 2 || continue
        w = view(fs.work, ntuple(_ -> Colon(), D)..., :, b)
        w .+= 1e-3 .* reshape(sin.(1:length(w)), size(w))
    end
    shared = filter(kv -> length(unique(first.(kv[2]))) > 1, values())
    @test !isempty(shared)
    unify!(fs, schedule)
    after = values()
    @test all(shared) do (key, list)
        b1 = last(first(sort(list; by=first)))
        b2 = last(first(filter(x -> x[1] == 2, list)))
        expected = b1 + (b2 - b1) / 2
        all(x -> isequal(x[2], expected), after[key])
    end
end

@tier_each (name == "2D swapped" ? :quick : :gate) @testset "A chart group's ghosts beyond a kinked glue are left unwritten, and nothing reads them: $name" for (name,
                                                                                                            roots,
                                                                                                            σs,
                                                                                                            _,
                                                                                                            _) in
                                                                                                           PATCH_LAYOUTS
    # Guards the fill of a chart group interpolated across its glues (M25):
    # a chart component is not a scalar across a kinked entry, so its
    # ghosts there are not interpolated (AMR-17) and stay as they were,
    # here `NaN`; every other stored point is the brick's, bit for bit,
    # which no `NaN` could be if any stage had read one. No atlas and no
    # glue order is needed, since nothing is interpolated, and a Cartesian
    # set filled with a chart set's schedule, which has no glue plan, is
    # refused.
    D = length(roots)
    image(p, m) = (abs(σs[p][m]), sign(σs[p][m]))
    patched, place = laid_out(roots, σs)
    brick = Forest(roots; N=4, leaves=laid_out_leaves(patched, place, roots))
    cut = 2                                  # the cut along the brick's axis 1
    for ((what, members), (_, bricksets)) in zip(chart_groups(patched, D; glue=:interpolate),
                                                chart_groups(brick, D))
        group = SetGroup(members...)
        foreach(fs -> fill!(fs.work, NaN), members)
        fill_group_arbitrary!(members, place, image)
        hooks = ntuple(m -> group_hook(place, image, m), D)
        fill_ghosts!(group, GhostSchedule(group, PATCH_OPS); boundary=hooks)
        identity_image(p, m) = (m, 1)
        fill_group_arbitrary!(bricksets, (p, x) -> x, identity_image)
        for (m, fs) in enumerate(bricksets)
            fill_ghosts!(fs, GhostSchedule(fs, PATCH_OPS);
                         boundary=group_hook((p, x) -> x, identity_image, m))
        end
        index = Dict((level(k), leafbox(brick, k)[1]) => b
                     for (b, k) in enumerate(brick.leaves))
        beyond = written = wrong = 0
        for (m, fsp) in enumerate(members), b in 1:nblocks(fsp)
            k = blockkey(fsp, b)
            p = patch(patched, k)
            mb, σ = image(p, m)
            fsb = bricksets[mb]
            lo, hi = leafbox(patched, k)
            bb = index[(level(k), min.(place(p, lo), place(p, hi)))]
            blo = leafbox(brick, brick.leaves[bb])[1]
            cb = staggers(fsb)
            for idx in CartesianIndices(size(fsp.work)[1:D])
                X = place(p, exact_point(fsp, b, Tuple(idx)))
                across = p == 1 ? X[1] > cut : X[1] < cut
                inside = all(d -> 0 <= X[d] <= roots[d], 2:D)
                jdx = Int.(ntuple(d -> (X[d] - blo[d]) * 4 + fsb.G[d] +
                                       (cb[d] == 1 ? 1 : 1 // 2), D))
                for v in 1:fsp.nvars
                    x = fsp.work[Tuple(idx)..., v, b]
                    if across && inside
                        beyond += 1
                        wrong += !isnan(x)
                    elseif !across
                        written += 1
                        wrong += !isequal(x, σ * fsb.work[jdx..., v, bb])
                    end
                end
            end
        end
        @test beyond > 0 && written > 0
        @test wrong == 0
        # A Cartesian set of a member's layout, interpolated, takes a
        # schedule with a glue plan.
        cart = FieldSet(patched, 1; G=members[1].G, centering=members[1].centering,
                        glue=:interpolate)
        @test_throws "a chart index" fill_ghosts!(cart, GhostSchedule(group, PATCH_OPS)[1])
    end
end

@tier :gate @testset "A group's stage A over simulated ranks is the serial one: $name" for (name, roots,
                                                                                σs, _, _) in
                                                                               PATCH_LAYOUTS[[1, 6, 7]]
    # Guards stage A's one message round over a group's members (M25): a
    # copy held by another rank may be another member's, so both ends key
    # a value by the target's member and the sender's. Filled and unified
    # over two and three simulated ranks, every member must be the serial
    # one, bit for bit, with some members sent and every one received, and
    # a count over the primaries the serial count.
    D = length(roots)
    image(p, m) = (abs(σs[p][m]), sign(σs[p][m]))
    serial, place = laid_out(roots, σs)
    run(forest) = map(chart_groups(forest, D; glue=:interpolate)) do (what, members)
        group = SetGroup(members...)
        foreach(fs -> fill!(fs.work, NaN), members)
        fill_group_arbitrary!(members, place, image; perturb=true)
        hooks = ntuple(m -> group_hook(place, image, m), D)
        fill_ghosts!(group, GhostSchedule(group, PATCH_OPS); boundary=hooks)
        unify!(group, UnifySchedule(group))
        plan = group.means[][2]
        count = sum(fs -> mesh_mapreduce(x -> 1, +, 0, fs; vars=1, primaries=true),
                    members)
        return map(fs -> copy(fs.work), members), count,
               sum(plan.sendcounts; init=0), sum(plan.recvcounts; init=0)
    end
    expected = run(serial)
    for P in (2, 3)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = glue_rank_forest(serial, comms[r])
            got = run(forest)
            owned = blockrange(forest)
            same = all(zip(got, expected)) do ((works, _, _, _), (sworks, _, _, _))
                all(m -> isequal(works[m], selectdim(sworks[m], D + 2, owned)), 1:D)
            end
            return same, [g[2] for g in got], [g[3] for g in got], [g[4] for g in got]
        end
        @test all(first, results)
        @test all(r -> r[2] == [e[2] for e in expected], results)
        @test all(k -> sum(r -> r[4][k], results) > 0, 1:2)
        @test all(k -> sum(r -> r[3][k], results) == sum(r -> r[4][k], results), 1:2)
    end
end

# --- Kinked layouts: the five-patch disk and the seven-patch ball -------------------

# The copies of every element of a group's members over a disk or a ball,
# found from the charts alone: an own point of member `a` on patch `p` is
# an edge along, or a face across, chart axis `a` there, at the physical
# point `chart_map` gives, its axis the physical direction `J[:, a]` of
# `chart_jacobian`. Copies of one element lie at one point, up to rounding,
# with directions that agree up to the sign. Keyed by the rounded point
# and listed as `(patch, member, block, index, σ)`, `σ` the sign that
# carries the copy's direction onto the first copy's.
function element_copies(sets, ball)
    D = ball.D
    copies = Dict{NTuple{D,Int},Vector{Tuple{Int,Int,Int,NTuple{D,Int},Int}}}()
    reference = Dict{NTuple{D,Int},NTuple{D,Float64}}()
    for (m, fs) in enumerate(sets)
        c = staggers(fs)
        owned = CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + fs.forest.N + c[d]), D))
        for b in 1:nblocks(fs), idx in owned
            p = patch(fs.forest, blockkey(fs, b))
            ξ = Float64.(exact_point(fs, b, Tuple(idx)))
            x = TreeAMR.chart_map(ball, ξ, p)
            J = TreeAMR.chart_jacobian(ball, ξ, p)
            t = ntuple(i -> J[i][m], D)
            key = map(y -> round(Int, 1e6 * y), x)
            ref = get!(reference, key, t)
            dot = sum(t .* ref)
            push!(get!(copies, key, Tuple{Int,Int,Int,NTuple{D,Int},Int}[]),
                  (p, m, b, Tuple(idx), dot > 0 ? 1 : -1))
        end
    end
    return copies
end

# Whether every element's copies hold one number up to the sign, bit for
# bit, and how many elements are shared by how many patches.
function one_number_each(sets, copies)
    ok = true
    patches = Dict{Int,Int}()
    for list in values(copies)
        n = length(unique(first.(list)))
        patches[n] = get(patches, n, 0) + 1
        (p, m, b, idx, σ) = first(list)
        for v in 1:sets[m].nvars
            x = σ * sets[m].work[idx..., v, b]
            ok &= all(c -> isequal(c[5] * sets[c[2]].work[c[4]..., v, c[3]], x), list)
        end
    end
    return ok, patches
end

@tier_each (name == "five-patch disk" ? :quick : :gate) @testset "A group on the $name is one number per element: G=$G" for (name, ball) in (("five-patch disk", five_disk(2, 1)),
                                                                                                                                                       ("seven-patch ball", seven_ball(2, 1)),
                                                                                                                                                       ("thirteen-patch ball", thirteen_ball(2, 1, 1))),
                                                                                                                                                      G in (0, 1)
    # The milestone's acceptance layouts (M25): a square or a cube and the
    # shells over its sides, glued by quarter turns of the chart axes at
    # kinked entries, where an edge of one shell is an edge of the next
    # along another axis and of another member. Every element of the edge
    # group of a chart one-form and of the face group of a flux, perturbed
    # patch by patch, must become one number up to its sign, as the charts
    # say — on the lines where three patches meet, and four on the
    # thirteen-patch ball, too — and stay so under
    # a second `unify!`; a fill, with ghosts, must leave every own point as
    # `unify!` does;
    # a count over the primaries must find every element once; and a flux's
    # divergence summed over the cells must be its outward flux through the
    # outer boundary, the glued faces cancelling.
    D = ball.D
    forest = ball_forest(ball; N=4)
    for (what, members) in chart_groups(forest, D; G=G, glue=:interpolate)
        group = SetGroup(members...)
        copies = element_copies(members, ball)
        # Arbitrary data, different on every copy.
        for (m, fs) in enumerate(members)
            fill!(fs.work, NaN)
            for (key, list) in copies, (p, mm, b, idx, σ) in list
                mm == m || continue
                for v in 1:fs.nvars
                    fs.work[idx..., v, b] = arbitrary_value(Float64, (key, p), v)
                end
            end
        end
        before, _ = one_number_each(members, copies)
        @test !before
        unify!(group, UnifySchedule(group))
        ok, patches = one_number_each(members, copies)
        @test ok
        @test haskey(patches, 2)
        # An edge along a cube's edge is in the cube and two shells; a face
        # lies on no such line.
        D == 3 && what == "edges of a one-form" && @test haskey(patches, 3)
        ball.m′ > 0 && what == "edges of a one-form" && @test haskey(patches, 4)
        unified = map(fs -> copy(fs.work), members)
        unify!(group, UnifySchedule(group))
        @test all(m -> isequal(members[m].work, unified[m]), eachindex(members))
        # A fill gives every own point the value `unify!` gives it; a set
        # without ghosts, as a flux is, is unified alone.
        if G > 0
            for (m, fs) in enumerate(members)
                fill!(fs.work, NaN)
                for (key, list) in copies, (p, mm, b, idx, σ) in list
                    mm == m || continue
                    for v in 1:fs.nvars
                        fs.work[idx..., v, b] = arbitrary_value(Float64, (key, p), v)
                    end
                end
            end
            fill_ghosts!(group, GhostSchedule(group, PATCH_OPS))
            @test all(copies) do (key, list)
                all(((p, m, b, idx, σ),) -> all(v -> isequal(members[m].work[idx..., v, b],
                                                             unified[m][idx..., v, b]),
                                                1:members[m].nvars), list)
            end
        end
        # Every element once over the primaries.
        count = sum(fs -> mesh_mapreduce(x -> 1, +, 0, fs; vars=1, primaries=true), members)
        @test count == length(copies)
        if D == 2
            # In closed form: per patch of `a × b` cells, `a (b + 1) + (a + 1) b`
            # edges, less one copy of each edge on a glued face — four sides
            # of the square, `nN` edges each, and four diagonals, `mN` each.
            n, m, N = ball.n, ball.m, forest.N
            cells = [ball_roots(ball, p) .* N for p in 1:ball_patches(ball)]
            total = sum(((a, b),) -> a * (b + 1) + (a + 1) * b, cells)
            @test count == total - 4n * N - 4m * N
        end
        what == "faces of a flux" || continue
        # The divergence over the cells, the glued faces cancelling, against
        # the flux out through the outer boundary: every outermost shell's
        # high face along its radial axis.
        divergence = outward = scale = 0.0
        for (a, fs) in enumerate(members), b in 1:nblocks(fs)
            k = blockkey(fs, b)
            p = patch(forest, k)
            kr, _, outer = ball_shell(ball, p)
            outermost = kr != 0 && (outer || ball.m′ == 0)
            lo, hi = leafbox(forest, k)
            cells = CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + forest.N), D))
            e = CartesianIndex(ntuple(d -> d == a ? 1 : 0, D))
            for v in 1:fs.nvars, I in cells
                divergence += fs.work[I + e, v, b] - fs.work[I, v, b]
                scale += abs(fs.work[I, v, b])
                if outermost && a == kr && hi[a] == ball_roots(ball, p)[a] &&
                   I[a] == fs.G[a] + forest.N
                    outward += fs.work[I + e, v, b]
                end
            end
        end
        @test isapprox(divergence, outward; atol=1e-12 * scale)
    end
end

# --- Symmetries on patches: reduced disks and balls --------------------------------

# The symmetry of a reduced layout as signed permutation matrices: the
# mirror of `x_D`, or the quarter turn in `(x_1, x_2)` (`e_1 → e_2`,
# `e_2 → −e_1`), and the group they generate.
function symmetry_group(kind, D)
    I = [i == j ? 1 : 0 for i in 1:D, j in 1:D]
    if kind === :half
        M = copy(I)
        M[D, D] = -1
        return [I, M]
    end
    Q = copy(I)
    Q[1, 1] = Q[2, 2] = 0
    Q[2, 1], Q[1, 2] = 1, -1
    return [I, Q, Q * Q, Q * Q * Q]
end

# The canonical representative `x′` of the point `x` (rounded to the grid of
# `element_copies`, as integers) under the symmetry, and the elements `R`
# of the group with `R x′ = x`: one, or every element that leaves a point
# on the mirror plane or on the turn's axis where it is. The half takes
# `x_D ≥ 0`, the quarter `x_1 > 0, x_2 ≥ 0` (the axis itself apart).
function canonical(kind, key)
    D = length(key)
    group = symmetry_group(kind, D)
    inside(y) = kind === :half ? y[D] >= 0 : (y[1] > 0 && y[2] >= 0) || (y[1] == y[2] == 0)
    for R in group
        y = Tuple(transpose(R) * collect(key))          # R⁻¹ x, R orthogonal
        inside(y) || continue
        return y, [S for S in group if S * collect(y) == collect(key)]
    end
    error("no representative of $key")
end

# The patch `P` of `ball` carried by `R⁻¹`: the cube onto itself, the shell
# over `(k, s)` onto the shell over the face `R⁻¹ (s e_k)` lies on.
function patch_image(ball, R, P)
    k, s, outer = ball_shell(ball, P)
    k == 0 && return 1
    u = transpose(R) * [j == k ? s : 0 for j in 1:(ball.D)]
    j = findfirst(!=(0), u)
    q = ball_shell_index(j, u[j])
    return outer ? q + 2ball.D : q
end

# The value of variable `v` of member `a` of the edge or the face group at
# the chart position `ξ` of full patch `P`, exactly symmetric under the
# symmetry of `kind`: the canonical element's arbitrary value, carried by
# each `R` that maps it here, with the sign of the element's axis
# (`J[:, a]`) against a fixed direction, and for a flux's Cartesian index
# `i` the row `i` of `R`; averaged over the `R`, so that a component the
# symmetry negates is zero on its plane. With `perturb`, a term that
# depends on the patch too, carried alike, so that the copies of an
# element differ while the data stays symmetric.
function symmetric_value(ball, kind, P, ξ, a, v; perturb::Bool=false)
    D = ball.D
    x = TreeAMR.chart_map(ball, ξ, P)
    J = TreeAMR.chart_jacobian(ball, ξ, P)
    t = [J[i][a] for i in 1:D]
    w = [1.0, 0.37, 0.13][1:D]
    key = map(y -> round(Int, 1e6 * y), x)
    x′, Rs = canonical(kind, key)
    total = 0.0
    for R in Rs
        s = sum((transpose(R) * t) .* w) > 0 ? 1 : -1
        P′ = patch_image(ball, R, P)
        c(j) = arbitrary_value(Float64, (x′, j), 0) +
               (perturb ? 1e-3 * arbitrary_value(Float64, (x′, j, P′), 1) : 0.0)
        total += s * (v == 1 ? c(0) : sum(R[v - 1, j] * c(j) for j in 1:D))
    end
    return total / length(Rs)
end

# Every own point of every member, over the full layout or a reduced one
# (`r`, whose patches are offset into the full ones), from
# `symmetric_value`; every other stored point NaN.
function fill_symmetric!(members, ball, kind, r=nothing; perturb::Bool=false)
    for (a, fs) in enumerate(members)
        D = length(fs.G)
        c = staggers(fs)
        owned = CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + fs.forest.N + c[d]), D))
        fill!(fs.work, NaN)
        for b in 1:nblocks(fs)
            p = patch(fs.forest, blockkey(fs, b))
            P, lo = r === nothing ? (p, ntuple(_ -> 0, D)) : (r.full[p], Tuple(r.lo[p]))
            for idx in owned
                ξ = Float64.(exact_point(fs, b, Tuple(idx))) .+ lo
                for v in 1:fs.nvars
                    fs.work[Tuple(idx)..., v, b] = symmetric_value(ball, kind, P, ξ, a, v;
                                                                   perturb=perturb)
                end
            end
        end
    end
    return members
end

# Every stored point of every block of the reduced layout's members against
# the full layout's block at the same patch and position, at the same
# stored index: `(differing, compared, worst)`, a `±0` pair and a `NaN`
# pair alike; with `ghosts_to`, a ghost that differs by no more than that
# is not counted, `worst` the largest such difference.
function reduced_difference(rmembers, fmembers, r; ghosts_to=0.0)
    full = first(fmembers).forest
    index = Dict((patch(full, k), level(k), leafbox(full, k)[1]) => b
                 for (b, k) in enumerate(full.leaves))
    differing = compared = 0
    worst = 0.0
    for (m, fs) in enumerate(rmembers), b in 1:nblocks(fs)
        k = blockkey(fs, b)
        p = patch(fs.forest, k)
        lo = leafbox(fs.forest, k)[1] .+ Tuple(r.lo[p])
        bf = index[(r.full[p], level(k), lo)]
        D = length(fs.G)
        c = staggers(fs)
        for I in CartesianIndices(size(fs.work)[1:D]), v in 1:fs.nvars
            x, y = fs.work[I, v, b], fmembers[m].work[I, v, bf]
            compared += 1
            (x == y || (isnan(x) && isnan(y))) && continue
            own = all(d -> fs.G[d] < I[d] <= fs.G[d] + fs.forest.N + c[d], 1:D)
            if !own && abs(x - y) <= ghosts_to
                worst = max(worst, abs(x - y))
                continue
            end
            differing += 1
        end
    end
    return differing, compared, worst
end

@tier_each (name == "five-patch disk" ? :quick : :gate) @testset "A group on a $kind $name is the full layout's, restricted: G=$G" for (name, ball) in (("five-patch disk", five_disk(2, 1)),
                                                                                                                                                         ("seven-patch ball", seven_ball(2, 1))),
                                                                                                                                                        kind in (:half, :quarter),
                                                                                                                                                        G in (0, 1)
    # The symmetries on patches for chart groups (M25): a disk or a ball
    # reduced by a mirror through a mid-plane, whose faces on the plane are
    # the patches' own mirrors, or by the quarter turn about its axis, whose
    # cuts are glued by turned entries, beside the kinked glues of the
    # shells. Over data that is exactly symmetric, perturbed patch by patch
    # so that the copies of an element differ, the edge group of a chart
    # one-form and the face group of a flux, unified (no ghosts) or filled
    # (one layer), must hold at every stored point what the full layout
    # holds there, bit for bit, up to the `±0` of a projected zero: the
    # mirror's parity and the turn's variable map by chart and Cartesian
    # index, a ghost beyond a cut from across it, the means of stage A
    # over the classes of exact copies, and an unwritten ghost beyond a
    # kinked glue unwritten in both.
    D = ball.D
    r = reduced_ball(ball, kind)
    reduced, full = reduced_forest(r), ball_forest(ball; N=4)
    for ((what, rmembers), (_, fmembers)) in zip(chart_groups(reduced, D; G=G, glue=:interpolate),
                                                chart_groups(full, D; G=G, glue=:interpolate))
        fill_symmetric!(rmembers, ball, kind, r; perturb=true)
        fill_symmetric!(fmembers, ball, kind; perturb=true)
        for (members, forest) in ((rmembers, reduced), (fmembers, full))
            group = SetGroup(members...)
            G == 0 ? unify!(group, UnifySchedule(group)) :
                     fill_ghosts!(group, GhostSchedule(group, PATCH_OPS))
        end
        differing, compared, _ = reduced_difference(rmembers, fmembers, r)
        @test compared > 0
        @test differing == 0
    end
end

@tier_each (name == "five-patch disk" ? :quick : :gate) @testset "On a mirror plane a group's odd chart components are zero, its even ones kept: $name" for (name, ball) in (("five-patch disk", five_disk(2, 1)),
                                                                                                                                                                          ("seven-patch ball", seven_ball(2, 1)))
    # Stage P of a chart group on a patch's own mirror (M25): on the plane
    # `x_D = 0` a flux through it, `Fρ_D`, is odd, and so is `FS_{iD}` for
    # a Cartesian `i ≠ D`, whose index the mirror leaves while it reverses
    # the chart one; `FS_{DD}` is reversed twice, even. An edge along the
    # plane, `A_j` for `j ≠ D`, is even. From arbitrary data, with no
    # symmetry, `unify!` must make every odd one zero on the plane and
    # leave every even one nonzero there: a parity by the Cartesian label
    # alone, or by the chart dimension alone, gets one of them wrong.
    D = ball.D
    r = reduced_ball(ball, :half)
    forest = reduced_forest(r)
    for (what, members) in chart_groups(forest, D; glue=:interpolate, G=0)
        for (a, fs) in enumerate(members), b in 1:nblocks(fs)
            for I in CartesianIndices(size(fs.work)[1:D]), v in 1:fs.nvars
                fs.work[I, v, b] = arbitrary_value(Float64, (a, b, Tuple(I)), v)
            end
        end
        group = SetGroup(members...)
        unify!(group, UnifySchedule(group))
        odd = even = 0
        wrong = 0
        for (a, fs) in enumerate(members), b in 1:nblocks(fs)
            k = blockkey(fs, b)
            p = patch(forest, k)
            c = staggers(fs)
            owned = CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + forest.N + c[d]), D))
            for idx in owned
                ξ = Float64.(exact_point(fs, b, Tuple(idx))) .+ Tuple(r.lo[p])
                x = TreeAMR.chart_map(ball, ξ, r.full[p])
                round(Int, 1e6 * x[D]) == 0 || continue
                for v in 1:fs.nvars
                    # Edges along the plane are `a ≠ D`; faces on it `a = D`.
                    isodd = what == "faces of a flux" && (v == 1 || v - 1 != D)
                    y = fs.work[Tuple(idx)..., v, b]
                    if isodd
                        odd += 1
                        wrong += y != 0
                    else
                        even += 1
                        wrong += y == 0
                    end
                end
            end
        end
        @test wrong == 0
        @test even > 0
        what == "faces of a flux" && @test odd > 0
    end
end

# --- Regridding and the state (M25 step 7) ---------------------------------------

# The flags that refine the blocks of the cube, or the reduced cube, that
# touch its centre, the turn's axis and the mirror plane through it: the
# same blocks of the full layout and their parts in a reduced one, away
# from the kinked glues when the cube has four roots a side.
function centre_flags(forest, ball, r=nothing)
    map(forest.leaves[blockrange(forest)]) do k
        p = patch(forest, k)
        P, lo = r === nothing ? (p, ntuple(_ -> 0, ball.D)) : (r.full[p], Tuple(r.lo[p]))
        P == 1 || return Keep
        a, b = leafbox(forest, k)
        return all(d -> a[d] + lo[d] <= ball.n // 2 <= b[d] + lo[d], 1:(ball.D)) ? Refine :
               Keep
    end
end

@tier_each (name == "five-patch disk" ? :quick : :gate) @testset "A group regridded on a $kind $name is the full layout's, restricted" for (name, ball) in (("five-patch disk", five_disk(4, 1)),
                                                                                                                                                          ("seven-patch ball", seven_ball(4, 1))),
                                                                                                                                                         kind in (:half, :quarter)
    # `regrid!` of a group (M25): the members filled as a group before
    # they move, each moved with its own schedule, and the kept blocks'
    # copies over the created ones through the group's tables. The blocks
    # about the cube's centre refined in a reduced layout and in the full
    # one alike, both groups, filled and regridded with the data the full
    # layout holds, must hold the full layout's values at every stored
    # point after the regrid and a fill, the own points bit for bit: the
    # prolongation beside the mirror plane or the turn's axis reads ghosts
    # the symmetry fills, which must be the full layout's own points.
    D = ball.D
    r = reduced_ball(ball, kind)
    for g in 1:2
        # Forests of their own for each group, which the regrid changes.
        reduced, full = reduced_forest(r), ball_forest(ball; N=4)
        what, rmembers = chart_groups(reduced, D; glue=:interpolate)[g]
        _, fmembers = chart_groups(full, D; glue=:interpolate)[g]
        for (members, forest, rr) in ((rmembers, reduced, r), (fmembers, full, nothing))
            fill_symmetric!(members, ball, kind, rr; perturb=true)
            group = SetGroup(members...)
            regrid!(forest, group => GhostSchedule(group, PATCH_OPS);
                    flags=centre_flags(forest, ball, rr))
            fill_ghosts!(group, GhostSchedule(group, PATCH_OPS))
        end
        @test any(k -> level(k) == 1, reduced.leaves)
        # Every own point bit for bit; a ghost beyond the mirror plane or
        # the turn's seam, beside a created block, to rounding: there the
        # reduced layout holds the symmetry's image of the created block's
        # own points, the full layout the points of the block across,
        # created by the same prolongation in the mirrored or turned frame,
        # whose sums run in another order (as for a set alone, M21).
        differing, compared, worst = reduced_difference(rmembers, fmembers, r;
                                                        ghosts_to=1e-14)
        @test compared > 0
        @test differing == 0
        @test worst < 1e-14
    end
end

# The flags that refine the leaf whose image in the brick has its low
# corner at `corner`, in brick root units: every other leaf kept.
function corner_flags(forest, place, corner)
    return map(forest.leaves[blockrange(forest)]) do k
        lo, hi = patch_leafbox(forest, k)
        p = patch(forest, k)
        return min.(place(p, lo), place(p, hi)) == corner ? Refine : Keep
    end
end

@testset "A group regridded with its members' hooks holds the brick's values: $what" for what in
                                                                                         ("edges of a one-form",
                                                                                          "faces of a flux")
    # `regrid!(forest, group => (schedules, hooks))` (TreeGRRMHD's AMR-22):
    # the fill before the transfer runs each member's own hook, so that a
    # block refined in a corner of the domain prolongates from its
    # parent's outer ghosts as the hooks set them. Without the hooks those
    # ghosts hold whatever the set held, here `NaN`, and the created
    # block's own points would read it. On the brick cut in two with its
    # second patch's axes swapped, where a member is filled only with its
    # group, every stored point after the regrid and a fill must be the
    # brick's, its members regridded alone with their own hooks: to
    # rounding, the swapped patch's prolongation summing in its own order
    # of dimensions. On the brick, the group with its hooks must be its
    # members regridded alone with theirs, bit for bit.
    roots, σs = (4, 3), ((1, 2), (2, 1))
    D = length(roots)
    image(p, m) = (abs(σs[p][m]), sign(σs[p][m]))
    identity_image(p, m) = (m, 1)
    brickplace(p, x) = x
    # The corner of patch 2 at the brick's high x face and low y face,
    # away from the cut at x = 2: both of its outer faces are prolongated
    # across by one member's cell-like dimension or the other's.
    corner = (3, 0)
    pick(groups) = only(members for (w, members) in groups if w == what)

    # The brick, its members regridded alone with their own hooks, and
    # regridded as a group with the same hooks.
    function brick_regrid(asgroup)
        patched, place = laid_out(roots, σs)
        brick = Forest(roots; N=4, leaves=laid_out_leaves(patched, place, roots))
        sets = pick(chart_groups(brick, D))
        foreach(fs -> fill!(fs.work, NaN), sets)
        fill_group_arbitrary!(sets, brickplace, identity_image)
        hooks = ntuple(m -> group_hook(brickplace, identity_image, m), D)
        flags = corner_flags(brick, brickplace, corner)
        if asgroup
            group = SetGroup(sets...)
            @test regrid!(brick, group => (GhostSchedule(group, PATCH_OPS), hooks);
                          flags=flags)
        else
            @test regrid!(brick, map((fs, h) -> fs => (GhostSchedule(fs, PATCH_OPS), h),
                                     sets, hooks); flags=flags)
        end
        return brick, sets, hooks
    end
    brick, bricksets, brickhooks = brick_regrid(false)
    _, groupsets, _ = brick_regrid(true)
    @test any(k -> level(k) == 1, brick.leaves)
    @test all(m -> isequal(groupsets[m].work, bricksets[m].work), 1:D)
    for (fs, h) in zip(bricksets, brickhooks)
        fill_ghosts!(fs, GhostSchedule(fs, PATCH_OPS); boundary=h)
    end

    # The swapped layout, regridded as a group with its members' hooks
    # and without them.
    for hooked in (true, false)
        patched, place = laid_out(roots, σs)
        members = pick(chart_groups(patched, D))
        group = SetGroup(members...)
        foreach(fs -> fill!(fs.work, NaN), members)
        fill_group_arbitrary!(members, place, image)
        hooks = ntuple(m -> group_hook(place, image, m), D)
        schedules = GhostSchedule(group, PATCH_OPS)
        flags = corner_flags(patched, place, corner)
        @test regrid!(patched, hooked ? group => (schedules, hooks) : group => schedules;
                      flags=flags)
        @test laid_out_leaves(patched, place, roots) == brick.leaves
        fill_ghosts!(group, GhostSchedule(group, PATCH_OPS); boundary=hooks)
        if hooked
            result = compare_group_through_layout(members, bricksets, place, image)
            @test result !== nothing
            result === nothing && continue
            worst, npoints = result
            @test worst < 1e-14
            @test npoints > 0
            @test !any(fs -> any(isnan, fs.work), members)
        else
            # The negative control: the created block read its parent's
            # outer ghosts unfilled.
            @test any(fs -> any(isnan, fs.work), members)
        end
    end
end

@testset "A group's hooks in regrid! are one or one per member, a member without one taking `boundary`" begin
    # The forms of AMR-22 against the fill they stand for: one hook for
    # every member is that hook in a tuple, and a member whose hook is
    # `nothing` is filled with the call's `boundary`, as a set alone
    # without a hook of its own is. Each regrid of the same brick, from
    # the same data, must write the same bits.
    roots = (2, 2)
    identity_image(p, m) = (m, 1)
    brickplace(p, x) = x
    h1 = group_hook(brickplace, identity_image, 1)
    h2 = group_hook(brickplace, identity_image, 2)
    function regridded(element, boundary)
        forest = Forest(roots; N=4)
        (_, sets), = chart_groups(forest, 2)
        foreach(fs -> fill!(fs.work, NaN), sets)
        fill_group_arbitrary!(sets, brickplace, identity_image)
        group = SetGroup(sets...)
        @test regrid!(forest, element(group, GhostSchedule(group, PATCH_OPS));
                      flags=corner_flags(forest, brickplace, (1, 0)), boundary=boundary)
        return map(fs -> copy(fs.work), sets)
    end
    both = regridded((g, s) -> g => (s, (h1, h2)), nothing)
    @test !any(w -> any(isnan, w), both)
    @test isequal(regridded((g, s) -> g => (s, (h1, nothing)), h2), both)
    @test isequal(regridded((g, s) -> g => (s, (nothing, h2)), h1), both)
    one = regridded((g, s) -> g => (s, h1), nothing)
    @test isequal(regridded((g, s) -> g => (s, (h1, h1)), nothing), one)
    @test isequal(regridded((g, s) -> g => s, h1), one)
    @test isequal(regridded((g, s) -> g => (s, nothing), h1), one)
end

@testset "regrid! refuses a group's hooks where they cannot run or do not fit, with the reason" begin
    # A hook that would never run, a tuple of hooks of the wrong length, or
    # a tuple as the call's `boundary`, which every set without a hook of
    # its own would be handed, must each be refused before anything moves,
    # saying why.
    forest = swapped_forest()
    _, wx, wy = chart_edges(forest)
    group = SetGroup(wx, wy)
    schedules = GhostSchedule(group, PATCH_OPS)
    h = CellBoundary((x, v, δ) -> zero(eltype(x)))
    keep = fill(Keep, length(blockrange(forest)))
    g = generation(forest)
    @test_throws "the hooks would never run" regrid!(forest, group => (nothing, (h, h));
                                                     flags=keep)
    @test_throws "got a tuple of 1 for 2 members" regrid!(forest,
                                                          group => (schedules, (h,));
                                                          flags=keep)
    @test_throws "`boundary` is one hook" regrid!(forest, group => schedules; flags=keep,
                                                  boundary=(h, h))
    @test_throws "`boundary` is one hook" regrid!(forest, wx => nothing; flags=keep,
                                                  boundary=(h,))
    @test generation(forest) == g
    @test regrid!(forest, group => (schedules, (h, h)); flags=keep) == false
    @test regrid!(forest, group => (schedules, h); flags=keep) == false
end

@testset "A group inside a tuple of sets is its members, for the state and unify!" begin
    # The state functions and `unify!` over a tuple holding a group (M25):
    # the group stands for its members, in order, a set index counting
    # members; `unify!` of the tuple unifies the group as a whole, which
    # its members alone, across the disk's kinked glues, cannot be; and
    # `isunified` and the norm read the same segments.
    ball = five_disk(2, 1)
    forest = ball_forest(ball; N=4)
    U = FieldSet(forest, 1; G=1, centering=vertexcentered(2), glue=:interpolate)
    (_, members), = chart_groups(forest, 2; G=0, glue=:interpolate)
    group = SetGroup(members...)
    sets = (U, group)
    flat = (U, members...)
    @test statelength(sets) == statelength(flat)
    @test staterange(sets, 3) == staterange(flat, 3)
    v = statevector(sets)
    @test length(v) == statelength(flat)
    for (i, fs) in enumerate(flat)
        w = stateview(v, sets, i)
        w .= arbitrary_value.(Float64, i, 1:length(w))
    end
    scatter!(sets, v)
    u = gather!(similar(v), sets)
    @test isequal(u, v)
    schedules = (UnifySchedule(U), UnifySchedule(group))
    @test !isunified(v, sets, schedules)
    w = copy(v)
    unify!(v, sets, schedules)
    unify!(stateview(w, sets, 1), U, schedules[1])
    rest = view(w, (statelength(U) + 1):length(w))
    unify!(rest, group, schedules[2])
    @test isequal(v, w)
    @test isunified(v, sets, schedules)
    @test unified_deviation(v, sets, schedules) == 0
    @test volume_weighted_norm(sets, v) == volume_weighted_norm(flat, v)
    @test_throws "one schedule per field set" unify!(v, sets, (schedules[1],))
end

@testset "A group adapts to its initial data as a pair does" begin
    # `adapt_to_initial_data!` of a group (M25): every member filled from
    # its initial data, the group filled before the criterion and
    # regridded together, until the mesh stops changing; it returns one
    # schedule per member, and the members are filled on the final mesh.
    ball = five_disk(4, 1)
    forest = ball_forest(ball; N=4)
    (_, members), = chart_groups(forest, 2; glue=:interpolate)
    group = SetGroup(members...)
    initial(x, v) = sin(x[1]) * cos(2x[2])
    flag(b, k) = patch(forest, k) == 1 && level(k) == 0 &&
                 all(d -> leafbox(forest, k)[1][d] <= 2 <= leafbox(forest, k)[2][d], 1:2) ?
                 Refine : Keep
    schedules, passes, converged = adapt_to_initial_data!(group, PATCH_OPS;
                                                          initial=initial, flag=flag)
    @test converged && passes == 2
    @test schedules isa NTuple{2,GhostSchedule}
    @test count(k -> level(k) == 1, forest.leaves) == 4 * 4
    @test all(fs -> nblocks(fs) == length(forest.leaves), members)
end

# A vertex set beside a group on a ball, interpolated across its glues and
# without ghosts, so that no patch corner is reached at N = 4.
ball_vertices(forest::Forest{D}) where {D} =
    FieldSet(forest, 1; G=0, centering=vertexcentered(D), glue=:interpolate)

# The flags of the adaptation tests: every root of the cube (patch 1) whose
# box holds its centre refined once, by position alone, so that every form
# of the cycle flags alike.
centre_root_flags(forest, n) =
    map(forest.leaves[blockrange(forest)]) do k
        lo, hi = leafbox(forest, k)
        return patch(forest, k) == 1 && level(k) == 0 &&
               all(d -> lo[d] <= n ÷ 2 <= hi[d], eachindex(lo)) ? Refine : Keep
    end

@tier_each (name == "five-patch disk" ? :quick : :gate) @testset "A group in the several-set form adapts as the group alone and the set beside it alone: $name" for (name,
                                                                                                                                                                     ball) in
                                                                                                                                                                    (("five-patch disk",
                                                                                                                                                                      five_disk(4, 1)),
                                                                                                                                                                     ("seven-patch ball",
                                                                                                                                                                      seven_ball(4, 1)))
    # TreeGRRMHD's AMR-23: `adapt_to_initial_data!`'s several-set form takes
    # a group as an element, `group => operators`, beside a vertex set interpolated across the glues, with the ball as
    # its atlas. Across
    # the ball's kinked glues, which exchange axes, a member alone is
    # refused, so the group is the only way its edge sets adapt with the
    # rest. The criterion depends on the blocks' positions alone, so the
    # three cycles flag alike: the converged mesh, the vertex set's data and
    # every member's must be what the one-set group form and the vertex
    # set's one-set form give, bit for bit, after as many passes. The criterion
    # receives the group itself in its slot, and the group's schedules are
    # returned in its place.
    D = ball.D
    ops = Operators(prolongation=2, restriction=2, glue=2)
    # Over the tuple, not `1:D`: initial data runs in a kernel, and a
    # reduction over a range recurses, which device code may not (M18).
    sines(x, v) = prod(ntuple(d -> sin(d * x[d]), Val(length(x))))
    initials = ntuple(m -> (x, v) -> m + sines(x, v), D)
    flags_of(forest) = sets -> centre_root_flags(forest, ball.n)

    forest = ball_forest(ball; N=4)
    U = ball_vertices(forest)
    (_, members), = chart_groups(forest, D; glue=:interpolate)
    group = SetGroup(members...)
    seen = Ref{Any}(nothing)
    criterion = sets -> (seen[] = sets; flags_of(forest)(sets))
    schedules, passes, converged = adapt_to_initial_data!((U => ops,
                                                           group => ops);
                                                          initial=(sines, initials),
                                                          flags=criterion, atlas=ball)
    @test converged && passes == 2
    @test seen[] isa Tuple{FieldSet,SetGroup} && seen[][2] === group
    @test schedules isa Tuple{GhostSchedule,NTuple{D,GhostSchedule}}
    @test count(k -> level(k) == 1, forest.leaves) == 2^D * 2^D

    alone = ball_forest(ball; N=4)
    (_, gmembers), = chart_groups(alone, D; glue=:interpolate)
    galone = SetGroup(gmembers...)
    _, gpasses, _ = adapt_to_initial_data!(galone, ops; initial=initials,
                                           flags=g -> flags_of(alone)(g))
    cellforest = ball_forest(ball; N=4)
    Ualone = ball_vertices(cellforest)
    _, upasses, _ = adapt_to_initial_data!(Ualone, ops; initial=sines,
                                           flags=fs -> flags_of(cellforest)(fs), atlas=ball)
    @test gpasses == upasses == passes
    @test alone.leaves == cellforest.leaves == forest.leaves
    @test isequal(U.work, Ualone.work)
    @test all(m -> isequal(members[m].work, gmembers[m].work), 1:D)
    # One callback for every member is that callback in a tuple.
    forest1 = ball_forest(ball; N=4)
    U1 = ball_vertices(forest1)
    (_, members1), = chart_groups(forest1, D; glue=:interpolate)
    adapt_to_initial_data!((U1 => ops, SetGroup(members1...) => ops);
                           initial=(sines, sines), flags=flags_of(forest1), atlas=ball)
    forest2 = ball_forest(ball; N=4)
    U2 = ball_vertices(forest2)
    (_, members2), = chart_groups(forest2, D; glue=:interpolate)
    adapt_to_initial_data!((U2 => ops, SetGroup(members2...) => ops);
                           initial=(sines, ntuple(_ -> sines, D)), flags=flags_of(forest2),
                           atlas=ball)
    @test forest1.leaves == forest2.leaves
    @test all(m -> isequal(members1[m].work, members2[m].work), 1:D)
end

@testset "On a brick a group in the several-set form is its members as elements" begin
    # On a brick no glue carries one member onto another, so a group
    # element must give each member what the member as an element of its
    # own gets, bit for bit: hooks one per member against each set's own,
    # a member whose hook is `nothing` taking the call's `boundary` as a
    # set without one does, and one hook for every member that hook in a
    # tuple. `group => nothing` resizes the members only, as `fs =>
    # nothing` does a set.
    roots = (4, 3)
    identity_image(p, m) = (m, 1)
    brickplace(p, x) = x
    h1 = group_hook(brickplace, identity_image, 1)
    h2 = group_hook(brickplace, identity_image, 2)
    i1(x, v) = 1 + sin(x[1]) * cos(2x[2])
    i2(x, v) = 2 + cos(x[1]) * sin(3x[2])
    function adapted(elements, initial, boundary)
        forest = Forest(roots; N=4)
        (_, sets), = chart_groups(forest, 2)
        foreach(fs -> fill!(fs.work, NaN), sets)
        _, passes, converged = adapt_to_initial_data!(elements(sets...); initial=initial,
            flag=(b, k) -> level(k) == 0 && leafbox(forest, k)[1] == (3, 0) ? Refine :
                           Keep, boundary=boundary)
        @test converged && passes == 2
        @test count(k -> level(k) == 1, forest.leaves) == 4
        return map(fs -> copy(fs.work), sets)
    end
    apart = adapted((a, b) -> (a => (PATCH_OPS, h1), b => (PATCH_OPS, h2)), (i1, i2),
                    nothing)
    @test !any(w -> any(isnan, w), apart)
    together = adapted((a, b) -> (SetGroup(a, b) => (PATCH_OPS, (h1, h2)),), ((i1, i2),),
                       nothing)
    @test isequal(together, apart)
    @test isequal(adapted((a, b) -> (SetGroup(a, b) => (PATCH_OPS, (h1, nothing)),),
                          ((i1, i2),), h2), apart)
    @test isequal(adapted((a, b) -> (SetGroup(a, b) => (PATCH_OPS, (nothing, h2)),),
                          ((i1, i2),), h1), apart)
    same = adapted((a, b) -> (a => (PATCH_OPS, h1), b => (PATCH_OPS, h1)), (i1, i2),
                   nothing)
    @test isequal(adapted((a, b) -> (SetGroup(a, b) => (PATCH_OPS, h1),), ((i1, i2),),
                          nothing), same)
    @test isequal(adapted((a, b) -> (SetGroup(a, b) => PATCH_OPS,), ((i1, i2),), h1), same)
    # Resized only, beside a set that adapts.
    forest = Forest(roots; N=4)
    U = FieldSet(forest, 1; G=1)
    (_, sets), = chart_groups(forest, 2)
    schedules, _, converged = adapt_to_initial_data!((U => PATCH_OPS,
                                                      SetGroup(sets...) => nothing);
                                                     initial=(i1, nothing),
                                                     flag=(b, k) -> level(k) == 0 &&
                                                                    leafbox(forest, k)[1] ==
                                                                    (3, 0) ? Refine : Keep)
    @test converged && schedules[2] === nothing
    @test all(fs -> nblocks(fs) == length(forest.leaves), sets)
end

@testset "A group's hooks act in the several-set cycle's fills, before the criterion" begin
    # The criterion may read a member's ghosts beyond the outer sphere,
    # which only the members' hooks write: with them, every such ghost it
    # reads holds the hook's value, a member whose hook is `nothing` taking
    # the call's `boundary`; without them, it reads the `NaN` the members
    # held (the negative control). The cycle's `regrid!` runs without a
    # transfer, so the hooks act in the cycle's own fills only.
    ball = five_disk(4, 1)
    D = ball.D
    shell = ball_shell_index(1, 1)               # the shell over +x, radial along 1
    marker(c) =
        function (fs::FieldSet{T}, b, key, δ, region) where {T}
            for idx in region, v in 1:fs.nvars
                fs.work[Tuple(idx)..., v, b] = T(c)
            end
            return nothing
        end
    # Member `m`'s ghosts beyond the outer face of every block of the shell,
    # across the face's own points only.
    function outer_ghosts(fs, b)
        G, N, c = fs.G, fs.forest.N, staggers(fs)
        along = (G[1] + N + c[1] + 1):size(fs.work, 1)
        across = (G[2] + 1):(G[2] + N + c[2])
        return vec(fs.work[along, across, :, b])
    end
    function adapt_reading(hooks, boundary)
        forest = ball_forest(ball; N=4)
        (_, members), = chart_groups(forest, D; glue=:interpolate)
        foreach(fs -> fill!(fs.work, NaN), members)
        group = SetGroup(members...)
        read = ntuple(_ -> Float64[], D)
        criterion = function (sets)
            g = only(sets)
            for (m, fs) in enumerate(g.sets), b in 1:nblocks(fs)
                patch(forest, blockkey(fs, b)) == shell || continue
                append!(read[m], outer_ghosts(fs, b))
            end
            return centre_root_flags(forest, ball.n)
        end
        element = hooks === nothing ? group => PATCH_OPS : group => (PATCH_OPS, hooks)
        _, _, converged = adapt_to_initial_data!((element,);
                                                 initial=((x, v) -> sin(x[1]),),
                                                 flags=criterion, boundary=boundary)
        @test converged
        return read
    end
    read = adapt_reading((marker(7.0), nothing), marker(9.0))
    @test all(!isempty, read)
    @test all(==(7.0), read[1]) && all(==(9.0), read[2])
    # The negative control.
    read = adapt_reading(nothing, nothing)
    @test any(r -> any(isnan, r), read)
end

@testset "The several-set form refuses a group's element where it does not fit, with the reason" begin
    # A tuple of hooks or of callbacks of the wrong length, hooks for a
    # group only resized, and a tuple as the call's `boundary`, which every
    # set without a hook of its own would be handed, must each be refused
    # before anything moves, saying why.
    forest = swapped_forest()
    _, wx, wy = chart_edges(forest)
    group = SetGroup(wx, wy)
    h = CellBoundary((x, v, δ) -> zero(eltype(x)))
    init = (x, v) -> 1.0
    keep = (b, k) -> Keep
    g = generation(forest)
    @test_throws "got a tuple of 3 for 2 members" adapt_to_initial_data!(
        (group => (PATCH_OPS, (h, h, h)),); initial=(init,), flag=keep)
    @test_throws "got a tuple of 1 for 2 members" adapt_to_initial_data!(
        (group => PATCH_OPS,); initial=((init,),), flag=keep)
    @test_throws "only resized (`group => nothing`)" adapt_to_initial_data!(
        (group => nothing,); initial=(init,), flag=keep)
    @test_throws "`group => operators`" adapt_to_initial_data!(
        (group => (nothing, (h, h)),); initial=(nothing,), flag=keep)
    @test_throws "`boundary` is one hook" adapt_to_initial_data!(
        (group => PATCH_OPS,); initial=(init,), flag=keep, boundary=(h, h))
    @test_throws "`pair => operators` with a RotationPair" adapt_to_initial_data!(
        ((wx, wy) => PATCH_OPS,); initial=(init,), flag=keep)
    @test generation(forest) == g
end
