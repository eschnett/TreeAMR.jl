# Groups of field sets that the forest's maps carry onto each other (M25):
# the edge sets of a one-form along a patch's chart axes, the face sets of
# a flux, which a glue that exchanges two axes carries onto each other.
# This file checks what a group is — its refusals, its tables, its
# layouts, and a RotationPair as a group of two; its fill is checked where
# it is filled.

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
    ab = FieldSet(forest, 2; G=1, centering=edgecentered(2, 1), components=[A[1], B[1]])
    a2 = FieldSet(forest, 1; G=1, centering=edgecentered(2, 2), components=[A[2]])
    b2 = FieldSet(forest, 1; G=1, centering=edgecentered(2, 2), components=[B[2]])
    @test_throws "which members 2 and 3 hold" SetGroup(ab, a2, b2)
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
