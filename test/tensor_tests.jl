# Variables as tensor components (M24): a field set that names its
# variables as components of Cartesian tensors has its `parity`, `rotation`
# and `halfturn` derived, and must fill, unify, pair and interpolate bit for
# bit as the same set declared by hand does. The hand-written declarations
# here are written the way the downstreams write theirs, independently of
# `src/tensors.jl`.

using TreeAMR: SignedPerm, fold_map, multiindex_action, quarter_turn, half_turn,
               mirror_map, identity_map, act, actionhash

# --- The keywords as a downstream writes them --------------------------------

# A component's parity under the mirror of axis `d`: odd where `d` occurs
# an odd number of times among its indices (TreeGeneralizedHarmonic's
# `_component_parity`, TreeHydro's `state_parity` and `flux_parity`).
hand_parity(idx, D) = ntuple(d -> isodd(count(==(d), idx)) ? OddParity : EvenParity, D)

# The signed variable map of a turn, index by index: under the quarter turn
# of `(d1, d2)` an index `d1` reads `d2` with a minus sign and `d2` reads
# `d1` (TreeGeneralizedHarmonic's `_component_rotation`); under the half
# turn both read themselves with a minus sign. The image is sorted within
# the symmetry groups, an antisymmetric swap changing the sign, and looked
# up among the variables.
function hand_turn(comps, groups, d1, d2; half=false)
    return map(comps) do (name, idx)
        s = 1
        img = Int[]
        for i in idx
            if half
                i in (d1, d2) && (s = -s)
                push!(img, i)
            elseif i == d1
                s = -s
                push!(img, d2)
            else
                push!(img, i == d2 ? d1 : i)
            end
        end
        for (anti, g) in groups
            vals = img[g]
            if anti
                inv = count(a < b && vals[a] > vals[b] for a in eachindex(g),
                            b in eachindex(g))
                isodd(inv) && (s = -s)
            end
            img[g] = sort(vals)
        end
        w = findfirst(==((name, Tuple(img))), comps)
        return s * w
    end
end

# The keywords of `comps` (a field's name and a canonical index tuple each)
# over `forest`, for the maps the forest has.
function hand_keywords(comps, groups, forest::Forest{D}) where {D}
    kw = (; parity=[hand_parity(idx, D) for (_, idx) in comps])
    pt = TreeAMR.patch_turn(forest)
    q = pt !== nothing && !pt[2] ? pt[1] : TreeAMR.rotating_dims(forest)
    h = pt !== nothing && pt[2] ? pt[1] : TreeAMR.halfturn_dims(forest)
    q === nothing || (kw = merge(kw, (; rotation=hand_turn(comps, groups, q...))))
    h === nothing || (kw = merge(kw, (; halfturn=hand_turn(comps, groups, h...; half=true))))
    return kw
end

# Declarations in the downstreams' shapes, as index tuples and their
# `TensorField`, with the symmetry groups `hand_turn` needs.
function declarations()
    ρ, E, S = TensorField(:ρ, 0), TensorField(:E, 0), TensorField(:S, 1)
    h = TensorField(:h, 2; symmetric=(1, 2))
    Φ = TensorField(:Φ, 3; symmetric=(2, 3))
    FS, Fρ = TensorField(:FS, 2), TensorField(:Fρ, 1)
    A = TensorField(:A, 1)
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    pairs(a) = [(i, j) for i in a for j in a if i <= j]
    return [
        # TreeHydro's state: a density, the momentum, an energy.
        (:state, [(ρ, ()), (S, (1,)), (S, (2,)), (S, (3,)), (E, ())],
         Tuple{Bool,Vector{Int}}[]),
        # TreeGeneralizedHarmonic's `h_ab`, time index 0.
        (:metric, [(h, p) for p in pairs(0:3)], [(false, [1, 2])]),
        # Its `Φ_iab`.
        (:Φ, [(Φ, (i, p...)) for i in 1:3 for p in pairs(0:3)], [(false, [2, 3])]),
        # TreeHydro's fluxes through faces normal to each axis: the mass flux,
        # and the momentum flux `F^{ed}`, which has no symmetry.
        (:flux, vcat([(Fρ, (d,)) for d in 1:3], [(FS, (e, d)) for e in 1:3 for d in 1:3]),
         Tuple{Bool,Vector{Int}}[]),
        # TreeGRRMHD's potential and an axial vector as its dual.
        (:A, [(A, (i,)) for i in 1:3], Tuple{Bool,Vector{Int}}[]),
        (:B, [(B, (2, 3)), (B, (1, 3)), (B, (1, 2))], [(true, [1, 2])]),
    ]
end

component(f, idx) = f[idx...]

# The forests the declarations are compared over: a brick mirrored at the
# low face of every axis, the quarter and half turns as a brick's seam and as
# a patch's turned glue (in 3D over a mirror of axis 3), and patches with
# mirror faces of their own.
function symmetric_forests(D)
    out = Pair{String,Any}[]
    push!(out, "mirrors" => Forest(ntuple(_ -> 2, D); N=4,
                                   reflecting=ntuple(_ -> (true, false), D)))
    if D >= 2
        for kind in (:quarter, :half)
            brick, patched = seam_forests(D, kind)
            push!(out, "$kind seam" => brick, "$kind glue" => patched)
        end
    end
    D == 2 && push!(out, "own mirrors" => strip_forest(:ownmirror))
    return out
end

# --- The action ----------------------------------------------------------------

@testset "A component's image under a map is the documented one" begin
    # Guards the direction and the sign of the action: a component read
    # from its image instead of its preimage, or a sign taken from the
    # wrong axis, turns `vx` into `+vy` and makes the derived maps disagree
    # with the keywords' documented examples.
    ρ, v = TensorField(:ρ, 0), TensorField(:v, 1)
    g = TensorField(:g, 2; symmetric=(1, 2))
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    vars = [ρ[], v[1], v[2], v[3]]
    signed((src, s)) = src .* s
    @test signed(TreeAMR.variable_action(vars, quarter_turn(1, 2))) == [1, -3, 2, 4]
    @test signed(TreeAMR.variable_action(vars, half_turn(1, 2))) == [1, -2, -3, 4]
    @test signed(TreeAMR.variable_action(vars, mirror_map(3))) == [1, 2, 3, -4]
    # A product of components takes the product of their parities.
    T = TensorField(:T, 2)
    @test act(mirror_map(1), T[1, 2])[2] == -1
    @test act(mirror_map(2), T[1, 2])[2] == -1
    @test act(mirror_map(3), T[1, 2])[2] == 1
    # Canonical images: a symmetric pair sorted, an antisymmetric one signed.
    @test g[3, 1] == g[1, 3]
    @test act(quarter_turn(1, 3), g[1, 3]) == (g[1, 3], -1)
    @test act(quarter_turn(2, 3), B[1, 2]) == (B[1, 3], -1)
    # The time index, and an axis no map of the forest moves, stay.
    h = TensorField(:h, 2; symmetric=(1, 2))
    @test act(quarter_turn(1, 2), h[0, 1]) == (h[0, 2], -1)
    @test act(quarter_turn(1, 2), h[0, 0]) == (h[0, 0], 1)
    @test act(quarter_turn(1, 2), v[3]) == (v[3], 1)
    # An axial vector: `B^x = B_yz` turns as a vector does.
    @test signed(TreeAMR.variable_action([B[2, 3], B[1, 3], B[1, 2]],
                                         quarter_turn(1, 2))) == [2, -1, 3]
    # Maps compose and invert.
    Q = quarter_turn(1, 2)
    @test Q ∘ Q ∘ Q ∘ Q == identity_map()
    @test Q ∘ Q == half_turn(1, 2)
    @test inv(Q) ∘ Q == identity_map()
end

# The old hand-written fold of a derivative's multi-index, as M12 and M21
# wrote it: on a brick, a sign per order along a mirrored axis and along the
# axes a quarter turn negates, and an odd turn exchanging the plane's two
# entries; on patches the permutation `fold_axes` built, column by column.
function old_brick_fold(m, mask, r, (d1, d2))
    flips = 0
    for d in eachindex(m)
        (mask >> (d - 1)) & 1 == 1 && (flips += m[d])
        (r == 1 || r == 2) && d == d1 && (flips += m[d])
        (r == 3 || r == 2) && d == d2 && (flips += m[d])
    end
    m′ = isodd(r) ? Base.setindex(Base.setindex(m, m[d2], d1), m[d1], d2) : m
    return m′, isodd(flips) ? -1 : 1
end

function old_patch_fold(m, mask, turn, (k1, k2))
    D = length(m)
    cols = ntuple(D) do j
        i, σ = j, (mask >> (j - 1)) & 1 == 1 ? -1 : 1
        for _ in 1:turn
            i == k1 ? (i = k2) : i == k2 ? ((i, σ) = (k1, -σ)) : nothing
        end
        (i, σ)
    end
    π = ntuple(i -> something(findfirst(c -> c[1] == i, cols), i), D)
    s = ntuple(i -> cols[π[i]][2], D)
    m′ = ntuple(e -> sum(ntuple(i -> π[i] == e ? m[i] : 0, D)), D)
    return m′, prod(ntuple(i -> isodd(m[i]) ? s[i] : 1, D))
end

@testset "A forest's catalogue holds every map it applies, the identity first" begin
    # The tables are indexed by the catalogue (M25): an entry missing would
    # refuse a schedule the forest builds, one listed twice or in another
    # order on another rank would give a transfer another column, and a
    # glue's turn of the chart axes taken for a Cartesian one would scale
    # a copy, turning a zero's sign.
    plain = Forest((2, 2); N=8)
    mirrors = Forest((2, 2, 2); N=8, reflecting=((true, false), (true, false),
                                                   (true, false)))
    quarter = Forest((2, 2, 1); N=8, rotating=(1, 2),
                     reflecting=((false, false), (false, false), (true, false)))
    half = Forest((1, 2, 1); N=8, halfturn=(1, 2),
                  reflecting=((false, false), (false, false), (true, false)))
    ball = ball_forest(seven_ball(2, 1); N=4)
    # The mirrors' eight products, each with the projections of the walls
    # it leaves alone, the 27 states of three walls; four turns by two
    # mirrors of z, and the projection beside the two that leave z alone;
    # the half turn likewise; the 48 signed permutations of the ball's
    # chart axes, every Cartesian part the identity.
    for (forest, n) in ((plain, 1), (mirrors, 27), (quarter, 10), (half, 6), (ball, 48))
        cat = TreeAMR.map_catalogue(forest)
        @test length(cat) == n
        @test TreeAMR.isidentity(cat.maps[1])
        @test issorted(cat.maps; by=TreeAMR.maporder) && allunique(cat.maps)
        @test all(i -> cat.index[cat.maps[i]] == i, eachindex(cat.maps))
        # Closed under composition, projections aside.
        plainmaps = filter(!TreeAMR.isprojected, cat.maps)
        @test all(Iterators.product(plainmaps, plainmaps)) do (a, b)
            haskey(cat.index, TreeAMR.MapPair(a.chart ∘ b.chart, a.cart ∘ b.cart))
        end
        # Built once per forest.
        @test TreeAMR.map_catalogue(forest) === cat
    end
    @test all(m -> TreeAMR.isidentity(m.cart), TreeAMR.map_catalogue(ball).maps)
    # A Cartesian set on the ball copies across every glue: its tables
    # carry each variable onto itself, unscaled.
    @test identity_tables(FieldSet(ball, 2; G=1))
    # Every transfer of a schedule names an entry, and the identity's
    # transfers name the first.
    fs = FieldSet(quarter, 4; G=1, rotation=(1, -3, 2, 4),
                  parity=[(NoParity, NoParity, EvenParity), (NoParity, NoParity, EvenParity),
                          (NoParity, NoParity, EvenParity), (NoParity, NoParity, OddParity)])
    schedule = GhostSchedule(fs, Operators(prolongation=2, restriction=2))
    groups = collect(Iterators.flatten((schedule.unify, schedule.phase1,
                                        schedule.phase2...)))
    @test all(g -> 1 <= g.mapcol <= length(TreeAMR.map_catalogue(quarter)), groups)
    @test all(g -> g.turned || g.mapcol == 1 || scales(quarter, g), groups)
end

@testset "The fold's map carries a multi-index as the hand-written folds did: D=$D" for
        D in 1:3
    # Guards the derivatives at a folded point (`interpolate!`): the brick's
    # inline signs and swapped multi-indices, and the patches' permutation,
    # are now one action of the fold's map. A sign or an entry that moved
    # differs here for some mirror, turn and order.
    ms = [m for m in Iterators.product(ntuple(_ -> 0:2, D)...) if sum(m) <= 3]
    plane = D >= 2 ? (1, 2) : (0, 0)
    for m in ms, mask in 0:(2^D - 1), r in (D >= 2 ? (0:3) : (0:0))
        P = fold_map(mask, r, plane)
        @test multiindex_action(P, m) == old_patch_fold(m, mask, r, plane)
        # The brick's mirrors are never in the seam's plane.
        D >= 2 && r != 0 && mask & 3 != 0 && continue
        @test multiindex_action(P, m) == old_brick_fold(m, mask, r, plane)
    end
end

@testset "A tensor declaration is refused where it cannot be, with the reason" begin
    # Guards the refusals: a component that is not one, a set that holds a
    # component twice or not the image a turn needs, and two declarations
    # that disagree must each say why rather than build a set that fills
    # wrongly.
    S = TensorField(:S, 1)
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    @test_throws "positions 1:2" TensorField(:g, 2; symmetric=(1, 3))
    @test_throws "overlap" TensorField(:g, 3; symmetric=(1, 2), antisymmetric=(2, 3))
    @test_throws "names 1 indices" S[1, 2]
    @test_throws "outside 0:3" S[4]
    @test_throws "identically zero" B[2, 2]
    @test_throws "minus B[2, 3]" B[3, 2]
    q = Forest((2, 2, 1); N=4, rotating=(1, 2))
    @test_throws "one entry per variable" FieldSet(q, 2; G=1, components=[S[1]])
    @test_throws "both S[1]" FieldSet(q, 2; G=1, components=[S[1], S[1]])
    @test_throws "carried by the quarter turn onto minus S[2]" FieldSet(
        q, 1; G=1, components=[S[1]])
    @test_throws "must be given the same thing twice" FieldSet(
        q, 2; G=1, components=[S[1], S[2]], rotation=(2, -1))
    m = Forest((2, 2); N=4, reflecting=((true, false), (false, false)))
    @test_throws "must be given the same thing twice" FieldSet(
        m, 1; G=1, components=[S[1]], parity=[EvenParity])
    # `NoParity` along an axis without a mirror says nothing, and agrees.
    @test FieldSet(m, 1; G=1, components=[S[1]],
                   parity=[(OddParity, NoParity)]).parity == [(OddParity, NoParity)]
end

# --- The chart basis (M25) ------------------------------------------------------

@testset "A map pair turns a chart index by its chart part and a Cartesian one by the other" begin
    # A chart component taken across a glue as a Cartesian one would keep
    # `A_1` where the patch across holds `±A_2`; a flux's Cartesian index
    # turned by the glue's chart map would mix the conserved vector's
    # components; a mirror on a patch read by its label for a chart index
    # would flip the wrong component.
    A = TensorField(:A, 1; basis=:chart)
    S = TensorField(:S, 1)
    FS = TensorField(:FS, 2; basis=(:cartesian, :chart))
    # A glue whose axis map takes chart axis 1 from axis 2 and axis 2 from
    # axis 1 reversed, turning no Cartesian axis.
    glue = TreeAMR.MapPair(TreeAMR.gather_map((2, 1, 3), (true, false, false)),
                           identity_map())
    @test act(glue, A[1]) == (A[2], 1)
    @test act(glue, A[2]) == (A[1], -1)
    @test act(glue, S[1]) == (S[1], 1)
    @test act(glue, FS[3, 1]) == (FS[3, 2], 1)
    @test act(glue, FS[3, 2]) == (FS[3, 1], -1)
    # A patch's mirror face normal to chart dimension 2 with label 3.
    wall = TreeAMR.MapPair(mirror_map(2), mirror_map(3))
    @test act(wall, A[2]) == (A[2], -1) && act(wall, A[3]) == (A[3], 1)
    @test act(wall, S[3]) == (S[3], -1) && act(wall, S[2]) == (S[2], 1)
    @test act(wall, FS[3, 2]) == (FS[3, 2], 1)
    @test act(wall, FS[1, 2]) == (FS[1, 2], -1)
    @test act(wall, FS[3, 1]) == (FS[3, 1], -1)
    # A turned entry: the chart axes by its axis map, the Cartesian ones by
    # the quarter turn.
    turned = TreeAMR.MapPair(TreeAMR.gather_map((2, 1, 3), (true, false, false)),
                             quarter_turn(1, 2))
    @test act(turned, FS[1, 1]) == (FS[2, 2], -1)
    # On a brick the two parts are one map, and a chart component acts as
    # the Cartesian one.
    Q = quarter_turn(1, 2)
    @test act(TreeAMR.MapPair(Q, Q), A[1])[2] == act(Q, S[1])[2]
    @test act(TreeAMR.MapPair(Q, Q), A[1])[1].indices == act(Q, S[1])[1].indices
end

@testset "A field declared twice is one field: its components are equal and hash alike" begin
    # A downstream declares a set's components in one call and compares
    # them, or looks them up, with those of another; equality by identity
    # of anything the declaration allocates, such as the basis of each
    # index, would make the two declarations differ while printing alike.
    for basis in (:cartesian, :chart, (:cartesian, :chart))
        declare() = TensorField(:FS, 2; basis)
        a, b = declare(), declare()
        @test a == b && isequal(a, b) && hash(a) == hash(b)
        @test [a[i, j] for i in 1:3 for j in 1:3] == [b[i, j] for i in 1:3 for j in 1:3]
        @test hash(a[1, 2]) == hash(b[1, 2])
        @test Dict(a[1, 2] => 1)[b[1, 2]] == 1
    end
    @test TensorField(:A, 1; basis=:chart) != TensorField(:A, 1)
    @test TensorField(:A, 1; basis=:chart) == TensorField(:A, 1; basis=(:chart,))
end

@testset "A chart basis is refused where it cannot be, with the reason" begin
    # An index symmetry across two bases would not survive a map that turns
    # one kind and not the other; a set with a chart index has no keyword
    # declaration that could hold, so one given beside it is refused rather
    # than trusted.
    @test_throws "joins indices of two bases" TensorField(:X, 2; symmetric=(1, 2),
                                                          basis=(:cartesian, :chart))
    @test_throws "is not accepted" TensorField(:X, 1; basis=:logical)
    @test_throws "names 1 indices" TensorField(:X, 2; basis=(:chart,))
    A = TensorField(:A, 1; basis=:chart)
    m = Forest((2, 2); N=4, reflecting=((true, false), (false, false)))
    @test_throws "declared by its components alone" FieldSet(
        m, 1; G=1, components=[A[1]], parity=[OddParity])
    fs = FieldSet(m, 2; G=1, components=[A[1], A[2]])
    @test fs.parity === nothing && fs.rotation === nothing && fs.halfturn === nothing
    @test sprint(show, A) == "TensorField(:A, 1; basis = :chart)"
    @test sprint(show, TensorField(:FS, 2; basis=(:cartesian, :chart))) ==
          "TensorField(:FS, 2; basis = (:cartesian, :chart))"
    # The ranks compare what the maps do: a chart set's components, with
    # their bases, since it has no keywords.
    S = TensorField(:S, 1)
    @test actionhash(fs) != actionhash(FieldSet(m, 2; G=1, components=[S[1], S[2]]))
end

@testset "On a brick a chart set has the Cartesian set's tables and fills as it: $name" for
        D in 1:3, (name, forest) in symmetric_forests(D)
    # On a brick the chart axes are the Cartesian ones, so declaring a set's
    # indices in either basis must change nothing: a difference would be a
    # map the catalogue pairs wrongly, or a column built otherwise.
    TreeAMR.ispatched(forest) && continue
    A = TensorField(:A, 1; basis=:chart)
    S = TensorField(:S, 1)
    Fc = TensorField(:F, 2; basis=(:cartesian, :chart))
    Fk = TensorField(:F, 2)
    ca = [A[d] for d in 1:D]
    ck = [S[d] for d in 1:D]
    # `F_33`, an index past the plane of every turn, so that the set is
    # closed under every map; in 3D a flux through the z face.
    fa = FieldSet(forest, D + 1; G=1, components=[ca; Fc[3, 3]])
    fk = FieldSet(forest, D + 1; G=1, components=[ck; Fk[3, 3]])
    @test same_tables(fa.tables, fk.tables)
    f(x, i) = i <= D ? sin(i * x[1] + x[end]) : x[1] * x[end] + 1
    for fs in (fa, fk)
        fill!(fs.work, NaN)
        fill_by_coordinates!(f, fs)
        sched = GhostSchedule(fs, PATCH_OPS)
        fill_ghosts!(fs, sched; boundary=boundary_by_coordinates(f))
        unify!(fs, sched)
    end
    @test isequal(fa.work, fk.work)
end

@testset "On a patch's mirror a chart set flips by its dimension and fills as the brick's" begin
    # A patch whose reflecting face normal to chart dimension 2 has mirror
    # label 1: a Cartesian vector flips its x component there, a chart
    # one-form the component along the face's normal. So the chart set on
    # the patch must fill as a Cartesian set does on the brick whose wall
    # is normal to y, bit for bit.
    patched = Forest([(roots=(2, 2), extents=((0.0, 2.0), (0.0, 2.0)),
                       mirror=((0, 0), (1, 0)))]; N=4)
    brick = Forest((2, 2); N=4, extents=((0.0, 2.0), (0.0, 2.0)),
                   reflecting=((false, false), (true, false)))
    A = TensorField(:A, 1; basis=:chart)
    S = TensorField(:S, 1)
    fa = FieldSet(patched, 2; G=1, components=[A[1], A[2]])
    fs = FieldSet(patched, 2; G=1, components=[S[1], S[2]])
    fb = FieldSet(brick, 2; G=1, components=[S[1], S[2]])
    wall = TreeAMR.mapindex(TreeAMR.map_catalogue(patched),
                            TreeAMR.MapPair(mirror_map(2), mirror_map(1)))
    @test Array(fa.tables.factors)[:, wall] == [1, -1]
    @test Array(fs.tables.factors)[:, wall] == [-1, 1]
    f(x, i) = (sin(x[1] + 2x[2]), cos(x[1] - x[2]))[i]
    for fs in (fa, fb)
        fill!(fs.work, NaN)
        fill_by_coordinates!(f, fs)
        sched = GhostSchedule(fs, PATCH_OPS)
        fill_ghosts!(fs, sched; boundary=boundary_by_coordinates(f))
        unify!(fs, sched)
    end
    @test isequal(fa.work, fb.work)
end

@testset "A RotationPair of chart sets on a brick is the Cartesian pair" begin
    # A pair's tables come from the components of both when they have a
    # chart index: on a brick they must be the keyword pair's.
    q = Forest((2, 2); N=4, rotating=(1, 2))
    B = TensorField(:B, 2; antisymmetric=(1, 2), basis=:chart)
    Bk = TensorField(:B, 2; antisymmetric=(1, 2))
    layout(d) = (; G=ntuple(e -> e == d ? 1 : 2, 2), centering=facecentered(2, d))
    pc = RotationPair(FieldSet(q, 1; layout(1)..., components=[B[2, 3]]),
                      FieldSet(q, 1; layout(2)..., components=[B[1, 3]]))
    pk = RotationPair(FieldSet(q, 1; layout(1)..., components=[Bk[2, 3]]),
                      FieldSet(q, 1; layout(2)..., components=[Bk[1, 3]]))
    @test same_tables(pc.atables, pk.atables) && same_tables(pc.btables, pk.btables)
end

# --- Equivalence with the keywords ---------------------------------------------

@testset "Declared as components, a set has the keywords' tables bit for bit: D=$D" for
        D in 2:3
    # Guards the derivation against the declarations the downstreams write
    # by hand: a parity, a turn's variable or its sign that differs for any
    # component of a scalar, vector, metric, `Φ_iab`, flux or axial vector,
    # on any symmetric forest, shows here as a table that differs.
    for (name, forest) in symmetric_forests(D), (what, decl, groups) in declarations()
        comps = [(f.name, Tuple(idx)) for (f, idx) in decl]
        cs = [component(f, idx) for (f, idx) in decl]
        n = length(cs)
        kw = hand_keywords(comps, groups, forest)
        fc = FieldSet(forest, n; G=1, components=cs)
        fk = FieldSet(forest, n; G=1, kw...)
        same = isequal(fc.parity, fk.parity) && isequal(fc.rotation, fk.rotation) &&
               isequal(fc.halfturn, fk.halfturn) && same_tables(fc.tables, fk.tables)
        same || @info "differs" name what fc.parity fk.parity fc.rotation fk.rotation
        @test same
        @test actionhash(fc) == actionhash(fk)
        # Both forms given, agreeing, keep the keywords.
        fb = FieldSet(forest, n; G=1, components=cs, kw...)
        @test same_tables(fb.tables, fk.tables) && fb.components == cs
    end
end

@testset "Declared as components, a set fills and unifies as the keywords' set: $kind" for
        kind in (:quarter, :half)
    # Guards the whole path, not only the tables: the same data filled and
    # unified through a set declared by components and one declared by hand,
    # on a refined brick with a seam over a mirror, must agree in every
    # stored bit.
    brick, _ = seam_forests(3, kind; refine=true)
    v = TensorField(:v, 1)
    cs = [v[1], v[2], v[3]]
    kw = hand_keywords([(:v, (1,)), (:v, (2,)), (:v, (3,))], Tuple{Bool,Vector{Int}}[],
                       brick)
    for C in (cellcentered(3), vertexcentered(3))
        fc = FieldSet(brick, 3; G=1, centering=C, components=cs)
        fk = FieldSet(brick, 3; G=1, centering=C, kw...)
        f(x, i) = (sin(x[1] + 2x[2]), cos(x[2] - x[3]), x[1] * x[3])[i]
        for fs in (fc, fk)
            fill!(fs.work, NaN)
            fill_by_coordinates!(f, fs)
            sched = GhostSchedule(fs, PATCH_OPS)
            fill_ghosts!(fs, sched; boundary=boundary_by_coordinates(f))
            unify!(fs, sched)
        end
        @test isequal(fc.work, fk.work)
    end
end

@testset "A RotationPair of components has the keyword pair's tables: D=$D" for D in 2:3
    # Guards the pair: two face sets that turn into each other, declared as
    # `B_yz` and `B_xz`, must derive the maps a pair declared by hand has,
    # and a partner that does not hold the image must be refused, naming it.
    q = Forest(ntuple(d -> d == 3 ? 1 : 2, D); N=4, rotating=(1, 2))
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    layout(d) = (; G=ntuple(e -> e == d ? 1 : 2, D), centering=facecentered(D, d))
    a = FieldSet(q, 1; layout(1)..., components=[B[2, 3]])
    b = FieldSet(q, 1; layout(2)..., components=[B[1, 3]])
    ak = FieldSet(q, 1; layout(1)..., rotation=(1,), parity=[hand_parity((2, 3), D)])
    bk = FieldSet(q, 1; layout(2)..., rotation=(-1,), parity=[hand_parity((1, 3), D)])
    pc, pk = RotationPair(a, b), RotationPair(ak, bk)
    @test same_tables(pc.atables, pk.atables) && same_tables(pc.btables, pk.btables)
    wrong = FieldSet(q, 1; layout(2)..., components=[B[1, 2]])
    @test_throws "must be B[1, 3]" RotationPair(a, wrong)
end

@testset "A set declared otherwise on one rank is refused on every rank" begin
    # Guards the ranks' comparison: a set's maps are not in its messages, so
    # one rank declaring a variable odd and another even would fill ghosts
    # with different signs and no error. The schedule's build, which every
    # rank enters, must refuse it on all of them.
    P = 2
    comms = gather_ranks(P)
    results = on_ranks(P) do r
        forest = Forest((4, 2); N=4, reflecting=((true, false), (false, false)),
                        comm=comms[r])
        par = r == 1 ? [OddParity] : [EvenParity]
        fs = FieldSet(forest, 1; G=1, parity=par)
        try
            GhostSchedule(fs, PATCH_OPS)
            return nothing
        catch e
            return sprint(showerror, e)
        end
    end
    @test all(r -> r !== nothing && occursin("different", r), results)
    # Declared alike, they build.
    comms = gather_ranks(P)
    built = on_ranks(P) do r
        forest = Forest((4, 2); N=4, reflecting=((true, false), (false, false)),
                        comm=comms[r])
        S = TensorField(:S, 1)
        GhostSchedule(FieldSet(forest, 2; G=1, components=[S[1], S[2]]), PATCH_OPS)
    end
    @test all(s -> s isa GhostSchedule, built)
end

# --- interpolate!'s fold ---------------------------------------------------------

# A scalar the brick's maps leave alone, its gradient and its Hessian,
# a scalar, a vector and a symmetric tensor whose derivatives up to second
# order are known exactly: `s = x⁴ + y⁴ + x²y²`, of degree four, which
# `Lagrange(6)` reproduces.
const FOLD_TERMS = ((1, 4, 0), (1, 0, 4), (1, 2, 2))
function fold_poly(x, a)
    v = 0.0
    for (c, p, q) in FOLD_TERMS
        (a[1] > p || a[2] > q) && continue
        f = c * prod(p - k for k in 0:(a[1] - 1); init=1) *
            prod(q - k for k in 0:(a[2] - 1); init=1)
        v += f * x[1]^(p - a[1]) * x[2]^(q - a[2])
    end
    return v
end
const FOLD_VARS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
fold_data(x, i) = fold_poly(x, FOLD_VARS[i])

@testset "interpolate! folds a tensor's second derivatives through the fold's map: $kind" for
        kind in (:mirrors, :quarter, :half)
    # Guards the derivatives at a folded point on a brick: each of a vector's
    # and a symmetric tensor's derivatives up to second order, at points
    # beyond every mirror and seam, must be the exact derivative of the
    # polynomial they hold. A derivative sign or a multi-index the fold
    # carried wrong differs by order one.
    ρ, v = TensorField(:ρ, 0), TensorField(:v, 1)
    T = TensorField(:T, 2; symmetric=(1, 2))
    cs = [ρ[], v[1], v[2], T[1, 1], T[1, 2], T[2, 2]]
    forest = kind === :mirrors ?
             Forest((2, 2); N=8, reflecting=((true, false), (true, false))) :
             kind === :quarter ? Forest((2, 2); N=8, rotating=(1, 2)) :
             Forest((2, 2); N=8, halfturn=(1, 2), extents=((0.0, 2.0), (-1.0, 1.0)))
    fs = FieldSet(forest, 6; G=3, centering=vertexcentered(2), components=cs)
    fill_by_coordinates!(fold_data, fs)
    fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                 boundary=boundary_by_coordinates(fold_data))
    lo = kind === :half ? -0.9 : -1.9
    hi = kind === :half ? 0.9 : 1.9
    rng = Xoshiro(24)
    xs = [(3.8 * rand(rng) - 1.9, lo + (hi - lo) * rand(rng)) for _ in 1:80]
    filter!(x -> x[1] < 0 || (kind !== :half && x[2] < 0), xs)
    derivs = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    res = interpolate(fs, xs, Lagrange(6); derivs=derivs)
    worst = 0.0
    for (j, x) in enumerate(xs), i in 1:6, (k, m) in enumerate(derivs)
        exact = fold_poly(x, FOLD_VARS[i] .+ m)
        worst = max(worst, abs(res.values[i, k, j] - exact))
    end
    @test worst < 1e-9
end

@testset "interpolate! through a turned glue folds a tensor's derivatives: $kind" for
        kind in (:quarter, :half)
    # Guards the patches' fold (`chain_folded_point!`): a scalar, its
    # gradient and its Hessian on one patch glued to itself by a turn,
    # through the identity atlas, against the full plane. A Hessian
    # component turned or signed wrong, or a second derivative carried back
    # wrong, differs from the full plane's.
    _, patched = seam_forests(2, kind; N=8)
    full = kind === :quarter ? Forest((4, 4); N=8, extents=((-2.0, 2.0), (-2.0, 2.0))) :
           Forest((4, 2); N=8, extents=((-2.0, 2.0), (0.0, 2.0)))
    c = kind === :quarter ? 0.0 : 1.0
    f(x) = (y = x[2] - c;
            (x[1]^2 * y^2 + cos(x[1]) + cos(y), 2x[1] * y^2 - sin(x[1]),
             2x[1]^2 * y - sin(y), 2y^2 - cos(x[1]), 4x[1] * y, 2x[1]^2 - cos(y)))
    ρ, v = TensorField(:ρ, 0), TensorField(:v, 1)
    T = TensorField(:T, 2; symmetric=(1, 2))
    fp = FieldSet(patched, 6; G=1, centering=elementcentered(2), P=3,
                  components=[ρ[], v[1], v[2], T[1, 1], T[1, 2], T[2, 2]])
    ff = FieldSet(full, 6; G=1, centering=elementcentered(2), P=3)
    fill_by_coordinates!((x, i) -> f(x)[i], fp)
    fill_by_coordinates!((x, i) -> f(x)[i], ff)
    xs = [(3.6 * ((7j) % 31) / 31 - 1.8, 3.6 * ((11j) % 29) / 29 - 1.8 + c) for j in 1:60]
    filter!(x -> kind === :quarter ? (x[1] < 0 || x[2] < 0) : x[1] < 0 && 0 < x[2] < 2, xs)
    @test length(xs) > 15
    derivs = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    p = interpolate(fp, xs, ElementPolynomial(); derivs=derivs, atlas=IdentityAtlas{2}())
    q = interpolate(ff, xs, ElementPolynomial(); derivs=derivs)
    @test maximum(abs, p.values - q.values) < 1e-10 * maximum(abs, q.values)
end
