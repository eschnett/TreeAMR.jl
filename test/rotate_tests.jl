# M12: a rotating seam — the forest (step 1), the turned ghosts (steps
# 2–3), regrid and conservation (step 4), interpolation (step 5), and the
# wave equation on a quadrant against the full plane (step 8).
#
# Only one quadrant of the plane is stored, and the low face of `d1` is
# glued to the low face of `d2` by a quarter turn. The tree sees the
# seam: the neighbor search returns the real leaves across it with their
# orientation, and balance keeps the two sides of it at one level. Every
# claim is stated against the unfolded forest of `ghost_oracles.jl`,
# built from turned `Rational` boxes, never against the seam's own key
# arithmetic.
#
# This file's definitions are in `helpers/rotate.jl`.

using KernelAbstractions: @kernel, @index, @Const
using TreeAMR: oriented_neighbors, virtual_offset, real_direction, rotating_dims,
               hasrotating

@testset "A rotating seam is refused where it cannot be glued" begin
    # A seam declared where the two low faces cannot be glued root for
    # root, or across a face that already means something else, must be
    # refused with the reason, not found later as a wrong neighbor.
    @test_throws "needs at least two dimensions" Forest((2,); N=4, rotating=(1, 2))
    @test_throws "outside 1:2" Forest((2, 2); N=4, rotating=(1, 3))
    @test_throws "outside 1:2" Forest((2, 2); N=4, rotating=(0, 1))
    @test_throws "names dimension 2 twice" Forest((2, 2); N=4, rotating=(2, 2))
    @test_throws "as many roots along dimension 1 as along 2" Forest((2, 1); N=4,
                                                                     rotating=(1, 2))
    @test_throws "dimension 2 is periodic" Forest((2, 2); N=4, periodic=(false, true),
                                                  rotating=(1, 2))
    @test_throws "dimension 1 has a reflecting face" Forest((2, 2); N=4,
                                                            reflecting=((false, true),
                                                                        (false, false)),
                                                            rotating=(1, 2))
    @test_throws "open question" Forest((2, 2, 1); N=4,
                                        reflecting=((false, false), (true, false),
                                                    (false, false)),
                                        rotating=(2, 1))
    # The third dimension may be anything.
    @test hasrotating(Forest((2, 2, 1); N=4, periodic=(false, false, true),
                             rotating=(1, 2)))
    @test hasrotating(Forest((2, 2, 1); N=4, rotating=(2, 1),
                             reflecting=((false, false), (false, false), (true, false))))
    # Either order; the pair as given, and none by default.
    @test rotating_dims(Forest((2, 1, 2); N=4, rotating=(3, 1))) == (3, 1)
    @test rotating_dims(Forest((2, 2); N=4)) === nothing
    @test Forest((2, 2); N=4).rotating == (0, 0)
    @test Forest{Float32}((2, 2); N=4, rotating=(1, 2)).rotating == (1, 2)
    @test Forest((2, 2); N=4, rotating=(1, 2),
                 extents=((0.0f0, 1.0f0), (0.0f0, 1.0f0))).rotating == (1, 2)

    forest = Forest((2, 2); N=8, rotating=(1, 2))

    # The digest's brick tells a seam from none, so ranks that disagree
    # about it are refused.
    plain = Forest((2, 2); N=8)
    @test TreeAMR.ForestDigest(forest, UInt(0), false).brick !=
          TreeAMR.ForestDigest(plain, UInt(0), false).brick
    @test !TreeAMR.sameforest(TreeAMR.ForestDigest(forest, UInt(0), false),
                              TreeAMR.ForestDigest(plain, UInt(0), false))
end

@testset "The seam's direction and offset maps turn by the rotation" begin
    # A wrong sign or swap here sends the finer-neighbor search to the
    # wrong children, or a restriction to the wrong stencil. Stated
    # against the turned boxes: the direction is the turn of a unit step,
    # and the offset that of a child's box inside its parent.
    for (d1, d2) in ((1, 2), (2, 1), (1, 3), (3, 2)), r in 0:3
        for δ in alldirections(Val(3))
            unit = (ntuple(_ -> 0//1, 3), ntuple(d -> δ[d] // 1, 3))
            turned = rotate_box(unit, -r, d1, d2)
            expected = ntuple(d -> Int(turned[1][d] + turned[2][d]), 3)
            @test real_direction(δ, r, d1, d2) == expected
        end
        for o in Iterators.product(0:1, 0:1, 0:1)
            # The child's box in its parent of size 2 centred on the axis,
            # turned forward by r into the virtual frame.
            box = (ntuple(d -> o[d] - 1//1, 3), ntuple(d -> o[d] + 0//1, 3))
            lo, _ = rotate_box(box, r, d1, d2)
            @test virtual_offset(o, r, d1, d2) == ntuple(d -> Int(lo[d]) + 1, 3)
        end
    end
end

@testset "The seam's neighbors are the unfolded forest's, turned back" begin
    # The tree glues the two low faces by a quarter turn: a wrong
    # orientation, a wrong real node, or a finer search in the wrong
    # direction would hand the schedule the wrong source. Against the
    # unfolded forest, on random unbalanced quadrants and then after
    # balance!, in D = 2 and in D = 3 with the third dimension outer,
    # periodic or reflecting at its low face.
    rng = MersenneTwister(1212)
    seen = Dict{Tuple{Int,Symbol},Int}()
    cases = [(Val(2), (1, 2), :outer), (Val(2), (2, 1), :outer),
             (Val(3), (1, 2), :outer), (Val(3), (1, 2), :periodic),
             (Val(3), (1, 2), :reflecting), (Val(3), (3, 1), :periodic),
             (Val(3), (2, 3), :reflecting)]
    for (V, rot, other) in cases, trial in 1:(V === Val(2) ? 6 : 3)
        quad = random_rotating_forest(rng, V; rotating=rot, M=rand(rng, 1:2),
                                      other=other, nsteps=V === Val(2) ? 30 : 12,
                                      maxlvl=3)
        bad, s = seam_neighbor_mismatches(quad)
        @test bad == 0
        mergewith!(+, seen, s)

        balance!(quad)
        @test isbalanced(quad)
        bad, s = seam_neighbor_mismatches(quad)
        @test bad == 0
        mergewith!(+, seen, s)
        full, _, _ = unfolded_forest(quad)
        d1, d2 = rot
        # Balanced and conforming, judged on the unfolded forest, which
        # has no seam for the package to know about.
        @test isbalanced(full)
        @test seam_conforming(full, d1, d2)
        V === Val(2) && trial == 1 &&
            @test balanced_by_geometry(full, full.leaves) && tiles_brick(full, full.leaves)
        # And accepted by the checked leaf path, as it was produced.
        @test Forest(quad.roots; N=4, periodic=quad.periodic,
                     reflecting=TreeAMR.reflecting_faces(quad), rotating=rot,
                     leaves=quad.leaves).leaves == quad.leaves
    end
    # Every orientation met every kind of neighbor, and none at all:
    # beyond an outer face, or across the seam and out again.
    for r in 0:3, kind in (:same, :coarser, :finer, :none)
        @test get(seen, (r, kind), 0) > 0
    end
end

@testset "A block at the axis is its own neighbor in three directions" begin
    # The quarter turns fix the axis, so the block there sees itself
    # beyond the seam on either side and across the corner, as a single
    # periodic root sees itself.
    forest = Forest((1, 1); N=4, rotating=(1, 2))
    k = only(forest.leaves)
    turned(r) = TreeAMR.Crossing(r, 0)
    @test oriented_neighbors(forest, k, (-1, 0)) == (turned(1), [k])
    @test oriented_neighbors(forest, k, (0, -1)) == (turned(3), [k])
    @test oriented_neighbors(forest, k, (-1, -1)) == (turned(2), [k])
    # Beyond the seam and the high face at once: nothing, but the
    # orientation of the region stepped into.
    @test oriented_neighbors(forest, k, (-1, 1)) == (turned(1), MortonKey{2}[])
    @test oriented_neighbors(forest, k, (1, -1)) == (turned(3), MortonKey{2}[])
    @test oriented_neighbors(forest, k, (1, 0)) == (turned(0), MortonKey{2}[])
    @test neighbor_keys(forest, k, (-1, 0)) == [k]

    # The seam is not a reflecting face: wall_direction finds only the
    # wall outside the plane.
    octant = Forest((1, 1, 1); N=4, rotating=(1, 2),
                    reflecting=((false, false), (false, false), (true, false)))
    k = only(octant.leaves)
    @test TreeAMR.wall_direction(octant, k, (-1, 0, -1)) ==
          ((-1, 0, 0), (TreeAMR.OuterFace, TreeAMR.OuterFace, TreeAMR.ReflectingFace))
    @test oriented_neighbors(octant, k, (-1, 0, 0)) == (turned(1), [k])
end

@testset "Balance makes the seam conforming, and the leaf path refuses it otherwise" begin
    # Conformity is what keeps every coarse-fine face off the seam; a
    # list that breaks it would give the interface restriction a face it
    # cannot handle, so it must be refused with the reason.
    forest = Forest((2, 2); N=4, rotating=(1, 2))
    # Root (0, 1) lies on the low face of dimension 1; across the seam
    # its face neighbor is root (1, 0), on the low face of dimension 2.
    up = only(filter(k -> root_position(forest, k.root) == (0, 1), forest.leaves))
    right = only(filter(k -> root_position(forest, k.root) == (1, 0), forest.leaves))
    refine!(forest, up)
    lopsided = copy(forest.leaves)
    # One level apart is 2:1 balanced, so only the seam rule is broken.
    @test balanced_by_geometry(Forest((2, 2); N=4), lopsided)
    @test !isbalanced(forest)
    @test Forest((2, 2); N=4, leaves=lopsided).leaves == lopsided
    @test_throws "not conforming at the rotating seam" Forest((2, 2); N=4,
                                                              rotating=(1, 2),
                                                              leaves=lopsided)
    @test_throws "across the seam's face" Forest((2, 2); N=4, rotating=(1, 2),
                                                 leaves=lopsided)
    balance!(forest)
    # The image root is refined to match, and nothing else.
    @test !isleaf(forest, right) && all(c -> isleaf(forest, c), childkeys(right))
    @test nleaves(forest) == 2 + 2 * 4
    @test isbalanced(forest)
    @test Forest((2, 2); N=4, rotating=(1, 2), leaves=forest.leaves).leaves ==
          forest.leaves

    # A level deeper, inside one root: the seam's face still wants one
    # level, from the leaves on either side of it.
    forest = Forest((1, 1); N=4, rotating=(1, 2))
    refine!(forest, only(forest.leaves))
    corner = only(filter(k -> k.coords == (1, 0), forest.leaves))
    refine!(forest, corner)                 # on the low face of dimension 2
    balance!(forest)
    image = MortonKey{2}(0, 1, (0, 1))      # its image on the low face of dimension 1
    @test !isleaf(forest, image)
    @test seam_conforming(first(unfolded_forest(forest)), 1, 2)

    # The ordinary 2:1 refusal is still the ordinary one.
    deep = Forest((2, 2); N=4, rotating=(1, 2))
    far = only(filter(k -> root_position(deep, k.root) == (1, 1), deep.leaves))
    refine!(deep, far)
    refine!(deep, first(childkeys(far)))
    @test_throws "not 2:1 balanced" Forest((2, 2); N=4, rotating=(1, 2),
                                           leaves=deep.leaves)
end

@testset "Completing marks moves no leaf by more than one level across the seam" begin
    # The regrid transfer is parent/child only; the seam rule raises a
    # leaf to its image's new level, and that must never be two levels
    # from its old one, or the transfer would have no source.
    rng = MersenneTwister(4242)
    for (V, rot, other) in ((Val(2), (1, 2), :outer), (Val(2), (2, 1), :outer),
                            (Val(3), (1, 2), :reflecting), (Val(3), (1, 3), :periodic)),
        trial in 1:(V === Val(2) ? 8 : 3), buffer in (0, 1)
        forest = random_rotating_forest(rng, V; rotating=rot, M=rand(rng, 1:2),
                                        other=other, nsteps=V === Val(2) ? 24 : 10,
                                        maxlvl=3)
        balance!(forest)
        flags = [rand(rng, (Refine, Keep, Coarsen, Coarsen)) for _ in forest.leaves]
        new = complete_marks(forest, flags; buffer=buffer)
        old = Set(forest.leaves)
        moved = count(new) do k
            k in old && return false
            level(k) > 0 && parentkey(k) in old && return false
            return !all(c -> c in old, childkeys(k))
        end
        @test moved == 0
        rebuilt = Forest(forest.roots; N=4, periodic=forest.periodic,
                         reflecting=TreeAMR.reflecting_faces(forest),
                         outflow=TreeAMR.outflow_faces(forest), rotating=rot, leaves=new)
        @test seam_conforming(first(unfolded_forest(rebuilt)), rot...)
    end
end

@testset "Adjacency across the seam is mutual, so every rank finds its targets" begin
    # A distributed schedule finds the remote targets of its blocks as
    # their neighbors (`remote_neighbors`), which needs adjacency to be
    # discoverable from both sides, across the seam as anywhere.
    rng = MersenneTwister(77)
    for (V, rot, other) in ((Val(2), (1, 2), :outer), (Val(3), (2, 1), :periodic)),
        trial in 1:3
        forest = random_rotating_forest(rng, V; rotating=rot, M=2, other=other,
                                        nsteps=V === Val(2) ? 24 : 10, maxlvl=3)
        balance!(forest)
        n = nleaves(forest)
        touching = [Set(find_leaf(forest, nb)
                        for δ in alldirections(V)
                        for nb in neighbor_keys(forest, forest.leaves[i], δ))
                    for i in 1:n]
        @test all(i -> all(j -> i in touching[j], touching[i]), 1:n)
        # Across the seam, by the unfolded forest: some pair is adjacent
        # only through it.
        full, image, back = unfolded_forest(forest)
        @test any(1:n) do i
            any(alldirections(V)) do δ
                any(nf -> first(back(nf)) != 0,
                    neighbor_keys(full, image(forest.leaves[i], 0), δ))
            end
        end
        for cut in (1, n ÷ 2, n - 1)
            range = 1:cut
            expected = sort!(unique!([j for i in range for j in touching[i]
                                      if !(j in range)]))
            @test TreeAMR.remote_neighbors(forest, range) == expected
        end
    end
end

# --- Steps 2 and 3: the field sets, and the ghosts across the seam ----------
#
# A ghost beyond the seam is the turned image of real data: read through
# the quarter turn's axis map and the field set's signed variable map, in
# the ordinary phases. Every claim is stated against data covariant under
# the turn, written out by formula, and against the full plane the
# quadrant folds, which holds the turned data explicitly.

@testset "A field set's rotation is refused where it cannot turn the variables" begin
    # A map that is not a quarter turn of the variables would fill the
    # seam's ghosts with the wrong variable or the wrong sign, silently;
    # it must be refused with the reason.
    forest = Forest((2, 2); N=8, rotating=(1, 2))
    @test_throws "needs `rotation`" FieldSet(forest, 3; G=1)
    @test_throws "one entry per variable" FieldSet(forest, 3; G=1, rotation=(1, -3))
    @test_throws "vector or tuple" FieldSet(forest, 1; G=1, rotation=1)
    @test_throws "nonzero integer" FieldSet(forest, 1; G=1, rotation=(1.0,))
    @test_throws "not a signed permutation" FieldSet(forest, 2; G=1, rotation=(1, 1))
    @test_throws "not a signed permutation" FieldSet(forest, 2; G=1, rotation=(0, 2))
    @test_throws "not a signed permutation" FieldSet(forest, 2; G=1, rotation=(1, 3))
    # Four quarter turns are none: a three-cycle is not a turn of
    # anything, and a sign that does not come back is not either.
    @test_throws "turned four times is not the identity" FieldSet(forest, 3; G=1,
                                                                  rotation=(2, 3, 1))
    @test_throws "turned four times is not the identity" FieldSet(forest, 4; G=1,
                                                                  rotation=(2, 3, 4, -1))
    # A vector, either order of the pair, and an axial vector's pseudo
    # sign are all quarter turns.
    @test FieldSet(forest, 3; G=1, rotation=(1, -3, 2)).rotation == [1, -3, 2]
    @test FieldSet(forest, 3; G=1, rotation=[1, 3, -2]).rotation == [1, 3, -2]
    @test FieldSet(forest, 1; G=1, rotation=(-1,)).rotation == [-1]

    # The mirror and the turn commute, so a variable and its image need
    # one parity in a reflecting dimension.
    octant = Forest((2, 2, 1); N=8, rotating=(1, 2),
                    reflecting=((false, false), (false, false), (true, false)))
    @test_throws "must have the same parity there" FieldSet(octant, 2; G=1,
        rotation=(-2, 1), parity=[(NoParity, NoParity, EvenParity),
                                  (NoParity, NoParity, OddParity)])
    @test FieldSet(octant, 2; G=1, rotation=(-2, 1),
                   parity=[(NoParity, NoParity, OddParity),
                           (NoParity, NoParity, OddParity)]).rotation == [-2, 1]

    # Over a forest without a seam the rotation may be omitted, and if
    # given is checked for its shape and otherwise ignored, as parity is,
    # so nothing written before M12 changes.
    plain = Forest((2, 2); N=8)
    @test FieldSet(plain, 1; G=1).rotation === nothing
    @test FieldSet(plain, 1; G=1).tables === nothing
    @test FieldSet(plain, 2; G=1, rotation=(2, 1)).tables === nothing
    @test_throws "not a signed permutation" FieldSet(plain, 2; G=1, rotation=(2, 2))
    # An asymmetric set's map is its partner's business, so a lone one is
    # not judged by its fourth power.
    @test FieldSet(forest, 3; G=(1, 2), rotation=(2, 3, 1)).rotation == [2, 3, 1]
end

@testset "The rotation tables compose the quarter turns and keep the parity columns" begin
    # The kernel reads variable `vars[v, c]` and multiplies by the factor at
    # column `c` of the map it applies (M25): a wrong composition puts the
    # wrong component or sign two or three turns away, and a wrong mirror
    # column would change every mirrored transfer of M10.
    forest = Forest((2, 2, 1); N=8, rotating=(1, 2),
                    reflecting=((false, false), (false, false), (true, false)))
    parity = [(NoParity, NoParity, EvenParity), (NoParity, NoParity, EvenParity),
              (NoParity, NoParity, EvenParity), (NoParity, NoParity, OddParity)]
    fs = FieldSet(forest, 4; G=1, rotation=(1, -3, 2, 4), parity=parity)
    # The catalogue: the four turns, with and without the mirror of z, and
    # the projection on the wall plane beside the two products of mirrors
    # that leave z alone.
    @test size(fs.tables.factors) == (4, 10)
    @test reduce(hcat, varcolumn(fs, 0, r) for r in 0:3) ==
          Int32[1 1 1 1; 2 3 2 3; 3 2 3 2; 4 4 4 4]
    nomirror(r) = factorcolumn(fs, 0, r)
    @test nomirror(0) == [1, 1, 1, 1]
    @test nomirror(1) == [1, -1, 1, 1]           # vx′ = −vy, vy′ = vx
    @test nomirror(2) == [1, -1, -1, 1]          # a half turn negates the plane
    @test nomirror(3) == [1, 1, -1, 1]
    # The mirror columns without a turn are M10's table; a mirrored and
    # turned column multiplies the two.
    flat = FieldSet(Forest((2, 2, 1); N=8,
                           reflecting=((false, false), (false, false), (true, false))),
                    4; G=1, parity=parity)
    @test factorcolumn(fs, 0b100, 0) == factorcolumn(flat, 0b100, 0) == [1, 1, 1, -1]
    @test factorcolumn(fs, 0b100, 1) == [1, -1, 1, -1]
    # A rotating forest without a reflecting face still has the table,
    # for the signs; a forest with neither has none.
    @test FieldSet(Forest((2, 2); N=8, rotating=(1, 2)), 1; G=1,
                   rotation=(1,)).tables.factors == ones(1, 4)
end

@testset "A RotationPair is refused unless its two sets turn into each other" begin
    # The pair's tables read one set's data for the other's ghosts; a
    # mismatched pair would read the wrong layout, variable or sign.
    forest = Forest((2, 2); N=8, rotating=(1, 2))
    Bx(; kw...) = FieldSet(forest, 1; G=(1, 2), centering=facecentered(2, 1),
                           rotation=(-1,), kw...)
    By(; kw...) = FieldSet(forest, 1; G=(2, 1), centering=facecentered(2, 2),
                           rotation=(1,), kw...)
    pair = RotationPair(Bx(), By())
    @test pair isa RotationPair
    @test [varcolumn(pair.atables, forest, 0, r)[1] for r in 0:3] == [1, 1, 1, 1]
    @test [membercolumn(pair.atables, forest, 0, r) for r in 0:3] == [1, 2, 1, 2]
    @test [membercolumn(pair.btables, forest, 0, r) for r in 0:3] == [2, 1, 2, 1]
    @test [factorcolumn(pair.atables, forest, 0, r)[1] for r in 0:3] == [1, -1, -1, 1]
    @test [factorcolumn(pair.btables, forest, 0, r)[1] for r in 0:3] == [1, 1, -1, -1]

    other = Forest((2, 2); N=8, rotating=(1, 2))
    @test_throws "over one forest" RotationPair(Bx(), FieldSet(other, 1; G=(2, 1),
        centering=facecentered(2, 2), rotation=(1,)))
    plain = Forest((2, 2); N=8)
    @test_throws "needs a forest with a rotating seam" RotationPair(
        FieldSet(plain, 1; G=(1, 2), centering=facecentered(2, 1)),
        FieldSet(plain, 1; G=(2, 1), centering=facecentered(2, 2)))
    @test_throws "each other's layout" RotationPair(Bx(), Bx())
    @test_throws "each other's layout" RotationPair(Bx(), FieldSet(forest, 1; G=(1, 2),
        centering=facecentered(2, 2), rotation=(1,)))
    @test_throws "turns into itself" RotationPair(FieldSet(forest, 1; G=1, rotation=(1,)),
                                                  FieldSet(forest, 1; G=1, rotation=(1,)))
    @test_throws "same number of variables" RotationPair(Bx(), FieldSet(forest, 2;
        G=(2, 1), centering=facecentered(2, 2), rotation=(1, 2)))
    @test_throws "one element type" RotationPair(Bx(), FieldSet{Float32}(forest, 1;
        G=(2, 1), centering=facecentered(2, 2), rotation=(1,)))
    # Q_a Q_b a quarter turn of the variables themselves: its square is
    # −I, not I.
    @test_throws "Q_a Q_b Q_a Q_b are not the identity" RotationPair(
        FieldSet(forest, 2; G=(1, 2), centering=facecentered(2, 1), rotation=(-2, 1)),
        FieldSet(forest, 2; G=(2, 1), centering=facecentered(2, 2), rotation=(1, 2)))
    octant = Forest((2, 2, 1); N=8, rotating=(1, 2),
                    reflecting=((false, false), (false, false), (true, false)))
    @test_throws "must have the same parity there" RotationPair(
        FieldSet(octant, 1; G=(1, 2, 1), centering=facecentered(3, 1), rotation=(-1,),
                 parity=[(NoParity, NoParity, EvenParity)]),
        FieldSet(octant, 1; G=(2, 1, 1), centering=facecentered(3, 2), rotation=(1,),
                 parity=[(NoParity, NoParity, OddParity)]))
end

@testset "Every ghost across the seam is defined and none is read undefined: D=$D" for
        D in (2, 3)
    # The seam reads real blocks elsewhere in the tree, at other levels,
    # through the turn: a region read before it is written, or never
    # written, stays `NaN`; a wrong axis map, variable or sign shows as a
    # deviation from data the operators reproduce exactly. Three levels
    # meet the seam side by side, and the axis, for every symmetric
    # centering, both orders, and in 3D the third dimension periodic,
    # outer (the hook's, across the seam's image too) and reflecting.
    cases = D == 2 ? [((1, 2), :none), ((2, 1), :none)] :
            [((1, 2), :periodic), ((1, 2), :outer), ((1, 2), :reflect_lo),
             ((3, 1), :periodic), ((2, 3), :reflect_lo)]
    bad = []
    seen = Dict{Tuple{Symbol,Int},Int}()
    # The staggered centerings are new kernels for each third dimension,
    # and the suite is compilation-bound, so the other orders of the pair
    # run cell and vertex only.
    for (rot, other) in cases, p in (2, 4),
        C in (rot == cases[1][1] ? symmetric_centerings(D, rot) :
              [cellcentered(D), vertexcentered(D)])
        nnan, worst, schedule = undefined_rotated_ghosts(Val(D); rotating=rot,
                                                         other=other, C=C, p=p)
        (nnan == 0 && worst < 1e-10) || push!(bad, (rot, other, C, p, nnan, worst))
        mergewith!(+, seen, rotation_counts(schedule))
    end
    @test isempty(bad)
    isempty(bad) || foreach(println, bad)
    # Every kind of transfer crosses the seam, in every orientation, so
    # the claim is not vacuous — but in 2D a half turn is only ever a
    # copy: a region beyond both low faces belongs to the block at the
    # axis, whose image there is itself. In 3D the half turn also reaches
    # that block's neighbors along the third dimension, at other levels.
    for kind in (:copy, :restrict, :prolong), r in 1:3
        D == 2 && r == 2 && kind !== :copy && continue
        @test get(seen, (kind, r), 0) > 0
    end
end

@testset "A rotating quadrant reproduces the turned full plane: D=$D" for D in (2, 3)
    # The definitional test, for data that is covariant under the turn
    # and no polynomial: every stored point of the quadrant, ghosts
    # included, equals the full plane's, which has no seam and holds the
    # turned data written out. The refinement reaches the seam and the
    # axis with three levels side by side.
    cases = D == 2 ? [((1, 2), :none), ((2, 1), :none)] :
            [((1, 2), :periodic), ((2, 1), :reflect_lo), ((3, 1), :outer)]
    worst = 0.0
    for (rot, other) in cases, C in (cellcentered(D), vertexcentered(D))
        result = rotating_vs_quadrupled(Val(D); rotating=rot, centering=C, other=other)
        @test result !== nothing
        result === nothing && continue
        w, npoints = result
        @test npoints > 0
        @test w < 1e-13
        worst = max(worst, w)
    end
    println("rotating_vs_quadrupled D=$D: worst deviation $worst")
end

@testset "A RotationPair reproduces the turned full plane set by set: D=$D" for
        D in (2, 3)
    # B_x across the seam is −B_y: a pair fill reads each set's ghosts
    # there out of the other, through the composed maps, with a
    # prolongation free to read its partner's coarser ghosts. Face
    # centering with G > 0 in the plane, with the variables stored in
    # swapped orders so the maps permute, and a cell-centered pair whose
    # ghost widths alone are swapped.
    cases = D == 2 ? [((1, 2), :none), ((2, 1), :none)] :
            [((1, 2), :reflect_lo), ((3, 2), :periodic)]
    worst = 0.0
    for (rot, other) in cases
        for (Ca, Ga, p) in ((facecentered(D, rot[1]), nothing, 4),
                            (cellcentered(D), ntuple(d -> d == rot[1] ? 2 : 1, D), 2))
            G = Ga === nothing ? ghosts_for(Ca, p) : Ga
            result = rotating_pair_vs_quadrupled(Val(D); rotating=rot, other=other, p=p,
                                                 Ca=Ca, Ga=G)
            @test result !== nothing
            result === nothing && continue
            w, npoints, (sa, sb) = result
            @test npoints > 0
            @test w < 1e-13
            worst = max(worst, w)
            # Each set's schedule partitions its own ghosts.
            for s in (sa, sb)
                @test occursin("rotated transfers", sprint(show, s))
                @test hook_regions_leave(s)
            end
        end
    end
    println("RotationPair vs the full plane D=$D: worst deviation $worst")
end

@testset "The schedule partitions the ghosts across the seam: D=$D" for D in (2, 3)
    # Every stored point outside the owned range is written exactly once,
    # by a transfer — rotated or not — or by the hook, and the hook is
    # handed only regions whose image leaves through an outer face. A
    # double write would race; a gap would be stale.
    cases = D == 2 ? [((1, 2), :none), ((2, 1), :none)] :
            [((1, 2), :outer), ((1, 2), :reflect_lo), ((2, 3), :periodic)]
    N = 8
    for (rot, other) in cases
        forest = rotating_forest(Val(D); rotating=rot, other=other, N=N)
        d1, d2 = rot
        swap(t) = Base.setindex(Base.setindex(t, t[d2], d1), t[d1], d2)
        layouts = [(C, ghosts_for(C, 4)) for C in symmetric_centerings(D, rot)]
        Cf = facecentered(D, d1)
        push!(layouts, (Cf, ghosts_for(Cf, 4)), (swap(Cf), swap(ghosts_for(Cf, 4))))
        for (C, G) in layouts
            fs = FieldSet(forest, D + 1; G=G, centering=C,
                          rotation=vector_rotation(D, rot),
                          parity=vector_parity(D, rot, other))
            schedule = GhostSchedule(fs, ROT_OPS4)
            counts = write_counts(schedule)
            # The own range, closed along a vertex-like dimension (M22).
            c = staggers(C)
            owned = ntuple(d -> (G[d] + 1):(G[d] + N + c[d]), D)
            ok = true
            for b in 1:nleaves(forest), idx in CartesianIndices(size(counts)[1:D])
                inside = all(d -> Tuple(idx)[d] in owned[d], 1:D)
                counts[idx, b] == (inside ? 0 : 1) || (ok = false)
            end
            @test ok
            @test hook_regions_leave(schedule)
        end
    end
end

@testset "An asymmetric set is refused alone where its ghosts are its partner's" begin
    # Filled alone, a set whose layout is not symmetric in the plane would
    # read its own data where its partner's belongs, the wrong component
    # in the wrong layout; the plain fill refuses it and says what to do.
    forest = rotating_forest(Val(2); rotating=(1, 2))
    Bx = FieldSet(forest, 1; G=(1, 2), centering=facecentered(2, 1), rotation=(-1,))
    By = FieldSet(forest, 1; G=(2, 1), centering=facecentered(2, 2), rotation=(1,))
    sx, sy = GhostSchedule(Bx, ROT_OPS4), GhostSchedule(By, ROT_OPS4)
    @test_throws "Fill it as a RotationPair" fill_ghosts!(Bx, sx)
    @test_throws "not symmetric in the rotating seam's dimensions" fill_ghosts!(By, sy)
    # One hook for both sets, or one each; and the schedules in order.
    hook = CellBoundary((x, v, δ) -> zero(eltype(x)))
    @test fill_ghosts!(RotationPair(Bx, By), (sx, sy); boundary=hook) isa RotationPair
    @test_throws "a tuple of two" fill_ghosts!(RotationPair(Bx, By), (sx, sy);
                                                boundary=(hook, hook, hook))
    @test_throws "ghost width" fill_ghosts!(RotationPair(Bx, By), (sy, sx))
    # A symmetric set needs no partner, and says how much it turns.
    fs = FieldSet(forest, 3; G=2, rotation=(1, -3, 2))
    s = GhostSchedule(fs, ROT_OPS4)
    @test occursin("rotated transfers", sprint(show, s))
    @test !occursin("mirrored", sprint(show, s))
    @test fill_ghosts!(fs, s) === fs
    # Off the seam nothing is said.
    plain = FieldSet(Forest((2, 2); N=8), 1; G=2)
    @test !occursin("rotated", sprint(show, GhostSchedule(plain, ROT_OPS4)))
    # A set with no ghosts in the plane has nothing across the seam: a
    # face-centered flux with G = 0 needs no partner, though no ghost
    # schedule serves it (check_operators wants G ≥ 1 along a
    # cell-centered dimension), and it is regridded without one.
    flux = FieldSet(forest, 1; G=0, centering=facecentered(2, 1), rotation=(-1,))
    @test [varcolumn(flux, 0, r)[1] for r in 0:3] == [1, 1, 1, 1]
    @test [membercolumn(flux, 0, r) for r in 0:3] == [1, 0, 0, 0]
end

# --- M12 step 4: regrid, initial data and the interface schedule -------------

@testset "A regrid across the seam keeps it conforming and the turned full plane: D=$D" for
        D in (2, 3)
    # A regrid moves blocks by parent/child transfers that never cross the
    # seam, but a prolongation reads its parent's ghosts, which do: a
    # regrid that skipped the fill, or filled a pair alone, would prolong
    # from stale or wrong seam ghosts. And the completion must keep the
    # seam conforming while moving no leaf by more than one level. Pass
    # one refines along the low face of d1 only, near the axis, so that
    # conformity must refine the image on the low face of d2; pass two
    # coarsens everything at level 2, as far as balance lets it; pass
    # three refines along the low face of d2 out to the high faces.
    lowface(forest, k, d) = leafbox(forest, k)[1][d] == 0
    near(forest, k, d, w) = leafbox(forest, k)[1][d] < w
    cases = D == 2 ? [((1, 2), :none), ((2, 1), :none)] :
            [((1, 2), :reflect_lo), ((3, 1), :periodic)]
    for (rot, other) in cases
        d1, d2 = rot
        passes = [(f, k) -> lowface(f, k, d1) && near(f, k, d2, 1) && level(k) < 3 ?
                            Refine : Keep,
                  (f, k) -> level(k) >= 2 ? Coarsen : Keep,
                  (f, k) -> lowface(f, k, d2) && level(k) < 2 ? Refine : Keep]
        for (label, kw) in (("cell", (; C=cellcentered(D))),
                            ("vertex", (; C=vertexcentered(D))),
                            ("pair", (; pair=true)))
            results = rotating_regrid_vs_quadrupled(Val(D); rotating=rot, other=other,
                                                    passes=passes, kw...)
            counts = [r.nleaves for r in results]
            for (i, r) in enumerate(results)
                @test r.moved
                @test r.conforming
                @test r.images
                @test r.npoints > 0
                @test r.worst < 1e-13
                (r.worst < 1e-13 && r.images) ||
                    println("regrid D=$D $rot $other $label pass $i: $r")
            end
            # Every pass changed the mesh, so the claim is not vacuous.
            @test counts[1] > 10 && counts[2] < counts[1] && counts[3] > counts[2]
            println("regrid across the seam D=$D $rot $other $label: leaves $counts, " *
                    "worst $(maximum(r -> r.worst, results))")
        end
    end
end

@testset "regrid! refuses an asymmetric set alone and takes a pair with its schedules" begin
    # Moved alone, a set whose ghosts across the seam are its partner's
    # would be filled from its own data before the transfer; the regrid
    # must refuse it with the hint, as the fill does, and agree on it on
    # every rank. Resizing it alone fills nothing and stays allowed.
    forest = rotating_forest(Val(2); rotating=(1, 2))
    Bx = FieldSet(forest, 1; G=(1, 2), centering=facecentered(2, 1), rotation=(-1,))
    By = FieldSet(forest, 1; G=(2, 1), centering=facecentered(2, 2), rotation=(1,))
    sx, sy = GhostSchedule(Bx, ROT_OPS4), GhostSchedule(By, ROT_OPS4)
    keep = fill(Keep, nleaves(forest))
    @test_throws "Regrid the two sets as a pair" regrid!(forest, Bx => sx; flags=keep)
    @test_throws "Regrid the two sets as a pair" regrid!(forest, [By => sy]; flags=keep)
    @test_throws "with its two schedules" regrid!(forest, RotationPair(Bx, By) => sx;
                                                  flags=keep)
    @test_throws "`pair => (schedule_a, schedule_b)`" regrid!(forest, RotationPair(Bx, By);
                                                              flags=keep)
    @test_throws "ghost width" regrid!(forest, RotationPair(Bx, By) => (sy, sx);
                                       flags=keep)
    @test regrid!(forest, [Bx => nothing, By => nothing]; flags=keep) == false
    @test regrid!(forest, RotationPair(Bx, By) => (sx, sy); flags=keep) == false
    # A refusal changes nothing, and a pair's regrid moves both sets.
    g = generation(forest)
    flags = [lowface_rule(forest, k) for k in forest.leaves]
    pair = RotationPair(Bx, By)
    @test regrid!(forest, pair => (sx, sy); flags=flags,
                  boundary=CellBoundary((x, v, δ) -> zero(eltype(x))))
    @test generation(forest) > g
    @test nblocks(Bx) == nblocks(By) == nleaves(forest)
    @test isbalanced(forest)
    # The pair's tables survive, since the sets' storage was replaced in
    # place: the pair fills again with fresh schedules.
    @test fill_ghosts!(pair, (GhostSchedule(Bx, ROT_OPS4), GhostSchedule(By, ROT_OPS4));
                       boundary=CellBoundary((x, v, δ) -> zero(eltype(x)))) === pair
end

@testset "A RotationPair brings its sets' hooks to regrid! in its own element" begin
    # `pair => ((schedule_a, schedule_b), hooks)` (TreeGRRMHD's AMR-22, for
    # the group of two a quarter turn makes): the pair is filled with its
    # sets' hooks before the transfer, one hook for both being the call's
    # `boundary`, bit for bit, and a tuple of the wrong length refused
    # before anything moves.
    ha = CellBoundary((x, v, δ) -> x[1] + 2x[2])
    hb = CellBoundary((x, v, δ) -> x[1] * x[2])
    function regridded(element, boundary)
        forest = rotating_forest(Val(2); rotating=(1, 2))
        Bx = FieldSet(forest, 1; G=(1, 2), centering=facecentered(2, 1), rotation=(-1,))
        By = FieldSet(forest, 1; G=(2, 1), centering=facecentered(2, 2), rotation=(1,))
        for (m, fs) in enumerate((Bx, By))
            fs.work .= reshape(arbitrary_value.(Float64, m, 1:length(fs.work)),
                               size(fs.work))
        end
        pair = RotationPair(Bx, By)
        schedules = (GhostSchedule(Bx, ROT_OPS4), GhostSchedule(By, ROT_OPS4))
        flags = [lowface_rule(forest, k) for k in forest.leaves]
        @test regrid!(forest, element(pair, schedules); flags=flags, boundary=boundary)
        return (copy(Bx.work), copy(By.work))
    end
    one = regridded((p, s) -> p => s, ha)
    @test isequal(regridded((p, s) -> p => (s, ha), nothing), one)
    @test isequal(regridded((p, s) -> p => (s, (ha, ha)), nothing), one)
    two = regridded((p, s) -> p => (s, (ha, hb)), nothing)
    @test isequal(regridded((p, s) -> p => (s, (nothing, hb)), ha), two)
    forest = rotating_forest(Val(2); rotating=(1, 2))
    Bx = FieldSet(forest, 1; G=(1, 2), centering=facecentered(2, 1), rotation=(-1,))
    By = FieldSet(forest, 1; G=(2, 1), centering=facecentered(2, 2), rotation=(1,))
    sx, sy = GhostSchedule(Bx, ROT_OPS4), GhostSchedule(By, ROT_OPS4)
    keep = fill(Keep, nleaves(forest))
    @test_throws "got a tuple of 3 for 2 members" regrid!(forest,
                                                          RotationPair(Bx, By) =>
                                                              ((sx, sy), (ha, ha, ha));
                                                          flags=keep)
    @test_throws "with its two schedules" regrid!(forest, RotationPair(Bx, By) => (sx, ha);
                                                  flags=keep)
end

@testset "The initial-data cycle adapts a rotating quadrant, alone or as a pair" begin
    # The cycle fills ghosts before it flags, and a pair's ghosts across
    # the seam are each other's; it must converge to a conforming mesh
    # and leave data that a fill reproduces exactly.
    p = 4
    ops = Operators(prolongation=p, restriction=p)
    rule(b, key, forest) = begin
        lo, hi = leafbox(forest, key)
        c = (lo .+ hi) ./ 2
        hypot(c[1], c[2]) < 0.8 && level(key) < 2 ? Refine : Keep
    end
    f = rotating_data(2, (1, 2), :none; poly=p)
    forest = Forest((2, 2); N=8, rotating=(1, 2), extents=((0.0, 2.0), (0.0, 2.0)))
    fs = FieldSet(forest, 3; G=ghosts_for(cellcentered(2), p),
                  rotation=vector_rotation(2, (1, 2)))
    schedule, passes, converged = adapt_to_initial_data!(fs, ops; initial=f,
        flag=(b, key) -> rule(b, key, forest), boundary=boundary_by_coordinates(f))
    @test converged
    @test passes == 3
    @test maxlevel(forest) == 2
    @test isbalanced(forest)
    fill_ghosts!(fs, schedule; boundary=boundary_by_coordinates(f))
    worst = maximum(Iterators.flatten(
        (abs(fs.work[idx, v, b] - f(coordinates(fs, b, Tuple(idx)), v))
         for idx in CartesianIndices(size(fs.work)[1:2]), v in 1:3) for b in 1:nblocks(fs)))
    @test worst < 1e-10

    # The pair form: two callbacks, the flags of the whole pair at once.
    field(x, k) = covariant_vector(x[1], x[2], k; poly=p)
    fa(x, v) = field(x, v)[1]
    fb(x, v) = field(x, 3 - v)[2]
    forest = Forest((2, 2); N=8, rotating=(1, 2), extents=((0.0, 2.0), (0.0, 2.0)))
    a = FieldSet(forest, 2; G=ghosts_for(facecentered(2, 1), p),
                 centering=facecentered(2, 1), rotation=(-2, -1))
    b = FieldSet(forest, 2; G=reverse(ghosts_for(facecentered(2, 1), p)),
                 centering=facecentered(2, 2), rotation=(2, 1))
    pair = RotationPair(a, b)
    @test_throws "Fill it as a RotationPair" adapt_to_initial_data!(a, ops; initial=fa,
        flag=(b, key) -> Keep)
    @test_throws "a tuple of two" adapt_to_initial_data!(pair, ops;
        initial=(fa, fb, fa), flag=(b, key) -> Keep)
    hooks = (boundary_by_coordinates(fa), boundary_by_coordinates(fb))
    (sa, sb), passes, converged = adapt_to_initial_data!(pair, ops; initial=(fa, fb),
        flags=pr -> [rule(i, key, forest) for (i, key) in enumerate(pr.a.forest.leaves)],
        boundary=hooks)
    @test converged
    @test maxlevel(forest) == 2
    @test isbalanced(forest)
    fill_ghosts!(pair, (sa, sb); boundary=hooks)
    worst = 0.0
    for (fs, g) in ((a, fa), (b, fb)), blk in 1:nblocks(fs),
        idx in CartesianIndices(size(fs.work)[1:2]), v in 1:2
        worst = max(worst, abs(fs.work[idx, v, blk] - g(coordinates(fs, blk, Tuple(idx)), v)))
    end
    @test worst < 1e-10
end

@testset "A pair in the several-set initial-data cycle adapts as the pair alone" begin
    # TreeGRRMHD's AMR-23: the several-set form takes a RotationPair as an
    # element, `pair => operators` or `pair => (operators, hooks)`, beside a
    # cell set, as `regrid!` does. The criterion depends on the blocks'
    # positions alone, so the converged mesh and both sets of the pair must
    # be what the pair's one-set form gives, bit for bit, and the cell set
    # what its own gives; the criterion receives the pair in its slot, and
    # the pair's two schedules are returned in its place.
    p = 4
    ops = Operators(prolongation=p, restriction=p)
    rule(key, forest) = begin
        lo, hi = leafbox(forest, key)
        c = (lo .+ hi) ./ 2
        hypot(c[1], c[2]) < 0.8 && level(key) < 2 ? Refine : Keep
    end
    field(x, k) = covariant_vector(x[1], x[2], k; poly=p)
    fa(x, v) = field(x, v)[1]
    fb(x, v) = field(x, 3 - v)[2]
    fu(x, v) = cos(hypot(x[1], x[2]))           # a scalar, the same a quarter turn away
    hooks = (boundary_by_coordinates(fa), boundary_by_coordinates(fb))
    function sets()
        forest = Forest((2, 2); N=8, rotating=(1, 2), extents=((0.0, 2.0), (0.0, 2.0)))
        a = FieldSet(forest, 2; G=ghosts_for(facecentered(2, 1), p),
                     centering=facecentered(2, 1), rotation=(-2, -1))
        b = FieldSet(forest, 2; G=reverse(ghosts_for(facecentered(2, 1), p)),
                     centering=facecentered(2, 2), rotation=(2, 1))
        u = FieldSet(forest, 1; G=ghosts_for(cellcentered(2), p), rotation=(1,))
        return forest, RotationPair(a, b), u
    end
    flags_of(forest) = _ -> [rule(key, forest) for key in forest.leaves]
    forest, pair, u = sets()
    seen = Ref{Any}(nothing)
    schedules, passes, converged = adapt_to_initial_data!((u => ops, pair => (ops, hooks));
        initial=(fu, (fa, fb)), flags=x -> (seen[] = x; flags_of(forest)(x)),
        boundary=boundary_by_coordinates(fu))
    @test converged
    @test maxlevel(forest) == 2
    @test seen[] isa Tuple{FieldSet,RotationPair} && seen[][2] === pair
    @test schedules isa Tuple{GhostSchedule,Tuple{GhostSchedule,GhostSchedule}}
    alone, apair, _ = sets()
    _, apasses, _ = adapt_to_initial_data!(apair, ops; initial=(fa, fb),
                                           flags=flags_of(alone), boundary=hooks)
    uforest, _, ualone = sets()
    _, upasses, _ = adapt_to_initial_data!(ualone, ops; initial=fu,
                                           flags=flags_of(uforest),
                                           boundary=boundary_by_coordinates(fu))
    @test apasses == upasses == passes
    @test alone.leaves == uforest.leaves == forest.leaves
    @test isequal(pair.a.work, apair.a.work) && isequal(pair.b.work, apair.b.work)
    @test isequal(u.work, ualone.work)
end

@testset "A flux pair's unify! makes the seam's copies one number through the turn: D=$D" for
        D in (2, 3)
    # Guards the interface restriction across the seam on closed blocks
    # (M22): a flux normal to `d1` and one normal to `d2` turn into each
    # other, so a point of the seam plane has its copies in both, and
    # `unify!` of the pair must make them one number through the turn,
    # `F_{d1}(0, y) = −F_{d2}(y, 0)`, bit for bit; away from the seam the
    # pair restricts as the same leaves without the seam do; and a member
    # alone is refused, since its seam copies are its partner's.
    rot = (1, 2)
    other = D == 2 ? :none : :periodic
    forest = rotating_forest(Val(D); rotating=rot, other=other)
    plain = Forest(forest.roots; N=forest.N, periodic=forest.periodic,
                   extents=forest.extents, leaves=copy(forest.leaves))
    rng = Xoshiro(12)
    fx = FieldSet(forest, 1; G=0, centering=facecentered(D, 1), rotation=(-1,))
    fy = FieldSet(forest, 1; G=0, centering=facecentered(D, 2), rotation=(1,))
    px = FieldSet(plain, 1; G=0, centering=facecentered(D, 1))
    py = FieldSet(plain, 1; G=0, centering=facecentered(D, 2))
    @test_throws "Unify it as a RotationPair" unify!(fx, UnifySchedule(fx))
    for (f, q) in ((fx, px), (fy, py))
        f.work .= randn(rng, size(f.work))
        q.work .= f.work
        unify!(q, UnifySchedule(q))
    end
    unify!(RotationPair(fx, fy), (UnifySchedule(fx), UnifySchedule(fy)))
    # The own points by position, off the seam against the plain forest,
    # and on it against the image in the partner.
    function points(f)
        out = Dict{Any,Float64}()
        for b in 1:nblocks(f), I in CartesianIndices(size(f.work)[1:D])
            out[coordinates(f, b, Tuple(I))] = f.work[I, 1, b]
        end
        return out
    end
    bits(x) = reinterpret(UInt64, x)
    X, Y, PX, PY = points(fx), points(fy), points(px), points(py)
    turn(x) = Base.setindex(Base.setindex(x, x[2], 1), x[1], 2)
    nseam = 0
    @test all(X) do (x, v)
        if x[1] == 0
            nseam += 1
            return bits(v) == bits(-Y[turn(x)] + 0.0)     # a turned zero is +0
        end
        return x[2] == 0 || bits(v) == bits(PX[x])
    end
    @test all(((y, v),) -> y[2] == 0 || y[1] == 0 || bits(v) == bits(PY[y]), Y)
    @test nseam > 0
end

@testset "Rigid rotation conserves mass through the seam and coarse-fine faces" begin
    # The seam's two faces must exchange exactly the flux one loses and
    # the other gains, and the coarse-fine faces inside the quadrant need
    # the fixup, as anywhere: a leak at the seam or at an interface shows
    # as a drift of the total mass. The bump crosses the seam during the
    # run and the refinement boundary at radius 1.2 cuts through it; the
    # negative control drops the fixup and must drift.
    for rot in ((1, 2), (2, 1))
        forest = rotating_forest(Val(2); rotating=rot)
        @test maxlevel(forest) == 2
        hmin = minimum(k -> spacing(forest, k), forest.leaves)
        dt = 0.4 * hmin / (2 * sqrt(2.0))
        nsteps = ceil(Int, 0.45 / dt)               # a quarter of a radian and more
        m0, m1, crossed = advect_through_seam(forest; fixup=true, nsteps=nsteps, dt=dt)
        drift = abs(m1 - m0) / m0
        @test drift < 1e-13
        @test crossed > 0.1 * m0
        n0, n1, _ = advect_through_seam(forest; fixup=false, nsteps=nsteps, dt=dt)
        leak = abs(n1 - n0) / n0
        @test n0 == m0
        @test leak > 1e-3
        println("rigid rotation through the seam $rot: $nsteps steps, crossed " *
                "$(crossed / m0) of the mass, drift $drift with the fixup, $leak without")
    end
end

# --- M12 step 5: interpolation beyond the seam -------------------------------

@testset "Interpolation beyond the seam is the turned field: D=$D" for D in (2, 3)
    # A point beyond the seam is answered from its preimage in the
    # quadrant: a wrong fold, variable, sign or derivative remap gives a
    # wrong value there, which the polynomial data would show at once, and
    # the turned value must be the preimage's bit for bit, since the
    # stencil, its block and its arithmetic are the same. The smooth data
    # are compared against the full plane, which holds them written out:
    # at the preimage, turned, which is where the quadrant's stored points
    # are the full plane's; and at the point itself, which agrees to
    # roundoff for cell centering only. A vertex-like full plane is not
    # itself covariant under the turn at coarse-fine faces — half-open
    # ownership puts the shared plane, and a different ghost stencil, on
    # a block's high side — so there the two agree to interpolation
    # accuracy, and the quadrant is the covariant one.
    cases = D == 2 ? [((1, 2), :none), ((2, 1), :none)] :
            [((1, 2), :reflect_lo), ((3, 1), :periodic)]
    derivs = (ntuple(_ -> 0, D), ntuple(k -> ntuple(d -> Int(d == k), D), D)...)
    worst_poly, worst_full = 0.0, 0.0
    worst_direct = Dict(:cell => 0.0, :vertex => 0.0)
    for (rot, other) in cases, C in (cellcentered(D), vertexcentered(D))
        d1, d2 = rot
        z = outofplane(D, rot)
        mirrors = other === :reflect_lo
        rng = Xoshiro(hash((D, rot, C)))
        # Points inside the quadrant, away from the high faces, and their
        # images R^r q (and mirrored below z = 0, where z reflects).
        qs = [ntuple(d -> 0.05 + 1.9 * rand(rng), D) for _ in 1:60]
        image(q, r, m) = Tuple(turn_matrix(D, rot, r; mirror=m, z=z) * collect(q))
        turns = [(r, m) for r in 0:3 for m in (mirrors ? (false, true) : (false,))]

        # Polynomial data, which every operator and the interpolant
        # reproduce: every point anywhere in the plane is exact.
        p = 4
        f = rotating_data(D, rot, other; poly=p)
        fs = FieldSet(rotating_forest(Val(D); rotating=rot, other=other), D + 1;
                      G=ghosts_for(C, p), centering=C,
                      rotation=vector_rotation(D, rot),
                      parity=vector_parity(D, rot, other))
        fill_by_coordinates!(f, fs)
        fill_ghosts!(fs, GhostSchedule(fs, ROT_OPS4); boundary=boundary_by_coordinates(f))
        xs = [image(q, r, m) for q in qs for (r, m) in turns]
        res = interpolate(fs, xs, Lagrange(4); derivs=derivs)
        # Located once and evaluated apart (M19), the turn is the same.
        @test split_matches(fs, xs, Lagrange(4); derivs=derivs)
        for (j, x) in enumerate(xs), v in 1:(D + 1)
            worst_poly = max(worst_poly, abs(res.values[v, 1, j] - f(x, v)))
            for d in 1:D
                worst_poly = max(worst_poly,
                                 abs(res.values[v, 1 + d, j] - complex_step(f, x, v, d)))
            end
        end

        # The turned value is the preimage's, turned, bit for bit.
        vq = interpolate(fs, qs, Lagrange(4); derivs=derivs).values
        exact = true
        for (iq, q) in enumerate(qs), (r, m) in turns
            vp = interpolate(fs, [image(q, r, m)], Lagrange(4); derivs=derivs).values
            exact &= vp[:, :, 1] == turned_values(vq[:, :, iq],
                                                  turn_matrix(D, rot, r; mirror=m, z=z))
        end
        @test exact
        # `locate_point` folds the same way.
        @test all(locate_point(fs.forest, image(q, r, m)) == locate_point(fs.forest, q)
                  for q in qs[1:10] for (r, m) in turns)

        # Smooth data against the full plane, at random points anywhere.
        quad, full = quadrant_and_full(Val(D); rotating=rot, other=other, N=8)
        g = rotating_data(D, rot, other)
        par = vector_parity(D, rot, other)
        fsq = FieldSet(quad, D + 1; G=ghosts_for(C, 4), centering=C, parity=par,
                       rotation=vector_rotation(D, rot))
        fsf = FieldSet(full, D + 1; G=ghosts_for(C, 4), centering=C, parity=par)
        for s in (fsq, fsf)
            fill_by_coordinates!(g, s)
            fill_ghosts!(s, GhostSchedule(s, ROT_OPS4); boundary=boundary_by_coordinates(g))
        end
        ys = [ntuple(d -> d == z && !mirrors ? 0.05 + 1.9 * rand(rng) :
                          3.9 * rand(rng) - 1.95, D) for _ in 1:400]
        a = interpolate(fsq, ys, Lagrange(4); derivs=derivs)
        b = interpolate(fsf, ys, Lagrange(4); derivs=derivs)
        # The preimage of each point, by the test's own turns: `O' = O⁻¹`.
        Os = map(ys) do y
            r = y[d1] < 0 ? (y[d2] < 0 ? 2 : 1) : (y[d2] < 0 ? 3 : 0)
            turn_matrix(D, rot, r; mirror=mirrors && y[z] < 0, z=z)
        end
        pre = [Tuple(O' * collect(y)) for (O, y) in zip(Os, ys)]
        bq = interpolate(fsf, pre, Lagrange(4); derivs=derivs).values
        for j in eachindex(ys)
            worst_full = max(worst_full, maximum(abs.(a.values[:, :, j] .-
                                                      turned_values(bq[:, :, j], Os[j]))))
        end
        kind = first(C)
        worst_direct[kind] = max(worst_direct[kind], maximum(abs.(a.values .- b.values)))
        # Every orientation is met.
        seen = Set(Int(y[d1] < 0) + 2 * Int(y[d2] < 0) for y in ys)
        @test length(seen) == 4

        # A subset of the variables, reordered, is the same numbers.
        sub = interpolate(fsq, ys, Lagrange(4); derivs=derivs, vars=[3, 2])
        @test sub.values == a.values[[3, 2], :, :]
    end
    @test worst_poly < 1e-9
    @test worst_full < 1e-12
    @test worst_direct[:cell] < 1e-12
    @test worst_direct[:vertex] < 2e-2               # values and gradients
    println("interpolation beyond the seam D=$D: polynomial data within $worst_poly, " *
            "smooth data within $worst_full of the full plane at the turned preimage; " *
            "at the point itself $(worst_direct[:cell]) (cell) and " *
            "$(worst_direct[:vertex]) (vertex)")
end

@testset "Interpolation beyond the seam in Float32, with a region" begin
    # The fold and the turned tables in another element type, and a
    # region's flags, which are tested where the stencil is read: a
    # turned point and its preimage share both.
    rot = (1, 2)
    quad, _ = quadrant_and_full(Val(2); rotating=rot, other=:none, N=8)
    quad32 = Forest{Float32}(quad.roots; N=quad.N, rotating=rot,
                             extents=((0.0f0, 2.0f0), (0.0f0, 2.0f0)),
                             leaves=copy(quad.leaves))
    g = rotating_data(2, rot, :none)
    derivs = ((0, 0), (1, 0), (0, 1))
    res = map((quad, quad32)) do forest
        T = floattype(forest)
        fs = FieldSet{T}(forest, 3; G=2, rotation=vector_rotation(2, rot))
        fill_by_coordinates!(g, fs)
        fill_ghosts!(fs, GhostSchedule(fs, ROT_OPS4); boundary=boundary_by_coordinates(g))
        rng = Xoshiro(5)
        qs = [(T(0.05 + 1.9 * rand(rng)), T(0.05 + 1.9 * rand(rng))) for _ in 1:40]
        ps = [(-q[2], q[1]) for q in qs]                 # R q, r = 1
        region = Ellipsoid((T(0.6), T(0.4)), (T(0.3), T(0.5)))
        vq = interpolate(fs, qs, Lagrange(4); derivs=derivs, exclude=region)
        vp = interpolate(fs, ps, Lagrange(4); derivs=derivs, exclude=region)
        O = turn_matrix(2, rot, 1)
        @test all(j -> vp.values[:, :, j] == turned_values(vq.values[:, :, j], O), 1:40)
        @test vp.excluded == vq.excluded
        @test 0 < count(vp.excluded) < 40
        vp.values
    end
    @test eltype(res[2]) === Float32
    @test maximum(abs.(res[2] .- res[1])) < 1e-4
    println("Float32 beyond the seam: within $(maximum(abs.(res[2] .- res[1]))) of Float64")
end

@testset "A turned point reads variables it was not asked for" begin
    # The failure mode: the turn takes a requested component to one that is
    # not in `vars` — the metric's g_xz to g_yz — and an implementation that
    # only loaded the requested variables would read the wrong one. The
    # kernel reads the turned variable from the whole field set, so `vars`
    # needs no closure under the rotation. (Metric order xx, xy, xz, yy, yz,
    # zz; under R, g_xz′ = −g_yz.)
    rot = (4, -2, -5, 1, 3, 6)
    par = [ntuple(d -> d == 3 && v in (3, 5) ? OddParity : EvenParity, 3) for v in 1:6]
    forest = Forest((2, 2, 2); N=8, rotating=(1, 2),
                    reflecting=((false, false), (false, false), (true, false)))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    fs = FieldSet(forest, 6; G=2, centering=vertexcentered(3), parity=par, rotation=rot)
    f(x, v) = sin(0.7x[1] + 0.3v) * cos(0.4x[2] - 0.2v) * (1 + 0.1v * x[3]^2) +
              0.05v * x[1] * x[2]
    fill_by_coordinates!(f, fs)
    fill_ghosts!(fs, GhostSchedule(fs, ROT_OPS4); boundary=boundary_by_coordinates(f))
    derivs = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
              (2, 0, 0), (1, 1, 0), (0, 2, 0))
    q = (0.83, 0.41, 0.57)
    p = (-q[2], q[1], q[3])                         # R q, beyond the low x face
    a = interpolate(fs, [p], Lagrange(4); derivs=derivs, vars=[3]).values[1, :, 1]
    b = interpolate(fs, [q], Lagrange(4); derivs=derivs, vars=[5]).values[1, :, 1]
    # g_xz(p) = −g_yz(q) with q = (p_y, −p_x, p_z): ∂ₓ ↦ −∂_y, ∂_y ↦ ∂ₓ,
    # once per order, so ∂ₓ² ↦ ∂_y², ∂_y² ↦ ∂ₓ² and ∂ₓ∂_y ↦ −∂_y∂ₓ.
    @test a == [-b[1], b[3], -b[2], -b[4], -b[7], b[6], -b[5]]
end

@testset "A set that turns into its partner refuses points beyond the seam" begin
    # A face-centered set's value beyond the seam is its partner's, turned;
    # read from itself it would be the wrong component in the wrong
    # layout, so the point is refused with the reason, after the launch,
    # as an outside point is — and inside the quadrant it interpolates.
    forest = rotating_forest(Val(2); rotating=(1, 2))
    Bx = FieldSet(forest, 1; G=(1, 2), centering=facecentered(2, 1), rotation=(-1,))
    By = FieldSet(forest, 1; G=(2, 1), centering=facecentered(2, 2), rotation=(1,))
    fill_by_coordinates!((x, v) -> x[1] + 2x[2], Bx)
    fill_ghosts!(RotationPair(Bx, By), (GhostSchedule(Bx, ROT_OPS4),
                                        GhostSchedule(By, ROT_OPS4));
                 boundary=CellBoundary((x, v, δ) -> zero(eltype(x))))
    @test interpolate(Bx, [(0.3, 0.7)], Lagrange(2)).values[1] ≈ 0.3 + 1.4
    @test_throws "lies 1 quarter turn(s) away across the rotating seam" interpolate(
        Bx, [(0.3, 0.7), (-0.2, 0.5)], Lagrange(2))
    @test_throws "Interpolate the partner at the turned point" interpolate(
        By, [(-0.2, -0.5)], Lagrange(2))
    # Located apart, the point is found, and refused by the set that
    # cannot turn it, as the fused path refuses it.
    pts = locate(forest, [(0.3, 0.7), (-0.2, 0.5)])
    @test all(pts.inside)
    @test_throws "lies 1 quarter turn(s) away across the rotating seam" interpolate(
        Bx, pts, Lagrange(2))
    # Beyond a high face, turned or not, is outside, and the faces say
    # which are the seam.
    @test_throws "rotating seam below" interpolate(Bx, [(2.5, 0.5)], Lagrange(2))
    @test_throws "is outside the domain" interpolate(Bx, [(-0.5, 2.5)], Lagrange(2))
    fs = FieldSet(forest, 1; G=2, rotation=(1,))
    @test_throws "is outside the domain" interpolate(fs, [(-2.5, 0.5)], Lagrange(2))
    @test locate_point(forest, (-2.5, 0.5)) === nothing
end

# --- M12 step 8: the wave equation on a quadrant ------------------------------
#
# The acceptance test of the whole seam: a quadrant evolved through many
# fills must stay the quarter of the full plane it stands for. The scalar
# wave and a two-component vector wave (each Cartesian component of a
# covariant vector field obeys the wave equation, and the turn mixes
# them) are evolved on the quadrant of `quadrant_and_full` and on the
# full plane it folds, with the same refinement, the same steps and the
# exact solution in the hook on the outer faces of both.
#
# The exact solution is a sum of the four turns of one standing mode `f`,
# an eigenfunction of the Laplacian that has no symmetry of its own,
# so the sum is invariant under the quarter turn and under no mirror.
# It is summed as `(t₀ + t₂) + (t₁ + t₃)`, `t_r = f(Rʳp)`: at `Rp` the
# terms come round as `(t₁ + t₃) + (t₂ + t₀)`, which floating-point
# addition, being commutative, makes the same bits, so the data is
# invariant bit for bit, not only to roundoff. The vector is its
# gradient, `∇φ(p) = Σ R⁻ʳ ∇f(Rʳp)`, summed the same way, and covariant
# bit for bit for the same reason. That is what lets the vertex-centered
# seam planes, which the quadrant owns twice, start out equal.

@testset "The wave on a quadrant evolves as the full plane it folds: K=$K" for K in (1, 2)
    # Many fills compound whatever one fill gets wrong: a wrong turn of
    # the ghosts, of the vector's components or of their signs, or a
    # seam treated as an outer face, makes the quadrant's solution drift
    # from the full plane's. Cell-centered the quadrant owns exactly the
    # full plane's points in its quarter and the two agree to roundoff at
    # every stored point. Vertex-centered they cannot: the full plane is
    # not covariant itself, because which side owns the shared plane of a
    # coarse-fine face (the block above it) is not turned with the mesh,
    # so a face whose plane the coarse block evolves becomes, a half turn
    # away, one whose plane the fine block evolves. The quadrant, which
    # is covariant by construction, must then lie within the full plane's
    # own defect of it; and it owns the two seam planes twice, as the
    # same points, and must keep them equal.
    rotation = rotwave_rotation(K, (1, 2))
    for C in (cellcentered(2), vertexcentered(2))
        full = rotating_wave(; N=16, C=C, K=K, full=true)
        quad = rotating_wave(; N=16, C=C, K=K, full=false)
        @test quad.nsteps == full.nsteps
        @test 4 * quad.nblocks == full.nblocks
        @test quad.linf ≈ full.linf rtol = 1e-8
        worst, npoints = compare_matching_blocks(quad.fs, full.fs)
        defect = turned_defect(full.fs, rotation)
        @test npoints > 0
        line = "wave on a quadrant, K=$K, $(C[1]): $(quad.nsteps) steps, " *
               "linf $(quad.linf) against $(full.linf), every stored point within " *
               "$worst, the full plane covariant to $defect"
        if C == cellcentered(2)
            @test worst < 1e-12
            @test defect < 1e-12
        else
            @test 0 < worst < defect < 1e-2
            seam, npairs = seam_plane_mismatch(quad.fs)
            @test npairs > 0
            @test seam == 0
            line *= ", seam planes $seam apart over $npairs pairs"
        end
        println(line)
    end
end

@testset "The wave on a quadrant converges at the interface-order rate" begin
    # Order-4 operators against the 2nd-order Laplacian: rate 2, as on
    # the periodic box and the reflecting half box. The turned ghosts are
    # copies and the prolongations and restrictions next to the seam the
    # ordinary ones read in the virtual frame, so the seam may cost
    # nothing; an inconsistency there (a ghost off by one point, a
    # half-turned edge) shows as a rate below 2 long before a single fill
    # looks wrong.
    for C in (cellcentered(2), vertexcentered(2)), K in (1, 2)
        hs, l2, linf = Float64[], Float64[], Float64[]
        for N in (8, 16, 32)
            r = rotating_wave(; N=N, C=C, K=K, full=false)
            push!(hs, r.h)
            push!(l2, r.l2)
            push!(linf, r.linf)
        end
        rl2, rlinf = convergence_rate(hs, l2), convergence_rate(hs, linf)
        @test rl2 ≈ 2.0 atol = 0.15
        @test rlinf ≈ 2.0 atol = 0.2
        println("wave on a quadrant, K=$K, $(C[1]): rates $rl2 (l2), $rlinf (linf); " *
                "l2 $l2")
    end
end
