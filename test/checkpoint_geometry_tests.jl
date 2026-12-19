# Checkpoints of the forests and sets beyond a brick of cells (TreeAMR's
# M12, M14, M16, M17, M20 and M21): a rotating quadrant with a set that
# turns into itself and a `RotationPair`, a half turn, element sets beside
# cell sets, and forests of patches with their glue, a symmetry of their
# own, a set interpolated across a glue and the seven-patch ball. Each
# round-trips bit for bit and fills to what was filled, a file that hides
# or damages what it needs is refused with the reason, and a brick's file
# is what it was before any of them.
#
# The rotating sets are those of `rotating_vs_quadrupled` and
# `rotating_pair_vs_quadrupled` (`ghost_oracles.jl`); what the
# checkpoint files share is `helpers/checkpoint.jl`.

# --- rotating forests (M12)----------------------------------------------------

# A rotating quadrant with a symmetric set — a scalar and a vector, which
# the seam turns into themselves — and a `RotationPair` of face-centered
# sets, `(B_{d1}, F_{d1})` and `(F_{d2}, B_{d2})`, which turn into each
# other: the sets of `rotating_vs_quadrupled` and
# `rotating_pair_vs_quadrupled` (`ghost_oracles.jl`), in element type `T`.
function rotating_checkpoint_sets(::Val{D}, ::Type{T}; other, p=4, poly=0) where {D,T}
    rotating = (1, 2)
    d1, d2 = rotating
    z = outofplane(D, rotating)
    forest = rotating_forest(Val(D); rotating=rotating, other=other, N=D == 3 ? 4 : 8)
    f = rotating_data(D, rotating, other; poly=poly)
    fs = FieldSet{T}(forest, D + 1; G=ghosts_for(vertexcentered(D), p),
                     centering=vertexcentered(D), rotation=vector_rotation(D, rotating),
                     parity=vector_parity(D, rotating, other))
    field(x, k) = covariant_vector(x[d1], x[d2], k; poly=poly)
    ov = Val(other)                     # not a `Symbol`: runs in a kernel (M18)
    zf(x, odd) = outofplane_factor(x, D, rotating, ov, odd; poly=poly)
    fa = (x, v) -> v == 1 ? field(x, 1)[1] * zf(x, false) : field(x, 2)[1] * zf(x, true)
    fb = (x, v) -> v == 1 ? field(x, 2)[2] * zf(x, true) : field(x, 1)[2] * zf(x, false)
    parity(odd) = other === :reflect_lo ?
                  [ntuple(d -> d != z ? NoParity : o ? OddParity : EvenParity, D)
                   for o in odd] : nothing
    Ca = facecentered(D, d1)
    swap(t) = Base.setindex(Base.setindex(t, t[d2], d1), t[d1], d2)
    a = FieldSet{T}(forest, 2; G=ghosts_for(Ca, p), centering=Ca,
                    parity=parity((false, true)), rotation=(-2, -1))
    b = FieldSet{T}(forest, 2; G=swap(ghosts_for(Ca, p)), centering=swap(Ca),
                    parity=parity((true, false)), rotation=(2, 1))
    hooks = (boundary_by_coordinates(f), boundary_by_coordinates(fa),
             boundary_by_coordinates(fb))
    return forest, (fs, a, b), (f, fa, fb), hooks
end

@testset "A rotating checkpoint round-trips bit for bit, a pair included: D=$D, $T" for
        (D, T, other) in ((2, Float32x2, :outer), (3, Float64, :reflect_lo))
    # The failure: a load that drops the seam — the forest comes back with
    # two outer faces where the seam was, or a set without its rotation —
    # which only the next fill would show, as ghosts the hook wrote
    # instead of the turned data; or a reader that does not know the seam
    # and reads it all the same. So the forest's pair, every set's map and
    # tables, the state, and the working arrays after both sides fill the
    # same way, the pair through a pair rebuilt from the two loaded sets,
    # are compared as bytes; and the file lists the feature `rotating`,
    # which a reader from before M12 does not know and so refuses.
    p = D == 3 ? 2 : 4
    ops = Operators(prolongation=p, restriction=p)
    # Polynomial data in `Float32x2`, which has no `sin`; the noise below
    # makes every value structureless all the same.
    forest, sets, formulas, hooks = rotating_checkpoint_sets(Val(D), T; other=other, p=p,
                                                             poly=T === Float64 ? 0 : p)
    rng = MersenneTwister(12)
    states = map(sets, formulas) do fs, f
        fill_by_coordinates!(f, fs)
        u = statevector(fs)
        gather!(u, fs)
        u .+= T.(rand(rng, length(u))) ./ 64
        scatter!(fs, u)
        u
    end
    names = ("u", "a", "b")
    path = joinpath(mktempdir(), "rotating.h5")
    save_checkpoint(path, forest; fieldsets=Tuple(n => (fs, u) for (n, fs, u) in
                                                  zip(names, sets, states)),
                    application="Rotating" => 1)
    @test file_features(path) == ["brick", "rotating", "closed_blocks"]
    ck = load_checkpoint(path; types=(Float32x2,))
    @test ck.forest.rotating == forest.rotating
    @test TreeAMR.rotating_dims(ck.forest) == (1, 2)
    @test ck.forest.leaves == forest.leaves
    @test ck.forest.faces == forest.faces
    loaded = map(n -> ck.fieldsets[n].fieldset, names)
    for (fs, back, n, u) in zip(sets, loaded, names, states)
        @test back.rotation == fs.rotation
        @test (back.G, back.centering, back.parity) == (fs.G, fs.centering, fs.parity)
        @test same_tables(back.tables, fs.tables)
        @test bytes(ck.fieldsets[n].state) == bytes(u)
    end

    fs, a, b = sets
    fs′, a′, b′ = loaded
    for (s, set) in ((fs, sets), (fs′, loaded))
        fill_ghosts!(set[1], GhostSchedule(set[1], ops); boundary=hooks[1])
        fill_ghosts!(RotationPair(set[2], set[3]),
                     (GhostSchedule(set[2], ops), GhostSchedule(set[3], ops));
                     boundary=hooks[2:3])
    end
    @test bytes(fs′.work) == bytes(fs.work)
    @test bytes(a′.work) == bytes(a.work)
    @test bytes(b′.work) == bytes(b.work)
end

# Element sets (TreeAMR's M16): an element-centered set beside a cell set
# in one file, over a forest refined once at a corner, so that every set
# has coarse-fine faces. One case a dimension, the element type and the
# face kinds rotating: periodic in `Float64`, a reflecting wall with
# outer faces and the hook in `Float32x2`, and order 1 over a periodic
# cube in `Float32`.
function element_checkpoint_sets(D, T)
    P = D == 3 ? 1 : 3
    N = 2(P + 1)
    reflects = D == 2
    forest = Forest{T === Float32x2 ? Float64 : T}(
        ntuple(_ -> 2, D); N=N, periodic=ntuple(_ -> !reflects, D),
        reflecting=ntuple(d -> reflects && d == 1 ? (true, false) : (false, false), D))
    refine!(forest, [forest.leaves[1]])
    parity = reflects ? [(OddParity, EvenParity), (EvenParity, EvenParity)] : nothing
    p = D == 3 ? 2 : 4
    efs = FieldSet{T}(forest, 2; G=1, centering=elementcentered(D), P=P, parity=parity)
    cfs = FieldSet{T}(forest, 2; G=ghosts_for(cellcentered(D), p), parity=parity)
    eops = Operators(family=ElementLocal)
    cops = Operators(prolongation=p, restriction=p)
    return forest, (efs, cfs), (eops, cops)
end

@testset "An element set round-trips bit for bit beside a cell set: D=$D, $T" for
        (D, T) in ((1, Float64), (2, Float32x2), (3, Float32))
    # The failure: an element set restored without its order `P`, or with
    # another one, which builds without complaint where `N` allows it and
    # then puts every node, weight and stencil in the wrong place; or a
    # load that confuses the element set with the cell set beside it,
    # which has the same storage and owned ranges. So both sets, their
    # states and their working arrays after the same fill are compared as
    # bytes, and so is what a regrid of each then makes, which for the
    # element set is built from `P` alone; and the file lists the feature
    # `elements` and stores `P` for the element set only.
    forest, sets, ops = element_checkpoint_sets(D, T)
    f = (x, v) -> v + x[1] / 3 - x[D]^2 / 5 + x[1] * x[D] / 7
    hook = boundary_by_coordinates(f)
    rng = MersenneTwister(16)
    states = map(sets) do fs
        fill_by_coordinates!(f, fs)
        u = statevector(fs)
        gather!(u, fs)
        u .+= T.(rand(rng, length(u))) ./ 64
        scatter!(fs, u)
        u
    end
    path = joinpath(mktempdir(), "elements.h5")
    save_checkpoint(path, forest;
                    fieldsets=("elements" => (sets[1], states[1]),
                               "cells" => (sets[2], states[2])),
                    application="Elements" => 1)
    @test file_features(path) == ["brick", "elements"]
    h5open(path) do file
        e, c = file["TreeAMR.jl/fieldsets/elements"], file["TreeAMR.jl/fieldsets/cells"]
        @test read_attribute(e, "P") == sets[1].P
        @test read_attribute(e, "centering") == fill("element", D)
        @test !haskey(attributes(c), "P")
    end
    ck = load_checkpoint(path; types=(Float32x2,))
    loaded = (ck.fieldsets["elements"].fieldset, ck.fieldsets["cells"].fieldset)
    @test loaded[1].P == sets[1].P
    @test loaded[1].centering == elementcentered(D)
    @test loaded[2].P == 0
    @test loaded[2].centering == cellcentered(D)
    for (fs, back, u, name) in zip(sets, loaded, states, ("elements", "cells"))
        @test (back.nvars, back.G, back.parity) == (fs.nvars, fs.G, fs.parity)
        @test eltype(back.work) === T
        @test bytes(ck.fieldsets[name].state) == bytes(u)
    end

    scheds = map((fs, o) -> GhostSchedule(fs, o), sets, ops)
    lscheds = map((fs, o) -> GhostSchedule(fs, o), loaded, ops)
    @test lscheds[1].P == scheds[1].P
    for (fs, back, s, ls) in zip(sets, loaded, scheds, lscheds)
        fill_ghosts!(fs, s; boundary=hook)
        fill_ghosts!(back, ls; boundary=hook)
        @test bytes(back.work) == bytes(fs.work)
    end
    # The refined corner coarsened and the last block refined, in both runs.
    flags(fs) = [level(blockkey(fs, b)) == 1 ? Coarsen : b == nblocks(fs) ? Refine : Keep
                 for b in 1:nblocks(fs)]
    @test regrid!(forest, Tuple(fs => s for (fs, s) in zip(sets, scheds));
                  flags=flags(sets[1]), boundary=hook)
    @test regrid!(ck.forest, Tuple(fs => s for (fs, s) in zip(loaded, lscheds));
                  flags=flags(loaded[1]), boundary=hook)
    @test ck.forest.leaves == forest.leaves
    for (fs, back) in zip(sets, loaded)
        @test bytes(back.work) == bytes(fs.work)
    end
end

@testset "An element file lists its feature, and one that hides it or its order is refused" begin
    # The failure: a file with an element set read by a reader that does
    # not know elements, which would refuse the centering without saying
    # why, or build the set without its order; or a file whose sets,
    # orders and feature disagree, read anyway. A file without element
    # sets lists nothing new and stores nothing new.
    forest = Forest((2, 2); N=8, periodic=(true, true))
    efs = FieldSet(forest, 1; G=1, centering=elementcentered(2), P=3)
    cfs = FieldSet(forest, 1; G=1)
    dir = mktempdir()
    path = joinpath(dir, "elements.h5")
    save_checkpoint(path, forest; fieldsets=("e" => efs, "c" => cfs),
                    application="Elements" => 1)
    @test file_features(path) == ["brick", "elements"]
    plain = joinpath(dir, "plain.h5")
    save_checkpoint(plain, forest; fieldsets=("c" => cfs,), application="Elements" => 1)
    @test file_features(plain) == ["brick"]

    # A reader that does not know the feature refuses the file by it.
    unknown = edited_copy(path, "unknown.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick", "elements2"])
    end
    @test_throws "the feature \"elements2\"" load_checkpoint(unknown)
    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick"])
    end
    @test_throws "does not list the feature \"elements\"" load_checkpoint(unlisted)
    orderless = edited_copy(path, "orderless.h5") do file
        delete_attribute(file["TreeAMR.jl/fieldsets/e"], "P")
    end
    @test_throws "but no element order P" load_checkpoint(orderless)
    # The order as stored is checked by the field set, as a caller's is:
    # one the layout does not allow, one on a set without elements, and
    # one that is not a number.
    wrong = edited_copy(path, "wrong.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/e"], "P", 2)
    end
    @test_throws "whole parent elements" load_checkpoint(wrong)
    misplaced = edited_copy(path, "misplaced.h5") do file
        write_attribute(file["TreeAMR.jl/fieldsets/c"], "P", 3)
    end
    @test_throws "has no elements" load_checkpoint(misplaced)
    @test load_checkpoint(misplaced; fieldsets="e").fieldsets["e"].fieldset.P == 3
    named = edited_copy(path, "named.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/e"], "P", "three")
    end
    @test_throws "has the element order \"three\", not an integer" load_checkpoint(named)
end

@testset "A rotating file without its feature or its seam is refused, saying why" begin
    # The failure: a file whose seam and feature disagree, or whose maps
    # are damaged, read anyway — with the seam as two outer faces, or a
    # map the constructor would refuse from a caller. And a file without
    # a seam must not list the feature, so that every reader of its
    # format version still reads it.
    forest, sets, formulas, _ = rotating_checkpoint_sets(Val(2), Float64; other=:outer)
    foreach(fill_by_coordinates!, formulas, sets)
    dir = mktempdir()
    path = joinpath(dir, "rotating.h5")
    save_checkpoint(path, forest; fieldsets=("u" => sets[1], "a" => sets[2]),
                    application="Rotating" => 1)
    @test load_checkpoint(path).forest.rotating == forest.rotating
    plain = joinpath(dir, "plain.h5")
    save_checkpoint(plain, Forest((2, 2); N=4); fieldsets=(),
                    application="Rotating" => 1)
    @test file_features(plain) == ["brick"]

    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick"])
    end
    @test_throws "does not list the feature \"rotating\"" load_checkpoint(unlisted)
    @test_throws "checkpoint_environment(path, dir)" load_checkpoint(unlisted)
    seamless = edited_copy(path, "seamless.h5") do file
        delete_attribute(file["TreeAMR.jl/forest"], "rotating")
    end
    @test_throws "lists the feature \"rotating\", but its forest has no" (
        load_checkpoint(seamless))
    unknown = edited_copy(path, "unknown.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features",
                           ["brick", "rotating", "spiral"])
    end
    @test_throws "the feature \"spiral\"" load_checkpoint(unknown)
    # The pair as stored is checked by the forest: a dimension out of
    # range, and the seam on a periodic dimension.
    outside = edited_copy(path, "outside.h5") do file
        replace_attribute!(file["TreeAMR.jl/forest"], "rotating", [1, 3])
    end
    @test_throws "names a dimension outside 1:2" load_checkpoint(outside)
    unpaired = edited_copy(path, "unpaired.h5") do file
        replace_attribute!(file["TreeAMR.jl/forest"], "rotating", [1, 2, 3])
    end
    @test_throws "is not a pair of dimensions" load_checkpoint(unpaired)
    # A map that is not a signed permutation, one of the wrong length, and
    # none at all on a rotating forest.
    unturned = edited_copy(path, "unturned.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/u"], "rotation", [1, 2, 2])
    end
    @test_throws "is not a signed permutation" load_checkpoint(unturned)
    short = edited_copy(path, "short.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/a"], "rotation", [-2])
    end
    @test_throws "field set \"a\" has the rotation [-2], not 2 signed" load_checkpoint(short)
    mapless = edited_copy(path, "mapless.h5") do file
        delete_attribute(file["TreeAMR.jl/fieldsets/u"], "rotation")
    end
    @test_throws "so the field set needs `rotation`" load_checkpoint(mapless)
end

# --- half turns (TreeAMR's M14) -------------------------------------------------
#
# A half-turn seam is saved as its pair under its own feature, and every
# field set's `halfturn` map with it; a reader that drops either loads the
# seam as an outer face, which only the next fill would show.

@testset "A half-turn checkpoint round-trips bit for bit: D=$D, $T" for
        (D, T, other) in ((2, Float32x2, :outer), (3, Float64, :reflect_lo))
    # The failure: the forest back without its seam, or a set without its
    # map. So the forest's pair, every set's map and tables, the state and
    # the working arrays after both sides fill the same way are compared as
    # bytes, and the file lists the feature `halfturn`, which an earlier
    # reader does not know and so refuses.
    p = D == 3 ? 2 : 4
    ops = Operators(prolongation=p, restriction=p)
    plane = (1, 2)
    forest = halfturn_forest(Val(D); plane=plane, other=other, N=D == 3 ? 4 : 8)
    f = halfturn_data(D, plane, other; poly=T === Float64 ? 0 : p)
    parity = vector_parity(D, plane, other)
    sets = [FieldSet{T}(forest, D + 1; G=ghosts_for(C, p), centering=C, parity=parity,
                        halfturn=vector_halfturn(D, plane))
            for C in (vertexcentered(D), facecentered(D, 2))]
    rng = MersenneTwister(13)
    states = map(sets) do fs
        fill_by_coordinates!(f, fs)
        u = statevector(fs)
        gather!(u, fs)
        u .+= T.(rand(rng, length(u))) ./ 64
        scatter!(fs, u)
        u
    end
    names = ("v", "f")
    path = joinpath(mktempdir(), "halfturn.h5")
    save_checkpoint(path, forest; fieldsets=Tuple(n => (fs, u) for (n, fs, u) in
                                                  zip(names, sets, states)),
                    application="HalfTurn" => 1)
    @test file_features(path) == ["brick", "halfturn", "closed_blocks"]
    ck = load_checkpoint(path; types=(Float32x2,))
    @test ck.forest.rotating == forest.rotating
    @test TreeAMR.halfturn_dims(ck.forest) == plane
    @test ck.forest.leaves == forest.leaves
    loaded = map(n -> ck.fieldsets[n].fieldset, names)
    hook = boundary_by_coordinates(f)
    for (fs, back, n, u) in zip(sets, loaded, names, states)
        @test back.halfturn == fs.halfturn
        @test same_tables(back.tables, fs.tables)
        @test bytes(ck.fieldsets[n].state) == bytes(u)
        fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=hook)
        fill_ghosts!(back, GhostSchedule(back, ops); boundary=hook)
        @test bytes(back.work) == bytes(fs.work)
    end
end

@testset "A half-turn file without its feature, its seam or its map is refused, saying why" begin
    # The failure: a file whose seam and feature disagree, or whose map is
    # damaged or missing, read anyway.
    plane = (1, 2)
    forest = halfturn_forest(Val(2); plane=plane, other=:outer)
    f = halfturn_data(2, plane, :outer)
    fs = FieldSet(forest, 3; G=2, halfturn=vector_halfturn(2, plane))
    fill_by_coordinates!(f, fs)
    dir = mktempdir()
    path = joinpath(dir, "halfturn.h5")
    save_checkpoint(path, forest; fieldsets=("u" => fs,), application="HalfTurn" => 1)
    @test TreeAMR.halfturn_dims(load_checkpoint(path).forest) == plane
    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick"])
    end
    @test_throws "does not list the feature \"halfturn\"" load_checkpoint(unlisted)
    seamless = edited_copy(path, "seamless.h5") do file
        delete_attribute(file["TreeAMR.jl/forest"], "halfturn")
    end
    @test_throws "lists the feature \"halfturn\", but its forest has no" (
        load_checkpoint(seamless))
    twice = edited_copy(path, "twice.h5") do file
        replace_attribute!(file["TreeAMR.jl/forest"], "halfturn", [1, 1])
    end
    @test_throws "names dimension 1 twice" load_checkpoint(twice)
    short = edited_copy(path, "short.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/u"], "halfturn", [1, -2])
    end
    @test_throws "has the half-turn map [1, -2], not 3 signed" load_checkpoint(short)
    mapless = edited_copy(path, "mapless.h5") do file
        delete_attribute(file["TreeAMR.jl/fieldsets/u"], "halfturn")
    end
    @test_throws "so the field set needs `halfturn`" load_checkpoint(mapless)
end

# --- forests of patches (TreeAMR's M17) -----------------------------------------
#
# A forest of patches is saved as its patches and its glue table under the
# feature `patches`, in place of `brick`; a reader that lost the glue would
# load every glued face as an outer one, and one that misread a map would
# turn the data across it, which only the next fill would show. The
# forests are those of TreeAMR's `test/patch_tests.jl`: the annulus, two
# patches with swapped and reversed axes, and the cubed sphere.

# Both directions of the gluing of face `from` to face `to` by the signed
# permutation `σ`: the entry as given, and its inverse.
function glue_both(from, to, σ)
    D = length(σ)
    τ = ntuple(D) do a
        e = findfirst(e -> abs(σ[e]) == a, 1:D)
        return sign(σ[e]) * e
    end
    return [(from=from, to=to, map=σ), (from=to, to=from, map=τ)]
end

# The annulus: four patches of `(2, 1)` roots, angle along dimension 1 and
# radius along 2, each glued at its high face of dimension 1 to the low
# face of the next with the identity, so that it has no patch corner and
# every centering runs.
annulus(::Type{T}; N=4) where {T} =
    Forest{T}([(roots=(2, 1), extents=((0, 2), (1, 2))) for _ in 1:4]; N=N,
              glue=reduce(vcat, [glue_both((p, 1, 2), (mod1(p + 1, 4), 1, 1), (1, 2))
                                 for p in 1:4]))

# Two patches with their axes swapped and both reversed, the high face of
# dimension 1 of the first glued to the high face of dimension 2 of the
# second, over extents of their own: a cell set and an element set run, a
# vertex set is refused (a reversed vertex-like dimension).
swapped_pair(::Type{T}; N=4) where {T} =
    Forest{T}([(roots=(2, 3),), (roots=(3, 2), extents=((5, 8), (-2, 0)))]; N=N,
              glue=glue_both((1, 1, 2), (2, 2, 2), (-2, -1)))

# The six faces of the cube `[-1, 1]³`, each a patch `(ξ, η, r)` over
# `[-1, 1]² × [1, 2]`, with the frame `(n, u, v)` its point `n + ξ u + η v`
# is placed by, and the glue derived from the frames (as in TreeAMR's
# `test/patch_tests.jl`, which says how). It has patch corners, so only an
# element set runs.
const CUBE_FRAMES = (([1, 0, 0], [0, 1, 0], [0, 0, 1]),
                     ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
                     ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
                     ([0, -1, 0], [-1, 0, 0], [0, 0, 1]),
                     ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
                     ([0, 0, -1], [0, 1, 0], [-1, 0, 0]))

function cubed_sphere_glue()
    glue = []
    for (p, (n, u, v)) in enumerate(CUBE_FRAMES), d in 1:2, s in 1:2
        a = (u, v)
        q = findfirst(f -> f[1] == (s == 2 ? 1 : -1) .* a[d], CUBE_FRAMES)
        aq = CUBE_FRAMES[q][2:3]
        d2, s2 = only((d2, s2) for d2 in 1:2 for s2 in 1:2
                      if (s2 == 2 ? 1 : -1) .* aq[d2] == n)
        t, t2 = 3 - d, 3 - d2
        σ = Base.setindex(Base.setindex((0, 0, 3),
                                        (s2 == 1 ? 1 : -1) * (s == 2 ? 1 : -1) * d2, d),
                          (a[t] == aq[t2] ? 1 : -1) * t2, t)
        push!(glue, (from=(p, d, s), to=(q, d2, s2), map=σ))
    end
    return glue
end

cubed_sphere(::Type{T}; N=4) where {T} =
    Forest{T}([(roots=(2, 2, 1), extents=((-1, 1), (-1, 1), (1, 2))) for _ in 1:6]; N=N,
              glue=cubed_sphere_glue())

# Refine the first leaf and balance, which across a glued face refines the
# leaf there too: a forest on two levels, coarse-fine at edges across the
# glue.
function refine_first!(forest)
    refine!(forest, [forest.leaves[1]])
    balance!(forest)
    return forest
end

const PATCH_OPS = Operators(prolongation=2, restriction=2)
const PATCH_ELEMENT_OPS = Operators(family=ElementLocal)
patch_ops(fs) = fs.P > 0 ? PATCH_ELEMENT_OPS : PATCH_OPS

# The cases: a name, the forest, the geometry type, the field type and the
# centerings. Polynomial data, since `Float32x2` has no `sin`; noise makes
# every value structureless all the same.
const PATCH_CASES = [
    ("the annulus", () -> refine_first!(annulus(Float64)), Float64,
     [cellcentered(2), vertexcentered(2), elementcentered(2)]),
    ("two patches swapped and reversed", () -> refine_first!(swapped_pair(Float32x2)),
     Float32x2, [cellcentered(2), elementcentered(2)]),
    ("the cubed sphere", () -> refine_first!(cubed_sphere(Float32)), Float32,
     [elementcentered(3)])]

@testset "A forest of patches round-trips bit for bit, its glue included: $name" for
        (name, build, T, centerings) in PATCH_CASES
    # The failure: a forest back without its glue, or with a glue that
    # differs in a map, a face or an extent — which builds, and turns or
    # misplaces whatever crosses it — or a field set that comes back over
    # another forest. So the forest's patches and glue, its digest, the
    # patch of every block, the states, and the working arrays after both
    # sides fill and regrid the same way are compared exactly, and the file
    # lists `patches` and not `brick`.
    forest = build()
    D = length(forest.roots)
    @test TreeAMR.patch_keywords(forest) !== nothing
    f = WithPatch((x, p, v) -> v + p / 3 + x[1] / 5 - x[D]^2 / 7 + x[1] * x[D] / 11)
    hook = boundary_by_coordinates(f)
    sets = [FieldSet{T}(forest, 2; G=1, centering=C,
                        P=first(C) === :element ? 1 : nothing)
            for C in centerings]
    rng = MersenneTwister(17)
    states = map(sets) do fs
        fill_by_coordinates!(f, fs)
        u = statevector(fs)
        gather!(u, fs)
        u .+= T.(rand(rng, length(u))) ./ 64
        scatter!(fs, u)
        u
    end
    names = ["s$i" for i in eachindex(sets)]
    path = joinpath(mktempdir(), "patches.h5")
    save_checkpoint(path, forest; fieldsets=Tuple(n => (fs, u) for (n, fs, u) in
                                                  zip(names, sets, states)),
                    application="Patches" => 1)
    @test file_features(path) ==
          ["patches"; any(fs -> fs.P > 0, sets) ? ["elements"] : [];
           any(fs -> :vertex in fs.centering, sets) ? ["closed_blocks"] : []]
    h5open(path) do file
        g = file["TreeAMR.jl/forest"]
        @test read_attribute(g, "connectivity") == "patches"
        @test !any(n -> haskey(attributes(g), n), ("roots", "periodic"))
        @test !haskey(g, "extents")
        @test size(g["patch_roots"]) == (D, TreeAMR.npatches(forest))
    end
    ck = load_checkpoint(path; types=(Float32x2,))
    kw, kw′ = TreeAMR.patch_keywords(forest), TreeAMR.patch_keywords(ck.forest)
    @test kw′.glue == kw.glue
    @test [p.roots for p in kw′.patches] == [p.roots for p in kw.patches]
    @test all(zip(kw′.patches, kw.patches)) do (a, b)
        return all(d -> all(s -> a.extents[d][s] === b.extents[d][s], 1:2), 1:D)
    end
    @test ck.forest.leaves == forest.leaves
    @test ck.forest.faces == forest.faces
    @test block_patches(ck.forest) == block_patches(forest)
    digest, digest′ = (TreeAMR.ForestDigest(x, UInt(0), false)
                       for x in (forest, ck.forest))
    @test (digest′.nleaves, digest′.leaves, digest′.brick) ==
          (digest.nleaves, digest.leaves, digest.brick)
    loaded = map(n -> ck.fieldsets[n].fieldset, names)
    for (fs, back, n, u) in zip(sets, loaded, names, states)
        @test back.forest === ck.forest
        @test (back.G, back.centering, back.P) == (fs.G, fs.centering, fs.P)
        @test eltype(back.work) === T
        @test bytes(ck.fieldsets[n].state) == bytes(u)
    end
    scheds = map(fs -> GhostSchedule(fs, patch_ops(fs)), sets)
    lscheds = map(fs -> GhostSchedule(fs, patch_ops(fs)), loaded)
    for (fs, back, s, ls) in zip(sets, loaded, scheds, lscheds)
        fill_ghosts!(fs, s; boundary=hook)
        fill_ghosts!(back, ls; boundary=hook)
        @test bytes(back.work) == bytes(fs.work)
    end
    # The last block refined, in both runs: the regrid balances across the
    # glue of the loaded forest as across the saved one's.
    flags(fs) = [b == nblocks(fs) ? Refine : Keep for b in 1:nblocks(fs)]
    @test regrid!(forest, Tuple(fs => s for (fs, s) in zip(sets, scheds));
                  flags=flags(sets[1]), boundary=hook)
    @test regrid!(ck.forest, Tuple(fs => s for (fs, s) in zip(loaded, lscheds));
                  flags=flags(loaded[1]), boundary=hook)
    @test ck.forest.leaves == forest.leaves
    for (fs, back) in zip(sets, loaded)
        @test bytes(back.work) == bytes(fs.work)
    end
end

# A symmetry of the patches' own (TreeAMR's M21, from TreeAMR 0.3.1): the
# cases, each a name, a forest and a field set over it. A brick's quarter
# and half turn written as turned glue entries of the one patch it is, the
# quarter turn's under the patch's own mirror at the low face of axis 3;
# and two patches swapped across their glue, each with its own mirror and
# outflow faces, under labels that are not the logical dimensions.
function turned_patch(kind; D=2)
    roots = ntuple(_ -> 2, D)
    if kind === :quarter
        σ = ntuple(e -> e == 1 ? -2 : e == 2 ? 1 : e, D)
        τ = ntuple(e -> e == 1 ? 2 : e == 2 ? -1 : e, D)
        glue = [(from=(1, 1, 1), to=(1, 2, 1), map=σ, turn=1),
                (from=(1, 2, 1), to=(1, 1, 1), map=τ, turn=3)]
        mirror = ntuple(d -> d == 3 ? (3, 0) : (0, 0), D)
        forest = Forest([(roots=roots, mirror=mirror)]; N=4, glue=glue, rotating=(1, 2))
        parity = [ntuple(d -> d == 3 ? OddParity : EvenParity, D), ntuple(_ -> EvenParity, D),
                  ntuple(_ -> EvenParity, D)]
        kw = D == 3 ? (rotation=(1, -3, 2), parity=parity) : (rotation=(1, -3, 2),)
    else
        glue = [(from=(1, 1, 1), to=(1, 1, 1), map=ntuple(e -> e <= 2 ? -e : e, D), turn=2)]
        forest = Forest([(roots=roots,)]; N=4, glue=glue, halfturn=(1, 2))
        kw = (halfturn=(1, -2, -3),)
    end
    refine!(forest, forest.leaves[1])
    balance!(forest)
    return forest, FieldSet(forest, 3; G=1, centering=vertexcentered(D), kw...)
end
function mirrored_pair()
    patches = [(roots=(2, 2), mirror=((0, 0), (2, 0)), outflow=((false, false), (false, true))),
               (roots=(2, 2), mirror=((2, 0), (0, 0)), outflow=((false, true), (false, false)))]
    forest = Forest(patches; N=4, glue=glue_both((1, 1, 2), (2, 2, 1), (2, 1)))
    refine_first!(forest)
    return forest, FieldSet(forest, 2; G=1, centering=vertexcentered(2),
                            parity=[(EvenParity, EvenParity), (EvenParity, OddParity)])
end
const SYMMETRIC_PATCH_CASES = [("a quarter turn as a turned glue, 2D", () -> turned_patch(:quarter)),
                               ("a quarter turn under a patch's own mirror, 3D",
                                () -> turned_patch(:quarter; D=3)),
                               ("a half turn as a turned glue", () -> turned_patch(:half)),
                               ("two patches with mirror and outflow faces of their own",
                                mirrored_pair)]

@testset "A forest of patches with a symmetry of its own round-trips: $name" for
        (name, build) in SYMMETRIC_PATCH_CASES
    # The failure: a symmetric forest of patches back without its patches'
    # own faces, its glue's turns or its turn's plane — a forest that builds,
    # but fills its symmetry planes as outer faces and its seams as plain
    # copies. So the patches form's arguments, the digest and the fills of
    # the saved and the loaded set are compared exactly, and the file lists
    # `patch_symmetry`. TreeAMR 0.3.0 has no such forest.
    pkgversion(TreeAMR) >= v"0.3.1" || return
    forest, fs = build()
    D = length(forest.roots)
    f = WithPatch((x, p, v) -> v + p / 3 + x[1] / 5 - x[D]^2 / 7 + x[1] * x[D] / 11)
    hook = boundary_by_coordinates(f)
    fill_by_coordinates!(f, fs)
    path = joinpath(mktempdir(), "symmetric.h5")
    save_checkpoint(path, forest; fieldsets=("u" => fs,), application="Symmetric" => 1)
    @test "patch_symmetry" in file_features(path)
    ck = load_checkpoint(path)
    @test TreeAMR.patch_keywords(ck.forest) == TreeAMR.patch_keywords(forest)
    @test ck.forest.leaves == forest.leaves
    digest, digest′ = (TreeAMR.ForestDigest(x, UInt(0), false) for x in (forest, ck.forest))
    @test digest′.brick == digest.brick
    back = ck.fieldsets["u"].fieldset
    @test bytes(back.work) == bytes(fs.work)
    fill_ghosts!(fs, GhostSchedule(fs, PATCH_OPS); boundary=hook)
    fill_ghosts!(back, GhostSchedule(back, PATCH_OPS); boundary=hook)
    @test bytes(back.work) == bytes(fs.work)
end

@testset "A file whose patches' symmetry is hidden or damaged is refused, saying why" begin
    # The failure: a symmetric forest of patches read as one without its
    # symmetry, by a reader that does not know the feature or from a file
    # that lost part of it. Each refusal names what is missing.
    pkgversion(TreeAMR) >= v"0.3.1" || return
    forest, fs = turned_patch(:quarter; D=3)
    fill_by_coordinates!(WithPatch((x, p, v) -> p + x[1]), fs)
    dir = mktempdir()
    path = joinpath(dir, "symmetric.h5")
    save_checkpoint(path, forest; fieldsets=("u" => fs,), application="Symmetric" => 1)
    @test "patch_symmetry" in TreeIOHDF5.FEATURES
    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features",
                           filter(!=("patch_symmetry"), file_features(path)))
    end
    @test_throws "does not list the feature \"patch_symmetry\"" load_checkpoint(unlisted)
    for (name, what) in (("glue_turn", "one of `glue_turn`"),
                         ("patch_outflow", "one of `patch_mirror` and `patch_outflow`"))
        missing = edited_copy(path, "missing.h5") do file
            delete_object(file["TreeAMR.jl/forest"], name)
        end
        @test_throws what load_checkpoint(missing)
    end
    noplane = edited_copy(path, "noplane.h5") do file
        delete_attribute(file["TreeAMR.jl/forest"], "patch_rotating")
    end
    @test_throws "one of `glue_turn`" load_checkpoint(noplane)
    # What the turns say is the forest's to check, with its own reasons.
    unturned = edited_copy(path, "unturned.h5") do file
        g = file["TreeAMR.jl/forest"]
        turns = read(g["glue_turn"])
        delete_object(g, "glue_turn")
        g["glue_turn"] = [turns[1], turns[1]]
    end
    @test_throws "turned by -r" load_checkpoint(unturned)
end

@testset "A file over patches that hides or damages its glue is refused, saying why" begin
    # The failure: a file over patches read by a reader that does not know
    # them, which would build some brick or fail without saying why; or a
    # file whose connectivity and feature disagree, or whose patches or glue
    # are missing or damaged, read anyway. What the glue says is checked by
    # the forest, as a caller's is, so its refusals are the forest's own.
    forest = annulus(Float64)
    fs = FieldSet(forest, 1; G=1)
    fill_by_coordinates!(WithPatch((x, p, v) -> p + x[1]), fs)
    dir = mktempdir()
    path = joinpath(dir, "patches.h5")
    save_checkpoint(path, forest; fieldsets=("u" => fs,), application="Patches" => 1)
    @test load_checkpoint(path).forest.leaves == forest.leaves
    @test "patches" in TreeIOHDF5.FEATURES

    # A reader that does not know the feature refuses the file by it.
    unknown = edited_copy(path, "unknown.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["patches2"])
    end
    @test_throws "the feature \"patches2\"" load_checkpoint(unknown)
    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick"])
    end
    @test_throws "does not list the feature \"patches\"" load_checkpoint(unlisted)
    bricked = edited_copy(path, "bricked.h5") do file
        replace_attribute!(file["TreeAMR.jl/forest"], "connectivity", "brick")
    end
    @test_throws "but its forest's connectivity is \"brick\"" load_checkpoint(bricked)
    other = edited_copy(path, "other.h5") do file
        replace_attribute!(file["TreeAMR.jl/forest"], "connectivity", "cubes")
    end
    @test_throws "reads only \"brick\" and \"patches\"" load_checkpoint(other)
    for name in ("patch_roots", "patch_extents", "glue_from", "glue_to", "glue_map")
        missing = edited_copy(path, "missing.h5") do file
            delete_object(file["TreeAMR.jl/forest"], name)
        end
        @test_throws "has no `$name` dataset" load_checkpoint(missing)
    end
    reshaped = edited_copy(path, "reshaped.h5") do file
        g = file["TreeAMR.jl/forest"]
        delete_object(g, "glue_map")
        g["glue_map"] = ones(Int64, 3, 8)
    end
    @test_throws "the glue's maps has dimensions (3, 8) where the layout needs (2, 8)" (
        load_checkpoint(reshaped))
    # The glue as stored is checked by the forest: a map whose reverse is
    # not its inverse, a face of a patch that does not exist, and a patch
    # whose roots are twice as wide as the others'.
    turned = edited_copy(path, "turned.h5") do file
        g = file["TreeAMR.jl/forest"]
        maps = read(g["glue_map"])
        maps[2, 1] = -maps[2, 1]
        delete_object(g, "glue_map")
        g["glue_map"] = maps
    end
    @test_throws "each the inverse of the other" load_checkpoint(turned)
    astray = edited_copy(path, "astray.h5") do file
        g = file["TreeAMR.jl/forest"]
        to = read(g["glue_to"])
        to[1, 1] = 9
        delete_object(g, "glue_to")
        g["glue_to"] = to
    end
    @test_throws "patch 9" load_checkpoint(astray)
    wider = edited_copy(path, "wider.h5") do file
        g = file["TreeAMR.jl/forest"]
        extents = read(g["patch_extents"])
        extents[2, :, 3] .= (4.0, 3.0)
        delete_object(g, "patch_extents")
        g["patch_extents"] = extents
    end
    @test_throws "differ in cell size" load_checkpoint(wider)
end

# Two patches glued to each other at both faces of dimension 1, each
# wrapped along dimension 2: every face glued, so that a vertex set
# interpolated across the glue (TreeAMR's M20) has glued planes on every
# block face. Under half-open ownership its high face planes there were
# an appendix after the cores; its closed blocks (TreeAMR's M22) hold
# them.
function glued_torus(::Type{T}; N=8, n=2) where {T}
    glue = [glue_both((1, 1, 2), (2, 1, 1), (1, 2)); glue_both((2, 1, 2), (1, 1, 1), (1, 2));
            [(from=(p, 2, s), to=(p, 2, 3 - s), map=(1, 2)) for p in 1:2 for s in 1:2]]
    return Forest{T}([(roots=(n, n), extents=((0, 1), (0, 1))) for _ in 1:2]; N=N,
                     glue=glue)
end

@testset "A set interpolated across a glue round-trips: $T" for T in (Float64, Float32x2)
    # The failure: a set loaded without its glue mode, which builds and
    # copies where it interpolated; or a glue mode hidden behind a feature
    # a reader does not see, loaded anyway. Every state is compared byte
    # for byte. A closed block (TreeAMR's M22) holds every plane of a
    # vertex set's glued faces, so nothing is stored beside the data.
    forest = glued_torus(T === Float32x2 ? Float64 : T)
    vfs = FieldSet{T}(forest, 2; G=3, centering=vertexcentered(2), glue=:interpolate)
    cfs = FieldSet{T}(forest, 1; G=3, glue=:interpolate)
    wfs = FieldSet{T}(forest, 1; G=2, centering=vertexcentered(2))
    @test statelength(vfs) == nleaves(forest) * 2 * (forest.N + 1)^2
    rng = MersenneTwister(23)
    states = [T.(rand(rng, statelength(fs))) for fs in (vfs, cfs, wfs)]
    dir = mktempdir()
    path = joinpath(dir, "glue.h5")
    save_checkpoint(path, forest;
                    fieldsets=("v" => (vfs, states[1]), "c" => (cfs, states[2]),
                               "w" => (wfs, states[3])),
                    application="Glue" => 1)
    @test file_features(path) == ["patches", "interpolated_glue", "closed_blocks"]
    h5open(path) do file
        sets = file["TreeAMR.jl/fieldsets"]
        @test read_attribute(sets["v"], "glue") == "interpolate"
        @test read_attribute(sets["c"], "glue") == "interpolate"
        @test !haskey(attributes(sets["w"]), "glue")
        part = file[PART * "/fieldsets"]
        @test all(name -> keys(part[name]) == ["data", "data_crc32c"], ("v", "c", "w"))
        @test !haskey(file["TreeAMR.jl/parttable"], "appendix_crc32c")
    end
    ck = load_checkpoint(path; types=(Float32x2,))
    for (name, fs, u) in zip(("v", "c", "w"), (vfs, cfs, wfs), states)
        back = ck.fieldsets[name]
        @test back.fieldset.glue === fs.glue
        @test bytes(back.state) == bytes(u)
    end
    v = statevector(ck.fieldsets["v"].fieldset)
    gather!(v, ck.fieldsets["v"].fieldset)
    @test bytes(v) == bytes(states[1])

    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["patches", "closed_blocks"])
    end
    @test_throws "does not list the feature \"interpolated_glue\"" load_checkpoint(
        unlisted; types=(Float32x2,))
    odd = edited_copy(path, "odd.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/v"], "glue", "copy")
    end
    @test_throws "has the glue mode \"copy\"" load_checkpoint(odd; types=(Float32x2,))
    # A file of the half-open layout, which stored the glued planes as an
    # appendix, is refused as any half-open file with a vertex-like set is.
    halfopen = edited_copy(path, "halfopen.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["patches", "interpolated_glue"])
    end
    @test_throws "was written with half-open ownership" load_checkpoint(
        halfopen; types=(Float32x2,))
    @test bytes(load_checkpoint(halfopen; types=(Float32x2,),
                                fieldsets=("c",)).fieldsets["c"].state) == bytes(states[2])
end

# The glue of the seven-patch ball of TreeMultiPatch (TreeAMR's M20): a
# cube of `n³` roots (patch 1) and six shells over its faces `(k, s)`
# (patches 2–7), of `m` roots along their radial dimension `k`, which runs
# outward, and `n` along the other two. The cube is glued to each shell's
# inner face, high to low by the identity or low to low with `k`
# reversed; the shells to each other by quarter turns. Only the
# connectivity matters to a checkpoint, so the patches keep the default
# box of their roots.
const BALL_SHELLS = ((1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1))
ball_index(k, s) = 1 + 2(k - 1) + (s == 1 ? 2 : 1)
ball_side(s) = s == 1 ? 2 : 1
function seven_ball_forest(n, m; N=8)
    glue = []
    for (k, s) in BALL_SHELLS
        p = ball_index(k, s)
        σ = ntuple(e -> e == k ? s * k : e, 3)
        push!(glue, (from=(1, k, ball_side(s)), to=(p, k, 1), map=σ))
        push!(glue, (from=(p, k, 1), to=(1, k, ball_side(s)), map=σ))
        for (l, t) in BALL_SHELLS
            l == k && continue
            σ = ntuple(e -> e == k ? l : e == l ? (s == t ? -k : k) : e, 3)
            push!(glue, (from=(p, l, ball_side(t)), to=(ball_index(l, t), k, ball_side(s)),
                         map=σ))
        end
    end
    patches = [(roots=(n, n, n),);
               [(roots=ntuple(j -> j == k ? m : n, 3),) for (k, _) in BALL_SHELLS]]
    return Forest(patches; N=N, glue=glue)
end

@testset "The seven-patch ball round-trips, cube edges and corners included" begin
    # The failure: a closed block's planes misplaced where the glue is
    # irregular — at the cube's edges, where three shells meet, and its
    # corners, where four patches do. The state comes back byte for byte,
    # every block `(N + 1)³` points a variable.
    forest = seven_ball_forest(2, 1)
    fs = FieldSet(forest, 2; G=3, centering=vertexcentered(3), glue=:interpolate)
    @test statelength(fs) == nleaves(forest) * 2 * (forest.N + 1)^3
    u = rand(MersenneTwister(29), statelength(fs))
    path = joinpath(mktempdir(), "ball.h5")
    save_checkpoint(path, forest; fieldsets=("u" => (fs, u),), application="Ball" => 1)
    @test h5open(f -> size(f[PART * "/fieldsets/u/data"]), path) ==
          (9, 9, 9, 2, nleaves(forest))
    ck = load_checkpoint(path)
    back = ck.fieldsets["u"]
    @test back.fieldset.glue === :interpolate
    @test bytes(back.state) == bytes(u)
    v = statevector(back.fieldset)
    gather!(v, back.fieldset)
    @test bytes(v) == bytes(u)
end

@testset "A brick's file is what it was before patches" begin
    # The failure: patches leaking into a brick's file — a feature that
    # makes every earlier reader refuse it, or a dataset it does not know —
    # so that a brick saved by this version no longer loads in the one
    # before. So the forest group of a brick holds exactly the names it
    # held, and the file lists `brick` alone.
    forest = refine_first!(Forest((2, 1); N=4, extents=((0.0, 2.0), (1.0, 2.0))))
    path = joinpath(mktempdir(), "brick.h5")
    save_checkpoint(path, forest; fieldsets=("u" => FieldSet(forest, 1; G=1),),
                    application="Brick" => 1)
    @test file_features(path) == ["brick"]
    h5open(path) do file
        g = file["TreeAMR.jl/forest"]
        @test sort(collect(keys(attributes(g)))) ==
              ["D", "N", "connectivity", "geometry_type", "leaves_crc32c", "periodic",
               "reflecting", "roots"]
        @test sort(collect(keys(g))) == ["coords", "extents", "level", "root"]
        @test read_attribute(g, "connectivity") == "brick"
    end
end
