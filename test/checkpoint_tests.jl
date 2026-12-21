# Checkpoint and restart (M9a; the companion package TreeIOHDF5's from
# TreeAMR 0.2.0 to 0.4.1, back in TreeAMR since M26): the round trip and
# the refusals.
#
# A checkpoint is worth something only if a run restarted from it is the
# run that was interrupted, bit for bit, and only if a file it cannot
# interpret is refused rather than misread. So the claims here are
# byte-for-byte equalities and refusals with reasons: a field set, its
# forest and the application's plain data come back exactly, in every
# centering, dimension, element type and face kind; a newer format, an
# unknown feature, a type the reader cannot name and a value outside the
# plain-data vocabulary are each refused with a message saying why; a
# write that fails leaves the previous checkpoint as it was; and a
# version-1 file, written before the part files of M7 step 6b, still
# loads (`test/fixtures/`), as does every file TreeAMR's HDF5 extension
# wrote before TreeIOHDF5 and every file TreeIOHDF5 wrote. Serially a
# checkpoint is one file, its one part inside the index; the part files
# themselves are the MPI checkpoint workload's
# (`checkpoint_mpi_workload.jl`). The restarts through regrids are
# `checkpoint_restart_tests.jl`'s, and the forests beyond a brick of
# cells — rotating seams, half turns, element sets, patches —
# `checkpoint_geometry_tests.jl`'s.
#
# The round trip uses the face-kind oracles of `ghost_oracles.jl`
# (`faces_forest`, `parity_data`, `ghosts_for`), and what the checkpoint
# files share is `helpers/checkpoint.jl`.

# A struct, which plain data refuses: the application converts it.
struct CheckpointParams
    cfl::Float64
end

# --- the round trip --------------------------------------------------------

# The cases: every centering in every dimension, in the element types
# (geometry, field) and the face kinds, so that every type meets
# reflecting parity, periodic wrap, an outflow face and an outer hook. The last type pair
# is a field set narrower than its geometry, the one case where the two
# element types differ. In D = 1 there are only two centerings, so each
# runs in all four type pairs, against all four face kinds; in D = 2
# and 3 each centering runs once, the types and kinds rotating so that
# the pairings differ between the two. Every other case is filtered, so
# the chunked layout is read back as often as the contiguous one.
const ROUNDTRIP_TYPES = ((Float64, Float64), (Float32, Float32), (Float32x2, Float32x2),
                         (Float64, Float32))
const ROUNDTRIP_KINDS = Dict(
    1 => ((:periodic,), (:reflect_lo,), (:outer,), (:reflect_both,)),
    2 => ((:reflect_lo, :outer), (:periodic, :reflect_hi), (:outflow_lo, :periodic),
          (:reflect_both, :outer)),
    3 => ((:reflect_lo, :outer, :periodic), (:outer, :reflect_hi, :periodic),
          (:outflow_both, :periodic, :reflect_lo), (:outer, :outer, :reflect_both)))

function roundtrip_cases()
    cases = []
    for D in 1:3
        Cs = unique([cellcentered(D), vertexcentered(D), facecentered(D, D),
                     edgecentered(D, D)])
        for (ci, C) in enumerate(Cs), j in (D == 1 ? (1:4) : (0:0))
            t, k = D == 1 ? (j, j + 2(ci - 1)) : (ci + D - 2, ci + D - 1)
            push!(cases, (; D, C, types=ROUNDTRIP_TYPES[mod1(t, 4)],
                          kinds=ROUNDTRIP_KINDS[D][mod1(k, 4)],
                          filtered=isodd(length(cases))))
        end
    end
    return cases
end

# The quick tier keeps the line's cases in a Float64 geometry, which
# reach every face kind, both centerings, a narrower field type and the
# filtered layout; the gate the rest (TESTING.md).
@tier_each (c.D == 1 && first(c.types) === Float64 ? :quick : :gate) @testset "A checkpoint round-trips bit for bit: D=$(c.D), C=$(c.C), $(c.types), $(c.kinds)" for
        c in roundtrip_cases()
    # The failure: anything a load gets not quite right — a block out of
    # order, a limb swapped, an extent rounded through Float64, a parity
    # dropped, the shared plane or a wall row left for the file to supply
    # — which a comparison to tolerance would let through and a restart
    # would carry into the interior. So everything is compared as bytes:
    # the state vector, and the working arrays once both sets have been
    # filled by the same schedule and the same hook, which is how an
    # application rebuilds what the file does not store.
    (; D, C, kinds) = c
    R, T = c.types
    p = D == 3 ? 2 : 4
    ops = Operators(prolongation=p, restriction=p)
    forest = faces_forest(kinds; T=R, N=D == 3 ? 4 : 8)
    f, parity = parity_data(T, kinds, p)
    reflects = any(r -> r[1] || r[2], TreeAMR.reflecting_faces(forest))
    fs = FieldSet{T}(forest, 2; G=ghosts_for(C, p), centering=C,
                     parity=reflects ? parity : nothing)
    fill_by_coordinates!(f, fs)
    # Structureless owned data on top of the polynomial, so that a
    # misplaced block or variable cannot happen to hold the right value.
    u = statevector(fs)
    gather!(u, fs)
    u .+= T.(rand(MersenneTwister(7), length(u))) ./ 64
    scatter!(fs, u)
    hook = boundary_by_coordinates(f)

    path = joinpath(mktempdir(), "roundtrip.h5")
    filters = c.filtered ? (HDF5.Filters.Shuffle(), HDF5.Filters.Deflate(1)) : ()
    @test save_checkpoint(path, forest; fieldsets=("state" => (fs, u),),
                          application="RoundTrip" => 3, data=(; D), filters) == path
    ck = load_checkpoint(path; types=(Float32x2,))
    loaded, v = ck.fieldsets["state"].fieldset, ck.fieldsets["state"].state

    @test ck.forest !== forest
    @test ck.forest.leaves == forest.leaves
    @test generation(ck.forest) == 0
    @test ck.forest.roots == forest.roots
    @test ck.forest.N == forest.N
    @test ck.forest.periodic == forest.periodic
    @test ck.forest.faces == forest.faces
    @test ck.forest.extents === forest.extents                 # bitwise, in R
    @test floattype(ck.forest) === R
    @test loaded.forest === ck.forest
    @test eltype(loaded.work) === T
    @test (loaded.nvars, loaded.G, loaded.centering) == (fs.nvars, fs.G, fs.centering)
    @test loaded.parity == fs.parity
    @test size(loaded.work) == size(fs.work)
    @test eltype(v) === T
    @test bytes(v) == bytes(u)
    @test ck.application == ("RoundTrip" => 3)
    @test ck.data === (; D)

    fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=hook)
    fill_ghosts!(loaded, GhostSchedule(loaded, ops); boundary=hook)
    @test bytes(loaded.work) == bytes(fs.work)
end

# --- restarts --------------------------------------------------------------

@testset "An outflow file lists its feature, and one that hides it is refused" begin
    # The failure: a file with outflow faces read by a reader that does
    # not know them, which would load them as outer faces and fill their
    # ghosts from the hook; or a file whose faces and feature disagree,
    # read anyway. A file without outflow faces lists nothing new, so
    # every earlier reader of its format version still reads it.
    forest = Forest((2, 2); N=4, reflecting=((true, false), (false, false)),
                    outflow=((false, true), (true, true)))
    dir = mktempdir()
    path = joinpath(dir, "outflow.h5")
    save_checkpoint(path, forest; fieldsets=(), application="Outflow" => 1)
    @test file_features(path) == ["brick", "outflow"]
    back = load_checkpoint(path).forest
    @test back.faces == forest.faces
    @test TreeAMR.outflow_faces(back) == ((false, true), (true, true))
    plain = joinpath(dir, "plain.h5")
    save_checkpoint(plain, Forest((2, 2); N=4, reflecting=((true, false), (false, false)));
                    fieldsets=(), application="Outflow" => 1)
    @test file_features(plain) == ["brick"]
    @test TreeAMR.outflow_faces(load_checkpoint(plain).forest) ==
          ((false, false), (false, false))

    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick"])
    end
    @test_throws "does not list the feature \"outflow\"" load_checkpoint(unlisted)
    faceless = edited_copy(path, "faceless.h5") do file
        delete_attribute(file["TreeAMR.jl/forest"], "outflow")
    end
    @test_throws "lists the feature \"outflow\", but its forest has no" (
        load_checkpoint(faceless))
    # The faces as stored are checked by the forest: one that is both
    # reflecting and outflow.
    both = edited_copy(path, "both.h5") do file
        replace_attribute!(file["TreeAMR.jl/forest"], "outflow", UInt8[1 0; 1 1])
    end
    @test_throws "both reflecting and outflow" load_checkpoint(both)
end

@testset "A reloaded forest places its points as the saved one, off zero: $T" for
    T in (Float64, Float32)
    # The failure: a reloaded forest whose positions differ from the saved
    # one's in the last bits, so that data written at a point is read back
    # at another. Positions are counted from zero where zero is on a
    # patch's grid, else from its low corner (M22 steps 10b and
    # 10f): from the extents and the roots alone, which the file stores,
    # and not from the face kinds or the seam, so the same extents under
    # any faces reload to the same block origins bit for bit.
    ext = ((T(0.3), T(1.3)), (T(0.3), T(1.3)))
    dir = mktempdir()
    origins = Any[]
    for (i, kw) in enumerate(((;), (; reflecting=((false, true), (false, false))),
                              (; reflecting=((true, true), (false, false)),
                               outflow=((false, false), (true, true))),
                              (; rotating=(1, 2)), (; halfturn=(1, 2))))
        forest = Forest{T}((2, 2); N=6, extents=ext, kw...)
        refine!(forest, [first(forest.leaves)])
        balance!(forest)
        path = joinpath(dir, "anchor$i.h5")
        save_checkpoint(path, forest; fieldsets=(), application="Anchor" => 1)
        back = load_checkpoint(path).forest
        @test TreeAMR.patch_anchor(T, back, 1) == TreeAMR.patch_anchor(T, forest, 1)
        @test all(k -> block_origin(back, k) === block_origin(forest, k), forest.leaves)
        push!(origins, Dict(k => block_origin(back, k) for k in back.leaves))
    end
    # A seam's conformity refines more leaves; compare those all have.
    common = intersect(map(keys, origins)...)
    @test all(o -> all(k -> o[k] === origins[1][k], common), origins)
end

@testset "A vertex-like set is stored closed, and a file that hides it is refused" begin
    # The failure: a set with a vertex-like dimension stored or read with
    # `N` points along it, as the half-open layout before TreeAMR 0.3 held
    # it, rather than the `N + 1` of its closed blocks (M22); or
    # a file of the half-open layout read into closed blocks, its points
    # shifted by a plane. A file whose sets are all cell-like lists
    # nothing new.
    forest = Forest((2, 2); N=4, outflow=((true, true), (false, false)))
    v = FieldSet(forest, 1; G=1, centering=vertexcentered(2))
    x = FieldSet(forest, 2; G=1, centering=facecentered(2, 1))
    c = FieldSet(forest, 1; G=1)
    dir = mktempdir()
    path = joinpath(dir, "closed.h5")
    rng = MersenneTwister(31)
    states = [rand(rng, statelength(fs)) for fs in (v, x, c)]
    save_checkpoint(path, forest;
                    fieldsets=("v" => (v, states[1]), "x" => (x, states[2]),
                               "c" => (c, states[3])),
                    application="Closed" => 1)
    @test file_features(path) == ["brick", "outflow", "closed_blocks"]
    h5open(path) do file
        sets = file[PART * "/fieldsets"]
        @test size(sets["v/data"]) == (5, 5, 1, 4)
        @test size(sets["x/data"]) == (5, 4, 2, 4)
        @test size(sets["c/data"]) == (4, 4, 1, 4)
    end
    ck = load_checkpoint(path)
    for (name, u) in zip(("v", "x", "c"), states)
        @test bytes(ck.fieldsets[name].state) == bytes(u)
    end
    plain = joinpath(dir, "plain.h5")
    save_checkpoint(plain, forest; fieldsets=("c" => c,), application="Closed" => 1)
    @test file_features(plain) == ["brick", "outflow"]

    # Without the feature the file is of the half-open layout, and so is a
    # set with the `walls` attribute of AMR-8; both are refused,
    # saying why. Its cell-like sets still load.
    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick", "outflow"])
    end
    @test_throws "was written with half-open ownership, before TreeAMR 0.3" load_checkpoint(
        unlisted)
    @test_throws "cannot be recovered from it without a ghost fill" load_checkpoint(unlisted)
    @test_throws "cell-centered and element sets can still be loaded" load_checkpoint(
        unlisted)
    @test bytes(load_checkpoint(unlisted; fieldsets=("c",)).fieldsets["c"].state) ==
          bytes(states[3])
    walled = edited_copy(path, "walled.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features",
                           ["brick", "outflow", "symmetric_walls"])
        write_attribute(file["TreeAMR.jl/fieldsets/v"], "walls", "symmetric")
    end
    @test_throws "(with symmetric walls)" load_checkpoint(walled)
end

# --- refusals ----------------------------------------------------------------

@testset "A file this version cannot interpret is refused, saying why" begin
    # The failure: a reader that goes ahead with a file it does not
    # understand — a newer format, a must-understand feature it lacks, a
    # type it cannot name or whose layout differs, a damaged leaf list —
    # and returns a run that is silently not the one that was saved; or a
    # refusal that does not say what to do about it.
    dir = mktempdir()
    forest = Forest((2, 2); N=4, periodic=(true, true))
    fs = FieldSet(forest, 1; G=1)
    fill_by_coordinates!((x, v) -> x[1] + 2x[2], fs)
    path = joinpath(dir, "good.h5")
    save_checkpoint(path, forest; fieldsets=("u" => fs,), application="Refusals" => 1)
    @test load_checkpoint(path).forest.leaves == forest.leaves

    newer = edited_copy(path, "newer.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "format_version", 3)
    end
    @test_throws "format version 3" load_checkpoint(newer)
    @test_throws "reads format versions 1 and 2" load_checkpoint(newer)
    @test_throws "written by a newer TreeAMR" load_checkpoint(newer)
    @test_throws "The file was written by TreeAMR $(pkgversion(TreeAMR))" load_checkpoint(
        newer)
    @test_throws "checkpoint_environment(path, dir)" load_checkpoint(newer)

    feature = edited_copy(path, "feature.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", ["brick", "multiblock"])
    end
    @test_throws "the feature \"multiblock\"" load_checkpoint(feature)
    @test_throws "refused rather than misread" load_checkpoint(feature)

    # A limb type the reader cannot name, in the geometry and in a field
    # set narrower than it, and one whose layout is not the file's.
    wide = Forest{Float32x2}((2,); N=4, periodic=(true,))
    widepath = joinpath(dir, "wide.h5")
    save_checkpoint(widepath, wide; fieldsets=("u" => FieldSet(wide, 1; G=1),),
                    application="Refusals" => 1)
    @test_throws "the forest's geometry is stored in MultiFloats.MultiFloat{Float32, 2}" (
        load_checkpoint(widepath))
    @test_throws "pass the type in `types`" load_checkpoint(widepath)
    @test load_checkpoint(widepath; types=(Float32x2,)).forest.extents === wide.extents
    narrow = Forest((2,); N=4, periodic=(true,))
    narrowpath = joinpath(dir, "narrow.h5")
    save_checkpoint(narrowpath, narrow;
                    fieldsets=("u" => FieldSet{Float32x2}(narrow, 1; G=1),),
                    application="Refusals" => 1)
    @test_throws "field set \"u\" is stored in MultiFloats" load_checkpoint(narrowpath)
    @test_throws "types" load_checkpoint(narrowpath; types=(Float32,))
    relimbed = edited_copy(narrowpath, "relimbed.h5") do file
        replace_attribute!(file["TreeAMR.jl/fieldsets/u"], "nlimbs", 4)
    end
    @test_throws "does not match the file's" load_checkpoint(relimbed; types=(Float32x2,))
    @test_throws "collection of types" load_checkpoint(narrowpath; types=(1,))

    # A leaf list out of order is refused by the forest, as it would be
    # from any other caller: here with the checksum recomputed, which would
    # refuse it first.
    swapped = edited_copy(path, "swapped.h5") do file
        g = file["TreeAMR.jl/forest"]
        r = read(g["root"])
        g["root"][1:2] = r[[2, 1]]
        ext = CKPT
        replace_attribute!(g, "leaves_crc32c",
                           ext.leaves_checksum(read(g["root"]), read(g["level"]),
                                               read(g["coords"])))
    end
    @test_throws "out of curve order" load_checkpoint(swapped)

    # Damage that leaves a valid file: a leaf column's rows zeroed, as one
    # rank's were in the four-node run that showed the need (M7 step 6),
    # and one value of a field set changed, in the contiguous layout and
    # in the chunked one; and the value changed with its block's checksum
    # recomputed, which the index's checksum of the part's checksums
    # refuses. In format version 2 the checksums are required: a file
    # without them is damaged (a version-1 file without them loads
    # unchecked, below).
    big = Forest((4, 4); N=4, periodic=(true, true))
    refine!(big, big.leaves[[1, 6]])
    bigfs = FieldSet(big, 2; G=1)
    fill_by_coordinates!((x, v) -> x[1] + 2x[2] + v, bigfs)
    for filters in ((), (HDF5.Filters.Shuffle(), HDF5.Filters.Deflate(1)))
        intact = joinpath(dir, "intact.h5")
        save_checkpoint(intact, big; fieldsets=("u" => bigfs,), application="Refusals" => 1,
                        filters=filters)
        zeroed = edited_copy(intact, "zeroed.h5") do file
            coords = file["TreeAMR.jl/forest/coords"]
            c = read(coords)
            c[:, 9:14] .= 0
            coords[:, :] = c
        end
        @test_throws "the leaf list does not match the checksum" load_checkpoint(zeroed)
        @test_throws "refused rather than read into a wrong mesh" load_checkpoint(zeroed)
        @test_throws "checkpoint_environment(path, dir)" load_checkpoint(zeroed)
        changed = edited_copy(intact, "changed.h5") do file
            data = file["$PART/fieldsets/u/data"]
            d = read(data)
            d[3, 2, 1, 7] += 1
            data[:, :, :, :] = d
        end
        @test_throws("the data of field set \"u\" do not match the checksums stored " *
                     "with them in 1 of its $(nleaves(big)) blocks, the first being block 7",
                     load_checkpoint(changed))
        resummed = edited_copy(changed, "resummed.h5") do file
            ext = CKPT
            sums = file["$PART/fieldsets/u/data_crc32c"]
            d = read(file["$PART/fieldsets/u/data"])
            s = read(sums)
            s[7] = ext.crc_of(collect(vec(d[:, :, :, 7])))
            sums[:] = s
        end
        @test_throws("holds checksums of field set \"u\" that do not match the index's",
                     load_checkpoint(resummed))
        unsummed = edited_copy(intact, "unsummed.h5") do file
            delete_object(file["$PART/fieldsets/u"], "data_crc32c")
        end
        @test_throws "has no checksums of field set \"u\"" load_checkpoint(unsummed)
        unleaved = edited_copy(intact, "unleaved.h5") do file
            delete_attribute(file["TreeAMR.jl/forest"], "leaves_crc32c")
        end
        @test_throws "the leaf list has no checksum" load_checkpoint(unleaved)
    end

    @test_throws "no field set named \"nope\"; it holds \"u\"" load_checkpoint(
        path; fieldsets=("nope",))

    # Not a checkpoint at all: no file, not HDF5, HDF5 without our group.
    @test_throws "no such file" load_checkpoint(joinpath(dir, "missing.h5"))
    text = joinpath(dir, "text.h5")
    write(text, "not HDF5")
    @test_throws "not a TreeAMR checkpoint: it is not an HDF5 file" load_checkpoint(text)
    other = joinpath(dir, "other.h5")
    h5open(file -> write(file, "x", [1, 2, 3]), other, "w")
    @test_throws "not a TreeAMR checkpoint: it is an HDF5 file with no /TreeAMR.jl" (
        load_checkpoint(other))
end

@testset "A limb type has one name on every Julia, and its old spellings still load" begin
    # The failure: a name that follows how the running Julia prints the
    # type, which Julia 1.14 spells by an alias (`Float32x2`) where 1.13
    # does not, so that a file written under one cannot be loaded under
    # the other; or a reader that no longer accepts a spelling an earlier
    # version wrote: the 1.13 one, which the version-1 fixtures hold, and
    # the alias the type's own module binds, which an earlier version
    # wrote under 1.14. An alias of another type still matches nothing.
    @test CKPT.typename(Float32x2) == "MultiFloats.MultiFloat{Float32, 2}"
    @test CKPT.typename(Complex{Float32x2}) ==
          "Complex{MultiFloats.MultiFloat{Float32, 2}}"
    @test CKPT.typename(ComplexF32) == "ComplexF32"
    forest = Forest((2,); N=4, periodic=(true,))
    path = joinpath(mktempdir(), "limbs.h5")
    save_checkpoint(path, forest; fieldsets=("u" => FieldSet{Float32x2}(forest, 1; G=1),),
                    application="Names" => 1)
    @test h5open(file -> read_attribute(file["TreeAMR.jl/fieldsets/u"], "eltype"),
                 path) == "MultiFloats.MultiFloat{Float32, 2}"
    for (name, loads) in ("MultiFloats.Float32x2" => true,
                          "MultiFloats.Float64x2" => false,
                          "MultiFloat{Float32, 2}" => false)
        renamed = edited_copy(path, "renamed.h5") do file
            replace_attribute!(file["TreeAMR.jl/fieldsets/u"], "eltype", name)
        end
        if loads
            ck = load_checkpoint(renamed; types=(Float32x2,))
            @test eltype(ck.fieldsets["u"].state) === Float32x2
        else
            @test_throws "pass the type in `types`" load_checkpoint(renamed;
                                                                    types=(Float32x2,))
        end
    end
end

@testset "What cannot be saved is refused before anything is written" begin
    # The failure: a checkpoint that stores something it cannot restore —
    # a field set over another mesh, a state vector of the wrong length or
    # type, a struct whose type name would tie the file to its definition,
    # an application group that collides with TreeAMR's — or, having
    # started, leaves a partial file behind.
    dir = mktempdir()
    path = joinpath(dir, "run.h5")
    forest = Forest((2, 2); N=4, periodic=(true, true))
    fs = FieldSet(forest, 1; G=1)
    save(; kw...) = save_checkpoint(path, forest;
                                    (; fieldsets=("u" => fs,), application="Saves" => 1,
                                     kw...)...)
    twin = Forest((2, 2); N=4, periodic=(true, true))          # equal, not the same
    @test_throws "over another forest" save(fieldsets=("u" => FieldSet(twin, 1; G=1),))
    @test_throws "two field sets are named \"u\"" save(fieldsets=("u" => fs, "u" => fs))
    @test_throws "has 3 entries, but the field set needs 64" save(
        fieldsets=("u" => (fs, zeros(3)),))
    @test_throws "has element type Float32" save(
        fieldsets=("u" => (fs, zeros(Float32, statelength(fs))),))
    @test_throws "cannot name an HDF5 object" save(fieldsets=("a/b" => fs,))
    @test_throws "no default `fieldsets`" save_checkpoint(path, forest;
                                                         application="Saves" => 1)
    @test_throws "no default `application`" save_checkpoint(path, forest;
                                                           fieldsets=("u" => fs,))
    @test_throws "cannot be named \"TreeAMR.jl\"" save(application="TreeAMR.jl" => 1)
    @test_throws "cannot name an HDF5 object" save(application="My/App" => 1)
    @test_throws "`application` is `name => version`" save(application="MyApp")
    @test_throws "/Saves/data/params is a CheckpointParams, which is not plain data" save(
        data=(; t=0.0, params=CheckpointParams(0.25)))
    @test_throws "Convert anything else to a NamedTuple" save(
        data=(; params=CheckpointParams(0.25)))
    @test readdir(dir) == []                         # neither the file nor a partial one
end

@testset "A write that fails leaves the previous checkpoint intact" begin
    # The failure: a crash or an error in the middle of a write that
    # destroys the checkpoint a restart would need, or a `.partial` file
    # left for the next write to trip over; here an error of the do-block,
    # and the I/O process failing after its first write (a test hook).
    dir = mktempdir()
    path = joinpath(dir, "run.h5")
    forest = Forest((2,); N=4, periodic=(true,))
    fs = FieldSet(forest, 1; G=1)
    save(f, which) = save_checkpoint(f, path, forest; fieldsets=("u" => fs,),
                                     application="Atomic" => 1, data=(; which))
    save(_ -> nothing, 1)
    @test_throws "interrupted while writing" save(2) do app
        write_plain(app, "extra", [1, 2, 3])
        error("interrupted while writing")
    end
    @test load_checkpoint(path).data.which == 1
    @test readdir(dir) == ["run.h5"]
    ext = CKPT
    ext.FAIL_PART[] = 0
    try
        @test_throws "failed on purpose after its first write" save(_ -> nothing, 4)
    finally
        ext.FAIL_PART[] = -1
    end
    @test load_checkpoint(path).data.which == 1
    @test readdir(dir) == ["run.h5"]
    # And a write that succeeds replaces it, with what its do-block added.
    save(3) do app
        write_plain(app, "extra", [4, 5, 6])
    end
    ck = load_checkpoint(app -> read_plain(app, "extra"), path)
    @test ck.data.which == 3
    @test ck.result == [4, 5, 6]
    @test readdir(dir) == ["run.h5"]
end

@testset "A synced write and an unsynced one store the same checkpoint" begin
    # The failure: the flush to stable storage that `sync` adds changing
    # what is written, failing on an ordinary file or directory, or
    # passing over an error in silence. That the data then survive a
    # power loss is the operating system's promise, and not testable
    # here.
    dir = mktempdir()
    forest = Forest((2, 2); N=4, periodic=(true, false))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    fs = FieldSet(forest, 2; G=1)
    fill_by_coordinates!((x, v) -> v * x[1] - x[2], fs)
    paths = map((true, false)) do sync
        path = joinpath(dir, "sync-$sync.h5")
        @test save_checkpoint(path, forest; fieldsets=("u" => fs,),
                              application="Sync" => 1, data=(; sync), sync) == path
        return path
    end
    synced, unsynced = load_checkpoint.(paths)
    @test synced.forest.leaves == unsynced.forest.leaves == forest.leaves
    @test bytes(synced.fieldsets["u"].state) == bytes(unsynced.fieldsets["u"].state)
    @test (synced.data.sync, unsynced.data.sync) == (true, false)
    @test sort(readdir(dir)) == ["sync-false.h5", "sync-true.h5"]
    # One file, of format version 2, its one part inside it, and a save id.
    h5open(paths[1]) do file
        root = file["TreeAMR.jl"]
        @test read_attribute(root, "format_version") == 2
        @test occursin(r"^[0-9a-f]{32}$", read_attribute(root, "save_id"))
        @test read(root["parttable/file"]) == [""]
        @test (read(root["parttable/first_block"]), read(root["parttable/last_block"])) ==
              ([1], [nleaves(forest)])
        @test read_attribute(file[PART], "save_id") == read_attribute(root, "save_id")
        @test haskey(file, "$PART/fieldsets/u/data")
        @test !haskey(root, "fieldsets/u/data")
    end
    # The flush itself, on a file, on a directory, and refusing a path
    # that is not there rather than skipping it.
    ext = CKPT
    @test ext.flush_to_storage(paths[1]) === nothing
    @test ext.flush_to_storage(dir; directory=true) === nothing
    Sys.iswindows() ||
        @test_throws SystemError ext.flush_to_storage(joinpath(dir, "missing.h5"))
end

# --- plain data ----------------------------------------------------------------

@testset "Plain data round-trip exactly" begin
    # The failure: application state that comes back as something else —
    # a Rational through Float64, a Symbol as a String, a Bool as a
    # bitfield another reader cannot read, a NamedTuple's fields
    # reordered, a Dict's keys changing type, an integer narrowed or
    # widened, a Float16 or a subnormal rounded.
    values = (; r8=Int8(-3) // Int8(7), r32=Int32(1) // Int32(3),
              r64=typemax(Int64) // 2, ru16=UInt16(5) // UInt16(9), rinf=1 // 0,
              sym=:alpha, spaced=Symbol("with space"), empty="", text="ünïcödé",
              version=v"0.1.3-rc1+build.5", nothing_=nothing, yes=true, no=false,
              i8=Int8(-128), u64=typemax(UInt64), i64=typemin(Int64),
              f16=Float16(0.1), f32=1.0f0 / 3, negzero=-0.0, sub=floatmin(Float64) / 3,
              inf=-Inf, nan=NaN, c64=1.0 + 2.0im, c32i=Complex{Int32}(1, -2), cbool=im,
              c16=ComplexF16(0.5, -1),
              ints=[1, 2, 3], matrix=[1.0 2.0; 3.0 4.0], noints=Int[],
              f32s=Float32[1, 2, 3], bools=Bool[true, false, true],
              complexes=[1.0im, 2.0 + 0im], strings=["a" "b"; "c" "d"], nostrings=String[],
              tuple=(1, "two", 3.0, :four, nothing, 5 // 6), same=(1.5, 2.5, 3.5),
              sameints=(1, 2, 3), notuple=(), one=(7,),
              nested=(; z=1, a=(; c=2.5, b=(; deep=:yes)), m=[1 2]),
              strdict=Dict("x" => 1, "y" => [1.0, 2.0]),
              symdict=Dict(:p => (; q=1), :r => "s"), emptydict=Dict{String,Int}())
    path = joinpath(mktempdir(), "plain.h5")
    forest = Forest((2,); N=4, periodic=(true,))
    save_checkpoint(path, forest; fieldsets=(), application="Plain" => 7, data=values)
    ck = load_checkpoint(path)
    @test ck.application == ("Plain" => 7)
    @test isempty(ck.fieldsets)
    @test keys(ck.data) == keys(values)                        # field order kept
    @test keys(ck.data.nested) == (:z, :a, :m)
    for k in keys(values)
        want, got = values[k], ck.data[k]
        if want isa AbstractDict
            @test got isa Dict{keytype(want),Any}
            @test isequal(got, want)
        else
            @test typeof(got) === typeof(want)
            @test isequal(got, want)
            isbits(want) && @test got === want
        end
    end

    # The same through `write_plain` and `read_plain` on a bare file, and
    # the values that are refused, with the item's path in the message.
    bare = joinpath(mktempdir(), "bare.h5")
    h5open(bare, "w") do file
        write_plain(file, "recipe", (; cfl=2 // 5, name="sod"))
        g = create_group(file, "nested")
        write_plain(g, "x", 1.5)
        @test_throws "/char is a Char, which is not plain data" write_plain(file, "char", 'c')
        @test_throws "BigFloat" write_plain(file, "big", big(1.0))
        # A type in a message is printed as Julia prints it, which for
        # Float32x2 differs between Julia 1.13 and 1.14.
        limbs = r"/limbs is a .*(MultiFloat|Float32x2).*, which is not plain data"
        @test_throws limbs write_plain(file, "limbs", Float32x2(1))
        @test_throws "a Dict with keys of type Int64" write_plain(file, "d", Dict(1 => 2))
        @test_throws "an array of Any" write_plain(file, "a", Any[1, 2])
        @test_throws "/nested/f/f is a" write_plain(g, "f", (; f=sin))
        @test_throws "cannot name an HDF5 object" write_plain(file, "a/b", 1)
        @test_throws "cannot name an HDF5 object" write_plain(
            file, "t", NamedTuple{(Symbol("a/b"),)}((1,)))
        @test_throws "already holds an item named \"recipe\"" write_plain(file, "recipe", 1)
        # A NUL, which an HDF5 string cannot hold, refused before anything
        # is written.
        @test_throws "/nul holds a string with a NUL character" write_plain(file, "nul",
                                                                         "a\0b")
        @test_throws "/nuls/n holds a string with a NUL" write_plain(file, "nuls",
                                                                  (; ok="x", n=["\0"]))
        @test !haskey(file, "nul") && !haskey(file, "nuls")
        write(file, "foreign", [1, 2])
    end
    h5open(bare, "r") do file
        @test read_plain(file, "recipe") === (; cfl=2 // 5, name="sod")
        @test read_plain(file["nested"], "x") === 1.5
        @test_throws "no `type` attribute" read_plain(file, "foreign")
        @test_throws "holds no item named \"missing\"" read_plain(file, "missing")
    end
end

# --- environment, provenance and subsets -----------------------------------------

@testset "checkpoint_environment writes the stored environment, even for a refused file" begin
    # The failure: a refusal whose remedy does not work — the texts
    # written out differ from the writer's, or the function itself refuses
    # the file whose format it exists to get around — and provenance that
    # does not say who wrote the file.
    dir = mktempdir()
    path = joinpath(dir, "run.h5")
    forest = Forest((2,); N=4, periodic=(true,))
    save_checkpoint(path, forest; fieldsets=(), application="Environment" => 1)
    p = load_checkpoint(path).provenance
    @test p.project == read(Base.active_project(), String)
    @test !isempty(p.manifest)
    @test p.treeamr_version == pkgversion(TreeAMR)
    # TreeIOHDF5's version, which the files it wrote record (an additive
    # field; the fixture TreeIOHDF5 0.2.14 wrote, below): TreeAMR records
    # none, and a file without it reads as `nothing`.
    @test p.treeiohdf5_version === nothing
    @test h5open(file -> !haskey(file["TreeAMR.jl/provenance"], "treeiohdf5_version"),
                 path)
    @test p.julia_version == VERSION
    @test p.nthreads == Threads.nthreads()
    # The rank count, added by M7 (an additive field): a serial file says
    # 1, and a file written before there was one reads as 1 too.
    @test p.nranks == 1
    @test p.nparts == 1
    older = edited_copy(path, "older.h5") do file
        delete_object(file, "TreeAMR.jl/provenance/nranks")
        delete_object(file, "TreeAMR.jl/provenance/nparts")
    end
    @test load_checkpoint(older).provenance.nranks == 1
    @test load_checkpoint(older).provenance.nparts == 1
    @test p.hostname == gethostname()
    @test occursin(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", p.created)

    env = joinpath(dir, "env")
    @test checkpoint_environment(path, env) == env
    @test read(joinpath(env, "Project.toml"), String) == p.project
    @test read(joinpath(env, "Manifest.toml"), String) == p.manifest
    @test_throws "pass `force = true`" checkpoint_environment(path, env)
    @test checkpoint_environment(path, env; force=true) == env

    refused = edited_copy(path, "refused.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "format_version", 99)
    end
    @test_throws "format version 99" load_checkpoint(refused)
    env2 = checkpoint_environment(refused, joinpath(dir, "env2"))
    @test read(joinpath(env2, "Project.toml"), String) == p.project
    @test read(joinpath(env2, "Manifest.toml"), String) == p.manifest

    # A writer without a manifest stored an empty text: only the project
    # is written, and a warning says so.
    bare = edited_copy(path, "bare.h5") do file
        delete_object(file, "TreeAMR.jl/provenance/manifest")
        write(file["TreeAMR.jl/provenance"], "manifest", "")
    end
    env3 = joinpath(dir, "env3")
    @test_logs (:warn, r"stores no Manifest.toml") checkpoint_environment(bare, env3)
    @test isfile(joinpath(env3, "Project.toml"))
    @test !ispath(joinpath(env3, "Manifest.toml"))
    @test_throws "not a TreeAMR checkpoint" checkpoint_environment(
        joinpath(dir, "env", "Project.toml"), joinpath(dir, "env4"))
end

# --- version 1 ------------------------------------------------------------------

# The two version-1 files in `test/fixtures/`, written by the M7 step-6
# writer (HEAD 67c9153) before the part files replaced it, unfiltered and
# with Shuffle + Deflate(1), from an environment without a project file
# so that they stay small:
#
#     save_checkpoint(path, fixture_forest(); fieldsets=("u" => u, "w" => w),
#                     application="Fixture" => 1, filters, sync=false,
#                     data=(; t=1//3, chunk=7, tags=["a", "", "c"], name="fixture")) do app
#         write_plain(app, "extra", [1, 2, 3])
#     end
#
# with `u, w = fixture_sets(forest)`. The data are exact in binary, so
# rebuilding them gives the saved bits on any Julia version.
function fixture_forest(; comm=nothing)
    forest = Forest((2, 2); N=4, periodic=(true, false),
                    reflecting=((false, false), (false, true)), comm=comm)
    refine!(forest, forest.leaves[1])
    balance!(forest)
    return forest
end

function fixture_sets(forest)
    u = FieldSet(forest, 2; G=1, parity=[(EvenParity, EvenParity), (OddParity, OddParity)])
    w = FieldSet{Float32x2}(forest, 1; G=1, centering=vertexcentered(2),
                            parity=[(EvenParity, OddParity)])
    fill_by_coordinates!((x, v) -> x[1] + 2x[2] + 3v, u)
    fill_by_coordinates!((x, v) -> Float32x2(x[1] - x[2] / 4), w)
    return u, w
end

const FIXTURES = joinpath(@__DIR__, "fixtures")

@testset "A version-1 file, written before the part files, still loads its cell sets" begin
    # The failure: a reader of format version 2 that no longer reads the
    # single files every earlier version wrote — those of M9a, and the
    # shared files of M7 step 6 — or reads them differently; and one that
    # refuses a version-1 file without checksums, which are optional there.
    # Their vertex set `w` is of the half-open layout, before TreeAMR 0.3's
    # closed blocks, and is refused, saying so; the cell set `u` loads.
    forest = fixture_forest()
    u, _ = fixture_sets(forest)
    want(fs) = (v = statevector(fs); gather!(v, fs); bytes(v))
    for name in ("plain", "filtered")
        path = joinpath(FIXTURES, "checkpoint-v1-$name.h5")
        @test_throws "was written with half-open ownership" load_checkpoint(
            path; types=(Float32x2,))
        ck = load_checkpoint(app -> read_plain(app, "extra"), path; types=(Float32x2,),
                             fieldsets=("u",))
        @test ck.forest.leaves == forest.leaves
        @test ck.forest.faces == forest.faces
        @test bytes(ck.fieldsets["u"].state) == want(u)
        @test ck.data == (; t=1 // 3, chunk=7, tags=["a", "", "c"], name="fixture")
        @test ck.result == [1, 2, 3]
        @test (ck.provenance.nranks, ck.provenance.nparts) == (1, 1)
        @test ck.provenance.treeiohdf5_version === nothing
        @test h5open(file -> read_attribute(file["TreeAMR.jl"], "format_version"),
                     path) == 1
    end
    # Edited in a copy outside the fixtures' directory.
    original = joinpath(mktempdir(), "v1.h5")
    cp(joinpath(FIXTURES, "checkpoint-v1-filtered.h5"), original)
    unsummed = edited_copy(original, "unsummed.h5") do file
        delete_attribute(file["TreeAMR.jl/forest"], "leaves_crc32c")
        delete_object(file["TreeAMR.jl/fieldsets/u"], "data_crc32c")
    end
    ck = load_checkpoint(unsummed; fieldsets=("u",))
    @test ck.forest.leaves == forest.leaves
    @test bytes(ck.fieldsets["u"].state) == want(u)
end

# --- a file TreeIOHDF5 wrote ---------------------------------------------------

# `test/fixtures/checkpoint-treeiohdf5-0.2.14.h5`, written by TreeIOHDF5
# 0.2.14 with TreeAMR 0.4.1, both from General, the last companion
# release before the checkpoints came back (M26), from an environment
# whose project file did not exist, so that it stays small:
#
#     save_checkpoint(path, forest; fieldsets=Tuple(treeiohdf5_fixture_states(forest)),
#                     application="Fixture" => 2, sync=false,
#                     data=(; t=1 // 3, step=7, name="treeiohdf5-0.2.14"))
#
# with `forest = treeiohdf5_fixture_forest()`. It holds what the features
# of TreeIOHDF5's releases record — a forest of patches, an element set,
# a vertex set in closed blocks and a group of sets declared by chart
# components — so that every later TreeAMR shows it reads the files the
# companion package wrote, beside the version-1 files above.
function treeiohdf5_fixture_forest()
    glue = []
    for p in 1:4
        q = mod1(p + 1, 4)
        push!(glue, (from=(p, 1, 2), to=(q, 1, 1), map=(1, 2)))
        push!(glue, (from=(q, 1, 1), to=(p, 1, 2), map=(1, 2)))
    end
    forest = Forest([(roots=(2, 1), extents=((0, 2), (1, 2))) for _ in 1:4]; N=4,
                    glue=glue)
    refine!(forest, [forest.leaves[1]])
    balance!(forest)
    return forest
end

# The sets, each `name => (fs, u)`: a cell set filled with values exact
# in binary, so that rebuilding it gives the saved bits on any Julia
# version, and a vertex set, an element set and a chart group, each
# unified as saved.
function treeiohdf5_fixture_states(forest)
    f = WithPatch((x, p, v) -> v + p / 4 + x[1] / 8 - x[2] / 2)
    c = FieldSet(forest, 2; G=1)
    v = FieldSet(forest, 1; G=1, centering=vertexcentered(2))
    e = FieldSet{Float32}(forest, 1; G=1, centering=elementcentered(2), P=1)
    A = TensorField(:A, 1; basis=:chart)
    a = Tuple(FieldSet(forest, 1; G=0, centering=edgecentered(2, k), components=[A[k]])
              for k in 1:2)
    ops = Operators(prolongation=2, restriction=2)
    eops = Operators(family=ElementLocal)
    states = Pair{String,Any}[]
    for (name, fs, o) in (("c", c, ops), ("v", v, ops), ("e", e, eops))
        fill_by_coordinates!(f, fs)
        u = statevector(fs)
        gather!(u, fs)
        name == "c" || unify!(u, fs, GhostSchedule(fs, o))
        push!(states, name => (fs, u))
    end
    for (k, fs) in enumerate(a)
        u = statevector(fs)
        u .= (1:length(u)) ./ 8 .+ k
        scatter!(fs, u)
    end
    group = SetGroup(a...)
    unify!(group, UnifySchedule(group))
    for (k, fs) in enumerate(a)
        u = statevector(fs)
        gather!(u, fs)
        push!(states, "A$k" => (fs, u))
    end
    return states
end

# Every difference between the HDF5 objects `a` and `b`, recursively: a
# name in one and not the other, an attribute or a dataset's value that
# differs, the paths in `skip` and the attributes named in `skipattrs`
# left out.
function h5_differences(a, b, path=""; skip=(), skipattrs=())
    out = String[]
    na = setdiff(keys(attributes(a)), skipattrs)
    nb = setdiff(keys(attributes(b)), skipattrs)
    sort(na) == sort(nb) || push!(out, "$path: attributes $(sort(na)) vs $(sort(nb))")
    for n in intersect(na, nb)
        read_attribute(a, n) == read_attribute(b, n) || push!(out, "$path@$n")
    end
    if a isa HDF5.Dataset
        read(a) == read(b) || push!(out, path)
        return out
    end
    ka = filter(k -> "$path/$k" ∉ skip, keys(a))
    kb = filter(k -> "$path/$k" ∉ skip, keys(b))
    sort(ka) == sort(kb) || push!(out, "$path: $(sort(ka)) vs $(sort(kb))")
    for k in intersect(ka, kb)
        append!(out, h5_differences(a[k], b[k], "$path/$k"; skip, skipattrs))
    end
    return out
end

# The gate's: it compiles the paths of patches, elements and chart
# groups, which no other quick testset here needs (TESTING.md).
@tier :gate @testset "A file TreeIOHDF5 wrote loads, and saves again as TreeIOHDF5 saved it" begin
    # The failure: a reader that stopped reading what the companion
    # package wrote between TreeAMR 0.2.0 and 0.4.1 — files that
    # applications hold — or a writer that drifted from its format when
    # the checkpoints came back. So the file loads, its forest and the
    # set whose data are exact are compared with a rebuild, and what it
    # loads, saved again by TreeAMR, is the same file, object for object,
    # but for who wrote it and the save's id.
    path = joinpath(FIXTURES, "checkpoint-treeiohdf5-0.2.14.h5")
    forest = treeiohdf5_fixture_forest()
    states = treeiohdf5_fixture_states(forest)
    names = first.(states)
    ck = load_checkpoint(path)
    @test ck.provenance.treeiohdf5_version == v"0.2.14"
    @test ck.provenance.treeamr_version == v"0.4.1"
    @test ck.application == ("Fixture" => 2)
    @test ck.data == (; t=1 // 3, step=7, name="treeiohdf5-0.2.14")
    @test TreeAMR.patch_keywords(ck.forest) == TreeAMR.patch_keywords(forest)
    @test ck.forest.leaves == forest.leaves
    @test sort(collect(keys(ck.fieldsets))) == sort(names)
    c, u = last(states[1])
    @test bytes(ck.fieldsets["c"].state) == bytes(u)
    for (name, (fs, _)) in states
        back = ck.fieldsets[name].fieldset
        @test (back.centering, back.G, back.P, eltype(back.work)) ==
              (fs.centering, fs.G, fs.P, eltype(fs.work))
        @test back.components == fs.components
    end
    @test "chart_basis" in file_features(path)
    again = joinpath(mktempdir(), "again.h5")
    save_checkpoint(again, ck.forest;
                    fieldsets=Tuple(n => (ck.fieldsets[n].fieldset, ck.fieldsets[n].state)
                                    for n in names),
                    application=ck.application, data=ck.data, sync=false)
    bad = h5open(path) do fa
        h5open(again) do fb
            h5_differences(fa, fb; skip=("/TreeAMR.jl/provenance",),
                           skipattrs=("save_id",))
        end
    end
    isempty(bad) || foreach(d -> println("differs: ", d), bad)
    @test isempty(bad)
end

@testset "A subset of the field sets loads on its own" begin
    # The failure: a subset that loads other sets too, or cannot be
    # loaded without them; and two sets of different layouts and types
    # over one forest that do not both come back.
    dir = mktempdir()
    path = joinpath(dir, "sets.h5")
    forest = Forest((2, 2); N=4, periodic=(true, false))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    a = FieldSet(forest, 2; G=1)
    b = FieldSet{Float32}(forest, 1; G=0, centering=facecentered(2, 2))
    fill_by_coordinates!((x, v) -> x[1] - v * x[2], a)
    fill_by_coordinates!((x, v) -> x[1] * x[2], b)
    ua, ub = statevector(a), statevector(b)
    gather!(ua, a)
    gather!(ub, b)
    save_checkpoint(path, forest; fieldsets=["a" => (a, ua), "b" => b],
                    application="Sets" => 1)
    only_b = load_checkpoint(path; fieldsets=("b",))
    @test collect(keys(only_b.fieldsets)) == ["b"]
    @test only_b.fieldsets["b"].fieldset.centering == facecentered(2, 2)
    @test bytes(only_b.fieldsets["b"].state) == bytes(ub)
    @test collect(keys(load_checkpoint(path; fieldsets="a").fieldsets)) == ["a"]
    both = load_checkpoint(path)
    @test sort(collect(keys(both.fieldsets))) == ["a", "b"]
    @test bytes(both.fieldsets["a"].state) == bytes(ua)
    @test both.fieldsets["a"].fieldset.forest === both.fieldsets["b"].fieldset.forest
    @test_throws "it holds \"a\", \"b\"" load_checkpoint(path; fieldsets=("a", "c"))
end
