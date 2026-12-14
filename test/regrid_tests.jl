# M4: regridding -- flag, complete, rebuild, transfer.

const OPS2 = Operators(prolongation=2, restriction=2)

"""A forest with random interior data, for transfer tests."""
function noisy_forest(rng, ::Val{D}; roots=3, N=4, G=1, periodic=true, nvars=1) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=N,
                    periodic=ntuple(_ -> periodic, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    fs = FieldSet(forest, nvars; G=G)
    for b in 1:nblocks(fs), v in 1:nvars
        interiorview(fs, b, v) .= rand(rng, size(interiorview(fs, b, v))...)
    end
    return forest, fs
end

@testset "complete_marks: D=$D" for D in (1, 2, 3)
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> true, D))
    before = copy(forest.leaves)

    # Keep everywhere is a no-op.
    keep = fill(Keep, nleaves(forest))
    @test complete_marks(forest, keep) == before
    @test forest.leaves == before                      # never modifies the forest

    # Refining one block adds its 2^D children, and keeps the array sorted.
    flags = copy(keep)
    flags[1] = Refine
    planned = complete_marks(forest, flags)
    @test length(planned) == length(before) - 1 + 2^D
    @test issorted(planned)
    @test allunique(planned)
    @test all(c -> c in planned, childkeys(before[1]))

    @test_throws DimensionMismatch complete_marks(forest, fill(Keep, nleaves(forest) + 1))
end

@testset "Coarsening needs a complete unanimous sibling group: D=$D" for D in (1, 2, 3)
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> true, D))
    parent = forest.leaves[1]
    refine!(forest, parent)
    balance!(forest)
    children = [k for k in forest.leaves if isancestor(parent, k)]
    @test length(children) == 2^D

    # One sibling short of unanimous: nothing coarsens.
    flags = [(k in children[1:(end - 1)]) ? Coarsen : Keep for k in forest.leaves]
    @test complete_marks(forest, flags) == forest.leaves

    # All siblings agree: the group collapses back to the parent.
    flags = [(k in children) ? Coarsen : Keep for k in forest.leaves]
    planned = complete_marks(forest, flags)
    @test parent in planned
    @test !any(c -> c in planned, children)
    @test issorted(planned)

    # A root-level block cannot coarsen; asking is simply ignored.
    flat = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> true, D))
    @test complete_marks(flat, fill(Coarsen, nleaves(flat))) == flat.leaves
end

@testset "Marks are completed for 2:1 balance: D=$D" for D in (1, 2)
    # Refining one corner of a brick twice would leave a 2-level jump
    # against its neighbors, so completion must refine them too.
    forest = Forest(ntuple(_ -> 4, D); N=4)
    refine!(forest, last(filter(k -> k.root == 0, forest.leaves)))
    balance!(forest)
    @test isbalanced(forest)

    deep = last(filter(k -> level(k) == 1, forest.leaves))
    flags = [k == deep ? Refine : Keep for k in forest.leaves]
    planned = complete_marks(forest, flags)

    scratch = Forest(ntuple(_ -> 4, D); N=4)
    empty!(scratch.leaves)
    append!(scratch.leaves, planned)
    @test isbalanced(scratch)
    # More blocks than the bare refinement asks for: the ripple is real.
    @test length(planned) > length(forest.leaves) - 1 + 2^D
end

# --- Buffering (CODE.md regridding step 2) ----------------------------

"""A uniform periodic brick and its centre block, for buffer tests."""
function buffer_forest(::Val{D}; roots=3, N=8) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    mid = only(filter(k -> root_position(forest, k.root) == ntuple(_ -> roots ÷ 2, D),
                      forest.leaves))
    return forest, mid
end

"""The leaves `neighbor_keys` reaches from `k` over the directions `δs`."""
neighbors_over(forest, k, δs) =
    unique(reduce(vcat, [neighbor_keys(forest, k, δ) for δ in δs]))

"""Which leaves of `forest` the buffer moved, and to what."""
function buffer_recruits(forest, flags, buffer)
    plain = RegridFlag[TreeAMR.markflag(m) for m in flags]
    marks = buffered_flags(forest, flags, buffer)
    return Dict(forest.leaves[b] => marks[b]
                for b in eachindex(marks) if marks[b] !== plain[b])
end

"""Fill every interior cell from a fresh seeded RNG, in block order."""
function fill_noise!(fs, seed)
    rng = MersenneTwister(seed)
    for b in 1:nblocks(fs), v in 1:fs.nvars
        interiorview(fs, b, v) .= rand(rng, size(interiorview(fs, b, v))...)
    end
    return fs
end

@testset "buffer=0 changes nothing: D=$D" for D in (1, 2)
    # The default must reproduce the unbuffered behaviour exactly -- both
    # the completed marks and the transferred data, bit for bit.
    build() = begin
        f = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D),
                   extents=ntuple(_ -> (0.0, 1.0), D))
        refine!(f, f.leaves[1])
        balance!(f)
        f
    end
    forest = build()
    fs = fill_noise!(FieldSet(forest, 1; G=1), 1300 + D)

    rng = MersenneTwister(1400 + D)
    flags = flag_blocks(forest) do b, k
        r = rand(rng)
        r < 0.3 ? Refine : r < 0.6 ? Coarsen : Keep
    end
    # Whether a random draw alone moves the mesh depends on the RNG stream,
    # which differs between Julia versions; one forced refinement makes the
    # regrids below a change on every version, and refinement is the one mark
    # that completion can never undo.
    flags[findlast(k -> level(k) == 0, forest.leaves)] = Refine
    @test complete_marks(forest, flags; buffer=0) == complete_marks(forest, flags)
    # A box spanning the whole interior is what an omitted box means.
    boxed = [(f, ntuple(_ -> 1:(forest.N), D)) for f in flags]
    @test complete_marks(forest, boxed; buffer=0) == complete_marks(forest, flags)

    # And the same through regrid!, data included.
    twin = build()
    tfs = fill_noise!(FieldSet(twin, 1; G=1), 1300 + D)
    @test twin.leaves == forest.leaves && tfs.work == fs.work
    @test regrid!(forest, fs => GhostSchedule(fs, OPS2); flags=flags)
    @test regrid!(twin, tfs => GhostSchedule(tfs, OPS2); flags=flags, buffer=0)
    @test twin.leaves == forest.leaves
    @test tfs.work == fs.work                          # exactly
end

@testset "A box well inside a block recruits nobody: D=$D" for D in (1, 2, 3)
    forest, mid = buffer_forest(Val(D))
    flags = flag_blocks((b, k) -> k == mid ? (Refine, ntuple(_ -> 4:5, D)) : Keep, forest)
    @test isempty(buffer_recruits(forest, flags, 2))   # margin 3 > buffer 2
    @test !isempty(buffer_recruits(forest, flags, 4))  # a wider one does reach out
end

@testset "A box near one face recruits only that face: D=$D" for D in (1, 2, 3)
    forest, mid = buffer_forest(Val(D))
    # Near the low-x face, mid-range in every other dimension.
    box = ntuple(d -> d == 1 ? (1:2) : (4:5), D)
    flags = flag_blocks((b, k) -> k == mid ? (Refine, box) : Keep, forest)
    recruits = buffer_recruits(forest, flags, 2)

    lox = ntuple(d -> d == 1 ? -1 : 0, D)
    @test sort(collect(keys(recruits))) == sort(neighbors_over(forest, mid, (lox,)))
    @test all(==(Refine), values(recruits))            # equal level: promoted
    if D >= 2
        # In particular no corner: the box never leaves the block in y.
        corner = only(neighbor_keys(forest, mid, ntuple(d -> d <= 2 ? -1 : 0, D)))
        @test !(corner in keys(recruits))
    end
end

@testset "A box near a corner recruits that corner's side: D=$D" for D in (2, 3)
    forest, mid = buffer_forest(Val(D))
    flags = flag_blocks((b, k) -> k == mid ? (Refine, ntuple(_ -> 1:2, D)) : Keep, forest)
    recruits = buffer_recruits(forest, flags, 2)

    # Every direction with only nonpositive components -- faces, edges,
    # and the corner on the low side -- and nothing on the high side.
    δs = filter(δ -> all(<=(0), δ), alldirections(Val(D)))
    @test length(δs) == 2^D - 1
    @test sort(collect(keys(recruits))) == sort(neighbors_over(forest, mid, δs))
    @test all(==(Refine), values(recruits))

    # The conjunction is the point: near low-x but mid-y, the (-1,-1,...)
    # corner is *not* reached, even though the same buffer reaches -x.
    corner = only(neighbor_keys(forest, mid, ntuple(_ -> -1, D)))
    @test corner in keys(recruits)
    edgebox = ntuple(d -> d == 1 ? (1:2) : (4:5), D)
    edgeflags = flag_blocks((b, k) -> k == mid ? (Refine, edgebox) : Keep, forest)
    @test !(corner in keys(buffer_recruits(forest, edgeflags, 2)))
end

@testset "An enum-only Refine buffers isotropically: D=$D" for D in (1, 2, 3)
    forest, mid = buffer_forest(Val(D))
    plain = flag_blocks((b, k) -> k == mid ? Refine : Keep, forest)
    whole = flag_blocks((b, k) -> k == mid ? (Refine, ntuple(_ -> 1:(forest.N), D)) : Keep,
                        forest)
    @test buffered_flags(forest, plain, 2) == buffered_flags(forest, whole, 2)

    # Every one of the 3^D - 1 surrounding directions joins the buffer.
    recruits = buffer_recruits(forest, plain, 2)
    @test sort(collect(keys(recruits))) ==
          sort(neighbors_over(forest, mid, alldirections(Val(D))))
end

@testset "Coarsen inside the buffer is demoted, finer neighbours only so" begin
    # The centre block is refined; the level-0 block across its low-x face
    # flags Refine with a box against that face. The level-1 leaves it
    # reaches are already finer, so they are demoted to Keep and not
    # promoted -- which breaks the unanimity their group needed to coarsen.
    forest, mid = buffer_forest(Val(2))
    refine!(forest, mid)
    balance!(forest)
    children = filter(k -> isancestor(mid, k), forest.leaves)
    @test length(children) == 4

    source = only(filter(k -> level(k) == 0 && root_position(forest, k.root) == (0, 1),
                         forest.leaves))
    flags = [k == source ? (Refine, (7:8, 4:5)) : (k in children ? Coarsen : Keep)
             for k in forest.leaves]

    touching = neighbor_keys(forest, source, (1, 0))
    @test length(touching) == 2                        # two children share the face
    marks = buffered_flags(forest, flags, 2)
    for (b, k) in enumerate(forest.leaves)
        if k in touching
            @test marks[b] === Keep                    # demoted, not promoted
        elseif k in children
            @test marks[b] === Coarsen                 # untouched by the buffer
        end
    end

    # Without the buffer the group is unanimous and collapses; with it the
    # children survive. That is the flicker suppression, operationally.
    @test !any(k -> isancestor(mid, k), complete_marks(forest, flags))
    @test count(k -> isancestor(mid, k), complete_marks(forest, flags; buffer=2)) == 4
end

@testset "A coarser neighbour in the buffer is promoted, and regrid! copes" begin
    forest, mid = buffer_forest(Val(2); N=8)
    refine!(forest, mid)
    balance!(forest)
    fs = FieldSet(forest, 1; G=2)
    fill_by_coordinates!((x, v) -> 3.0, fs)

    # A level-1 child with a box against the low-x face of its root: the
    # leaf across that face is a level-0 block, coarser than the source.
    source = MortonKey{2}(mid.root, 1, (0, 0))
    @test source in forest.leaves
    coarse = only(neighbor_keys(forest, source, (-1, 0)))
    @test level(coarse) == 0

    flags = [k == source ? (Refine, (1:2, 4:5)) : Keep for k in forest.leaves]
    @test buffer_recruits(forest, flags, 2) == Dict(coarse => Refine)

    @test regrid!(forest, fs => GhostSchedule(fs, OPS2); flags=flags, buffer=2)
    @test isbalanced(forest)
    @test issorted(forest.leaves)
    @test maxlevel(forest) == 2
    @test !(coarse in forest.leaves)                   # it really did refine
    @test all(c -> c in forest.leaves, childkeys(coarse))
    # A constant survives the transfer, so the promotion moved real data.
    for b in 1:nblocks(fs)
        @test all(≈(3.0), interiorview(fs, b, 1))
    end
end

@testset "A (Keep, box) source holds an equal-level margin" begin
    # Box-as-source: a block already at its target level reports
    # (Keep, box) and asks for its own level around it, pulling coarser
    # neighbours up without touching those already there.
    forest, mid = buffer_forest(Val(2); N=8)
    refine!(forest, mid)
    balance!(forest)

    source = MortonKey{2}(mid.root, 1, (0, 0))
    @test source in forest.leaves
    flags = [k == source ? (Keep, (1:8, 1:8)) : Keep for k in forest.leaves]
    recruits = buffer_recruits(forest, flags, 2)

    reached = neighbors_over(forest, source, alldirections(Val(2)))
    coarser = filter(k -> level(k) == 0, reached)        # across the root faces
    same = filter(k -> level(k) == 1, reached)           # siblings inside the root
    @test !isempty(coarser) && !isempty(same)

    # Only the coarser leaves move, and they move all the way to level 1.
    @test sort(collect(keys(recruits))) == sort(coarser)
    @test all(==(Refine), values(recruits))
    @test !any(k -> k in keys(recruits), same)
end

@testset "A bare Keep is not a source: D=$D" for D in (1, 2, 3)
    # Without a box a Keep must recruit nothing, whatever the buffer:
    # otherwise every quiescent block would hold its neighbours and
    # coarsening would die globally.
    forest, mid = buffer_forest(Val(D))
    keep = fill(Keep, nleaves(forest))
    @test buffered_flags(forest, keep, forest.N) == keep

    quiet = RegridFlag[k == mid ? Keep : Coarsen for k in forest.leaves]
    @test buffered_flags(forest, quiet, forest.N) == quiet
end

@testset "A (Coarsen, box) block is not a source: D=$D" for D in (1, 2, 3)
    # A box says where the criterion fired, not that anything must be
    # held: a block asking to coarsen never recruits.
    forest, mid = buffer_forest(Val(D))
    whole = ntuple(_ -> 1:(forest.N), D)
    flags = flag_blocks((b, k) -> k == mid ? (Coarsen, whole) : Keep, forest)
    @test isempty(buffer_recruits(forest, flags, forest.N))
end

@testset "A Keep source demotes at its level but not above it" begin
    # The demotion is scoped to the requested level. A level-0 Keep source
    # asks for level 0: its level-0 neighbours stop coarsening, but the
    # level-1 leaves across its refined neighbour are above what it asked
    # for and may still coarsen toward it.
    forest, mid = buffer_forest(Val(2))
    refine!(forest, mid)
    balance!(forest)

    source = only(filter(k -> level(k) == 0 && root_position(forest, k.root) == (0, 1),
                         forest.leaves))
    flags = [k == source ? (Keep, (1:8, 1:8)) : Coarsen for k in forest.leaves]
    marks = buffered_flags(forest, flags, 2)

    finer = neighbor_keys(forest, source, (1, 0))        # mid's children
    @test length(finer) == 2 && all(k -> level(k) == 1, finer)
    equal = neighbor_keys(forest, source, (0, 1))        # a plain level-0 neighbour
    @test all(k -> level(k) == 0, equal)

    for (b, k) in enumerate(forest.leaves)
        if k in finer
            @test marks[b] === Coarsen                   # above L: left alone
        elseif k in equal
            @test marks[b] === Keep                      # at L: demoted, not promoted
        end
    end
end

@testset "buffer=0 ignores box-as-source too: D=$D" for D in (1, 2)
    # Boxes on Keep and Coarsen flags are the new source form; with no
    # buffer they must still be inert, marks and data alike.
    build() = begin
        f = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D),
                   extents=ntuple(_ -> (0.0, 1.0), D))
        refine!(f, f.leaves[1])
        balance!(f)
        f
    end
    forest = build()
    fs = fill_noise!(FieldSet(forest, 1; G=1), 1300 + D)

    cycle = (Refine, Coarsen, Keep)
    plain = flag_blocks((b, k) -> cycle[mod1(b, 3)], forest)
    @test all(f -> f in plain, cycle)
    # Every flag carries a box, so under a nonzero buffer the Keeps would
    # be sources; at buffer=0 none of them may be.
    boxed = [(f, ntuple(d -> isodd(b + d) ? (1:2) : (3:(forest.N)), D))
             for (b, f) in enumerate(plain)]
    @test complete_marks(forest, boxed; buffer=0) == complete_marks(forest, plain)

    twin = build()
    tfs = fill_noise!(FieldSet(twin, 1; G=1), 1300 + D)
    @test regrid!(forest, fs => GhostSchedule(fs, OPS2); flags=plain)
    @test regrid!(twin, tfs => GhostSchedule(tfs, OPS2); flags=boxed, buffer=0)
    @test twin.leaves == forest.leaves
    @test tfs.work == fs.work                            # bit for bit
end

@testset "Buffer argument checking" begin
    forest, mid = buffer_forest(Val(2); N=8)
    keep = fill(Keep, nleaves(forest))
    @test_throws ArgumentError buffered_flags(forest, keep, -1)
    @test_throws ArgumentError buffered_flags(forest, keep, 9)   # wider than N
    @test buffered_flags(forest, keep, 8) == keep                # exactly N is fine

    bad(box) = [k == mid ? (Refine, box) : Keep for k in forest.leaves]
    @test_throws ArgumentError buffered_flags(forest, bad((0:2, 1:2)), 1)   # below 1
    @test_throws ArgumentError buffered_flags(forest, bad((1:2, 4:9)), 1)   # above N
    @test_throws ArgumentError buffered_flags(forest, bad((3:2, 1:2)), 1)   # empty
    @test_throws ArgumentError buffered_flags(forest, bad((1:2,)), 1)       # wrong rank
    @test_throws ArgumentError buffered_flags(forest, fill(1, nleaves(forest)), 1)
    # A flag vector that is not one per leaf — a rank's local flags, over
    # a distributed forest — is refused, saying where those go instead.
    @test_throws "one flag per leaf of the whole forest" buffered_flags(forest,
                                                                     keep[2:end], 1)
    @test_throws DimensionMismatch buffered_flags(forest, [keep; Keep], 0)
end

@testset "regrid! mechanics: D=$D" for D in (1, 2)
    forest = Forest(ntuple(_ -> 4, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    fs = FieldSet(forest, 2; G=1)
    fill_by_coordinates!((x, v) -> v + sum(x), fs)
    schedule = GhostSchedule(fs, OPS2)

    # No flags set: nothing happens, and the schedule stays usable.
    @test regrid!(forest, fs => schedule; flags=fill(Keep, nleaves(forest))) == false
    @test !isstale(schedule)

    before = nleaves(forest)
    gen = generation(forest)
    flags = flag_blocks((b, k) -> block_extent(forest, k)[1][2] <= 0.5 ? Refine : Keep, forest)
    @test regrid!(forest, fs => schedule; flags=flags) == true

    @test nleaves(forest) > before
    @test generation(forest) > gen
    @test isbalanced(forest)
    @test issorted(forest.leaves)
    @test isstale(schedule)                            # must be rebuilt
    # Storage was reallocated to match, and the field set stayed valid.
    @test nblocks(fs) == nleaves(forest)
    @test size(fs.work)[end] == nleaves(forest)
    @test all(isfinite, fs.work)

    rebuilt = GhostSchedule(fs, OPS2)
    @test !isstale(rebuilt)
    @test fill_ghosts!(fs, rebuilt) === fs
end

@testset "regrid! argument checking" begin
    forest = Forest((4,); N=4, periodic=(true,))
    fs = FieldSet(forest, 1; G=1)
    schedule = GhostSchedule(fs, OPS2)
    keep = fill(Keep, nleaves(forest))

    @test_throws DimensionMismatch regrid!(forest, fs => schedule;
                                           flags=fill(Keep, nleaves(forest) + 1))

    other = Forest((4,); N=4, periodic=(true,))
    @test_throws ArgumentError regrid!(other, fs => GhostSchedule(fs, OPS2); flags=keep)
    @test_throws ArgumentError regrid!(forest, FieldSet(other, 1; G=1) => schedule;
                                       flags=keep)

    # A field set must bring its *own* schedule: one built for a
    # different ghost width has the wrong ranges in every stencil.
    @test_throws "pair each field set" regrid!(forest, FieldSet(forest, 1; G=2) => schedule;
                                               flags=keep)

    # Bare field sets are the M6 form, and say so.
    @test_throws "=> schedule" regrid!(forest, fs, schedule; flags=keep)
    @test_throws "=> schedule" regrid!(forest, [fs]; flags=keep)

    # A schedule that predates a tree change cannot be trusted to fill
    # the ghosts the transfer reads.
    refine!(forest, forest.leaves[1])
    @test_throws ArgumentError regrid!(forest, fs => schedule;
                                       flags=fill(Keep, nleaves(forest)))
end

@testset "Transfer refuses a two-level jump" begin
    # Defensive: a single regrid may move a block by at most one level,
    # which holds whenever the previous tree was balanced. If that
    # invariant were ever broken, the transfer must say so rather than
    # silently produce wrong data.
    forest = Forest((2,); N=4, periodic=(true,))
    old = copy(forest.leaves)
    grandchildren = collect(Iterators.flatten(childkeys(c) for c in childkeys(old[1])))
    new = sort!(vcat(grandchildren, old[2:end]))
    @test_throws ArgumentError TreeAMR.transfer_groups(Float64, forest, (1,), (0,),
                                                      old, new, OPS2, CPU(); P=0)
end

@testset "Untouched blocks are copied bit-exactly: D=$D" for D in (1, 2)
    rng = MersenneTwister(700 + D)
    forest, fs = noisy_forest(rng, Val(D); roots=4)
    schedule = GhostSchedule(fs, OPS2)

    untouched = [k for k in forest.leaves if block_extent(forest, k)[1][1] >= 0.5]
    saved = Dict(k => copy(interiorview(fs, findfirst(==(k), forest.leaves), 1))
                 for k in untouched)

    flags = flag_blocks((b, k) -> block_extent(forest, k)[1][2] <= 0.25 ? Refine : Keep,
                        forest)
    @test regrid!(forest, fs => schedule; flags=flags)

    for k in untouched
        b = findfirst(==(k), forest.leaves)
        @test b !== nothing
        @test interiorview(fs, b, 1) == saved[k]       # exactly, not approximately
    end
end

@testset "Coarsening conserves any field exactly: D=$D" for D in (1, 2, 3)
    # Restriction at order 2 is the 2^D average, so a coarse cell is the
    # exact mean of its children and the volume integral is untouched --
    # whatever the data.
    rng = MersenneTwister(800 + D)
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    refine!(forest, copy(forest.leaves))
    balance!(forest)

    fs = FieldSet(forest, 1; G=1)
    for b in 1:nblocks(fs)
        interiorview(fs, b, 1) .= rand(rng, size(interiorview(fs, b, 1))...)
    end
    before = total_mass(fs)

    fine = nleaves(forest)
    @test regrid!(forest, fs => GhostSchedule(fs, OPS2);
                  flags=fill(Coarsen, nleaves(forest)))
    @test nleaves(forest) < fine
    @test total_mass(fs) ≈ before rtol = 1e-14
end

@testset "Regridding conserves representable fields: D=$D" for D in (1, 2, 3)
    # For a field the operators reproduce exactly, prolongation is exact
    # pointwise and midpoint quadrature is exact, so the volume integral
    # survives regridding to roundoff.
    rng = MersenneTwister(900 + D)

    # A constant is representable at any order, on a periodic domain.
    forest = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    fs = FieldSet(forest, 1; G=1)
    fill_by_coordinates!((x, v) -> 2.0, fs)
    before = total_mass(fs)
    for _ in 1:5
        schedule = GhostSchedule(fs, OPS2)
        flags = flag_blocks(forest) do b, k
            r = rand(rng)
            r < 0.35 && level(k) < 3 ? Refine : r < 0.7 ? Coarsen : Keep
        end
        regrid!(forest, fs => schedule; flags=flags)
        @test isbalanced(forest)
    end
    @test total_mass(fs) ≈ before rtol = 1e-12

    # A linear field is representable at order 2 -- but only where it is
    # single valued, so this one needs a non-periodic domain with the
    # exact solution on the boundary. (A polynomial is discontinuous
    # across a periodic seam, so mass would legitimately drift there.)
    linear = (x, v) -> 1.0 + sum(x)
    open = Forest(ntuple(_ -> 3, D); N=4, extents=ntuple(_ -> (0.0, 1.0), D))
    ofs = FieldSet(open, 1; G=1)
    fill_by_coordinates!(linear, ofs)
    before = total_mass(ofs)
    for _ in 1:5
        schedule = GhostSchedule(ofs, OPS2)
        flags = flag_blocks(open) do b, k
            r = rand(rng)
            r < 0.35 && level(k) < 3 ? Refine : r < 0.7 ? Coarsen : Keep
        end
        regrid!(open, ofs => schedule; flags=flags,
                boundary=boundary_by_coordinates(linear))
        @test isbalanced(open)
    end
    @test total_mass(ofs) ≈ before rtol = 1e-12
end

@testset "Conservative family: transfer conserves any field: D=$D" for D in (1, 2, 3)
    # The point of the conservative family. Prolongation reconstructs
    # over the coarse cell preserving its average, so the children always
    # average back to their parent -- exactly, for arbitrary data, not
    # merely for fields the operators reproduce.
    rng = MersenneTwister(1100 + D)
    for p in (1, 3)
        # Exactly the ghosts the order needs -- none at p = 1, where the
        # piecewise-constant prolongation reads only the containing cell
        # and the exact average only a cell's own children, so this also
        # carries a ghost-free field set across regrids.
        G = (p - 1) ÷ 2
        ops = Operators(prolongation=p, restriction=2, family=Conservative)
        forest = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D),
                        extents=ntuple(_ -> (0.0, 1.0), D))
        fs = FieldSet(forest, 1; G=G)
        for b in 1:nblocks(fs)
            interiorview(fs, b, 1) .= rand(rng, size(interiorview(fs, b, 1))...)
        end
        before = total_mass(fs)

        for _ in 1:5
            schedule = GhostSchedule(fs, ops)
            flags = flag_blocks(forest) do b, k
                r = rand(rng)
                r < 0.35 && level(k) < 3 ? Refine : r < 0.7 ? Coarsen : Keep
            end
            regrid!(forest, fs => schedule; flags=flags)
            @test isbalanced(forest)
        end
        @test total_mass(fs) ≈ before rtol = 1e-12
    end
end

@testset "Point-value transfer does not conserve arbitrary data" begin
    # The contrast that makes the family selection meaningful: with
    # point-value operators the same random field drifts, because
    # prolongation draws on neighbour values through the parent's ghosts
    # without those neighbours giving anything up.
    rng = MersenneTwister(1234)
    ops = Operators(prolongation=2, restriction=2)
    forest = Forest((3,); N=4, periodic=(true,), extents=((0.0, 1.0),))
    fs = FieldSet(forest, 1; G=1)
    for b in 1:nblocks(fs)
        interiorview(fs, b, 1) .= rand(rng, size(interiorview(fs, b, 1))...)
    end
    before = total_mass(fs)
    for _ in 1:5
        schedule = GhostSchedule(fs, ops)
        flags = flag_blocks(forest) do b, k
            r = rand(rng)
            r < 0.35 && level(k) < 3 ? Refine : r < 0.7 ? Coarsen : Keep
        end
        regrid!(forest, fs => schedule; flags=flags)
    end
    @test !isapprox(total_mass(fs), before; rtol=1e-8)
end

@testset "Several field sets regrid together: D=$D" for D in (1, 2)
    forest = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    state = FieldSet(forest, 2; G=1)
    aux = FieldSet(forest, 1; G=1)
    fill_by_coordinates!((x, v) -> 2.0, state)
    fill_by_coordinates!((x, v) -> 5.0, aux)

    flags = flag_blocks((b, k) -> block_extent(forest, k)[1][2] <= 0.4 ? Refine : Keep,
                        forest)
    @test regrid!(forest, [state => GhostSchedule(state, OPS2),
                           aux => GhostSchedule(aux, OPS2)]; flags=flags)

    @test nblocks(state) == nleaves(forest)
    @test nblocks(aux) == nleaves(forest)
    # Constants survive transfer exactly, in every field set.
    for b in 1:nblocks(state)
        @test all(≈(2.0), interiorview(state, b, 1))
        @test all(≈(5.0), interiorview(aux, b, 1))
    end
end

@testset "`fs => nothing` resizes a field set without transferring: D=$D" for D in (1, 2)
    # What a computed quantity wants — a flux the next right-hand side
    # overwrites anyway, and whose ghost-free layout has no schedule to
    # fill it from. The evolved set beside it still transfers.
    forest = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    state = FieldSet(forest, 1; G=1)
    flux = FieldSet(forest, 1; G=0)
    fill_by_coordinates!((x, v) -> 2.0, state)
    fill_by_coordinates!((x, v) -> 5.0, flux)

    flags = flag_blocks((b, k) -> b == 1 ? Refine : Keep, forest)
    @test regrid!(forest, [state => GhostSchedule(state, OPS2), flux => nothing];
                  flags=flags)

    @test nblocks(state) == nblocks(flux) == nleaves(forest)
    @test size(flux.work) == (ntuple(_ -> forest.N, D)..., 1, nleaves(forest))
    @test all(b -> all(≈(2.0), interiorview(state, b, 1)), 1:nblocks(state))
    @test all(iszero, flux.work)                 # resized, never transferred
end

@testset "transfer=false rebuilds the mesh without moving data: D=$D" for D in (1, 2)
    forest = Forest(ntuple(_ -> 3, D); N=4, periodic=ntuple(_ -> true, D))
    fs = FieldSet(forest, 1; G=1)
    fill_by_coordinates!((x, v) -> 7.0, fs)
    schedule = GhostSchedule(fs, OPS2)

    flags = flag_blocks((b, k) -> b == 1 ? Refine : Keep, forest)
    @test regrid!(forest, fs => schedule; flags=flags, transfer=false)
    @test nblocks(fs) == nleaves(forest)
    @test all(iszero, fs.work)                         # storage is fresh, not carried
end

@testset "Initial-data cycle: D=$D" for D in (1, 2)
    L = 1.0
    bump = (x, v) -> exp(-sum((x[d] - 0.5L)^2 for d in 1:D) / (2 * 0.06^2))
    forest = Forest(ntuple(_ -> 4, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, L), D))
    fs = FieldSet(forest, 1; G=1)

    # Refine towards the bump, in nested shells.
    function flag(b, k)
        ext = block_extent(forest, k)
        c = ntuple(d -> (ext[d][1] + ext[d][2]) / 2, D)
        r = sqrt(sum((c[d] - 0.5L)^2 for d in 1:D))
        want = r < 0.10 ? 3 : r < 0.20 ? 2 : r < 0.32 ? 1 : 0
        return level(k) < want ? Refine : level(k) > want ? Coarsen : Keep
    end

    schedule, passes, converged = adapt_to_initial_data!(fs, OPS2; initial=bump,
                                                         flag=flag, maxpasses=12)
    @test converged
    @test passes > 1                                   # it really did adapt
    @test isbalanced(forest)
    @test maxlevel(forest) == 3
    @test !isstale(schedule)

    # The hierarchy is a fixed point: running the cycle again converges
    # immediately without changing the mesh.
    leaves = copy(forest.leaves)
    _, again, converged2 = adapt_to_initial_data!(fs, OPS2; initial=bump, flag=flag)
    @test converged2
    @test again == 1
    @test forest.leaves == leaves

    # Data is the *re-evaluated* initial data, not something interpolated
    # from the coarse mesh it started on.
    for b in 1:nblocks(fs)
        k = blockkey(fs, b)
        block = blockview(fs, b, 1)
        for idx in CartesianIndices(ntuple(_ -> (fs.G[1] + 1):(fs.G[1] + forest.N), D))
            @test block[idx] ≈ bump(coordinates(fs, b, Tuple(idx)), 1)
        end
    end
end

@testset "Each field set may bring its own boundary hook to regrid!: D=$D" for D in (1, 2)
    # An all-variables hook is checked against its set's `nvars`, so one
    # shared hook cannot fill sets with different `nvars`; and sets of
    # different physics have different boundary data. Regridding them in
    # one call, each with its own hook, must move exactly what two
    # single-set calls move — the prolongation onto a fresh child at an
    # outer face reads the hook's ghosts.
    function setup()
        # `local`, or the assignments would rebind the testset's own names.
        local forest = Forest(ntuple(_ -> 2, D); N=8,
                              extents=ntuple(_ -> (0.0, 1.0), D))
        local cell = FieldSet(forest, 2; G=1)
        local vert = FieldSet(forest, 1; G=1, centering=vertexcentered(D))
        fill_by_coordinates!((x, v) -> v + sum(x)^2, cell)
        fill_by_coordinates!((x, v) -> 3 - prod(x), vert)
        return forest, cell, vert
    end
    hcell = CellBoundary(AllVariables((x, δ) -> (1 + sum(x)^2, 2 + sum(x)^2)))
    hvert = CellBoundary(AllVariables((x, δ) -> (3 - prod(x),)))
    flags(forest) = flag_blocks((b, k) -> b == 1 ? Refine : Keep, forest)

    forest, cell, vert = setup()
    @test regrid!(forest, (cell => (GhostSchedule(cell, OPS2), hcell),
                           vert => (GhostSchedule(vert, OPS2), hvert));
                  flags=flags(forest))
    f1, c1, _ = setup()
    @test regrid!(f1, c1 => GhostSchedule(c1, OPS2); flags=flags(f1), boundary=hcell)
    f2, _, v2 = setup()
    @test regrid!(f2, v2 => GhostSchedule(v2, OPS2); flags=flags(f2), boundary=hvert)
    @test forest.leaves == f1.leaves == f2.leaves
    @test cell.work == c1.work
    @test vert.work == v2.work

    # One shared all-variables hook cannot serve both, which is why.
    forest, cell, vert = setup()
    @test_throws "one value per variable" regrid!(
        forest, (cell => GhostSchedule(cell, OPS2), vert => GhostSchedule(vert, OPS2));
        flags=flags(forest), boundary=hcell)
    # A set's own hook replaces the shared one, which the other set uses.
    forest, cell, vert = setup()
    f2, _, v2 = setup()
    @test regrid!(forest, (cell => GhostSchedule(cell, OPS2),
                           vert => (GhostSchedule(vert, OPS2), hvert));
                  flags=flags(forest), boundary=hcell)
    @test regrid!(f2, v2 => GhostSchedule(v2, OPS2); flags=flags(f2), boundary=hvert)
    @test vert.work == v2.work
end

@testset "A per-set hook is refused where it would never run" begin
    # A set that is only resized is never filled, so a hook given for it
    # would be silently ignored; two schedules are a RotationPair's form.
    forest = Forest((2, 2); N=4)
    fs = FieldSet(forest, 1; G=1)
    hook = boundary_by_coordinates((x, v) -> 0.0)
    flags = flag_blocks((b, k) -> Keep, forest)
    @test_throws "would never run" regrid!(forest, fs => (nothing, hook); flags=flags)
    s = GhostSchedule(fs, OPS2)
    @test_throws "RotationPair" regrid!(forest, fs => (s, s); flags=flags)
    @test_throws "fs => schedule" regrid!(forest, fs => 3; flags=flags)
end

@testset "Several field sets adapt to their initial data together: D=$D" for D in (1, 2)
    # Sets with different `nvars` and centerings, each re-evaluated on the
    # final mesh — the adapted set alone would leave the others to be
    # filled afterwards, and a criterion reading the second set would
    # have nothing to read.
    L = 1.0
    bump(c) = x -> exp(-sum((x[d] - c)^2 for d in 1:D) / (2 * 0.08^2))
    matter = (x, v) -> v * bump(0.3)(x)
    metric = AllVariables(x -> (1 + bump(0.7)(x),))
    function flag(forest)
        return function (b, k)
            ext = block_extent(forest, k)
            c = ntuple(d -> (ext[d][1] + ext[d][2]) / 2, D)
            r = sqrt(sum((c[d] - 0.3L)^2 for d in 1:D))
            want = r < 0.15 ? 2 : r < 0.3 ? 1 : 0
            return level(k) < want ? Refine : level(k) > want ? Coarsen : Keep
        end
    end
    newforest() = Forest(ntuple(_ -> 4, D); N=4, periodic=ntuple(_ -> true, D),
                         extents=ntuple(_ -> (0.0, L), D))

    # The same mesh as the single-set cycle on the first set.
    alone = newforest()
    a1 = FieldSet(alone, 2; G=1)
    adapt_to_initial_data!(a1, OPS2; initial=matter, flag=flag(alone))

    forest = newforest()
    a = FieldSet(forest, 2; G=1)
    g = FieldSet(forest, 1; G=1, centering=vertexcentered(D))
    flux = FieldSet(forest, 3; G=0)
    schedules, passes, converged = adapt_to_initial_data!(
        (a => OPS2, g => OPS2, flux => nothing); initial=(matter, metric, nothing),
        flag=flag(forest))
    @test converged && passes > 1
    @test forest.leaves == alone.leaves
    @test length(schedules) == 3 && schedules[3] === nothing
    @test !isstale(schedules[1]) && !isstale(schedules[2])
    @test nblocks(flux) == nblocks(a) == nblocks(g) == nleaves(forest)
    # Every set holds its own initial data on the final mesh, at every
    # primary, and is unified: the cycle ends with a fill, so a copy takes
    # its primary's value — across the periodic wrap the data at `x = 1`,
    # which this bump is not periodic in (a difference of 3.3e-4 there
    # before 2026-12-01, when every copy held the data at its own
    # position). To rounding, not bit for bit: the data were evaluated in
    # a kernel, and the CPU's kernels (PoCL, M18) take their `sin` and
    # `exp` from another library than the host's.
    for (fs, f, s) in ((a, matter, schedules[1]), (g, (x, v) -> metric.f(x)[v], schedules[2]))
        worst = scale = 0.0
        mask = primary_mask(fs)
        for b in 1:nblocks(fs), v in 1:fs.nvars
            blk = blockview(fs, b, v)
            for idx in CartesianIndices(ntuple(d -> (fs.G[d] + 1):(fs.G[d] + forest.N),
                                               D))
                isprimary(mask, (Tuple(idx) .- fs.G)..., b) || continue
                want = f(coordinates(fs, b, Tuple(idx)), v)
                worst = max(worst, abs(blk[idx] - want))
                scale = max(scale, abs(want))
            end
        end
        @test worst <= 4 * eps(scale)
        u = statevector(fs)
        gather!(u, fs)
        @test isunified(u, fs, s)
    end

    # The criterion sees every set: refining on the second set's bump
    # refines there, where the first set is flat.
    forest = newforest()
    a = FieldSet(forest, 2; G=1)
    g = FieldSet(forest, 1; G=1, centering=vertexcentered(D))
    seen = Ref{Any}(nothing)
    byg = function (sets)
        seen[] = map(fs -> fs.nvars, sets)
        hi = block_mapreduce(identity, max, -Inf, sets[2]; primaries=false)
        return [level(blockkey(sets[2], b)) < 1 && hi[b] > 1.5 ? Refine : Keep
                for b in 1:nblocks(sets[2])]
    end
    _, _, converged = adapt_to_initial_data!((a => OPS2, g => OPS2);
                                             initial=(matter, metric), flags=byg)
    @test converged
    @test seen[] == (2, 1)
    refined = filter(k -> level(k) == 1, forest.leaves)
    @test !isempty(refined)
    @test all(refined) do k
        ext = block_extent(forest, k)
        all(d -> ext[d][1] - 0.25 <= 0.7 <= ext[d][2] + 0.25, 1:D)
    end
end

@testset "The several-set initial-data cycle refuses inconsistent arguments" begin
    # A set without operators cannot be filled, a set with them must be;
    # one callback too few would leave a set's data to whatever it held.
    forest = Forest((2, 2); N=4, periodic=(true, true))
    a = FieldSet(forest, 1; G=1)
    b = FieldSet(forest, 1; G=1)
    init = (x, v) -> 1.0
    flag = (i, k) -> Keep
    @test_throws "2 entries for 1" adapt_to_initial_data!((a => OPS2,);
                                                          initial=(init, init), flag=flag)
    @test_throws "only resized" adapt_to_initial_data!((a => OPS2, b => nothing);
                                                       initial=(init, init), flag=flag)
    @test_throws "`nothing` as its initial data" adapt_to_initial_data!(
        (a => OPS2, b => OPS2); initial=(init, nothing), flag=flag)
    @test_throws "different forest" adapt_to_initial_data!(
        (a => OPS2, FieldSet(Forest((2, 2); N=4), 1; G=1) => OPS2);
        initial=(init, init), flag=flag)
    @test_throws "fs => operators" adapt_to_initial_data!((a => 3,); initial=(init,),
                                                          flag=flag)
end
