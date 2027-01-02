# M7 step 4: the distributed regrid, without MPI.
#
# Over a forest distributed between ranks the regrid transfer is one
# stage over the new partition: every transfer of the serial regrid — a
# copy, a prolongation from the parent, or one child's share of a
# restriction — is local, sent (its source's *old* owner evaluates it
# into a buffer) or received (its target's *new* owner copies it into
# place). The ranks are simulated in one process, as in
# `exchange_tests.jl`, whose helpers this file uses: first in lockstep
# with the buffers wired directly, which checks the stage's layouts and
# values against the serial `regrid!`, and then through `regrid!` and
# `adapt_to_initial_data!` themselves, one task per rank, over a
# communicator whose collectives are real rendezvous between the tasks.
#
# This file's definitions are in `helpers/regrid_exchange.jl`.

using TreeAMR: regrid_sources, regrid_stage, split_regrid, equalsplit, MAX_LEVEL

@testset "The regrid stage moves every block as the serial regrid does: D=$D" for
        D in (1, 2, 3)
    # Over a partition that changes with the mesh, a transfer lost
    # between the old owner and the new one leaves a block zero, and one
    # laid out differently at the two ends puts another block's data in
    # its place. So over 1–5 simulated ranks, and one more rank than
    # leaves in 1D, the transfers held by all ranks together — local and
    # received — must be the serial regrid's exactly, both ends of every
    # message must derive the same layout, every sent transfer must
    # name its source's old owner and its target's new one, and every
    # rank's new blocks must come out bit for bit as the serial
    # regrid's, for every centering. The cases must include coarsened
    # blocks whose children had different owners and ranks without
    # blocks before or after.
    nstraddling = nempty = ncross = 0
    for kinds in EXCHANGE_KINDS[D]
        serial = faces_forest(kinds; N=8)
        old = copy(serial.leaves)
        new = complete_marks(serial, regrid_test_flags(serial))
        stransfers = Set((g.kind, Int(g.targetblocks[t]), Int(g.sourceblocks[t]))
                         for g in TreeAMR.transfer_groups(Float64, serial,
                                                          ntuple(_ -> 1, D),
                                                          ntuple(_ -> 0, D), old, new,
                                                          XOPS4, CPU(); P=0)
                         for t in 1:ntransfers(g))
        # In 3D the two coarsened groups are leaves 1–8 and 43–50 of 50,
        # which first straddle a rank boundary at 7 ranks.
        counts = D == 1 ? (1, 2, 3, 5, max(length(old), length(new)) + 1) :
                 D == 2 ? (2, 3, 5) : (2, 3, 7)
        for C in allcenterings(Val(D)), P in counts
            same, transfers, bad, nc, ns, empty = lockstep_regrid(serial, P, C,
                                                                  PointValue, Float64)
            @test same
            @test bad == 0
            @test length(transfers) == length(stransfers)
            @test Set(transfers) == stransfers
            P == 1 && @test nc == 0
            nstraddling += ns
            nempty += empty
            ncross += nc
        end
        same, _, bad, _, _, _ = lockstep_regrid(serial, 3, cellcentered(D), Conservative,
                                                Float64)
        @test same && bad == 0
        same, _, bad, _, _, _ = lockstep_regrid(serial, 3, cellcentered(D), Conservative,
                                                Float64; bounded=true)
        @test same && bad == 0
        same, _, bad, _, _, _ = lockstep_regrid(serial, 3, cellcentered(D), PointValue,
                                                Float64; bounded=true)
        @test same && bad == 0
    end
    @test ncross > 0
    @test nstraddling > 0
    D == 1 && @test nempty > 0
end

@testset "The regrid stage is bitwise in Float32 and Float32x2" begin
    # The unpack is `0 + 1·x`, which must return every value a pack
    # produces in each element type, the limbs of a Float32x2 included.
    for T in (Float32, Float32x2)
        serial = faces_forest((:outer, :reflect_both); T=T, N=8)
        same, _, bad, nc, _, _ = lockstep_regrid(serial, 3, cellcentered(2), PointValue, T)
        @test same && bad == 0 && nc > 0
        # The element set's wider windows (M16), in the same types.
        same, _, bad, nc, _, _ = lockstep_regrid(serial, 3, elementcentered(2),
                                                 ElementLocal, T; order=3)
        @test same && bad == 0 && nc > 0
    end
end

@testset "The regrid stage moves an element set as the serial regrid does: D=$D" for
        D in (1, 2, 3)
    # An element set refines by I, reading P+1 of the parent's owned
    # points, and coarsens by the exact projection, reading 2(P+1) of
    # each pair of children's, with no fill before either. A window that
    # reached a ghost would read a value the old owner never filled, and
    # a child's share evaluated by a rank other than its old owner, or
    # laid out differently at the two ends, would put another block's
    # data in its place: over 1–7 simulated ranks the transfers must be
    # the serial regrid's and the new blocks the serial ones bit for bit,
    # coarsened blocks whose children had two owners included.
    nstraddling = ncross = 0
    for kinds in EXCHANGE_KINDS[D], order in (1, 3)
        serial = faces_forest(kinds; N=8)
        old = copy(serial.leaves)
        new = complete_marks(serial, regrid_test_flags(serial))
        stransfers = Set((g.kind, Int(g.targetblocks[t]), Int(g.sourceblocks[t]))
                         for g in TreeAMR.transfer_groups(Float64, serial,
                                                          ntuple(_ -> 1, D),
                                                          ntuple(_ -> 0, D), old, new,
                                                          EOPS, CPU(); P=order)
                         for t in 1:ntransfers(g))
        counts = D == 1 ? (1, 2, 3, 5) : D == 2 ? (2, 3, 5) : (2, 3, 7)
        for P in counts
            same, transfers, bad, nc, ns, _ = lockstep_regrid(serial, P, elementcentered(D),
                                                              ElementLocal, Float64;
                                                              order=order)
            @test same
            @test bad == 0
            @test length(transfers) == length(stransfers)
            @test Set(transfers) == stransfers
            P == 1 && @test nc == 0
            nstraddling += ns
            ncross += nc
        end
    end
    @test ncross > 0
    @test nstraddling > 0
end

# --- regrid! itself, through a communicator ---------------------------------
#
# `regrid!` gathers the forest digest and the flags, so the ranks cannot
# be run one after another as the schedules are above: every rank runs
# as its own task, and the collectives meet in a rendezvous — each rank
# deposits its contribution for the `k`-th collective it enters and
# waits until all have — while the messages go through the mailbox of
# `exchange_tests.jl`.

@testset "Searching the buffer from each rank's own sources gives the serial marks: D=$D" for
        D in (1, 2, 3)
    # Each rank runs the buffer's neighbour search for its own sources
    # only and gathers its strongest recruits; every rank then applies
    # the union. A recruit lost at a rank boundary, one dropped as a
    # no-op that was not, or an application that depended on the order
    # of the recruits would make some rank's marks — and so its new
    # leaves — differ from the serial `buffered_flags` and
    # `complete_marks`. So on random forests with random flags, bare and
    # boxed, every buffer from 0 to 4 cells and 1–7 ranks (some without
    # blocks), every rank's marks and leaves must be the serial ones, and
    # so must `regrid!`'s mesh.
    rng = MersenneTwister(70 + D)
    N = 8
    function randomflag(rng)
        f = rand(rng, (Coarsen, Keep, Keep, Refine))
        rand(rng) < 0.5 && return f
        box = ntuple(D) do _
            lo, hi = minmax(rand(rng, 1:N), rand(rng, 1:N))
            lo:hi
        end
        return (f, box)
    end
    ncases = D == 3 ? 3 : 5
    nempty = nrecruits = 0
    for case in 1:ncases
        drawn = random_forest(rng, Val(D); nsteps=(D == 3 ? 6 : 12) * case, maxlvl=3,
                              maxroot=3)
        balance!(drawn)
        # The first case is tiny, so that most ranks hold no blocks.
        leaves = case == 1 ? Forest(drawn.roots; N=N).leaves : drawn.leaves
        serial = Forest(drawn.roots; N=N, periodic=drawn.periodic, leaves=leaves)
        flags = Any[randomflag(rng) for _ in serial.leaves]
        for buffer in 0:4
            smarks = buffered_flags(serial, flags, buffer)
            sleaves = complete_marks(serial, flags; buffer=buffer)
            nrecruits += count(smarks .!= TreeAMR.markflag.(flags))
            for P in 1:7
                comms = gather_ranks(P)
                results = on_ranks(P) do r
                    forest = Forest(serial.roots; N=N, periodic=serial.periodic,
                                    leaves=serial.leaves, comm=comms[r])
                    owned = blockrange(forest)
                    mine = [TreeAMR.RegridMark{D}(flags[i], N) for i in owned]
                    all_ = TreeAMR.allgatherv(forest.comm, mine)
                    marks = TreeAMR.regrid_marks(forest, all_, mine, buffer)
                    planned = TreeAMR.completed_leaves(forest, marks)
                    fs = FieldSet(forest, 1; G=0)
                    regrid!(forest, fs => nothing; flags=flags[owned], buffer=buffer)
                    (isempty(owned), marks, planned, copy(forest.leaves))
                end
                nempty += count(first, results)
                @test all(res -> res[2] == smarks, results)
                @test all(res -> res[3] == sleaves, results)
                @test all(res -> res[4] == sleaves, results)
            end
        end
    end
    @test nempty > 0
    @test nrecruits > 0
end

@testset "regrid! over a distributed forest is the serial regrid, block for block: D=$D" for
        D in (2, 3)
    # The whole driver: the agreed checks, the gather of each rank's own
    # flags (bare flags and (flag, box) pairs mixed, with a buffer), the
    # replicated completion, the distributed ghost fill the prolongation
    # reads, the transfer stage, and a block count that changes on every
    # rank. Several field sets regrid together — different variable
    # counts, ghost widths and centerings, and one only resized — and
    # every rank must end with the serial leaves and the serial arrays
    # on its new blocks, bit for bit, and the same answer.
    kinds = D == 2 ? (:outer, :reflect_both) : (:reflect_lo, :outer, :periodic)
    serial = faces_forest(kinds; N=8)
    hook = exchange_hook()
    layouts = ((3, cellcentered(D)), (2, vertexcentered(D)))
    sets(forest) = map(layouts) do (nvars, C)
        FieldSet(forest, nvars; G=exchange_ghosts(C, PointValue), centering=C,
                 parity=EXCHANGE_PARITY[1:nvars])
    end
    flux(forest) = FieldSet(forest, 1; G=0, centering=facecentered(D, 1),
                            parity=EXCHANGE_PARITY[1:1])
    # A box in a corner of every refined block, so the buffer recruits.
    mark(forest, k) = begin
        f = regrid_test_flags(forest)[findfirst(==(k), forest.leaves)]
        f === Refine ? (Refine, ntuple(_ -> 1:2, D)) : f
    end
    reference = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                       reflecting=TreeAMR.reflecting_faces(serial),
                       outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                       TreeAMR.seam_keywords(serial)...,
                       leaves=serial.leaves)
    sfs = sets(reference)
    alldata = map(enumerate(sfs)) do (i, fs)
        copyto!(fs.work, rand(MersenneTwister(10 + i), size(fs.work)...) .- 0.5)
        copy(fs.work)
    end
    sflags = Any[mark(reference, k) for k in reference.leaves]
    changed = regrid!(reference, (map(fs -> fs => GhostSchedule(fs, XOPS4), sfs)...,
                                  flux(reference) => nothing);
                      flags=sflags, buffer=2, boundary=hook)
    @test changed

    for P in (3, 5)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            owned = blockrange(forest)
            fss = sets(forest)
            for (fs, all_) in zip(fss, alldata)
                copyto!(fs.work, all_[ntuple(_ -> :, D + 1)..., owned])
            end
            fl = flux(forest)
            pairs = (map(fs -> fs => GhostSchedule(fs, XOPS4), fss)..., fl => nothing)
            flags = Any[mark(forest, forest.leaves[i]) for i in owned]
            got = regrid!(forest, pairs; flags=flags, buffer=2, boundary=hook)
            (got, copy(forest.leaves), blockrange(forest), map(fs -> copy(fs.work), fss),
             size(fl.work))
        end
        @test first(comms).mail.box.nmessages > 0       # blocks did cross ranks
        @test all(isempty ∘ last, first(comms).mail.box.channels)   # all consumed
        @test all(res -> res[1] == changed, results)
        @test all(res -> res[2] == reference.leaves, results)
        for (got, _, owned, works, fluxsize) in results
            for (w, fs) in zip(works, sfs)
                @test bitwise_equal(w, fs.work[ntuple(_ -> :, D + 1)..., owned])
            end
            @test last(fluxsize) == length(owned)
        end
        # Rebuilding the mesh without moving data: every rank's new
        # blocks are zero, and its old flags still decide the same mesh.
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            fs = first(sets(forest))
            fs.work .= 1
            flags = Any[mark(forest, forest.leaves[i]) for i in blockrange(forest)]
            regrid!(forest, fs => GhostSchedule(fs, XOPS4); flags=flags, buffer=2,
                    transfer=false)
            (copy(forest.leaves), all(iszero, fs.work), nblocks(fs) == length(blockrange(forest)))
        end
        @test all(res -> res[1] == reference.leaves && res[2] && res[3], results)
    end
end

@testset "regrid! over a distributed forest moves an element set as serially: D=$D" for
        D in (2, 3)
    # An element set's regrid skips the fill before its transfer, a choice
    # every rank must make alike from the layout alone, or one rank waits
    # in a fill the others skip. Beside a cell set that needs its fill and
    # the hook, in one call with a buffer, every rank must end with the
    # serial leaves and the serial arrays on its new blocks bit for bit,
    # and the GLL mass, conserved by the regrid, must be the serial one
    # to roundoff.
    kinds = D == 2 ? (:outer, :reflect_both) : (:reflect_lo, :outer, :periodic)
    serial = faces_forest(kinds; N=8)
    hook = exchange_hook()
    sets(forest) = (element_exchange_set(forest, 2, 3; parity=EXCHANGE_PARITY[1:2]) => EOPS,
                    FieldSet(forest, 3; G=exchange_ghosts(cellcentered(D), PointValue),
                             parity=EXCHANGE_PARITY) => XOPS4)
    copy_of(comm) = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                           reflecting=TreeAMR.reflecting_faces(serial),
                           outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                           leaves=serial.leaves, comm=comm)
    reference = copy_of(nothing)
    made = sets(reference)
    alldata = map(enumerate(made)) do (i, (fs, _))
        copyto!(fs.work, rand(MersenneTwister(20 + i), size(fs.work)...) .- 0.5)
        copy(fs.work)
    end
    efs = first(first(made))
    mass = [total_mass(efs, v) for v in 1:2]
    flags = regrid_test_flags(reference)
    @test regrid!(reference, map(p -> p.first => GhostSchedule(p...), made); flags=flags,
                  buffer=1, boundary=hook)
    smass = [total_mass(efs, v) for v in 1:2]
    @test smass ≈ mass rtol = 1e-14

    for P in (3, 5)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = copy_of(comms[r])
            owned = blockrange(forest)
            mine = sets(forest)
            for ((fs, _), all_) in zip(mine, alldata)
                copyto!(fs.work, all_[ntuple(_ -> :, D + 1)..., owned])
            end
            regrid!(forest, map(p -> p.first => GhostSchedule(p...), mine);
                    flags=flags[owned], buffer=1, boundary=hook)
            (copy(forest.leaves), blockrange(forest), map(p -> copy(p.first.work), mine),
             [total_mass(first(first(mine)), v) for v in 1:2])
        end
        @test first(comms).mail.box.nmessages > 0       # blocks did cross ranks
        @test all(isempty ∘ last, first(comms).mail.box.channels)   # all consumed
        for (leaves, owned, works, m) in results
            @test leaves == reference.leaves
            for (w, (fs, _)) in zip(works, made)
                @test bitwise_equal(w, fs.work[ntuple(_ -> :, D + 1)..., owned])
            end
            @test m ≈ smass rtol = 1e-14
        end
    end
end

# --- Host staging (step 8 of M7) ---------------------------------------------
#
# On a device whose memory the MPI cannot read, every stage's messages go
# through host mirrors of its buffers: download after the pack, send and
# receive from the mirrors, upload before the unpack. On the CPU the
# buffers are host memory and go to MPI directly, so that path would
# only ever run on a device, which the suite does not have. This
# communicator forces it on the CPU — it answers `hoststaging` with
# `true` for every buffer — and records the arrays the messages were
# handed out of, so the test can tell that the path it means to test is
# the one that ran.

@testset "Staging the messages through host mirrors delivers the same bits" begin
    # A staged message that lost its download, its upload, or a segment
    # boundary would deliver stale or shifted ghosts. So the ghost fill
    # with the hook, the interface restriction and `regrid!` itself run
    # with every message staged, at 3 ranks, and must reproduce the
    # serial results bit for bit; every buffer handed to the
    # communicator must be one of the stages' mirrors, never a stage
    # buffer; and a second fill must reuse the mirrors, the ones it
    # allocated on first use, and give the same bits.
    D = 2
    serial = faces_forest((:outer, :reflect_both); N=8)
    hook = exchange_hook()
    nvars = length(EXCHANGE_PARITY)
    C = vertexcentered(D)
    G = exchange_ghosts(C, PointValue)
    rebuilt(comm) = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                           reflecting=TreeAMR.reflecting_faces(serial),
                           outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                           TreeAMR.seam_keywords(serial)...,
                           leaves=serial.leaves, comm=comm)
    reference = rebuilt(nothing)
    sfs = FieldSet(reference, nvars; G=G, centering=C, parity=EXCHANGE_PARITY)
    data = exchange_data(MersenneTwister(21), Float64, size(sfs.work))
    copyto!(sfs.work, data)
    ssched = GhostSchedule(sfs, XOPS4)
    fill_ghosts!(sfs, ssched; boundary=hook)
    filled = copy(sfs.work)
    sflux = FieldSet(reference, nvars; G=0, centering=C, parity=EXCHANGE_PARITY)
    fdata = exchange_data(MersenneTwister(22), Float64, size(sflux.work))
    copyto!(sflux.work, fdata)
    unify!(sflux, UnifySchedule(sflux))
    sflags = Any[f === Refine ? (Refine, ntuple(_ -> 1:2, D)) : f
                 for f in regrid_test_flags(reference)]
    @test regrid!(reference, sfs => ssched; flags=sflags, buffer=2, boundary=hook)

    P = 3
    comms = map(StagingCommunicator, gather_ranks(P))
    results = on_ranks(P) do r
        comm = comms[r]
        forest = rebuilt(comm)
        owned = blockrange(forest)
        fs = FieldSet(forest, nvars; G=G, centering=C, parity=EXCHANGE_PARITY)
        copyto!(fs.work, data[:, :, :, owned])
        sched = GhostSchedule(fs, XOPS4)
        fill_ghosts!(fs, sched; boundary=hook)
        work = copy(fs.work)
        mirrors = [m for st in sched.stages if st.remote !== nothing
                   for m in st.remote.mirrors[nvars]]
        buffers = [x for st in sched.stages if st.remote !== nothing
                   for x in st.remote.buffers[nvars]]
        ghosts_handed = copy(comm.handed)
        # The same fill again, now that the mirrors exist.
        fill_ghosts!(fs, sched; boundary=hook)
        again = bitwise_equal(fs.work, work) &&
                all(splat(===), zip(mirrors, [m for st in sched.stages
                                              if st.remote !== nothing
                                              for m in st.remote.mirrors[nvars]]))
        flux = FieldSet(forest, nvars; G=0, centering=C, parity=EXCHANGE_PARITY)
        copyto!(flux.work, fdata[:, :, :, owned])
        isched = UnifySchedule(flux)
        unify!(flux, isched)
        imirrors = [m for st in isched.stages if st.remote !== nothing
                    for m in st.remote.mirrors[nvars]]
        empty!(comm.handed)
        flags = Any[sflags[i] for i in owned]
        regrid!(forest, fs => sched; flags=flags, buffer=2, boundary=hook)
        (owned, work, again, mirrors, buffers, ghosts_handed, copy(flux.work), imirrors,
         copy(comm.handed), copy(forest.leaves), blockrange(forest), copy(fs.work))
    end
    for (owned, work, again, mirrors, buffers, handed, fluxwork, imirrors, regridhanded,
         leaves, newowned, regridded) in results
        @test bitwise_equal(work, filled[:, :, :, owned])
        @test again
        @test !isempty(mirrors) && !isempty(handed)
        @test all(h -> any(m -> h === m, mirrors), handed)
        @test !any(h -> any(x -> h === x, buffers), handed)
        @test bitwise_equal(fluxwork, sflux.work[:, :, :, owned])
        @test !isempty(imirrors)
        @test leaves == reference.leaves
        @test bitwise_equal(regridded, sfs.work[:, :, :, newowned])
        # The regrid stage's messages were staged too: handed out of host
        # vectors that are none of the field set's arrays.
        @test !isempty(regridhanded) && all(h -> h isa Vector{Float64}, regridhanded)
    end
end

@testset "The buffer pool hands a buffer to one holder at a time" begin
    # A pool that handed out memory still leased, or reclaimed a lease
    # its holder can still use, would let two stages write one buffer. So
    # leases must not overlap; a released one, and one whose holder is
    # stale or gone, must be reused rather than reallocated, the stale
    # holder losing its entry; and a request no free buffer fits must
    # drop one rather than let the pool grow.
    pool = TreeAMR.BufferPool()
    B = Vector{Float64}
    make = cap -> TreeAMR.new_stagebuffer(B, CPU(), cap)
    lease(n, gen, holder) = TreeAMR.lease!(make, B, pool, :k, n, gen, holder, 1)
    span(x) = UInt(pointer(x)):(UInt(pointer(x)) + sizeof(x) - 1)
    h1, h2 = Dict{Int,Any}(), Dict{Int,Any}()
    a = lease(100, 0, h1)
    b = lease(50, 0, h2)
    @test a isa B && length(a) == 100 && length(b) == 50 && all(iszero, a)
    @test isempty(intersect(span(a), span(b)))
    @test pool.allocated == 2
    TreeAMR.release!(pool, (a,))
    c = lease(80, 0, h1)                 # fits a's buffer, so reuses it
    @test pointer(c) == pointer(a) && length(c) == 80 && pool.allocated == 2
    h2[1] = b
    h3, h4 = Dict{Int,Any}(), Dict{Int,Any}()
    d = lease(40, 1, h3)                 # a new generation: b and c are stale
    @test pool.allocated == 2 && !haskey(h2, 1) && length(pool.free[:k]) == 1
    @test pointer(d) == pointer(b)       # the smallest that fits
    e = lease(1000, 1, h4)               # fits nothing free: drops one
    @test pool.allocated == 3 && pool.dropped == 1 && length(e) == 1000
    @test isempty(pool.free[:k])
    @test lease(0, 1, h1) isa B && pool.allocated == 3
end

# A backend that page-locks as AMDGPU.jl does: it never unlocks, refuses a
# longer array at an address it has locked, and here records every lock.
struct NeverUnlocks <: KernelAbstractions.Backend end
const NEVER_UNLOCKED = Dict{Ptr{Cvoid},Int}()
function KernelAbstractions.pagelock!(::NeverUnlocks, a::Array)
    ptr = Ptr{Cvoid}(pointer(a))
    sizeof(a) <= get(NEVER_UNLOCKED, ptr, sizeof(a)) || error("still registered")
    get!(NEVER_UNLOCKED, ptr, sizeof(a))
    return nothing
end

@testset "Page-locked mirrors outlive their forest and are reused" begin
    # AMDGPU.jl keeps an address registered after its array is collected.
    # A mirror given back to the GC therefore left a stale registration for
    # the next array there: refused, or copied through and faulting the GPU
    # (Frontier, the third forest of a process). So no locked memory may be
    # freed; a live owner's must not be handed out; and a dropped buffer's
    # and a collected pool's must be reused, or a run would grow with every
    # forest it builds.
    empty!(NEVER_UNLOCKED)
    backend = NeverUnlocks()
    mine() = [l for l in TreeAMR.LOCKED_MEMORY if l.backend === NeverUnlocks]
    B = Vector{Float64}
    ptr(x) = Ptr{Cvoid}(pointer(x))
    @noinline function forest_life(sizes)
        pool = TreeAMR.BufferPool()
        make = cap -> TreeAMR.new_mirror(Float64, backend, cap, pool)
        ptrs = map(sizes) do n
            a = TreeAMR.lease!(make, B, pool, :m, n, 0, Dict{Int,Any}(1 => n), 1)
            p = ptr(a)
            TreeAMR.release!(pool, (a,))
            return p
        end
        return ptrs, pool.pagelocked
    end
    pool = TreeAMR.BufferPool()
    held = TreeAMR.new_mirror(Float64, backend, 1000, pool)
    ptrs, locked = forest_life((100, 400))        # 400 fits nothing: 100's is dropped
    @test locked == 2 && allunique([ptrs..., ptr(held.full)])
    n = length(mine())
    @test n == 3
    @test any(l -> ptr(l.mem) == ptrs[1] && l.owner.value === nothing, mine())
    # The last pool can stay reachable from this frame for one more round, so
    # two sets may alternate; the list must not grow beyond that.
    for _ in 1:8
        GC.gc()
        again, _ = forest_life((100, 400))
        @test ptr(held.full) ∉ again
    end
    @test length(mine()) <= n + 2
    @test all(l -> NEVER_UNLOCKED[ptr(l.mem)] == sizeof(l.mem), mine())
    @test length(NEVER_UNLOCKED) == length(mine())    # nothing locked was freed
    # Outside a pool the array itself is the owner.
    loose = TreeAMR.new_mirror(Float64, backend, 5000, nothing).full
    GC.gc()
    @test any(l -> l.owner.value === loose, mine())
    @test isempty(TreeAMR.new_mirror(Float64, backend, 0, nothing).full)
    GC.@preserve pool held nothing
end

@testset "Regrids reuse the message buffers and mirrors in the forest's pool" begin
    # Before the pool, every regrid of a distributed forest allocated the
    # buffers of its transfer stage and of the next schedule's first fill
    # afresh, and when staging allocated and page-locked their mirrors:
    # on Symmetry's H200s a staged regrid cost 48 ms against 8.7 direct
    # (M7 step 8). A pool that handed one buffer to two live stages, or
    # reclaimed a lease too early, would corrupt a message instead. So a
    # cycle of a refining and a coarsening regrid, with the schedule
    # rebuilt after each and filled as an application does, runs three
    # times at 3 ranks with every message staged: every fill and regrid
    # must give the serial bits, the live schedule's buffers and mirrors
    # must never overlap, a stale schedule must have lost its leases, and
    # the third cycle must allocate no buffer.
    D = 2
    ops = Operators(prolongation=4, restriction=4)
    initial = (x, v) -> sin(2.1 * x[1] + v) * cos(1.3 * x[2]) + 0.1 * x[1] * x[2]
    refine(forest) = flag_blocks((b, k) -> level(k) == 0 && k.root < 6 ? Refine : Keep,
                                 forest)
    coarsen(forest) = flag_blocks((b, k) -> level(k) == 1 && k.root < 6 ? Coarsen : Keep,
                                  forest)
    span(x) = UInt(pointer(x)):(UInt(pointer(x)) + sizeof(x) - 1)
    # The non-empty buffers and mirrors the schedule's stages hold now.
    held(sched) = [x for st in sched.stages if st.remote !== nothing
                   for d in (st.remote.buffers, st.remote.mirrors)
                   for pair in values(d) for x in pair if !isempty(x)]
    disjoint(xs) = all(isempty(intersect(span(xs[i]), span(xs[j])))
                       for i in eachindex(xs) for j in (i + 1):lastindex(xs))
    function cycles(comm)
        forest = Forest((4, 4); N=8, periodic=(true, true), comm=comm)
        fs = FieldSet(forest, 2; G=2)
        fill_by_coordinates!(initial, fs)
        sched = GhostSchedule(fs, ops)
        fill_ghosts!(fs, sched)
        snapshots, allocated, ok = Any[], Int[], true
        for _ in 1:3
            for flags in (refine, coarsen)
                regrid!(forest, fs => sched; flags=flags(forest))
                push!(snapshots, (blockrange(forest), copy(fs.work)))
                stale = sched
                sched = GhostSchedule(fs, ops)
                fill_ghosts!(fs, sched)
                push!(snapshots, (blockrange(forest), copy(fs.work)))
                ok &= disjoint(held(sched)) &&
                      all(st -> st.remote === nothing ||
                                (isempty(st.remote.buffers) && isempty(st.remote.mirrors)),
                          stale.stages)
            end
            pool = forest.state.pool
            push!(allocated, pool === nothing ? -1 : pool.allocated)
        end
        pool = forest.state.pool
        return snapshots, allocated, pool === nothing ? -1 : pool.pagelocked, ok, comm
    end
    # A serial forest has no stage with messages, and so no pool at all.
    reference, serialallocated, _, _, _ = cycles(nothing)
    @test serialallocated == [-1, -1, -1]
    P = 3
    comms = map(StagingCommunicator, gather_ranks(P))
    results = on_ranks(r -> cycles(comms[r]), P)
    for (snapshots, allocated, pagelocked, ok, comm) in results
        @test length(snapshots) == length(reference)
        @test all(bitwise_equal(work, reference[i][2][:, :, :, range])
                  for (i, (range, work)) in enumerate(snapshots))
        @test ok
        @test allocated[1] > 0 && pagelocked > 0 && !isempty(comm.handed)
        @test allocated[3] == allocated[2]
    end
end

@testset "adapt_to_initial_data! over a distributed forest starts from ranks without blocks" begin
    # From a single leaf, every rank but one starts empty, and each pass
    # gathers flags from ranks with and without blocks. Both criterion
    # forms — the host callback and a flag vector from `firing_boxes` —
    # must arrive at the serial mesh in the same number of passes, with
    # the serial initial data on every rank's blocks.
    ring = (x, v) -> tanh((sqrt((x[1] - 0.45)^2 + (x[2] - 0.55)^2) - 0.25) / 0.05) + v
    flag(forest) = (b, k) -> begin
        ext = block_extent(forest, k)
        c = ntuple(d -> (ext[d][1] + ext[d][2]) / 2, 2)
        abs(sqrt((c[1] - 0.45)^2 + (c[2] - 0.55)^2) - 0.25) < 0.75 / 2^level(k) &&
            level(k) < 3 ? Refine : Keep
    end
    fires(work, idx, b, x) = abs(work[idx..., 1, b]) < 0.9
    flags(fs) = map(enumerate(firing_boxes(fires, fs))) do (b, (n, box))
        n == 0 && return Keep
        return level(blockkey(fs, b)) < 3 ? (Refine, box) : (Keep, box)
    end
    criteria = (forest -> (; flag=flag(forest)), forest -> (; flags=flags, buffer=2))
    ops = Operators(prolongation=2, restriction=2)
    for criterion in criteria
        reference = Forest((1, 1); N=8)
        sfs = FieldSet(reference, 1; G=1, centering=vertexcentered(2))
        _, spasses, sconv = adapt_to_initial_data!(sfs, ops; initial=ring,
                                                   boundary=boundary_by_coordinates(ring),
                                                   criterion(reference)...)
        @test sconv && spasses > 1
        P = 3
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest((1, 1); N=8, comm=comms[r])
            fs = FieldSet(forest, 1; G=1, centering=vertexcentered(2))
            empty = nblocks(fs) == 0
            _, passes, conv = adapt_to_initial_data!(fs, ops; initial=ring,
                                                     boundary=boundary_by_coordinates(ring),
                                                     criterion(forest)...)
            (empty, passes, conv, copy(forest.leaves), blockrange(forest), copy(fs.work))
        end
        @test count(res -> res[1], results) == P - 1
        for (_, passes, conv, leaves, owned, work) in results
            @test (passes, conv) == (spasses, sconv)
            @test leaves == reference.leaves
            @test bitwise_equal(work, sfs.work[:, :, :, owned])
        end
    end
end

@testset "regrid! refuses an argument some ranks refuse on every rank" begin
    # A refusal raised on one rank alone would leave the others waiting
    # in the gather of the flags, or in the transfer. So a flag box out
    # of range on rank 1 only is refused on all three, rank 1 with its
    # own reason and the others naming it; so is a flag vector of the
    # wrong length on rank 0 (a `DimensionMismatch` there, as serially);
    # and a forest that changed on rank 2 alone is refused by the digest.
    P = 3
    function attempt(make_flags; diverge=false)
        comms = gather_ranks(P)
        on_ranks(P) do r
            forest = Forest((4, 4); N=8, comm=comms[r])
            if diverge && r == 3
                refine!(forest, [forest.leaves[1]])
                balance!(forest)
            end
            fs = FieldSet(forest, 1; G=2)
            # A schedule build is collective too, and would refuse the
            # diverged forest itself; the regrid then only resizes.
            sched = diverge ? nothing : GhostSchedule(fs, XOPS4)
            try
                regrid!(forest, fs => sched; flags=make_flags(r, length(blockrange(forest))))
                nothing
            catch err
                err
            end
        end
    end
    errs = attempt((r, n) -> Any[r == 2 && b == 1 ? (Refine, (1:9, 1:8)) : Keep
                                 for b in 1:n])
    @test errs[2] isa ArgumentError && occursin("outside the interior", errs[2].msg)
    @test all(i -> errs[i] isa ArgumentError &&
                   occursin("regrid! was refused on rank(s) 1 of 3", errs[i].msg), (1, 3))
    errs = attempt((r, n) -> fill(Keep, n + (r == 1)))
    @test errs[1] isa DimensionMismatch
    @test all(i -> occursin("regrid! was refused on rank(s) 0", errs[i].msg), (2, 3))
    errs = attempt((r, n) -> fill(Keep, n); diverge=true)
    @test all(e -> e isa ArgumentError &&
                   occursin("the forest differs between ranks, so regrid! is refused",
                            e.msg), errs)
end

# --- Rotating seams (M12) ---------------------------------------------------

@testset "regrid! over a distributed rotating quadrant is the serial regrid: D=$D" for
        D in (2, 3)
    # A pair is filled as a pair before its transfers, each member's
    # ghosts across the seam being the other's data, and the conforming
    # seam is kept by the replicated completion. Over 3 and 5 ranks, a
    # set that turns into itself and a `RotationPair` regridded together
    # — refining at the seam, which conformity carries from one face to
    # the other, and coarsening the finest blocks — must end with the
    # serial leaves and the serial arrays on every rank's new blocks, bit
    # for bit.
    N = D == 3 ? 4 : 8
    p = D == 3 ? 2 : 4
    ops = Operators(prolongation=p, restriction=p)
    other = D == 3 ? :reflect_lo : :outer
    serial = rotating_forest(Val(D); rotating=(1, 2), other=other, N=N)
    layouts = rotating_exchange_layouts(D, other; p=p)
    chosen = layouts[[1, 3, 4]]
    hook = exchange_hook()
    colons = ntuple(_ -> :, D + 1)
    rng = MersenneTwister(30 + D)
    sizes = map(l -> size(rotating_set(serial, l).work), chosen)
    alldata = [rotating_exchange_data(rng, Float64, sz, l[2] == 2 ? 2 : 3)
               for (sz, l) in zip(sizes, chosen)]
    # Refine the coarsest leaves on the low face of the first dimension,
    # coarsen the finest anywhere.
    mark(forest, k) = level(k) == maxlevel(forest) ? Coarsen :
                      level(k) == 0 && block_extent(forest, k)[1][1] == 0 ? Refine : Keep
    function entries(forest)
        fs, a, b = map(l -> rotating_set(forest, l), chosen)
        for (s, d) in zip((fs, a, b), alldata)
            copyto!(s.work, d[colons..., blockrange(forest)])
        end
        pair = RotationPair(a, b)
        return (fs => GhostSchedule(fs, ops),
                pair => (GhostSchedule(a, ops), GhostSchedule(b, ops))), (fs, a, b)
    end
    reference = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                       reflecting=TreeAMR.reflecting_faces(serial),
                       outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                       TreeAMR.seam_keywords(serial)..., leaves=serial.leaves)
    rentries, rsets = entries(reference)
    old = copy(reference.leaves)
    @test regrid!(reference, rentries; flags=[mark(reference, k) for k in reference.leaves],
                  boundary=hook)
    @test reference.leaves != old
    @test isbalanced(reference)

    for P in (3, 5)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            es, sets = entries(forest)
            flags = Any[mark(forest, forest.leaves[i]) for i in blockrange(forest)]
            got = regrid!(forest, es; flags=flags, boundary=hook)
            (got, copy(forest.leaves), blockrange(forest), map(s -> copy(s.work), sets))
        end
        @test first(comms).mail.box.nmessages > 0
        @test all(isempty ∘ last, first(comms).mail.box.channels)
        @test all(res -> res[1], results)
        @test all(res -> res[2] == reference.leaves, results)
        for (_, _, owned, works) in results, (w, s) in zip(works, rsets)
            @test bitwise_equal(w, s.work[colons..., owned])
        end
    end
end

@testset "adapt_to_initial_data! over a distributed rotating quadrant, alone or as a pair" begin
    # From a single leaf at the axis, every rank but one starts empty and
    # the leaf is its own neighbor across the seam three times over. The
    # cycle — a fill, the flags, the regrid, the data re-evaluated — must
    # reach the serial mesh in the serial number of passes, with the
    # serial data, for a set that turns into itself and for a pair.
    p = 4
    ops = Operators(prolongation=p, restriction=p)
    rotating = (1, 2)
    f = rotating_data(2, rotating, :outer)
    field(x, k) = covariant_vector(x[1], x[2], k)
    fa(x, v) = field(x, v)[1]
    fb(x, v) = field(x, 3 - v)[2]
    flag(forest) = (b, k) -> begin
        ext = block_extent(forest, k)
        level(k) == 0 ||
            level(k) < 2 && hypot((ext[1][1] + ext[1][2]) / 2,
                                  (ext[2][1] + ext[2][2]) / 2) < 0.5 ? Refine : Keep
    end
    quadrant(comm) = Forest((1, 1); N=8, rotating=rotating,
                            extents=((0.0, 1.0), (0.0, 1.0)), comm=comm)
    layouts = rotating_exchange_layouts(2, :outer; p=p)
    single(forest) = rotating_set(forest, layouts[1])
    pairof(forest) = RotationPair(rotating_set(forest, layouts[3]),
                                  rotating_set(forest, layouts[4]))
    hooks = (boundary_by_coordinates(fa), boundary_by_coordinates(fb))
    cases = (("alone", single, f, boundary_by_coordinates(f), fs -> (fs,)),
             ("pair", pairof, (fa, fb), hooks, q -> (q.a, q.b)))
    for (name, make, initial, boundary, members) in cases
        reference = quadrant(nothing)
        sx = make(reference)
        _, spasses, sconv = adapt_to_initial_data!(sx, ops; initial=initial,
                                                   boundary=boundary,
                                                   flag=flag(reference))
        @test sconv && spasses > 1
        @test maxlevel(reference) == 2
        P = 3
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = quadrant(comms[r])
            x = make(forest)
            empty = isempty(blockrange(forest))
            _, passes, conv = adapt_to_initial_data!(x, ops; initial=initial,
                                                     boundary=boundary, flag=flag(forest))
            (empty, passes, conv, copy(forest.leaves), blockrange(forest),
             map(s -> copy(s.work), members(x)))
        end
        @test count(res -> res[1], results) == P - 1
        for (_, passes, conv, leaves, owned, works) in results
            @test (passes, conv) == (spasses, sconv)
            @test leaves == reference.leaves
            @test all(((w, s),) -> bitwise_equal(w, s.work[:, :, :, owned]),
                      zip(works, members(sx)))
        end
    end
end

@testset "regrid! over a distributed half plane is the serial regrid: D=$D" for D in (2, 3)
    # The seam is kept conforming by the replicated completion, and a
    # prolongation reads its parent's ghosts across the seam. Over 3 and
    # 5 ranks, a cell- and a vertex-centered set regridded together —
    # refining at the seam on one side of the axis, which conformity
    # carries to the other, and coarsening the finest blocks — must end
    # with the serial leaves and the serial arrays, bit for bit.
    N = D == 3 ? 4 : 8
    p = D == 3 ? 2 : 4
    ops = Operators(prolongation=p, restriction=p)
    other = D == 3 ? :reflect_lo : :outer
    serial = halfturn_forest(Val(D); plane=(1, 2), other=other, N=N)
    chosen = halfturn_exchange_layouts(D, other; p=p)[1:2]
    hook = exchange_hook()
    colons = ntuple(_ -> :, D + 1)
    rng = MersenneTwister(60 + D)
    alldata = [rotating_exchange_data(rng, Float64, size(halfturn_set(serial, l).work), 2)
               for l in chosen]
    mark(forest, k) = level(k) == maxlevel(forest) ? Coarsen :
                      level(k) == 0 && block_extent(forest, k)[1][1] == 0 &&
                      block_extent(forest, k)[2][1] >= 1 ? Refine : Keep
    function entries(forest)
        sets = map(l -> halfturn_set(forest, l), chosen)
        for (s, d) in zip(sets, alldata)
            copyto!(s.work, d[colons..., blockrange(forest)])
        end
        return Tuple(s => GhostSchedule(s, ops) for s in sets), sets
    end
    reference = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                       reflecting=TreeAMR.reflecting_faces(serial),
                       outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                       TreeAMR.seam_keywords(serial)..., leaves=serial.leaves)
    rentries, rsets = entries(reference)
    old = copy(reference.leaves)
    @test regrid!(reference, rentries; flags=[mark(reference, k) for k in reference.leaves],
                  boundary=hook)
    @test reference.leaves != old
    @test isbalanced(reference)
    for P in (3, 5)
        comms = gather_ranks(P)
        results = on_ranks(P) do r
            forest = Forest(serial.roots; N=serial.N, periodic=serial.periodic,
                            reflecting=TreeAMR.reflecting_faces(serial),
                            outflow=TreeAMR.outflow_faces(serial), extents=serial.extents,
                            TreeAMR.seam_keywords(serial)...,
                            leaves=serial.leaves, comm=comms[r])
            es, sets = entries(forest)
            flags = Any[mark(forest, forest.leaves[i]) for i in blockrange(forest)]
            got = regrid!(forest, es; flags=flags, boundary=hook)
            (got, copy(forest.leaves), blockrange(forest), map(s -> copy(s.work), sets))
        end
        @test all(res -> res[1], results)
        @test all(res -> res[2] == reference.leaves, results)
        for (_, _, owned, works) in results, (w, s) in zip(works, rsets)
            @test bitwise_equal(w, s.work[colons..., owned])
        end
    end
end
