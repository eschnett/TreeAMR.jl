# The workload behind the M7 rank-count independence test.
#
# Run as a standalone script, it prints on rank 0 a digest of everything
# a distributed mesh produces, in lines that must not depend on the
# number of ranks:
#
#     mpiexec -n 3 julia --project=test test/mpi_workload.jl mpi
#     julia --project=test test/mpi_workload.jl                 # serially
#
# The field data are gathered to every rank in block order before they
# are digested — the state vector after several time steps, and the
# working arrays *with their ghosts* after a fill, so the exchange is
# checked bit for bit, ghosts included, and not only through what the
# ghosts did to the interior. Integer, max and min reductions are
# printed exactly. The floating-point sums are printed on lines whose
# second word is `sum`; they are promised to roundoff across rank counts
# only ("Reductions" under "Distributed meshes" in CODE.md), and the
# test compares them with a tolerance. Every other line must be
# identical byte for byte. Lines starting with `#` depend on the rank
# count — the refusals and the negative control — and are checked
# separately by `mpi_tests.jl`.
#
# Without the argument `mpi` the forests are serial, which is the
# reference; `mpi_tests.jl` runs it in a process of its own, like the
# ranks, so that both run the same compiled code (the `packages` line at
# the end says why). Deliberately self-contained —
# its own RK4 and SSPRK3, no ODE package, no test helpers — so that a
# rank starts in seconds. From step 4 of M7 on it regrids too: the
# leaves and the transferred arrays after every regrid are digested
# before any ghost fill, so the transfer itself is checked bit for bit.
# From step 5 on it interpolates: every rank queries its own slice of one
# global point list, and the answers gathered in rank order are the
# serial answers in global order. From M12 on it runs a rotating
# quadrant too: the wave, a set that turns into itself and a
# `RotationPair` through a fill, a regrid and interpolation beyond the
# seam; from M14 on a half plane, the wave and two sets through the same.
# It fills a nested mesh too, whose prolongation levels every rank runs as
# one group of stages, and from M16 on element sets, through a fill in one
# stage, the reductions and two regrids; from M17 on forests of patches,
# the annulus and the cubed sphere, through a fill across their glued
# faces with the patch handed to the callbacks; from M20 on ghosts
# interpolated across a glue, on the kinked torus; from AMR-13 on the
# public collectives, as an application calls them; from M21 on a brick's
# seams written as turned glue entries, against the seams; from M25 on a
# chart group on the five-patch disk; from M28 on a
# vector-valued set. The checkpoints are a workload of
# their own, `checkpoint_mpi_workload.jl`, since M26.

using TreeAMR
using MPI: MPI
using KernelAbstractions: @kernel, @index, @Const
using Printf: @sprintf
using SHA: sha256
using MultiFloats: Float32x2
using StaticArrays: SVector

const USE_MPI = "mpi" in ARGS
# The quick tier's cases only (TESTING.md): `quick_main` below.
const QUICK = "quick" in ARGS
USE_MPI && MPI.Init()
const COMM = USE_MPI ? MPI.COMM_WORLD : nothing
const RANK = USE_MPI ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
const NRANKS = USE_MPI ? MPI.Comm_size(MPI.COMM_WORLD) : 1
emit(words...) = (RANK == 0 && println(join(words, " ")); nothing)

# A case, or the part of one, that needs what a later step of M22 ("Closed
# blocks") rebuilds: one comment line in place of its output, which the
# comparison between rank counts skips, as it skips every `#` line.
pending_case(tag, step) = emit("# pending until M22 step $step:", tag)

digest(bytes::AbstractVector{UInt8}) = bytes2hex(sha256(bytes))[1:32]
digest(v::Vector{<:AbstractFloat}) = digest(reinterpret(UInt8, v))
digest(s::AbstractString) = digest(codeunits(s))

# Every rank's part of a per-block vector, in rank order, which is block
# order: the ranks own contiguous runs of the curve.
gathered(forest, v) = TreeAMR.allgatherv(forest.comm, collect(vec(v)))

# A forest refined twice around `centre`, so that three levels meet. A
# forest mutation is collective: every rank makes the same calls.
function forest_of(roots::NTuple{D,Int}, N; periodic=ntuple(_ -> false, D),
                   reflecting=ntuple(_ -> (false, false), D),
                   outflow=ntuple(_ -> (false, false), D), rotating=nothing,
                   halfturn=nothing, centre=nothing, levels=2) where {D}
    forest = Forest(roots; N=N, periodic=periodic, reflecting=reflecting,
                    outflow=outflow, rotating=rotating, halfturn=halfturn, comm=COMM)
    centre === nothing && return forest
    for lvl in 0:(levels - 1)
        r = 0.6 / 2^lvl
        targets = filter(forest.leaves) do k
            level(k) == lvl || return false
            ext = block_extent(forest, k)
            return all(d -> abs((ext[d][1] + ext[d][2]) / 2 - centre[d]) <= r, 1:D)
        end
        refine!(forest, targets)
        balance!(forest)
    end
    return forest
end

hasouter(forest::Forest{D}) where {D} =
    any(d -> !forest.periodic[d] && TreeAMR.OuterFace in forest.faces[d], 1:D)

# The serial schedule's transfer count, summed over the ranks: each
# rank's local transfers and those it receives. The ones it sends are
# another rank's received ones, so the totals sent and received agree.
function transfers(forest, groups, stages)
    nlocal = sum(TreeAMR.ntransfers, groups; init=0)
    layouts(f) = sum(st -> st.remote === nothing ? 0 : length(f(st.remote)), stages;
                     init=0)
    nrecv, nsent = layouts(r -> r.recvlayout), layouts(r -> r.sendlayout)
    counts = TreeAMR.allgather(forest.comm, (nlocal + nrecv, nsent, nrecv))
    total = sum(first, counts)
    balanced = sum(c -> c[2], counts) == sum(c -> c[3], counts)
    return "$total balanced $balanced"
end
transfers(forest, s::GhostSchedule) =
    transfers(forest, [s.unify; s.phase1; reduce(vcat, s.phase2; init=eltype(s.phase1)[])],
              s.stages)
transfers(forest, s::UnifySchedule) = transfers(forest, s.unify, s.stages)

# The reductions of one variable: exact ones as they are, sums marked.
# A sum or a count takes each point once, at its primary, and a maximum
# or a minimum every copy (M22); a set without a vertex-like dimension
# ignores the keyword.
function reductions(tag, fs, u)
    emit(tag, "count", mesh_mapreduce(x -> 1, +, 0, fs; primaries=true))
    emit(tag, "linf", @sprintf("%.17g", volume_weighted_norm(fs, u; p=Inf)))
    emit(tag, "min", @sprintf("%.17g", mesh_mapreduce(identity, min, Inf, fs; vars=1,
                                                      primaries=false)))
    emit(tag, "negmax",
         @sprintf("%.17g", mesh_mapreduce(x -> -abs(x) - 1, max, -Inf, fs; vars=1,
                                          primaries=false)))
    # An `init` that is not neutral, under a weight: every block's value
    # is `0.5 max(1, …) = 0.5`, so a rank with no blocks must contribute
    # nothing rather than its `init`, or this would print 1.
    emit(tag, "initmax",
         @sprintf("%.17g", mesh_mapreduce(x -> -abs(x), max, 1.0, fs; vars=1,
                                          weight=k -> 0.5, primaries=false)))
    emit(tag, "sum l2", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    emit(tag, "sum mass", @sprintf("%.17g", total_mass(fs, 1)))
    # A fold over points (M15): several results from one sweep and one
    # allgather. The count, the maximum and the minimum, and the count of
    # points in a slab of the domain, are exact at any rank count; the sum
    # of squares is marked as a sum.
    init = (n = Sum(0), hi = Max(-Inf), lo = Min(Inf), slab = Sum(0), sq = Sum(0.0))
    r = mesh_fold(TreeAMR.combine, init, fs; vars=1, primaries=true) do acc, p
        q = p.u[1]
        return TreeAMR.combine(acc, (n = Sum(1), hi = Max(q), lo = Min(q),
                                     slab = Sum(Int(p.x[1] < 0.5)), sq = Sum(q * q)))
    end
    emit(tag, "fold", r.n.value, @sprintf("%.17g", r.hi.value),
         @sprintf("%.17g", r.lo.value), r.slab.value)
    emit(tag, "sum fold", @sprintf("%.17g", r.sq.value))
    return nothing
end

# --- the wave equation, as in thread_workload.jl ---------------------------

@kernel function wave_kernel!(du, @Const(work), @Const(spacings), ::Val{D},
                              ::Val{G}) where {D,G}
    I = @index(Global, NTuple)
    b = I[D + 1]
    c = ntuple(d -> I[d] + G[d], Val(D))
    u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    for d in 1:D
        up = Base.setindex(c, c[d] + 1, d)
        um = Base.setindex(c, c[d] - 1, d)
        laplacian += work[up..., 1, b] - 2 * u0 + work[um..., 1, b]
    end
    h = spacings[b]
    du[ntuple(d -> I[d], Val(D))..., 1, b] = work[c..., 2, b]
    du[ntuple(d -> I[d], Val(D))..., 2, b] = laplacian / (h * h)
end

function wave_rhs!(du, u, fs, sched, spacings, ::Val{D}, ::Val{G}, boundary) where {D,G}
    scatter!(fs, u)
    fill_ghosts!(fs, sched; boundary=boundary)
    map_blocks!(wave_kernel!, fs, statearray(du, fs), fs.work, spacings, Val(D), Val(G))
    # Every right-hand side ends here: the state stays unified ("Copies in
    # a state" in CODE.md).
    unify!(du, fs, sched)
    return du
end

function rk4!(u, fs, sched, dt, nsteps, ::Val{D}, ::Val{G}, boundary) where {D,G}
    spacings = block_spacings(fs.forest)
    k1, k2, k3, k4, tmp = (similar(u) for _ in 1:5)
    for _ in 1:nsteps
        wave_rhs!(k1, u, fs, sched, spacings, Val(D), Val(G), boundary)
        @. tmp = u + (dt / 2) * k1
        wave_rhs!(k2, tmp, fs, sched, spacings, Val(D), Val(G), boundary)
        @. tmp = u + (dt / 2) * k2
        wave_rhs!(k3, tmp, fs, sched, spacings, Val(D), Val(G), boundary)
        @. tmp = u + dt * k3
        wave_rhs!(k4, tmp, fs, sched, spacings, Val(D), Val(G), boundary)
        @. u += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    end
    return u
end

pulse(x0, σ) = (x, v) -> begin
    g = exp(-sum(d -> (x[d] - x0[d])^2, 1:length(x)) / (2σ^2))
    v == 1 ? g : (x[1] - x0[1]) * g
end

# A message corrupted in flight, as a negative control: rewrite one
# rank's received ghosts from its last receive buffer with one value
# changed, and report whether the gathered digest notices. Collective.
function perturbed_digest_differs(forest, fs, sched, before)
    stage = findlast(st -> st.remote !== nothing && !isempty(st.remote.recvlayout),
                     sched.stages)
    has = TreeAMR.allgather(forest.comm, stage !== nothing)
    victim = findlast(has)
    victim === nothing && return nothing
    if RANK == victim - 1
        remote = sched.stages[stage].remote
        send, recv = remote.buffers[fs.nvars]
        recv[1] = nextfloat(recv[1])
        TreeAMR.unpack_stage!(fs, remote, (send, recv), TreeAMR.CPU())
    end
    return digest(gathered(forest, fs.work)) != before
end

function wave_case(tag, forest::Forest{D}; G, centering, ops, steps, parity=nothing,
                   rotation=nothing, halfturn=nothing, control=false) where {D}
    fs = FieldSet(forest, 2; G=G, centering=centering, parity=parity, rotation=rotation,
                  halfturn=halfturn)
    initial = pulse(ntuple(d -> 0.37 * forest.roots[d] + 0.05d, D), 0.3)
    boundary = hasouter(forest) ? boundary_by_coordinates(initial) : nothing
    fill_by_coordinates!(initial, fs)
    sched = GhostSchedule(fs, ops)
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    emit(tag, "transfers", transfers(forest, sched))
    fill_ghosts!(fs, sched; boundary=boundary)
    emit(tag, "filled", digest(gathered(forest, fs.work)))

    u = statevector(fs)
    gather!(u, fs)                      # unified: the fill above wrote every copy
    dt = 0.2 * minimum_spacing(forest)
    rk4!(u, fs, sched, dt, steps, Val(D), Val(fs.G), boundary)
    emit(tag, "state", digest(gathered(forest, u)))
    emit(tag, "unified", isunified(u, fs, sched))
    scatter!(fs, u)
    fill_ghosts!(fs, sched; boundary=boundary)
    work = digest(gathered(forest, fs.work))
    emit(tag, "work", work)
    reductions(tag, fs, u)
    if control
        differs = perturbed_digest_differs(forest, fs, sched, work)
        differs === nothing || emit("#", tag, "perturbed-ghost-changes-digest", differs)
    end
    return nothing
end

# --- every centering through one fill, and the interface restriction ------

# Data that no stencil reproduces by accident: a function of the global
# leaf, the stored index and the variable alone, so it is the same at
# any rank count, written over every stored point of a block. Smooth
# data would let a wrong source or a wrong weight go unnoticed wherever
# the two interpolants agree, and would make the injection at a
# vertex-like coarse-fine face a no-op.
function pseudorandom!(fs::FieldSet{T,D}) where {T,D}
    offset = first(blockrange(fs.forest)) - 1
    for b in 1:nblocks(fs), v in 1:fs.nvars
        block = blockview(fs, b, v)
        for idx in CartesianIndices(block)
            h = hash((offset + b, Tuple(idx), v))
            block[idx] = T((h >> 11) * 0x1p-53) - T(1) / 2
        end
    end
    return fs
end

function fill_case(tag, forest::Forest{D}, centerings; G, ops,
                   relative::Bool=false) where {D}
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    mirrored = findall(d -> any(TreeAMR.reflecting_faces(forest)[d]), 1:D)
    f = (x, v) -> sum(d -> (d + v) * x[d]^2 - x[d], 1:D) + v
    for (name, C) in centerings
        parity = isempty(mirrored) ? nothing :
                 [ntuple(d -> d == first(mirrored) ? OddParity : EvenParity, D),
                  ntuple(_ -> EvenParity, D)]
        fs = FieldSet(forest, 2; G=G, centering=C, parity=parity)
        pseudorandom!(fs)
        sched = GhostSchedule(fs, ops)
        boundary = !hasouter(forest) ? nothing :
                   relative ? CellBoundary(Relative(AllVariables(x -> (f(x, 1), f(x, 2))))) :
                   boundary_by_coordinates(f)
        fill_ghosts!(fs, sched; boundary=boundary)
        emit(tag, name, "transfers", transfers(forest, sched))
        emit(tag, name, "filled", digest(gathered(forest, fs.work)))
        any(==(:vertex), C) || continue
        isched = UnifySchedule(fs)
        unify!(fs, isched)
        emit(tag, name, "interfaces", transfers(forest, isched))
        emit(tag, name, "restricted", digest(gathered(forest, fs.work)))
    end
    return nothing
end

# `unify!` on a state vector of pseudorandom copies (M22): every
# secondary takes its primary's value, through one message round where
# the primary's block is another rank's; the state, gathered, and the
# count of points that changed, which a wrong primary would change.
function unify_case(tag, forest::Forest{D}) where {D}
    for (name, C) in ("vertex" => vertexcentered(D), "face1" => facecentered(D, 1))
        fs = FieldSet(forest, 2; G=1, centering=C)
        sched = GhostSchedule(fs, OPS2)
        u = statevector(fs)
        offset = first(blockrange(forest)) - 1
        A = statearray(u, fs)
        for b in 1:nblocks(fs), v in 1:2, I in CartesianIndices(size(A)[1:D])
            A[I, v, b] = 2 * (hash((offset + b, Tuple(I), v)) / typemax(UInt64)) - 1
        end
        before = copy(u)
        unify!(u, fs, sched)
        changed = TreeAMR.allgather(forest.comm, count(u .!= before))
        emit(tag, name, "unified", digest(gathered(forest, u)), sum(changed))
    end
    return nothing
end

# --- vector-valued sets (M28) ------------------------------------------------

# Values that are not real, through every message that carries them: the
# fill's stages, `unify!` on a state, a regrid that moves blocks, and the
# points and answers of `interpolate`, whose points are real. The vector
# crosses MPI through a derived datatype, as `Float32x2` does.
payload_digest(forest, v::AbstractArray{T}) where {T} =
    digest(collect(reinterpret(floattype(T), gathered(forest, v))))

function payload_case(tag, ::Type{T}) where {T}
    forest = forest_of((3, 3), 8; periodic=(true, false),
                       reflecting=((false, false), (true, true)), centre=(1.4, 0.5))
    fs = FieldSet{T}(forest, 2; G=2, centering=vertexcentered(2),
                     parity=[(EvenParity, OddParity), (EvenParity, EvenParity)])
    reals = reinterpret(reshape, floattype(T), fs.work)
    offset = first(blockrange(forest)) - 1
    for I in CartesianIndices(reals)
        i = Base.setindex(Tuple(I), I[ndims(reals)] + offset, ndims(reals))
        reals[I] = 2 * (hash(i) / typemax(UInt64)) - 1
    end
    sched = GhostSchedule(fs, OPS4)
    fill_ghosts!(fs, sched)
    emit(tag, "filled", payload_digest(forest, fs.work))
    u = gather!(statevector(fs), fs)
    emit(tag, "filled unified", isunified(u, fs, sched))
    u .*= 2
    u[1:3:end] .*= 3
    unify!(u, fs, sched)
    emit(tag, "unified", isunified(u, fs, sched))
    emit(tag, "linf", @sprintf("%.17g", volume_weighted_norm(fs, u; p=Inf)))
    emit(tag, "sum l2", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    for (c, m) in enumerate(reinterpret(floattype(T), [total_mass(fs)]))
        emit(tag, "sum mass$c", @sprintf("%.17g", m))
    end
    r = interpolate(fs, interpolation_points_inside(101), Lagrange(4);
                    derivs=((0, 0), (1, 1)))
    emit(tag, "interpolated", payload_digest(forest, r.values))
    flags = [isodd(offset + b) ? Refine : Coarsen for b in 1:nblocks(fs)]
    emit(tag, "regridded", regrid!(forest, fs => sched; flags=flags), nleaves(forest))
    emit(tag, "transferred", payload_digest(forest, stack(b -> interiorview(fs, b),
                                                          1:nblocks(fs))))
    return nothing
end

# This rank's slice of `n` points of `[0, 3]²`.
function interpolation_points_inside(n)
    φ, ψ = (sqrt(5.0) - 1) / 2, 0.7548776662466927
    xs = [(3 * mod(j * φ, 1.0), 3 * mod(j * ψ, 1.0)) for j in 1:n]
    return xs[(RANK * n ÷ NRANKS + 1):((RANK + 1) * n ÷ NRANKS)]
end

# --- prolongation levels run as one group of stages ----------------------

# The nested mesh TreeGeneralizedHarmonic reported, small: a reflecting
# octant of 4³ roots over [0, 32]³, with the cubes [0, 16)³, [0, 8)³ and
# [0, 4)³ at levels 1, 2 and 3. Every shell is two blocks thick, so no
# level reads what the one below writes, and each rank runs the levels
# it holds as one group of stages, their messages in flight together;
# a serial run has the group without the messages.
function nested_octant_of(N)
    forest = Forest((4, 4, 4); N=N, reflecting=ntuple(_ -> (true, false), 3),
                    extents=ntuple(_ -> (0, 32), 3), comm=COMM)
    for (lvl, side) in ((0, 16), (1, 8), (2, 4))
        refine!(forest, filter(k -> level(k) == lvl &&
                                    all(e -> e[2] <= side, block_extent(forest, k)),
                               forest.leaves))
        balance!(forest)
    end
    return forest
end

function grouped_case(tag)
    forest = nested_octant_of(8)
    fill_case(tag, forest, ("vertex" => vertexcentered(3),); G=3, ops=OPS6, relative=true)
    # How the ranks grouped, which depends on the rank count: per rank,
    # the stages of its largest group, and how many of them have messages.
    fs = FieldSet(forest, 1; G=3, centering=vertexcentered(3),
                  parity=[ntuple(_ -> EvenParity, 3)])
    sched = GhostSchedule(fs, OPS6)
    largest = argmax(length, sched.stagegroups)
    staged = count(i -> sched.stages[i].remote !== nothing, largest)
    groups = TreeAMR.allgather(forest.comm,
                               (length(largest), length(largest) > 1 ? staged : 0))
    emit("#", tag, "largest groups", join(first.(groups), " "), "with messages",
         join(last.(groups), " "))
    return nothing
end

# --- element sets (M16) -----------------------------------------------------

const OPSE = Operators(family=ElementLocal)

# The prolongations a rank receives in its stages, summed over the ranks:
# an element set's are in phase 1, with the copies and restrictions, so
# that its fill is one round of messages. A function of the rank count.
function received_prolongations(forest, sched)
    n = sum(st -> st.remote === nothing ? 0 :
                  count(e -> e.key.kind === :prolong, st.remote.recvlayout),
            sched.stages; init=0)
    return sum(TreeAMR.allgather(forest.comm, n))
end

# An element set of order `P` through a fill, whose prolongations every
# rank sends and receives in the one stage of phase 1, and whose edge
# and corner ghosts keep their data; the reductions, the norm and the
# mass by the GLL quadrature; and two regrids, which read owned points
# only, fill nothing first, and conserve the mass: the first refines the
# coarsest blocks and coarsens the finest, which leaves one level, and the
# second refines the low half of the domain along x₁ and coarsens the
# rest.
function element_case(tag, forest::Forest{D}; P, parity=nothing) where {D}
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    fs = FieldSet(forest, 2; G=1, centering=elementcentered(D), P=P, parity=parity)
    f = (x, v) -> sum(d -> (d + v) * x[d]^2 - x[d], 1:D) + v
    boundary = hasouter(forest) ? boundary_by_coordinates(f) : nothing
    pseudorandom!(fs)
    sched = GhostSchedule(fs, OPSE)
    fill_ghosts!(fs, sched; boundary=boundary)
    emit(tag, "transfers", transfers(forest, sched), "stages", length(sched.stages))
    emit("#", tag, "prolongations received", received_prolongations(forest, sched))
    emit(tag, "filled", digest(gathered(forest, fs.work)))
    u = statevector(fs)
    gather!(u, fs)
    reductions(tag, fs, u)
    conserved = true
    for cycle in 1:2
        offset = first(blockrange(forest)) - 1
        lmax = maxlevel(forest)
        flags = map(1:nblocks(fs)) do b
            k = forest.leaves[offset + b]
            cycle == 2 && return sum(block_extent(forest, k)[1]) < forest.roots[1] ?
                                 Refine : Coarsen
            return level(k) == 0 ? Refine : level(k) == lmax ? Coarsen : Keep
        end
        before = total_mass(fs, 1)
        regridded("$tag.$cycle", forest, (fs => sched,); flags=flags, boundary=boundary)
        after = total_mass(fs, 1)
        conserved &= abs(after - before) <= 1e-13 * abs(before)
        emit("$tag.$cycle", "sum mass", @sprintf("%.17g", after))
        sched = GhostSchedule(fs, OPSE)
        fill_ghosts!(fs, sched; boundary=boundary)
        emit("$tag.$cycle", "filled", digest(gathered(forest, fs.work)))
        u = statevector(fs)
        gather!(u, fs)
        emit("$tag.$cycle", "sum l2", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    end
    emit(tag, "conserved", conserved)
    return nothing
end

# --- Burgers' equation with the interface fixup, as in thread_workload.jl --

@kernel function flux_kernel!(flux, @Const(work), ::Val{D}, ::Val{GU}, ::Val{GF},
                              ::Val{d}) where {D,GU,GF,d}
    I = @index(Global, NTuple)
    b = I[D + 1]
    c = ntuple(e -> I[e] + GU[e], Val(D))
    m1 = Base.setindex(c, c[d] - 1, d)
    m2 = Base.setindex(c, c[d] - 2, d)
    p1 = Base.setindex(c, c[d] + 1, d)
    um2 = work[m2..., 1, b]
    um1 = work[m1..., 1, b]
    u0 = work[c..., 1, b]
    up1 = work[p1..., 1, b]
    uL = um1 + minmod(um1 - um2, u0 - um1) / 2
    uR = u0 - minmod(u0 - um1, up1 - u0) / 2
    a = max(abs(uL), abs(uR))
    flux[ntuple(e -> I[e] + GF[e], Val(D))..., 1, b] =
        (uL * uL / 2 + uR * uR / 2 - a * (uR - uL)) / 2
end

@inline function minmod(back, forw)
    z = zero(back)
    back * forw <= z && return z
    return abs(back) < abs(forw) ? back : forw
end

@kernel function divergence_kernel!(du, fluxes, @Const(spacings), ::Val{D},
                                    ::Val{GF}) where {D,GF}
    I = @index(Global, NTuple)
    b = I[D + 1]
    c = ntuple(e -> I[e] + GF[e], Val(D))
    acc = zero(eltype(du))
    for d in 1:D
        hi = Base.setindex(c, c[d] + 1, d)
        acc += fluxes[d][hi..., 1, b] - fluxes[d][c..., 1, b]
    end
    du[ntuple(e -> I[e], Val(D))..., 1, b] = -acc / spacings[b]
end

function burgers_rhs!(du, u, state, fluxes, sched, ischeds, spacings, ::Val{D},
                      ::Val{GU}, ::Val{GF}) where {D,GU,GF}
    scatter!(state, u)
    fill_ghosts!(state, sched)
    ntuple(Val(D)) do d
        map_blocks!(flux_kernel!, fluxes[d], fluxes[d].work, state.work, Val(D),
                    Val(GU), Val(GF), Val(d))
        unify!(fluxes[d], ischeds[d])
        nothing
    end
    map_blocks!(divergence_kernel!, state, statearray(du, state),
                map(f -> f.work, fluxes), spacings, Val(D), Val(GF))
    unify!(du, state, sched)
    return du
end

function burgers_case(tag, forest::Forest{D}; G, ops, steps) where {D}
    state = FieldSet(forest, 1; G=G)
    R = forest.roots[1]                 # not `forest`: `initial` runs in a kernel (M18)
    initial = (x, v) -> 1.0 + 0.5 * tanh(sin(2π * sum(x) / R) / 0.1)
    fill_by_coordinates!(initial, state)
    sched = GhostSchedule(state, ops)
    fluxes = ntuple(d -> FieldSet(forest, 1; G=0, centering=facecentered(D, d)), D)
    ischeds = ntuple(d -> UnifySchedule(fluxes[d]), D)
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    emit(tag, "transfers", transfers(forest, sched))
    for d in 1:D
        emit(tag, "interfaces$d", transfers(forest, ischeds[d]))
    end

    u = statevector(state)
    gather!(u, state)
    mass0 = total_mass(state, 1)
    spacings = block_spacings(forest)
    dt = 0.2 * minimum_spacing(forest) / (D * 1.5)
    args = (state, fluxes, sched, ischeds, spacings, Val(D), Val(state.G),
            Val(first(fluxes).G))
    k, u1, u2 = (similar(u) for _ in 1:3)
    for _ in 1:steps
        burgers_rhs!(k, u, args...)
        @. u1 = u + dt * k
        burgers_rhs!(k, u1, args...)
        @. u2 = (3 * u + u1 + dt * k) / 4
        burgers_rhs!(k, u2, args...)
        @. u = (u + 2 * (u2 + dt * k)) / 3
    end
    emit(tag, "state", digest(gathered(forest, u)))
    emit(tag, "unified", isunified(u, state, sched))
    # The fluxes of the final state, after the fixup, ghosts and all.
    burgers_rhs!(k, u, args...)
    for d in 1:D
        emit(tag, "flux$d", digest(gathered(forest, fluxes[d].work)))
    end
    scatter!(state, u)
    reductions(tag, state, u)
    mass = total_mass(state, 1)
    emit(tag, "conserved", abs(mass - mass0) <= 1e-13 * abs(mass0))
    return nothing
end

# --- regridding (step 4 of M7) ---------------------------------------------

# How a regrid moved blocks between ranks, from the leaves before and
# after: kept blocks whose owner rose and fell, and coarsened blocks
# whose `2^D` children had more than one owner. A function of the rank
# count, so it goes on `#` lines.
function migration(forest::Forest{D}, old, new) where {D}
    P = NRANKS
    owner(n, i) = TreeAMR.equalsplit_part(n, P, i) - 1
    oldindex = Dict(k => i for (i, k) in enumerate(old))
    up, down, straddling = 0, 0, 0
    for (j, k) in enumerate(new)
        i = get(oldindex, k, nothing)
        if i !== nothing
            up += owner(length(new), j) > owner(length(old), i)
            down += owner(length(new), j) < owner(length(old), i)
        elseif level(k) < TreeAMR.MAX_LEVEL &&
               all(c -> haskey(oldindex, c), TreeAMR.childkeys(k))
            owners = Set(owner(length(old), oldindex[c]) for c in TreeAMR.childkeys(k))
            straddling += length(owners) > 1
        end
    end
    return up, down, straddling
end

# A regrid of every pair, followed by the digests that do not depend on
# the rank count — the leaves, and each field set's arrays as the
# transfer left them, ghosts zero — and the `#` line that does.
function regridded(tag, forest, pairs; flags, buffer=0, boundary=nothing)
    old = copy(forest.leaves)
    changed = regrid!(forest, pairs; flags=flags, buffer=buffer, boundary=boundary)
    emit(tag, "regrid", changed, nleaves(forest), maxlevel(forest),
         digest(string(forest.leaves)))
    for (i, (fs, sched)) in enumerate(pairs)
        sched === nothing && continue
        if fs isa RotationPair                      # both members (M12)
            emit(tag, "transferred$i", digest(gathered(forest, fs.a.work)),
                 digest(gathered(forest, fs.b.work)))
        else
            emit(tag, "transferred$i", digest(gathered(forest, fs.work)))
        end
    end
    up, down, straddling = migration(forest, old, forest.leaves)
    emit("#", tag, "migrated", up, "up", down, "down", straddling, "straddling")
    return changed
end

# The tracked pulse: a right-moving Gaussian, vertex-centered, against
# outer faces with the hook, refined where it is large through
# `firing_boxes` (local) and regridded between RK4 steps.
pulse_fires(work, idx, b, x) = abs(work[idx..., 1, b]) > 0.2

function moving_pulse(x0, σ)
    return (x, v) -> begin
        g = exp(-sum(d -> (x[d] - x0[d])^2, 1:length(x)) / (2σ^2))
        v == 1 ? g : (x[1] - x0[1]) / σ^2 * g
    end
end

function pulse_flags(fs, lmax)
    return map(enumerate(firing_boxes(pulse_fires, fs))) do (b, (n, box))
        k = blockkey(fs, b)
        n == 0 && return level(k) > 0 ? Coarsen : Keep
        return level(k) < lmax ? (Refine, box) : (Keep, box)
    end
end

function tracked_pulse_case(tag; cycles, steps)
    forest = forest_of((4, 3), 8)
    D = 2
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(D))
    initial = moving_pulse((1.3, 1.4), 0.35)
    boundary = boundary_by_coordinates(initial)
    fill_by_coordinates!(initial, fs)
    sched = GhostSchedule(fs, OPS4)
    for cycle in 1:cycles
        fill_ghosts!(fs, sched; boundary=boundary)
        regridded("$tag.$cycle", forest, (fs => sched,); flags=pulse_flags(fs, 2),
                  buffer=2, boundary=boundary)
        sched = GhostSchedule(fs, OPS4)
        # The regrid recipe: rebuild, fill, gather, which leaves the state
        # unified.
        fill_ghosts!(fs, sched; boundary=boundary)
        u = statevector(fs)
        gather!(u, fs)
        rk4!(u, fs, sched, 0.2 * minimum_spacing(forest), steps, Val(D), Val(fs.G),
             boundary)
        emit("$tag.$cycle", "state", digest(gathered(forest, u)))
        emit("$tag.$cycle", "unified", isunified(u, fs, sched))
        scatter!(fs, u)
        emit("$tag.$cycle", "sum l2", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    end
    return nothing
end

# Burgers' shock through regrid cycles, with the fixup: conservative
# operators, so the regrid conserves mass as the steps do, and the flux
# sets are only resized (`fs => nothing`).
function burgers_fires(work, idx, b, x)
    m = 0.0
    for d in 1:length(idx)
        hi = Base.setindex(idx, idx[d] + 1, d)
        lo = Base.setindex(idx, idx[d] - 1, d)
        m = max(m, abs(work[hi..., 1, b] - work[lo..., 1, b]))
    end
    return m > 0.25
end

function burgers_regrid_case(tag; cycles, steps)
    D = 2
    forest = forest_of((4, 4), 8; periodic=(true, true))
    state = FieldSet(forest, 1; G=2)
    initial = (x, v) -> 1.0 + 0.5 * tanh((sin(π * x[1] / 2) + 0.3 * sin(π * x[2] / 2)) / 0.1)
    fill_by_coordinates!(initial, state)
    fluxes = ntuple(d -> FieldSet(forest, 1; G=0, centering=facecentered(D, d)), D)
    mass0 = total_mass(state, 1)
    conserved = true
    sched = GhostSchedule(state, OPSC)
    for cycle in 1:cycles
        fill_ghosts!(state, sched)
        flags = map(enumerate(firing_boxes(burgers_fires, state))) do (b, (n, box))
            k = blockkey(state, b)
            n == 0 && return level(k) > 0 ? Coarsen : Keep
            return level(k) < 2 ? (Refine, box) : (Keep, box)
        end
        before = total_mass(state, 1)
        pairs = (state => sched, map(f -> f => nothing, fluxes)...)
        regridded("$tag.$cycle", forest, pairs; flags=flags, buffer=3)
        after = total_mass(state, 1)
        conserved &= abs(after - before) <= 1e-13 * abs(before)
        sched = GhostSchedule(state, OPSC)
        ischeds = ntuple(d -> UnifySchedule(fluxes[d]), D)
        u = statevector(state)
        gather!(u, state)
        spacings = block_spacings(forest)
        dt = 0.2 * minimum_spacing(forest) / (D * 1.5)
        args = (state, fluxes, sched, ischeds, spacings, Val(D), Val(state.G),
                Val(first(fluxes).G))
        k, u1, u2 = (similar(u) for _ in 1:3)
        for _ in 1:steps
            burgers_rhs!(k, u, args...)
            @. u1 = u + dt * k
            burgers_rhs!(k, u1, args...)
            @. u2 = (3 * u + u1 + dt * k) / 4
            burgers_rhs!(k, u2, args...)
            @. u = (u + 2 * (u2 + dt * k)) / 3
        end
        scatter!(state, u)
        emit("$tag.$cycle", "state", digest(gathered(forest, u)))
        emit("$tag.$cycle", "unified", isunified(u, state, sched))
        emit("$tag.$cycle", "sum mass", @sprintf("%.17g", total_mass(state, 1)))
    end
    mass = total_mass(state, 1)
    emit(tag, "conserved", conserved && abs(mass - mass0) <= 1e-13 * abs(mass0))
    return nothing
end

# The initial-data cycle from a single leaf, so that at three ranks two
# start without blocks: once with the host flag callback, vertex-
# centered, and once with a flag vector from `firing_boxes`,
# cell-centered.
function adapt_case(tag)
    D = 2
    ring = (x, v) -> tanh((sqrt((x[1] - 0.45)^2 + (x[2] - 0.55)^2) - 0.25) / 0.05) + v
    forest = forest_of((1, 1), 8)
    fs = FieldSet(forest, 1; G=1, centering=vertexcentered(D))
    flag = (b, k) -> begin
        ext = block_extent(forest, k)
        c = ntuple(d -> (ext[d][1] + ext[d][2]) / 2, D)
        r = sqrt((c[1] - 0.45)^2 + (c[2] - 0.55)^2)
        abs(r - 0.25) < 0.75 / 2^level(k) && level(k) < 3 ? Refine : Keep
    end
    sched, passes, converged = adapt_to_initial_data!(fs, OPS2; initial=ring, flag=flag,
                                                      boundary=boundary_by_coordinates(ring))
    emit(tag, "flag", passes, converged, nleaves(forest), maxlevel(forest),
         digest(string(forest.leaves)), digest(gathered(forest, fs.work)))

    forest = forest_of((1, 1), 8)
    fs = FieldSet(forest, 1; G=2)
    fires(work, idx, b, x) = abs(work[idx..., 1, b]) < 0.9
    flags = fs -> map(enumerate(firing_boxes(fires, fs))) do (b, (n, box))
        n == 0 && return Keep
        return level(blockkey(fs, b)) < 3 ? (Refine, box) : (Keep, box)
    end
    sched, passes, converged = adapt_to_initial_data!(fs, OPS4; initial=ring, flags=flags,
                                                      buffer=2,
                                                      boundary=boundary_by_coordinates(ring))
    emit(tag, "flags", passes, converged, nleaves(forest), maxlevel(forest),
         digest(string(forest.leaves)), digest(gathered(forest, fs.work)))
    return nothing
end

# Blocks moving between ranks in both directions, and coarsenings whose
# siblings had different owners, over several field sets of different
# variable counts, ghost widths and centerings at once. 2×2 roots with
# three of them refined are 13 leaves, so at 2, 3 and 4 ranks a sibling
# group straddles a rank boundary; refining the first blocks of a
# uniform mesh moves every later block up the ranks, and coarsening them
# again moves them back. In another element type (`full = false`) only
# the cell-centered set over the 13 leaves, whose kernels are what each
# element type compiles anew.
function moving_blocks_case(tag, ::Type{T}; full=true) where {T}
    D = 2
    sets(forest) = full ?
                   (FieldSet{T}(forest, 2; G=2) => OPS4,
                    FieldSet{T}(forest, 1; G=1, centering=vertexcentered(D)) => OPS2,
                    FieldSet{T}(forest, 3; G=2, centering=facecentered(D, 2)) => OPS4) :
                   (FieldSet{T}(forest, 2; G=2) => OPS4,)
    first_blocks(forest, n, flag) = begin
        offset = first(blockrange(forest)) - 1
        RegridFlag[offset + b <= n ? flag : Keep for b in 1:length(blockrange(forest))]
    end
    for (shape, refined) in (full ? (((4, 4), 2), ((2, 2), 3)) : (((2, 2), 3),))
        forest = forest_of(shape, 8; periodic=(true, true))
        made = sets(forest)
        fss = map(first, made)
        foreach(pseudorandom!, fss)
        scheds() = map(p -> GhostSchedule(p.first, p.second), made)
        name = "$tag$(shape[1])"
        pairs = map(=>, fss, scheds())
        regridded("$name.refine", forest, pairs; flags=first_blocks(forest, refined, Refine))
        # Every child of the refined roots asks to coarsen.
        offset = first(blockrange(forest)) - 1
        flags = RegridFlag[level(forest.leaves[offset + b]) > 0 ? Coarsen : Keep
                           for b in 1:length(blockrange(forest))]
        pairs = map(=>, fss, scheds())
        foreach(p -> fill_ghosts!(p...), pairs)
        emit(name, "filled", join((digest(gathered(forest, fs.work)) for fs in fss), " "))
        regridded("$name.coarsen", forest, pairs; flags=flags)
        # Nothing asked for: no change, on every rank.
        pairs = map(=>, fss, scheds())
        emit(name, "unchanged",
             regrid!(forest, pairs; flags=fill(Keep, length(blockrange(forest)))))
    end
    return nothing
end

# --- point interpolation (step 5 of M7) ------------------------------------

# A global list of points, the same at any rank count, of which rank `r`
# queries a contiguous slice — unevenly, rank 1 none — so that gathering
# the answers in rank order gives them in global order. The points cover
# the domain and run half a period beyond the periodic dimension and
# beyond the reflecting wall, so they are wrapped and mirrored, and
# nearly every one lives on another rank than the one that asks.
function interpolation_points(n)
    φ = (sqrt(5.0) - 1) / 2
    xs = [(-1.5 + 6.0 * mod(j * φ, 1.0), -1.5 + 4.5 * mod(j * φ^2, 1.0)) for j in 1:n]
    weights = [(2, 0, 5, 1, 3)[r % 5 + 1] for r in 0:(NRANKS - 1)]
    cuts = [0; round.(Int, n .* cumsum(weights) ./ sum(weights))]
    return xs[(cuts[RANK + 1] + 1):cuts[RANK + 2]]
end

function interpolate_case(tag)
    D = 2
    forest = forest_of((3, 3), 8; periodic=(true, false),
                       reflecting=((false, false), (true, false)), centre=(1.4, 0.5))
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    parity = [(EvenParity, OddParity), (EvenParity, EvenParity)]
    xs = interpolation_points(301)
    for T in (Float64, Float32x2)
        fs = FieldSet{T}(forest, 2; G=2, parity=parity)
        pseudorandom!(fs)
        f = (x, v) -> v + x[1] / 7 + x[2]^2 / 5
        fill_ghosts!(fs, GhostSchedule(fs, OPS4); boundary=boundary_by_coordinates(f))
        name = "$tag." * (T === Float64 ? "F64" : "F32x2")
        if T === Float64
            r = interpolate(fs, xs, Lagrange(4);
                            derivs=((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)),
                            vars=[2, 1], exclude=Ellipsoid((1.4, 0.5), (0.4, 0.3)))
            flags = gathered(forest, r.excluded)
            emit(name, "excluded", count(flags), digest(reinterpret(UInt8, flags)))
            emit(name, "derivatives", digest(gathered(forest, r.values)))
        end
        r = interpolate(fs, xs, Lagrange(4))
        emit(name, "values", length(gathered(forest, r.excluded)),
             digest(gathered(forest, r.values)))
    end
    return nothing
end

# --- located batches (M19) ---------------------------------------------------

# A polar atlas on `annulus_of`'s four patches of `(2, 2)` roots: patch `p`
# covers the angles `[(p − 1)π/2, pπ/2]`, its `ξ₁ ∈ [0, 2]` the angle and
# `ξ₂ ∈ [0, 2]` twice the radius beyond 1. The hole and beyond the rim are
# in no patch.
struct RingAtlas end
function TreeAMR.chart_locate(::RingAtlas, x)
    r = hypot(x[1], x[2])
    1 <= r <= 2 || return nothing
    s = 4 * mod(atan(x[2], x[1]), 2π) / π
    p = clamp(floor(Int, s / 2) + 1, 1, 4)
    return ((clamp(s - 2(p - 1), 0.0, 2.0), 2(r - 1)), p)
end
function TreeAMR.chart_map(::RingAtlas, ξ, p)
    θ = π / 4 * (2(p - 1) + ξ[1])
    r = 1 + ξ[2] / 2
    return (r * cos(θ), r * sin(θ))
end
function TreeAMR.chart_jacobian(::RingAtlas, ξ, p)
    θ = π / 4 * (2(p - 1) + ξ[1])
    r = 1 + ξ[2] / 2
    return ((-r * sin(θ) * π / 4, cos(θ) / 2), (r * cos(θ) * π / 4, sin(θ) / 2))
end

# Physical points over the annulus's bounding box, its hole and corners
# included, located once through the atlas and routed to the owners of
# their blocks, then evaluated with physical gradients and an excluded
# region; PatchPoints in chart coordinates in every patch; and the element lattice,
# which every rank evaluates alone. Each rank asks for its own uneven
# slice, so the values gathered in rank order are the serial ones.
function located_case(tag)
    forest = annulus_of(8)
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    fs = FieldSet(forest, 2; G=1, centering=elementcentered(2), P=3)
    pseudorandom!(fs)
    # Two incommensurate steps: `φ²` would put the points on a line, since
    # `φ² = 1 − φ`.
    φ, ψ = (sqrt(5.0) - 1) / 2, 0.7548776662466927
    all_xs = [(-2.2 + 4.4 * mod(j * φ, 1.0), -2.2 + 4.4 * mod(j * ψ, 1.0)) for j in 1:211]
    weights = [(2, 0, 5, 1, 3)[r % 5 + 1] for r in 0:(NRANKS - 1)]
    cuts = [0; round.(Int, length(all_xs) .* cumsum(weights) ./ sum(weights))]
    mine = (cuts[RANK + 1] + 1):cuts[RANK + 2]
    pts = locate(forest, all_xs[mine]; atlas=RingAtlas(), outside=:mark)
    r = interpolate(fs, pts, ElementPolynomial(); derivs=((0, 0), (1, 0), (0, 1)),
                    exclude=Ellipsoid((1.2, 0.4), (0.4, 0.3)))
    inside = gathered(forest, r.inside)
    emit(tag, "inside", count(inside), digest(reinterpret(UInt8, inside)))
    flags = gathered(forest, r.excluded)
    emit(tag, "excluded", count(flags), digest(reinterpret(UInt8, flags)))
    emit(tag, "physical", digest(gathered(forest, r.values)))
    emit(tag, "positions",
         digest(reinterpret(UInt8, gathered(forest, collect(Iterators.flatten(
             positions(pts)))))))
    qs = [PatchPoint((2 * mod(j * φ, 1.0), 2 * mod(j * ψ, 1.0)), 1 + j % 4)
          for j in 1:97]
    q = interpolate(fs, qs[RANK == 0 ? (1:97) : (1:0)], ElementPolynomial();
                    derivs=((0, 0), (1, 1)))
    emit(tag, "chart", digest(gathered(forest, q.values)))
    lat = interpolate(fs, element_lattice(fs, 2), ElementPolynomial())
    emit(tag, "lattice", length(gathered(forest, lat.inside)),
         digest(gathered(forest, lat.values)))
    return nothing
end

# --- ranks without blocks ---------------------------------------------------

# Two leaves, so that at three ranks one rank holds no block, through
# every operation an application makes on it: the all-variables forms of
# the fill and the boundary hook, the wave equation, the interface
# restriction, interpolation, regrids that give the empty rank blocks
# and take them away again, and the initial-data cycle. A
# step that assumed a rank has a block 1 throws there while the others
# wait, which `main` turns into an abort: the all-variables hook's length
# check did, until it was guarded in 0.1.6.
const EMPTY_PARITY = [(OddParity, EvenParity), (EvenParity, EvenParity)]
const EMPTY_DATA = AllVariables(x -> (sin(2x[1]) + x[2] / 3, x[1] * x[2] - 1))
const EMPTY_HOOK = CellBoundary(AllVariables((x, δ) -> EMPTY_DATA.f(x)))

function empty_rank_case(tag)
    D = 2
    forest = forest_of((2, 1), 8; reflecting=((true, false), (false, false)))
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    empties() = count(iszero, TreeAMR.allgather(forest.comm, length(blockrange(forest))))
    emit("#", tag, "empty ranks", empties())
    fs = FieldSet(forest, 2; G=2, parity=EMPTY_PARITY)
    fill_by_coordinates!(EMPTY_DATA, fs)
    sched = GhostSchedule(fs, OPS4)
    fill_ghosts!(fs, sched; boundary=EMPTY_HOOK)
    emit(tag, "filled", digest(gathered(forest, fs.work)))
    u = statevector(fs)
    gather!(u, fs)
    rk4!(u, fs, sched, 0.2 * minimum_spacing(forest), 3, Val(D), Val(fs.G), EMPTY_HOOK)
    emit(tag, "state", digest(gathered(forest, u)))
    emit(tag, "unified", isunified(u, fs, sched))
    scatter!(fs, u)
    reductions(tag, fs, u)

    vfs = FieldSet(forest, 2; G=0, centering=vertexcentered(D), parity=EMPTY_PARITY)
    pseudorandom!(vfs)
    unify!(vfs, UnifySchedule(vfs))
    emit(tag, "restricted", digest(gathered(forest, vfs.work)))

    # Rank 0 asks for every point, beyond the wall too; the others for none.
    fill_ghosts!(fs, sched; boundary=EMPTY_HOOK)
    pts = [(-0.4 + 2.35 * mod(j * 0.618034, 1.0), 0.97 * mod(j * 0.381966, 1.0))
           for j in 1:23]
    r = interpolate(fs, RANK == 0 ? pts : similar(pts, 0), Lagrange(4);
                    derivs=((0, 0), (1, 0)))
    emit(tag, "interpolated", digest(gathered(forest, r.values)))

    # Refined, every rank has blocks; coarsened again, the third has none.
    regridded("$tag.refine", forest, (fs => sched, vfs => nothing);
              flags=fill(Refine, length(blockrange(forest))), boundary=EMPTY_HOOK)
    sched = GhostSchedule(fs, OPS4)
    fill_ghosts!(fs, sched; boundary=EMPTY_HOOK)
    emit(tag, "refined", digest(gathered(forest, fs.work)))
    regridded("$tag.coarsen", forest, (fs => sched,);
              flags=fill(Coarsen, length(blockrange(forest))), boundary=EMPTY_HOOK)
    sched = GhostSchedule(fs, OPS4)
    fill_ghosts!(fs, sched; boundary=EMPTY_HOOK)
    emit(tag, "coarsened", digest(gathered(forest, fs.work)))
    emit("#", tag, "empty ranks after the regrids", empties())

    # The initial-data cycle from the two leaves, in both callback forms.
    for (name, initial) in (("all", EMPTY_DATA), ("each", (x, v) -> EMPTY_DATA.f(x)[v]))
        forest = forest_of((2, 1), 8; reflecting=((true, false), (false, false)))
        fs = FieldSet(forest, 2; G=2, parity=EMPTY_PARITY)
        _, passes, converged = adapt_to_initial_data!(
            fs, OPS4; initial=initial, boundary=EMPTY_HOOK,
            flag=(b, k) -> level(k) < 1 && block_extent(forest, k)[1][1] < 0.5 ?
                           Refine : Keep)
        emit(tag, "adapted", name, passes, converged, nleaves(forest),
             digest(gathered(forest, fs.work)))
    end
    return nothing
end

# --- rotating seams (M12) ---------------------------------------------------

# A quadrant `[0, 3]^2` with a rotating seam, refined at the axis and the
# seam, through every operation: the fill of a set that turns into itself
# — a scalar and a vector, cell-centered — and of a `RotationPair` of
# face-centered sets, `(B_1, F_1)` and `(F_2, B_2)`, whose stages are
# merged and share their tags; a regrid of both, the pair filled as a pair
# before its transfer; interpolation over the whole plane, three quarters
# of the points turned back across the seam. Each
# set has a variable that is zero everywhere, the vector's `v_2` and each
# member's second, so the turned ghosts hold `−0`, which a pack that
# applied the sign would turn into `+0`; the digests are of the bytes.
const QUAD_DATA = (x, v) -> v + x[1] / 7 - x[2]^2 / 5 + x[1] * x[2] / 11
const QUAD_HOOK = boundary_by_coordinates(QUAD_DATA)

# The rotated transfers this rank receives from another, summed over the
# ranks: none serially, some wherever the seam's transfers cross ranks.
function rotated_received(forest, scheds...)
    mine = sum(scheds) do sched
        sum(st -> st.remote === nothing ? 0 :
                  count(e -> e.key.orientation != 0, st.remote.recvlayout),
            sched.stages; init=0)
    end
    return sum(TreeAMR.allgather(forest.comm, mine))
end

# Pseudorandom data with variable `zero` set to zero, ghosts included.
function quad_data!(fs, zero)
    pseudorandom!(fs)
    for b in 1:nblocks(fs)
        blockview(fs, b, zero) .= 0
    end
    return fs
end

negzeros(forest, fs) = count(x -> iszero(x) && signbit(x), gathered(forest, fs.work))

function quad_sets(forest)
    fs = FieldSet(forest, 3; G=2, rotation=(1, -3, 2))
    a = FieldSet(forest, 2; G=2, centering=facecentered(2, 1), rotation=(-2, -1))
    b = FieldSet(forest, 2; G=2, centering=facecentered(2, 2), rotation=(2, 1))
    return fs, RotationPair(a, b)
end

function quad_fill!(forest, fs, pair)
    sched = GhostSchedule(fs, OPS4)
    pscheds = (GhostSchedule(pair.a, OPS4), GhostSchedule(pair.b, OPS4))
    fill_ghosts!(fs, sched; boundary=QUAD_HOOK)
    fill_ghosts!(pair, pscheds; boundary=QUAD_HOOK)
    return sched, pscheds
end

quad_digests(forest, fs, pair) =
    (digest(gathered(forest, fs.work)), digest(gathered(forest, pair.a.work)),
     digest(gathered(forest, pair.b.work)))

# A global list of points over `[-2.9, 2.9]^2`, three quarters of them
# beyond the seam, of which rank `r` queries its slice as in
# `interpolation_points`. (Not `φ` and `φ²` as there: their fractional
# parts sum to one, which would put every point on one diagonal.)
seam_points_all(n) = [(-2.9 + 5.8 * mod(j * (sqrt(5.0) - 1) / 2, 1.0),
                       -2.9 + 5.8 * mod(j * (sqrt(2.0) - 1), 1.0)) for j in 1:n]

function seam_points(n)
    xs = seam_points_all(n)
    weights = [(2, 0, 5, 1, 3)[r % 5 + 1] for r in 0:(NRANKS - 1)]
    cuts = [0; round.(Int, n .* cumsum(weights) ./ sum(weights))]
    return xs[(cuts[RANK + 1] + 1):cuts[RANK + 2]]
end

function rotating_case(tag)
    forest = forest_of((3, 3), 8; rotating=(1, 2), centre=(0.4, 0.5))
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    fs, pair = quad_sets(forest)
    quad_data!(fs, 3)
    quad_data!(pair.a, 2)
    quad_data!(pair.b, 2)
    sched, pscheds = quad_fill!(forest, fs, pair)
    emit(tag, "transfers", transfers(forest, sched), transfers(forest, pscheds[1]),
         transfers(forest, pscheds[2]))
    emit(tag, "filled", quad_digests(forest, fs, pair)...)
    emit(tag, "negzero", negzeros(forest, fs), negzeros(forest, pair.a),
         negzeros(forest, pair.b))
    emit("#", tag, "rotated received", rotated_received(forest, sched, pscheds...))

    # Refine along the low face of the first dimension, which conformity
    # carries to the low face of the second, and coarsen the finest
    # blocks off the seam.
    flags = map(1:nblocks(fs)) do b
        k = blockkey(fs, b)
        ext = block_extent(forest, k)
        onseam = ext[1][1] == 0 || ext[2][1] == 0
        level(k) < 2 && ext[1][1] == 0 && ext[2][1] < 2 ? Refine :
        level(k) == 2 && !onseam ? Coarsen : Keep
    end
    regridded("$tag.regrid", forest, (fs => sched, pair => pscheds); flags=flags,
              boundary=QUAD_HOOK)
    sched, pscheds = quad_fill!(forest, fs, pair)
    emit(tag, "refilled", quad_digests(forest, fs, pair)...)

    xs = seam_points(257)
    r = interpolate(fs, xs, Lagrange(4); derivs=((0, 0), (1, 0), (0, 1)), vars=[2, 3, 1])
    emit(tag, "interpolated", length(gathered(forest, r.excluded)),
         count(x -> x[1] < 0 || x[2] < 0, seam_points_all(257)),
         digest(gathered(forest, r.values)))
    return nothing
end

# The quadrant wave, as `wave_case` runs it, on a single leaf at the axis
# — its own neighbor across the seam three times over — so that at two
# and three ranks only one rank has a block: the fill, the wave, a pair's
# fill, interpolation beyond the seam from rank 0 alone, regrids that
# give every rank blocks and take them away again.
function rotating_empty_case(tag)
    forest = Forest((1, 1); N=8, rotating=(1, 2), comm=COMM)
    empties() = count(iszero, TreeAMR.allgather(forest.comm, length(blockrange(forest))))
    emit("#", tag, "empty ranks", empties())
    fs = FieldSet(forest, 2; G=2, centering=vertexcentered(2), rotation=(1, 2))
    fill_by_coordinates!(QUAD_DATA, fs)
    sched = GhostSchedule(fs, OPS4)
    fill_ghosts!(fs, sched; boundary=QUAD_HOOK)
    emit(tag, "filled", digest(gathered(forest, fs.work)))
    u = statevector(fs)
    gather!(u, fs)
    rk4!(u, fs, sched, 0.2 * minimum_spacing(forest), 3, Val(2), Val(fs.G), QUAD_HOOK)
    emit(tag, "state", digest(gathered(forest, u)))
    emit(tag, "unified", isunified(u, fs, sched))
    scatter!(fs, u)
    reductions(tag, fs, u)
    _, pair = quad_sets(forest)
    fill_by_coordinates!(QUAD_DATA, pair.a)
    fill_by_coordinates!(QUAD_DATA, pair.b)
    pscheds = (GhostSchedule(pair.a, OPS4), GhostSchedule(pair.b, OPS4))
    fill_ghosts!(pair, pscheds; boundary=QUAD_HOOK)
    emit(tag, "pair", digest(gathered(forest, pair.a.work)),
         digest(gathered(forest, pair.b.work)))
    fill_ghosts!(fs, sched; boundary=QUAD_HOOK)
    pts = [(-0.95 + 1.9 * mod(j * 0.618034, 1.0), -0.95 + 1.9 * mod(j * 0.381966, 1.0))
           for j in 1:19]
    r = interpolate(fs, RANK == 0 ? pts : similar(pts, 0), Lagrange(4);
                    derivs=((0, 0), (0, 1)))
    emit(tag, "interpolated", digest(gathered(forest, r.values)))
    regridded("$tag.refine", forest, (fs => sched, pair => pscheds);
              flags=fill(Refine, length(blockrange(forest))), boundary=QUAD_HOOK)
    emit("#", tag, "empty ranks after refining", empties())
    sched = GhostSchedule(fs, OPS4)
    pscheds = (GhostSchedule(pair.a, OPS4), GhostSchedule(pair.b, OPS4))
    regridded("$tag.coarsen", forest, (fs => sched, pair => pscheds);
              flags=fill(Coarsen, length(blockrange(forest))), boundary=QUAD_HOOK)
    emit("#", tag, "empty ranks after coarsening", empties())
    return nothing
end

# --- half-turn seams (M14) -------------------------------------------------

# A half plane `[0, 2] × [0, 4]` with a half-turn seam on the low face of
# the first dimension, the axis at `y = 2`, refined beside the seam above
# the axis, so that conformity refines its image below: the fill of a
# cell-centered scalar and vector and of a vertex-centered one, whose
# seam slab is partitioned one plane up; a regrid of both; and
# interpolation over the whole plane, about half of the points turned
# back across the seam. The vector's second component is zero
# everywhere, so the turned ghosts hold `−0`.
function halfturn_fill!(fs)
    sched = GhostSchedule(fs, OPS4)
    fill_ghosts!(fs, sched; boundary=QUAD_HOOK)
    return sched
end

function halfturn_case(tag)
    forest = forest_of((2, 4), 8; halfturn=(1, 2), centre=(0.4, 2.9))
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    fc = FieldSet(forest, 3; G=2, halfturn=(1, -2, -3))
    fv = FieldSet(forest, 3; G=2, centering=vertexcentered(2), halfturn=(1, -2, -3))
    quad_data!(fc, 3)
    quad_data!(fv, 3)
    sc, sv = halfturn_fill!(fc), halfturn_fill!(fv)
    emit(tag, "transfers", transfers(forest, sc), transfers(forest, sv))
    emit(tag, "filled", digest(gathered(forest, fc.work)), digest(gathered(forest, fv.work)))
    emit(tag, "negzero", negzeros(forest, fc), negzeros(forest, fv))
    emit("#", tag, "rotated received", rotated_received(forest, sc, sv))

    # Refine along the seam below the axis, which conformity carries above
    # it, and coarsen the finest blocks off the seam.
    flags = map(1:nblocks(fc)) do b
        k = blockkey(fc, b)
        ext = block_extent(forest, k)
        level(k) < 2 && ext[1][1] == 0 && 1 <= ext[2][1] < 2 ? Refine :
        level(k) == 2 && ext[1][1] != 0 ? Coarsen : Keep
    end
    regridded("$tag.regrid", forest, (fc => sc, fv => sv); flags=flags, boundary=QUAD_HOOK)
    sc, sv = halfturn_fill!(fc), halfturn_fill!(fv)
    emit(tag, "refilled", digest(gathered(forest, fc.work)),
         digest(gathered(forest, fv.work)))

    all_points = [(-1.9 + 3.8 * mod(j * (sqrt(5.0) - 1) / 2, 1.0),
                   0.1 + 3.8 * mod(j * (sqrt(2.0) - 1), 1.0)) for j in 1:257]
    weights = [(2, 0, 5, 1, 3)[r % 5 + 1] for r in 0:(NRANKS - 1)]
    cuts = [0; round.(Int, 257 .* cumsum(weights) ./ sum(weights))]
    xs = all_points[(cuts[RANK + 1] + 1):cuts[RANK + 2]]
    for (name, fs) in (("cell", fc), ("vertex", fv))
        r = interpolate(fs, xs, Lagrange(4); derivs=((0, 0), (1, 0), (0, 1)),
                        vars=[2, 3, 1])
        emit(tag, "interpolated", name, length(gathered(forest, r.excluded)),
             count(x -> x[1] < 0, all_points), digest(gathered(forest, r.values)))
    end
    return nothing
end

# --- forests of patches (M17) ----------------------------------------------

# The annulus, four patches of `(2, 2)` roots on one chart box each,
# glued around a ring with the identity, and a cubed-sphere shell, six
# faces of `(2, 2, 1)` roots glued along both tangents with swapped and
# reversed axes, whose patch corners leave the element set as the one it
# fills. Each set is given its data and its boundary values through
# `WithPatch` by one function of the point each patch's map places, and
# goes through one fill, digested with its ghosts, and
# the reductions. The annulus has more roots than there are ranks, so
# that the blocks on either side of a glued face have different owners:
# the `#` lines count the transfers each rank receives across a glue.
# The faces of the cube `[-1, 1]³`, each a patch `(ξ, η, r)` placed at
# `r (n + ξ u + η v) / |n + ξ u + η v|` by its frame `(n, u, v)`.
const CUBE_FRAMES = (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
                     ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
                     ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (-1, 0, 0)))

# Around the annulus the angle runs along x₁ and the radius along x₂.
function patch_point(x::NTuple{2}, p)
    θ = (p - 1 + x[1] / 2) * (π / 2)
    r = 1 + x[2] / 2
    return (r * cos(θ), r * sin(θ))
end
function patch_point(x::NTuple{3}, p)
    n, u, v = CUBE_FRAMES[p]
    c = n .+ x[1] .* u .+ x[2] .* v
    return c .* (x[3] / sqrt(sum(abs2, c)))
end

function patch_data(x, p, v)
    y = patch_point(x, p)
    return v + sin(2 * y[1]) * cos(y[2]) + sum(y) / 3
end

# Both directions of a glue: `map` sends axis `e` of `from`'s patch to
# axis `|map[e]|` of `to`'s, reversed where negative, and the reverse is
# its inverse.
function glued(from, to, map)
    D = length(map)
    inverse = ntuple(a -> (e = findfirst(e -> abs(map[e]) == a, 1:D); sign(map[e]) * e),
                     D)
    return [(from=from, to=to, map=map), (from=to, to=from, map=inverse)]
end

# The ring, its last glue by `last`: `(1, -2)` reverses the radius there,
# which makes a Möbius strip of it.
annulus_of(N; last=(1, 2)) =
    Forest([(roots=(2, 2),) for _ in 1:4]; N=N, comm=COMM,
           glue=reduce(vcat, [glued((p, 1, 2), (mod1(p + 1, 4), 1, 1),
                                    p == 4 ? last : (1, 2)) for p in 1:4]))

# The glue of the cubed sphere, derived from the frames: face `(d, s)` of
# patch `p` is the edge at `±a_d`, shared with the patch whose `n` that
# is, where it is the face at `n_p`. Out of the one face is into the
# other, the tangent along the edge is parallel in both frames, and the
# radius is the radius. Every face is a `from` once.
function cube_glue()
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

cubed_sphere_of(N) = Forest([(roots=(2, 2, 1), extents=((-1, 1), (-1, 1), (1, 2)))
                             for _ in 1:6]; N=N, glue=cube_glue(), comm=COMM)

# The transfers this rank receives from another across a glued face,
# summed over the ranks: none serially. Told by the patches of the target
# and the source, global leaves both, since a key carries the glue's axis
# map only (M22), which is the identity on the annulus.
function glued_received(forest, sched)
    across(e) = patch(forest, forest.leaves[e.target]) !=
                patch(forest, forest.leaves[e.source])
    n = sum(st -> st.remote === nothing ? 0 : count(across, st.remote.recvlayout),
            sched.stages; init=0)
    return sum(TreeAMR.allgather(forest.comm, n))
end

function patch_case(tag, forest::Forest{D}, sets) where {D}
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    data = WithPatch(patch_data)
    boundary = boundary_by_coordinates(data)
    for (name, C, G, P, ops) in sets
        fs = FieldSet(forest, 2; G=G, centering=C, P=P)
        fill_by_coordinates!(data, fs)
        sched = GhostSchedule(fs, ops)
        fill_ghosts!(fs, sched; boundary=boundary)
        emit(tag, name, "transfers", transfers(forest, sched))
        emit(tag, name, "filled", digest(gathered(forest, fs.work)))
        emit("#", tag, name, "glued received", glued_received(forest, sched))
        u = statevector(fs)
        gather!(u, fs)
        reductions("$tag.$name", fs, u)
    end
    return nothing
end

# --- ghosts interpolated across a glue (M20) --------------------------------

# The kinked torus of `bench/coupling/torus.jl`: patch 1 affine, patch 2
# `x = aη + bη²`, `y = ζ + cη(1 − η)`, so that the maps kink at both glues
# of dimension 1; dimension 2 wraps. Each patch `[0, 1]²` of `n²` roots.
struct GlueTorus end
const GA, GB, GC = 0.8, 0.4, 0.3
function TreeAMR.chart_map(::GlueTorus, ξ, p)
    p == 1 && return (-1 + ξ[1], ξ[2])
    return (GA * ξ[1] + GB * ξ[1]^2, ξ[2] + GC * ξ[1] * (1 - ξ[1]))
end
function TreeAMR.chart_locate(::GlueTorus, x)
    X = mod(x[1] + 1, 1 + GA + GB) - 1
    X < 0 && return ((X + 1, mod(x[2], 1.0)), 1)
    η = (-GA + sqrt(GA^2 + 4GB * X)) / (2GB)
    return ((η, mod(x[2] - GC * η * (1 - η), 1.0)), 2)
end

glue_torus(n) =
    Forest([(roots=(n, n), extents=((0.0, 1.0), (0.0, 1.0))) for _ in 1:2]; N=8,
           comm=COMM,
           glue=vcat(glued((1, 1, 2), (2, 1, 1), (1, 2)), glued((2, 1, 2), (1, 1, 1), (1, 2)),
                     [(from=(p, 2, 2), to=(p, 2, 1), map=(1, 2)) for p in 1:2],
                     [(from=(p, 2, 1), to=(p, 2, 2), map=(1, 2)) for p in 1:2]))

const OPSG = Operators(prolongation=4, restriction=4, glue=6)

# Every own point, closed (M22), from a smooth function of the physical
# point, through the state vector.
function glue_state(fs)
    forest = fs.forest
    N = forest.N
    u = statevector(fs)
    A = statearray(u, fs)
    for b in 1:nblocks(fs)
        k = blockkey(fs, b)
        p = patch(forest, k)
        for I in CartesianIndices((N + 1, N + 1)), v in 1:fs.nvars
            x = TreeAMR.chart_map(GlueTorus(), coordinates(fs, b, Tuple(I) .+ fs.G), p)
            A[Tuple(I)..., v, b] = v * (0.5 + sin(2π * (2x[1] / (1 + GA + GB) + x[2]) + 0.3))
        end
    end
    return u
end

# The ghosts of this rank's blocks that another rank evaluated, summed
# over the ranks: none serially.
glue_received(forest, sched) =
    sum(TreeAMR.allgather(forest.comm, length(sched.glueplan.recvtarget)))

# The kinked torus, vertex-centered and interpolated across its glues:
# one fill, digested with its ghosts and stage A's means (M22), and the
# reductions, which count each glued face point once; then a regrid that
# refines the interior and keeps every block on a glued face, carrying its
# points between ranks, and the fill again on the new partition.
function glue_case(tag)
    forest = glue_torus(4)
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    fs = FieldSet(forest, 2; G=3, centering=vertexcentered(2), glue=:interpolate)
    u = glue_state(fs)
    sched = GhostSchedule(fs, OPSG; atlas=GlueTorus())
    # A writer of the state unifies after it writes: the copies of a glued
    # point, evaluated at positions that differ, become their mean.
    emit(tag, "written-unified", isunified(u, fs, sched))
    unify!(u, fs, sched)
    emit(tag, "unified", isunified(u, fs, sched))
    scatter!(fs, u)
    fill_ghosts!(fs, sched)
    emit(tag, "transfers", transfers(forest, sched))
    emit(tag, "filled", digest(gathered(forest, fs.work)))
    emit(tag, "statelength", sum(TreeAMR.allgather(forest.comm, statelength(fs))))
    emit("#", tag, "glue received", glue_received(forest, sched))
    reductions(tag, fs, u)
    emit(tag, "regridded", regrid!(forest, fs => sched; flags=fill(Refine, nblocks(fs))),
         nleaves(forest), digest(string(forest.leaves)))
    sched = GhostSchedule(fs, OPSG; atlas=GlueTorus())
    fill_ghosts!(fs, sched)
    emit(tag, "refilled", digest(gathered(forest, fs.work)))
    return nothing
end

# --- a chart group on the five-patch disk (M25) -------------------------------

# The five-patch disk of `test/helpers/ball.jl`, written out again since
# this file uses no helper: a square of `n × n` roots and the four shells
# over its sides `(k, s)`, `m` roots along their radial axis `k`, glued to
# the square and, by quarter turns of the chart axes, to each other.
function disk_glue()
    shells = ((1, -1), (1, 1), (2, -1), (2, 1))
    index(k, s) = 1 + 2(k - 1) + (s == 1 ? 2 : 1)
    side(s) = s == 1 ? 2 : 1
    glue = []
    for (k, s) in shells
        p = index(k, s)
        σ = ntuple(e -> e == k ? s * k : e, 2)
        push!(glue, (from=(1, k, side(s)), to=(p, k, 1), map=σ))
        push!(glue, (from=(p, k, 1), to=(1, k, side(s)), map=σ))
        for (l, t) in shells
            l == k && continue
            σ = ntuple(e -> e == k ? l : e == l ? (s == t ? -k : k) : e, 2)
            push!(glue, (from=(p, l, side(t)), to=(index(l, t), k, side(s)), map=σ))
        end
    end
    return glue
end

disk_of(N; n=4, m=1) =
    Forest([(roots=p == 1 ? (n, n) : ntuple(j -> j == p ÷ 2 ? m : n, 2),)
            for p in 1:5]; N=N, glue=disk_glue(), comm=COMM)

# The edge group of a one-form by its chart components on the disk,
# interpolated across the kinked glues: data a function of the global
# leaf, the stored index and the member alone, filled as a group, its
# state unified as a whole, then a regrid that refines the square's
# centre and keeps every block on a glued face, carrying the members
# between ranks, and the fill again. The digests include the ghosts, the
# ones beyond a kinked glue left as they were written.
function group_case(tag)
    forest = disk_of(4)
    emit(tag, "leaves", nleaves(forest), maxlevel(forest), digest(string(forest.leaves)))
    A = TensorField(:A, 1; basis=:chart)
    members = [FieldSet(forest, 1; G=1, centering=edgecentered(2, a), components=[A[a]],
                        glue=:interpolate) for a in 1:2]
    offset = first(blockrange(forest)) - 1
    for (a, fs) in enumerate(members), b in 1:nblocks(fs)
        block = blockview(fs, b, 1)
        for idx in CartesianIndices(block)
            block[idx] = ((hash((offset + b, Tuple(idx), a)) >> 11) * 0x1p-53) - 0.5
        end
    end
    group = SetGroup(members...)
    scheds = GhostSchedule(group, OPS2)
    fill_ghosts!(group, scheds)
    for (a, fs) in enumerate(members)
        emit(tag, "member $a", "transfers", transfers(forest, scheds[a]))
        emit(tag, "member $a", "filled", digest(gathered(forest, fs.work)))
    end
    u = statevector((group,))
    gather!(u, (group,))
    usched = UnifySchedule(group)
    emit(tag, "unified", isunified(u, (group,), (usched,)))
    w = copy(u)
    w .+= 1e-3
    unify!(w, (group,), (usched,))
    # Each member's segment gathered by itself: a rank's part of the state
    # holds its blocks of every member, in member order.
    emit(tag, "perturbed-unified", isunified(w, (group,), (usched,)),
         [digest(gathered(forest, stateview(w, (group,), a))) for a in 1:2]...)
    for (a, fs) in enumerate(members)
        reductions("$tag.member$a", fs, stateview(u, (group,), a))
    end
    flags = map(forest.leaves[blockrange(forest)]) do k
        x, y = block_extent(forest, k)
        patch(forest, k) == 1 && x[1] <= 2 <= x[2] && y[1] <= 2 <= y[2] ? Refine : Keep
    end
    emit(tag, "regridded", regrid!(forest, group => scheds; flags=flags),
         nleaves(forest), digest(string(forest.leaves)))
    scheds = GhostSchedule(group, OPS2)
    fill_ghosts!(group, scheds)
    for (a, fs) in enumerate(members)
        emit(tag, "member $a", "refilled", digest(gathered(forest, fs.work)))
    end
    return nothing
end

# A brick's seam written as glue entries of the one patch it is (M21): the
# quarter turn and the half turn, a vertex-like set, filled, regridded at
# the seam and filled again, every value equal to the brick seam's on the
# same leaves. What is printed is the glue form's, and whether it is the
# brick's, which does not depend on the rank count.
function turn_case(tag)
    for (name, turn, glue, map_) in
        (("quarter", (rotating=(1, 2),),
          [(from=(1, 1, 1), to=(1, 2, 1), map=(-2, 1), turn=1),
           (from=(1, 2, 1), to=(1, 1, 1), map=(2, -1), turn=3)], (rotation=(1, -3, 2),)),
         ("half", (halfturn=(1, 2),),
          [(from=(1, 1, 1), to=(1, 1, 1), map=(-1, -2), turn=2)], (halfturn=(1, -2, -3),)))
        brick = Forest((4, 4); N=4, comm=COMM, turn...)
        patched = Forest([(roots=(4, 4),)]; N=4, glue=glue, comm=COMM, turn...)
        f(x, v) = (sin(x[1] + 2x[2]), cos(3x[1] - x[2]), x[1] * x[2])[v]
        hook = boundary_by_coordinates(f)
        ops = Operators(prolongation=2, restriction=2)
        sets = map((brick, patched)) do forest
            fs = FieldSet(forest, 3; G=1, centering=vertexcentered(2), map_...)
            fill_by_coordinates!(f, fs)
            fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=hook)
            return fs
        end
        same() = gathered(brick, sets[1].work) == gathered(patched, sets[2].work)
        emit(tag, name, "filled", digest(gathered(patched, sets[2].work)), same())
        for (forest, fs) in zip((brick, patched), sets)
            seam = [any(d -> block_extent(forest, blockkey(fs, b))[d][1] == 0, 1:2) ?
                    Refine : Keep
                    for b in 1:nblocks(fs)]
            regrid!(forest, fs => GhostSchedule(fs, ops); flags=seam, boundary=hook)
            fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=hook)
        end
        emit(tag, name, "regridded", nleaves(patched), digest(string(patched.leaves)),
             digest(gathered(patched, sets[2].work)), patched.leaves == brick.leaves,
             same())
    end
    return nothing
end

# --- the refusals, which only a distributed run can show -------------------

# A forest mutated on one rank only, a layout that differs on one rank,
# and an argument one rank alone refuses: each must be refused on every
# rank, with the same reason on those that did not refuse themselves.
function refusals()
    NRANKS > 1 || return nothing
    world = TreeAMR.communicator(COMM)
    function attempt(f)
        msg = try
            f()
            ""
        catch err
            err isa Union{ArgumentError,DimensionMismatch} || rethrow()
            err.msg
        end
        refused = TreeAMR.allgather(world, !isempty(msg))
        return count(refused), msg
    end
    ops4 = Operators(prolongation=4, restriction=4)

    forest = Forest((4, 4); N=8, comm=COMM)
    if RANK == 1
        refine!(forest, [forest.leaves[1]])
        balance!(forest)
    end
    n, msg = attempt(() -> GhostSchedule(FieldSet(forest, 1; G=2), ops4))
    emit("# diverged refused on", n, "of", NRANKS, "ranks:", msg)

    forest = Forest((4, 4); N=8, comm=COMM)
    ops = RANK == 1 ? Operators(prolongation=2, restriction=2) : ops4
    n, msg = attempt(() -> GhostSchedule(FieldSet(forest, 1; G=2), ops))
    emit("# layout refused on", n, "of", NRANKS, "ranks:", msg)

    # G = 1 is too narrow for order 4, which only rank 1 asks for.
    n, msg = attempt(() -> GhostSchedule(FieldSet(forest, 1; G=1),
                                         RANK == 1 ? ops4 :
                                         Operators(prolongation=2, restriction=2)))
    emit("# partial refused on", n, "of", NRANKS, "ranks:", msg)

    # A diverged forest is refused by the unify schedule too: refined
    # everywhere on rank 0 only.
    forest = Forest((4, 4); N=8, comm=COMM)
    RANK == 0 && refine!(forest, copy(forest.leaves))
    n, msg = attempt(() -> UnifySchedule(FieldSet(forest, 1; G=0,
                                                      centering=facecentered(2, 1))))
    emit("# interface diverged refused on", n, "of", NRANKS, "ranks:", msg)

    # regrid!'s argument checks are agreed the same way (step 4): a flag
    # box out of range on rank 1 only, a flag vector of the wrong length
    # on rank 0 only (a `DimensionMismatch` there, as serially), another
    # `buffer` on rank 1, and a forest refined on rank 1 only, with a
    # field set that rank 1's own checks accept.
    forest = Forest((4, 4); N=8, comm=COMM)
    fs = FieldSet(forest, 1; G=2)
    sched = GhostSchedule(fs, ops4)
    nb = length(blockrange(forest))
    flags = Any[RANK == 1 && b == 1 ? (Refine, (1:9, 1:8)) : Keep for b in 1:nb]
    n, msg = attempt(() -> regrid!(forest, fs => sched; flags=flags))
    emit("# regrid box refused on", n, "of", NRANKS, "ranks:", msg)
    n, msg = attempt(() -> regrid!(forest, fs => sched; flags=fill(Keep, nb + (RANK == 0))))
    emit("# regrid length refused on", n, "of", NRANKS, "ranks:", msg)
    n, msg = attempt(() -> regrid!(forest, fs => sched; flags=fill(Refine, nb),
                                   buffer=RANK == 1 ? 1 : 0))
    emit("# regrid buffer refused on", n, "of", NRANKS, "ranks:", msg)
    emit("# regrid refusals left the forest alone", all(TreeAMR.allgather(world,
                                                                          nleaves(forest) == 16)))
    if RANK == 1
        refine!(forest, [forest.leaves[end]])
        balance!(forest)
        fs = FieldSet(forest, 1; G=2)
    end
    n, msg = attempt(() -> regrid!(forest, fs => nothing;
                                   flags=fill(Keep, length(blockrange(forest)))))
    emit("# regrid diverged refused on", n, "of", NRANKS, "ranks:", msg)

    # A point outside the domain on rank 1 only (step 5): refused on every
    # rank before anything is routed, rank 0 naming rank 1's point.
    forest = Forest((4, 4); N=8, comm=COMM)
    fs = FieldSet(forest, 1; G=2)
    n, msg = attempt(() -> interpolate(fs, RANK == 1 ? [(0.5, 0.5), (0.5, 9.0)] :
                                           [(0.5, 0.5)], Lagrange(4)))
    emit("# interpolate outside refused on", n, "of", NRANKS, "ranks:", msg)

    # A rotating seam (M12): a point beyond it on rank 1 only, for a set
    # that turns into its partner, which `interpolate` does not read; and
    # such a set regridded alone on rank 1, where the others regrid the
    # pair. Each refused on every rank, rank 1 with its own reason.
    forest = Forest((2, 2); N=8, rotating=(1, 2), comm=COMM)
    _, pair = quad_sets(forest)
    n, msg = attempt(() -> interpolate(pair.a, RANK == 1 ? [(0.5, 0.5), (-0.5, 0.7)] :
                                               [(0.5, 0.5)], Lagrange(4)))
    emit("# rotating interpolate refused on", n, "of", NRANKS, "ranks:", msg)
    pscheds = (GhostSchedule(pair.a, ops4), GhostSchedule(pair.b, ops4))
    nb = length(blockrange(forest))
    n, msg = attempt(() -> regrid!(forest, RANK == 1 ?
                                           (pair.a => pscheds[1], pair.b => pscheds[2]) :
                                           (pair => pscheds,); flags=fill(Keep, nb)))
    emit("# rotating regrid refused on", n, "of", NRANKS, "ranks:", msg)

    # An element set of another order on rank 1 only (M16): its stencils
    # and its fill differ, so its schedule is refused on every rank.
    forest = Forest((2, 2); N=8, comm=COMM)
    efs = FieldSet(forest, 1; G=1, centering=elementcentered(2), P=RANK == 1 ? 1 : 3)
    n, msg = attempt(() -> GhostSchedule(efs, OPSE))
    emit("# element order refused on", n, "of", NRANKS, "ranks:", msg)

    # A forest of patches glued otherwise on rank 1 only (M17), a Möbius
    # strip there and a ring elsewhere: the leaves are the same, so only
    # the glue in the forest's digest tells them apart, and the schedule
    # is refused on every rank.
    forest = annulus_of(8; last=RANK == 1 ? (1, -2) : (1, 2))
    n, msg = attempt(() -> GhostSchedule(FieldSet(forest, 1; G=2), ops4))
    emit("# glue diverged refused on", n, "of", NRANKS, "ranks:", msg)
    return nothing
end

# The public collectives (AMR-13), as an application calls them: through
# `communicator` of a field set and of its forest, over a single leaf, so
# that at two and three ranks every rank but rank 0 is without blocks and
# takes part all the same. Each rank checks the gathered vectors against
# what rank order makes them, and that every rank holds the same ones;
# what is printed does not depend on the rank count.
function public_verbs(tag)
    forest = Forest((1, 1); N=4, comm=COMM)
    fs = FieldSet(forest, 1; G=1)
    comm = communicator(fs)
    P, r = TreeAMR.commsize(comm), TreeAMR.commrank(comm)
    good = comm === communicator(forest) === forest.comm && (P, r) == (NRANKS, RANK)
    # One value a rank, in rank order: its rank and its block count.
    pairs = TreeAMR.allgather(comm, (r, nblocks(fs)))
    good &= pairs == [(s, Int(s == 0)) for s in 0:(P - 1)]
    # A vector a rank, of differing lengths and empty on rank 0: rank s
    # contributes s copies of s.
    v = TreeAMR.allgatherv(comm, fill(r, r))
    good &= v == reduce(vcat, [fill(s, s) for s in 0:(P - 1)]; init=Int[])
    # Every rank holds the same vectors.
    h = TreeAMR.allgather(comm, hash((pairs, v)))
    good &= all(==(first(h)), h)
    emit(tag, "public", all(TreeAMR.allgather(comm, good)), sum(last, pairs))
    return nothing
end

# The verbs the exchange does not use (`alltoallv` routes interpolation
# points from step 5 on), with empty contributions, and the one
# duplicate per communicator: every forest over `COMM` holds the same
# `MPICommunicator`.
function verbs()
    NRANKS > 1 || return nothing
    world = TreeAMR.communicator(COMM)
    shared = all(_ -> Forest((2, 2); N=4, comm=COMM).comm === world, 1:20)
    emit("# one duplicate per communicator", shared && TreeAMR.communicator(COMM) === world)
    # The device-aware setting (step 8) shares the duplicate, and a buffer
    # that is not a contiguous host vector is refused before anything is
    # sent, naming the setting; over a device-aware communicator a range
    # is no dense device vector either.
    aware = TreeAMR.communicator(COMM; deviceaware=true)
    refused(c) = try
        TreeAMR.isend(c, 1:3, (RANK + 1) % NRANKS, 99)
        false
    catch err
        err isa ArgumentError && occursin("deviceaware = true", sprint(showerror, err))
    end
    emit("# device-aware shares the duplicate",
         aware.comm === world.comm && aware.deviceaware && !world.deviceaware &&
         Forest((2, 2); N=4, comm=aware).comm === aware &&
         !TreeAMR.hoststaging(aware, zeros(1)) && !TreeAMR.hoststaging(world, zeros(1)) &&
         refused(world) && !refused(aware) &&
         (try TreeAMR.isend(aware, 1:3, (RANK + 1) % NRANKS, 99); false
          catch err; err isa ArgumentError end))
    # Rank r sends s + 1 copies of 100r + s to rank s, and nothing to
    # itself when r is even.
    counts = [s == RANK && iseven(RANK) ? 0 : s + 1 for s in 0:(NRANKS - 1)]
    send = reduce(vcat, [fill(100RANK + s, counts[s + 1]) for s in 0:(NRANKS - 1)])
    recv, rcounts = TreeAMR.alltoallv(world, send, counts)
    expect = [r == RANK && iseven(RANK) ? 0 : RANK + 1 for r in 0:(NRANKS - 1)]
    good = rcounts == expect &&
           recv == reduce(vcat, [fill(100r + RANK, expect[r + 1]) for r in 0:(NRANKS - 1)])
    # `allgatherv` with an empty contribution from rank 0.
    v = TreeAMR.allgatherv(world, collect(1.0:RANK))
    good &= v == reduce(vcat, [collect(1.0:r) for r in 0:(NRANKS - 1)])
    emit("# verbs agree on every rank", all(TreeAMR.allgather(world, good)))
    return nothing
end

# --- the cases --------------------------------------------------------------

const OPS4 = Operators(prolongation=4, restriction=4)
const OPS2 = Operators(prolongation=2, restriction=2)
const OPS6 = Operators(prolongation=6, restriction=6)
const OPSC = Operators(family=Conservative, prolongation=3, restriction=2)
const OPSCB = Operators(family=Conservative, prolongation=3, restriction=2,
                        bounded=true)
const OPS4B = Operators(prolongation=4, restriction=4, bounded=true)
const OPSCS = Operators(family=Conservative, prolongation=3, restriction=2,
                        vertex_prolongation=4)

# The packages this process loaded, which the reference and the ranks
# must share. A package image can carry its own compiled copy of a Base
# function, built for the image's CPU target, and once loaded that copy
# runs in place of the system image's: FastPower's carries `hypot`, which
# picks its algorithm by whether the target has an FMA, and an image
# built for `generic;znver2,clone_all;znver4,clone_all` runs its generic
# clone on an Intel CPU. A reference that had loaded FastPower (through
# OrdinaryDiffEq, in the test process) differed from the ranks in the
# last bit of `hypot` on Symmetry's H200 nodes ("Distributed meshes" in
# HISTORY.md). So the reference runs in a process like the ranks', and
# this line, compared like the others, fails if it did not; the `#` line
# names the packages.
function packages()
    names = sort!([id.name for id in keys(Base.loaded_modules)])
    emit("packages", length(names), digest(join(names, " ")))
    emit("# packages", join(names, " "))
    return nothing
end

# The quick tier's cases: one wave with outer faces on three levels and
# the negative control, Burgers with the fixup at coarse-fine faces, and
# one regrid cycle of the tracked pulse. They are cases of `main` with the
# same arguments, so their lines are lines of the full workload, apart
# from the pulse's fewer cycles.
function quick_main()
    wave_case("W2v", forest_of((4, 4), 8; centre=(1.6, 2.3)); G=1,
              centering=vertexcentered(2), ops=OPS4, steps=6, control=true)
    burgers_case("B2", forest_of((4, 4), 8; periodic=(true, true), centre=(1.6, 2.3));
                 G=2, ops=OPSC, steps=4)
    tracked_pulse_case("TP"; cycles=1, steps=4)
    packages()
    return nothing
end

function main()
    emit("# ranks", NRANKS)
    QUICK && return quick_main()
    # D = 1: two leaves on a periodic line, so a third rank has no blocks;
    # then three levels against outer faces, which brings in the hook.
    wave_case("W1p", forest_of((2,), 8; periodic=(true,)); G=2,
              centering=cellcentered(1), ops=OPS4, steps=8)
    wave_case("W1o", forest_of((4,), 8; centre=(1.3,)); G=2, centering=cellcentered(1),
              ops=OPS4, steps=8)
    # D = 2, vertex-centered, outer faces, three levels; with the
    # negative control.
    wave_case("W2v", forest_of((4, 4), 8; centre=(1.6, 2.3)); G=1,
              centering=vertexcentered(2), ops=OPS4, steps=6, control=true)
    # D = 3, cell-centered, periodic, three levels.
    wave_case("W3c", forest_of((2, 2, 2), 4; periodic=(true, true, true),
                               centre=(0.7, 0.8, 1.2)); G=1,
              centering=cellcentered(3), ops=OPS2, steps=3)
    # A reflecting box: walls at both ends of every dimension, vertex-
    # centered so that the derived wall plane occurs, and the low walls
    # only, cell-centered, with an outflow face and an outer one
    # opposite. The first variable is odd across the x₁ walls.
    parity = [(OddParity, EvenParity), (EvenParity, EvenParity)]
    wave_case("R2v", forest_of((3, 3), 8; reflecting=((true, true), (true, true)),
                               centre=(0.4, 0.5)); G=1,
              centering=vertexcentered(2), ops=OPS4, steps=6, parity=parity)
    wave_case("R2c", forest_of((3, 3), 8; reflecting=((true, false), (true, false)),
                               outflow=((false, true), (false, false)),
                               centre=(0.4, 0.5)); G=2,
              centering=cellcentered(2), ops=OPS4, steps=6, parity=parity)
    # Burgers' equation with the fixup at coarse-fine faces.
    burgers_case("B2", forest_of((4, 4), 8; periodic=(true, true), centre=(1.6, 2.3));
                 G=2, ops=OPSC, steps=4)
    # Every centering through one fill.
    fill_case("F2", forest_of((3, 3), 8; periodic=(true, false),
                              reflecting=((false, false), (true, true)),
                              centre=(1.4, 0.5)),
              ("cell" => cellcentered(2), "vertex" => vertexcentered(2),
               "face1" => facecentered(2, 1), "face2" => facecentered(2, 2));
              G=2, ops=OPS4)
    fill_case("F3", forest_of((2, 2, 2), 4; periodic=(true, false, false),
                              reflecting=((false, false), (true, false), (false, false)),
                              outflow=((false, false), (false, false), (false, true)),
                              centre=(0.7, 0.4, 1.2)),
              ("vertex" => vertexcentered(3), "face3" => facecentered(3, 3),
               "edge1" => edgecentered(3, 1));
              G=1, ops=OPS2)
    # The bounded prolongation across ranks, mirrored and clamped
    # rows included: computed by the sender, read through the same columns.
    fill_case("B2", forest_of((3, 3), 8; reflecting=((true, false), (false, false)),
                              outflow=((false, true), (true, false)),
                              centre=(0.4, 0.5)),
              ("cell" => cellcentered(2),); G=1, ops=OPSCB)
    # The bounded point-value interpolation across ranks: prolongations and
    # interpolating restrictions, mirrored at a reflecting vertex-like face,
    # each clamped by the sender into its bracket.
    fill_case("BP", forest_of((3, 3), 8; reflecting=((true, true), (false, false)),
                              outflow=((false, false), (true, false)),
                              centre=(0.4, 0.5)),
              ("cell" => cellcentered(2), "vertex" => vertexcentered(2)); G=2, ops=OPS4B)
    # The relative hook: the ghosts beyond the outer faces from the block's
    # own data, its corner rows read across block faces after the stage
    # that fills them, on whichever rank holds them.
    fill_case("RH", forest_of((3, 3), 8; outflow=((false, false), (true, false)),
                              centre=(0.4, 0.5)),
              ("cell" => cellcentered(2), "vertex" => vertexcentered(2)); G=2, ops=OPS4,
              relative=true)
    # Staggered sets under the conservative family: averages along the
    # cell-like dimension, point values along the vertex-like one, the wall
    # planes of the reflecting faces evolved and projected by stage P.
    fill_case("CS", forest_of((3, 3), 8; periodic=(true, false),
                              reflecting=((false, false), (true, true)),
                              centre=(1.4, 0.5)),
              ("face1" => facecentered(2, 1), "face2" => facecentered(2, 2)); G=2,
              ops=OPSCS)
    # Regridding: the tracked pulse, Burgers' shock with mass conserved,
    # the initial-data cycle from one leaf, and blocks moving between
    # ranks over several field sets, in Float64 and Float32x2. Float32 is
    # not repeated here (dropped in step 9): it crosses MPI as a native
    # type, its regrid stage is checked bitwise in process by
    # `regrid_exchange_tests.jl`, and Float32x2 is the element type MPI
    # sends through a derived datatype, so it is the one that adds a code
    # path.
    tracked_pulse_case("TP"; cycles=3, steps=4)
    burgers_regrid_case("BR"; cycles=3, steps=3)
    adapt_case("A2")
    moving_blocks_case("M", Float64)
    moving_blocks_case("M32x2-", Float32x2; full=false)
    # Closed blocks (M22 step 2), uniform: the vertex-centered wave in a box
    # of outer faces, its walls evolved, and on a periodic box one root
    # wide along x, whose blocks are their own neighbours there; every
    # vertex-like centering through one fill; and `unify!` on a state.
    wave_case("U2v", forest_of((3, 3), 8); G=1, centering=vertexcentered(2), ops=OPS4,
              steps=6)
    wave_case("U2p", forest_of((1, 3), 8; periodic=(true, true)); G=1,
              centering=vertexcentered(2), ops=OPS4, steps=6)
    fill_case("U3", forest_of((2, 2, 3), 4; periodic=(true, false, false)),
              ("vertex" => vertexcentered(3), "face3" => facecentered(3, 3),
               "edge1" => edgecentered(3, 1)); G=1, ops=OPS2)
    unify_case("UU", forest_of((3, 2), 8; periodic=(false, true)))
    # Point interpolation, routed to the owners and back.
    interpolate_case("I2")
    # Located batches on a forest of patches (M19): through an atlas,
    # PatchPoints, and the element lattice.
    located_case("L2")
    # A rank without blocks through everything, at three ranks.
    empty_rank_case("E2")
    # A rotating quadrant (M12): the vertex-centered wave in 2D, and in 3D
    # cell-centered over a reflecting low face below the plane, an octant;
    # a set that turns into itself and a pair through a fill, a regrid and
    # interpolation; and a single leaf at the axis, which
    # leaves every rank but one without blocks.
    wave_case("Q2v", forest_of((3, 3), 8; rotating=(1, 2), centre=(0.4, 0.5)); G=1,
              centering=vertexcentered(2), ops=OPS4, steps=6, rotation=(1, 2))
    wave_case("Q3c", forest_of((2, 2, 2), 4; rotating=(1, 2),
                               reflecting=((false, false), (false, false), (true, false)),
                               centre=(0.5, 0.6, 0.4)); G=1,
              centering=cellcentered(3), ops=OPS2, steps=3, rotation=(1, 2),
              parity=[ntuple(_ -> EvenParity, 3), ntuple(_ -> EvenParity, 3)])
    rotating_case("Q2")
    rotating_empty_case("QE2")
    # The nested octant, whose prolongation levels every rank runs as one
    # group of stages.
    grouped_case("N3")
    # Element sets (M16), on three levels: order 3 over a periodic square
    # and over a reflecting wall with outer faces and the hook, order 1
    # over a periodic cube.
    element_case("EL2p", forest_of((3, 3), 8; periodic=(true, true), centre=(1.4, 1.5));
                 P=3)
    element_case("EL2r", forest_of((3, 3), 8; reflecting=((true, false), (false, false)),
                                   centre=(0.4, 0.5));
                 P=3, parity=[(OddParity, EvenParity), (EvenParity, EvenParity)])
    element_case("EL3p", forest_of((2, 2, 2), 4; periodic=(true, true, true),
                                   centre=(0.7, 0.8, 1.2)); P=1)
    # A half plane (M14): the vertex-centered wave, whose seam slab is
    # partitioned one plane up, and two sets through a fill, a regrid and
    # interpolation beyond the seam.
    wave_case("H2v", forest_of((2, 4), 8; halfturn=(1, 2), centre=(0.4, 2.9)); G=1,
              centering=vertexcentered(2), ops=OPS4, steps=6, halfturn=(1, 2))
    halfturn_case("H2")
    # Forests of patches (M17): the annulus in every centering, and the
    # cubed sphere's element set, whose glue turns what it sends.
    patch_case("PR2", annulus_of(8),
               (("cell", cellcentered(2), 2, nothing, OPS4),
                ("vertex", vertexcentered(2), 2, nothing, OPS4),
                ("element", elementcentered(2), 1, 3, OPSE)))
    patch_case("PS3", cubed_sphere_of(4), (("element", elementcentered(3), 1, 1, OPSE),))
    # Ghosts interpolated across a glue (M20), on the kinked torus.
    glue_case("G2")
    # Turns as glue entries (M21), against the brick's seams.
    turn_case("T2")
    # A chart group on the five-patch disk (M25).
    group_case("C2")
    # Values that are not real (M28). A vector only: a complex number
    # crosses MPI as a native type, and its cases are in `payload_tests.jl`.
    payload_case("PV", SVector{3,Float64})
    public_verbs("V")
    refusals()
    verbs()
    packages()
    return nothing
end

try
    main()
catch err
    # A rank that fails must not leave the others waiting in a
    # collective: take the whole job down.
    showerror(stderr, err, catch_backtrace())
    println(stderr)
    USE_MPI && MPI.Abort(MPI.COMM_WORLD, 1)
    rethrow()
end
