# M18's probe of the ghost fill on KernelAbstractions 0.10's CPU (PoCL)
# at full occupancy, where `bench/threads.jl` found the fill 2-3x slower
# than on 0.9 from 56 threads on, though not at 48, while the right-hand
# side's own kernel kept its speed.
#
#     TREEAMR_BENCH_N=16 TREEAMR_BENCH_ROOTS=8 julia -t 64 --project=test bench/fill_probe.jl
#
# The mesh is `bench/threads.jl`'s. What it measures:
#
# - `fill_ghosts!` and the whole right-hand side, best and median of
#   `TREEAMR_BENCH_REPS` (default 200) calls.
# - On 0.10 only: every transfer launch of the fill, through a method of
#   TreeAMR's internal `launch_transfer!` for the CPU defined here. Per
#   fill, the launches, their work-items, and the workgroups KA's default
#   size would make of them (`cpu_workgroupsize`, one-dimensional: an
#   estimate); per thread, the time spent inside launches, as the mean
#   and the maximum over threads against the fill's wall time.
#   `TREEAMR_PROBE_WG` chooses the launch's workgroup: `default` (KA's
#   choice, which is what the port does), `transfer` (one workgroup per
#   transfer, `(box..., nvars, 1)`), `launch` (the whole launch as one
#   workgroup where it fits the device's cap, as 0.9's `single` launch
#   did, else per transfer).
# - Per thread, over the timed fills: CPU time against wall time, and
#   involuntary context switches (`getrusage(RUSAGE_THREAD)`).
# - `TREEAMR_PROBE_MICRO=1`: a launch microbenchmark, a copy of `m`
#   items per thread launched `K` times from inside `@threads :static`
#   (as owner launch B and the fill do): all threads on one kernel, all
#   threads on one kernel with one workgroup per launch, thread 1 alone,
#   and every thread on a kernel of its own (which shares no
#   `HostKernelHandle` statistics with the others).
# - `TREEAMR_PROBE_NOGC=1`: the garbage collector off during the timed
#   calls.
#
# `TREEAMR_PROBE_PERFCTL=<fifo>,<ack fifo>`: write `enable`/`disable` to
# `perf record`/`perf stat --control fifo:<fifo>,<ack fifo> -D -1` around
# the timed fills only, so that compilation is not sampled.

using TreeAMR
import KernelAbstractions
const KA = KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const, get_backend, synchronize, CPU
using Printf: @printf, @sprintf
median(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

const KA10 = pkgversion(KA) >= v"0.10"
const D = 3
const N = parse(Int, get(ENV, "TREEAMR_BENCH_N", "16"))
const ROOTS = parse(Int, get(ENV, "TREEAMR_BENCH_ROOTS", "8"))
const REPS = parse(Int, get(ENV, "TREEAMR_BENCH_REPS", "200"))
const G = 2
const OPS = Operators(prolongation=4, restriction=4)
const WG = get(ENV, "TREEAMR_PROBE_WG", "default")
WG in ("default", "transfer", "launch") || error("TREEAMR_PROBE_WG: $WG")
const NT = Threads.nthreads()

# --- perf control ---------------------------------------------------------
const PERFCTL = get(ENV, "TREEAMR_PROBE_PERFCTL", "")
function perfctl(cmd)
    isempty(PERFCTL) && return nothing
    ctl, ack = split(PERFCTL, ",")
    open(ctl, "w") do io
        write(io, cmd, "\n")
    end
    open(ack, "r") do io
        readline(io)
    end
    return nothing
end

# --- per-thread recorders --------------------------------------------------
# Padded to a cache line and more per thread: column `tid`.
const PAD = 16
const CNT = zeros(Int, PAD, Threads.maxthreadid() + 1)
# rows: 1 launches, 2 work-items, 3 ns inside launches, 4 estimated workgroups
const TS = [zeros(Int64, 2) for _ in 1:(Threads.maxthreadid() + 1)]
const RU = [zeros(Int64, 18) for _ in 1:(Threads.maxthreadid() + 1)]
function threadcpu(k)
    ts = TS[k]
    ccall(:clock_gettime, Cint, (Cint, Ptr{Int64}), 3, ts)   # CLOCK_THREAD_CPUTIME_ID
    return ts[1] * 1_000_000_000 + ts[2]
end
function nivcsw(k)
    r = RU[k]
    ccall(:getrusage, Cint, (Cint, Ptr{Int64}), 1, r)        # RUSAGE_THREAD
    return r[18]
end
# Per thread, on that thread: (cpu ns, involuntary switches, cpu id).
function thread_snapshot()
    out = zeros(Int, 3, NT)
    Threads.@threads :static for c in 1:NT
        k = Threads.threadid()
        out[1, c] = threadcpu(k)
        out[2, c] = nivcsw(k)
        out[3, c] = Sys.islinux() ? ccall(:sched_getcpu, Cint, ()) : -1
    end
    return out
end

if KA10
    const LIMITS = KA.POCL.device_limits()
    const CAP = Int(LIMITS.max_work_group_size)
    estgroups(n) = cld(n, KA.POCL.POCLKernels.cpu_workgroupsize(
        n, LIMITS.compute_units, LIMITS.max_work_group_size,
        LIMITS.preferred_work_group_size_multiple))
    # A method for the CPU, more specific than the package's own (which
    # takes any backend): the shaped launch of `run_group!`, timed and
    # counted, with the workgroup `TREEAMR_PROBE_WG` asks for.
    function TreeAMR.launch_transfer!(backend::CPU, flat::Bool, extents,
                                      dest, src, targetblocks, sourceblocks, srcstarts,
                                      weights, singles, args...)
        flat && error("fill_probe: the flat launch is not instrumented")
        t0 = time_ns()
        k = TreeAMR.transfer_kernel!(backend)
        items = prod(extents)
        pert = prod(Base.front(extents))
        if WG == "launch" && items <= CAP
            k(nothing, dest, src, targetblocks, sourceblocks, srcstarts, weights,
              singles, args...; ndrange=extents, workgroupsize=extents)
            g = 1
        elseif WG != "default" && pert <= CAP
            k(nothing, dest, src, targetblocks, sourceblocks, srcstarts, weights,
              singles, args...; ndrange=extents, workgroupsize=(Base.front(extents)..., 1))
            g = last(extents)
        else
            k(nothing, dest, src, targetblocks, sourceblocks, srcstarts, weights,
              singles, args...; ndrange=extents)
            g = estgroups(items)
        end
        t1 = time_ns()
        tid = Threads.threadid()
        @inbounds begin
            CNT[1, tid] += 1
            CNT[2, tid] += items
            CNT[3, tid] += Int(t1 - t0)
            CNT[4, tid] += g
        end
        return nothing
    end
end

@kernel function bench_rhs_kernel!(du, @Const(work), @Const(spacings),
                                   ::Val{DD}, ::Val{GG}) where {DD,GG}
    I = @index(Global, NTuple)
    b = I[DD + 1]
    c = ntuple(d -> I[d] + GG[d], Val(DD))
    u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    for d in 1:DD
        up = Base.setindex(c, c[d] + 1, d)
        um = Base.setindex(c, c[d] - 1, d)
        laplacian += work[up..., 1, b] - 2 * u0 + work[um..., 1, b]
    end
    h = spacings[b]
    du[ntuple(d -> I[d], Val(DD))..., 1, b] = work[c..., 2, b]
    du[ntuple(d -> I[d], Val(DD))..., 2, b] = laplacian / (h * h)
end

function build_forest(::Val{DD}) where {DD}
    forest = Forest(ntuple(_ -> ROOTS, DD); N=N,
                    periodic=ntuple(_ -> true, DD),
                    extents=ntuple(_ -> (0.0, 1.0), DD))
    targets = filter(forest.leaves) do k
        ext = block_extent(forest, k)
        all(d -> 0.25 < (ext[d][1] + ext[d][2]) / 2 < 0.75, 1:DD)
    end
    refine!(forest, targets)
    balance!(forest)
    return forest
end

function timeall(f, reps)
    f(); f()
    ts = zeros(reps)
    for i in 1:reps
        ts[i] = @elapsed f()
    end
    return ts
end

# --- the launch microbenchmark --------------------------------------------
@kernel function mcopy!(y, @Const(x), off::Int)
    i = @index(Global, Linear)
    @inbounds y[i + off] = x[i + off]
end
@kernel function mcopyv!(y, @Const(x), off::Int, ::Val{C}) where {C}
    i = @index(Global, Linear)
    @inbounds y[i + off] = x[i + off]
end

function mloop(y, x, off, m, K, single::Bool)
    k = mcopy!(CPU())
    t0 = time_ns()
    if single
        for _ in 1:K
            k(y, x, off; ndrange=m, workgroupsize=min(m, 1024))
        end
    else
        for _ in 1:K
            k(y, x, off; ndrange=m)
        end
    end
    return (time_ns() - t0) / K
end
function mloopv(::Val{C}, y, x, off, m, K) where {C}
    k = mcopyv!(CPU())
    t0 = time_ns()
    for _ in 1:K
        k(y, x, off, Val(C); ndrange=m)
    end
    return (time_ns() - t0) / K
end

function micro(m, K, mode)
    x = ones(NT * m)
    y = zeros(NT * m)
    per = fill(NaN, NT)
    for _ in 1:2                    # the first round compiles and warms
        Threads.@threads :static for c in 1:NT
            mode === :one && c != 1 && continue
            off = (c - 1) * m
            per[c] = mode === :distinct ? mloopv(Val(c), y, x, off, m, K) :
                     mloop(y, x, off, m, K, mode === :single)
        end
    end
    v = filter(!isnan, per)
    return sum(v) / length(v), maximum(v)
end

function main()
    forest = build_forest(Val(D))
    fs = FieldSet(forest, 2; G=G)
    schedule = GhostSchedule(fs, OPS)
    spacings = block_spacings(forest)
    fill_by_coordinates!((x, v) -> sin(2π * x[1]) + v, fs)
    u = statevector(fs)
    gather!(u, fs)
    unify!(u, fs, schedule)
    du = similar(u)
    dua = statearray(du, fs)
    rhs!() = begin
        scatter!(fs, u)
        fill_ghosts!(fs, schedule)
        map_blocks!(bench_rhs_kernel!, fs, dua, fs.work, spacings, Val(D), Val(fs.G))
        unify!(du, fs, schedule)
    end
    fillg!() = fill_ghosts!(fs, schedule)

    @printf("# KernelAbstractions %s, threads=%d, blocks=%d, N=%d, wg=%s\n",
            pkgversion(KA), NT, nleaves(forest), N, KA10 ? WG : "0.9")
    if KA10
        @printf("# PoCL limits: %s\n", LIMITS)
        @printf("# owner launch %s\n", get(ENV, "TREEAMR_OWNER_LAUNCH", "B"))
    end

    # `TREEAMR_PROBE_NOGC=1`: no collection during the timed calls, to
    # see whether a collection waiting for threads inside PoCL kernels
    # (which reach no safepoint) costs anything.
    nogc = get(ENV, "TREEAMR_PROBE_NOGC", "0") == "1"
    nogc && (GC.gc(); GC.enable(false))
    t_rhs = timeall(rhs!, REPS)
    fillg!(); fillg!()
    fill!(CNT, 0)
    s0 = thread_snapshot()
    w0 = time_ns()
    perfctl("enable")
    t_fill = zeros(REPS)
    for i in 1:REPS
        t_fill[i] = @elapsed fillg!()
    end
    perfctl("disable")
    wall = (time_ns() - w0) / 1e9
    s1 = thread_snapshot()
    nogc && GC.enable(true)
    nogc && println("# GC disabled during the timed calls")

    @printf("%d\t%s\trhs\tbest %.6f\tmedian %.6f\n", NT, WG, minimum(t_rhs), median(t_rhs))
    @printf("%d\t%s\tfill_ghosts\tbest %.6f\tmedian %.6f\n", NT, WG, minimum(t_fill),
            median(t_fill))
    if KA10
        tids = Threads.threadpooltids(:default)
        L = CNT[1, tids] ./ REPS
        I = CNT[2, tids] ./ REPS
        T = CNT[3, tids] ./ REPS ./ 1e9
        W = CNT[4, tids] ./ REPS
        @printf("%d\t%s\tper fill: %d launches, %d work-items, %d workgroups (%s)\n",
                NT, WG, round(Int, sum(L)), round(Int, sum(I)), round(Int, sum(W)),
                WG == "default" ? "estimated" : "default ones estimated")
        @printf("%d\t%s\tper thread and fill: launches %.1f, workgroups %.1f, time in launches mean %.6f max %.6f (thread %d) min %.6f, fill mean %.6f\n", NT, WG, sum(L) / NT, sum(W) / NT, sum(T) / NT,
                maximum(T), argmax(T), minimum(T), sum(t_fill) / REPS)
        @printf("%d\t%s\tper launch: %.2f µs mean, %.0f work-items\n", NT, WG,
                1e6 * sum(T) / sum(L), sum(I) / sum(L))
        order = sortperm(T; rev=true)
        @printf("# slowest threads (tid:s per fill): %s\n",
                join([@sprintf("%d:%.6f", t, T[t]) for t in order[1:min(8, NT)]], " "))
    end
    cpu = (s1[1, :] .- s0[1, :]) ./ 1e9
    sw = s1[2, :] .- s0[2, :]
    @printf("%d\t%s\tthread cpu/wall over the fills: mean %.3f min %.3f (thread %d); involuntary switches total %d max %d (thread %d)\n", NT, WG,
            sum(cpu) / NT / wall, minimum(cpu) / wall, argmin(cpu), sum(sw),
            maximum(sw), argmax(sw))
    @printf("# cpus of threads: %s\n", join(s1[3, :], ","))
    @printf("# GC: %d threads; allocation per fill %.1f kB\n", Threads.ngcthreads(),
            (@allocated fillg!()) / 1e3)

    if KA10 && get(ENV, "TREEAMR_PROBE_MICRO", "0") == "1"
        for m in (256, 4096, 32768)
            K = m <= 4096 ? 2000 : 500
            for mode in (:all, :single, :one, :distinct)
                mean, mx = micro(m, K, mode)
                @printf("%d\tmicro\tm=%d\t%s\tper launch mean %.2f µs max %.2f µs\n",
                        NT, m, mode, mean / 1e3, mx / 1e3)
            end
        end
    end
    return nothing
end

main()
