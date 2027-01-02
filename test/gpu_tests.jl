# GPU support (M6).
#
# There is no GPU on CI, and there is no way to put one there. But
# nothing in this file is *about* a GPU: it is about the API that makes
# a device possible — an explicitly chosen backend, a schedule whose
# stencils live where the kernel reads them, a boundary hook expressed
# per cell, a flagging path that reduces blocks on the device, reductions
# that do not scalar-index. All of that runs on `CPU()` too, which is a
# KernelAbstractions backend like any other, and it is exercised here on
# every run. A device is then one more entry in `BACKENDS`.
#
# To add one, name it in the environment and run the suite from a scratch
# environment that develops this checkout and adds the device package
# beside the test environment's own dependencies (`test/Project.toml`).
# The test environment itself must not gain a device package: CI has no
# device and would install it on every run for nothing.
# `jobs/gpu.toml` has SimLaunch build such an environment for CUDA
# (`env = "test+cuda"`); for Metal,
# from the repository root:
#
#     julia --project=<env> -e 'using Pkg; Pkg.develop(path = ".");
#         Pkg.add(url = "https://github.com/eschnett/IMEXRungeKutta.jl", rev = "main");
#         Pkg.add(["Metal", "ForwardDiff", "HDF5", "KernelAbstractions", "MPI", "MultiFloats",
#                  "OrdinaryDiffEqLowOrderRK", "OrdinaryDiffEqSSPRK", "Printf",
#                  "Random", "SHA", "SciMLBase", "StaticArrays", "Test"])'
#     TREEAMR_TEST_BACKEND=metal TREEAMR_TEST_DEVICE_ONLY=1 \
#         julia --project=<env> test/runtests.jl gpu_tests
#
# which is the laptop's device run (TESTING.md): this file by name, since
# it is in the gate tier and a run without file names is the quick tier,
# on the device only. Without `TREEAMR_TEST_DEVICE_ONLY` the CPU backend
# runs beside the device, and with `TREEAMR_TEST_TIER=gate` and no file
# name the whole suite runs in that environment, as `jobs/gpu.toml` does
# on an H200.
#
# `cuda`, `metal` and `amdgpu` are recognized. A backend that is named
# but not functional is reported and skipped rather than failing: the
# point is to make running on real hardware easy, not to make its
# absence an error. `jobs/gpu.toml` does exactly this on Symmetry's H200
# partition, which is where the Float64 CUDA numbers come from. For
# `amdgpu` the environment gets AMDGPU 2.8, the last release on
# KernelAbstractions 0.9, which uses the system ROCm (`module load
# rocm`); that is how it passes on Frontier's MI250X (HISTORY.md, M6).

using KernelAbstractions: CPU, get_backend, supports_float64, @kernel, @index

# A pointwise pass over every *stored* cell: the global index already is
# the stored index under `stored = true`, so this kernel adds no `G`.
@kernel function double_stored!(work, ::Val{D}) where {D}
    I = @index(Global, NTuple)
    c = ntuple(d -> I[d], Val(D))
    work[c..., 1, I[D + 1]] = 2 * work[c..., 1, I[D + 1]]
end

# The device package is loaded at top level, in its own statement, so
# that everything after it is compiled in a world that can see it.
# `include` evaluates this file statement by statement at top level even
# though `runtests.jl` calls it from inside a testset, which is what
# makes a conditional `using` legal here.
const GPU_NAME = lowercase(get(ENV, "TREEAMR_TEST_BACKEND", ""))

if GPU_NAME == "cuda"
    using CUDA
elseif GPU_NAME == "metal"
    using Metal
elseif GPU_NAME == "amdgpu"
    using AMDGPU
elseif !isempty(GPU_NAME)
    error("TREEAMR_TEST_BACKEND must be \"cuda\", \"metal\" or \"amdgpu\", got \"$GPU_NAME\"")
end

# Which backends to test, and in which element types. A device without
# hardware fp64 gets Float32 only — the mesh is generic in its float
# type precisely so that this is a configuration and not a port.
# `TREEAMR_TEST_T` narrows the types to one, `Float64` or `Float32`, and
# `TREEAMR_TEST_DEVICE_ONLY=1` leaves the CPU backend out where a device
# is named: the gate's GPU job runs one process a type on the device,
# since both types and the CPU backend in one process take 17 minutes on
# an H200, nearly all of it compilation (TESTING.md; job 623611), and
# the CPU backend is the CPU node's.
const GPU_ONLY_T = let want = get(ENV, "TREEAMR_TEST_T", "")
    want in ("", "Float64", "Float32") ||
        error("TREEAMR_TEST_T must be Float64 or Float32, got \"$want\"")
    want
end
gpu_types(types) = Tuple(T for T in types if GPU_ONLY_T in ("", string(T)))

const BACKENDS = let out = Any[]
    device = GPU_NAME == "cuda" ? (CUDA.functional() ? CUDABackend() : nothing) :
             GPU_NAME == "metal" ? (Metal.functional() ? MetalBackend() : nothing) :
             GPU_NAME == "amdgpu" ? (AMDGPU.functional() ? ROCBackend() : nothing) :
             nothing
    device !== nothing && get(ENV, "TREEAMR_TEST_DEVICE_ONLY", "") == "1" ||
        push!(out, ("CPU", CPU(), gpu_types((Float64, Float32))))
    if device === nothing
        isempty(GPU_NAME) ||
            @info "TREEAMR_TEST_BACKEND=$GPU_NAME is not functional here; CPU only"
    else
        types = gpu_types(supports_float64(device) ? (Float64, Float32) : (Float32,))
        @info "Testing on $(nameof(typeof(device))) in $types" *
              (length(out) == 0 ? ", and not on the CPU backend" : "")
        push!(out, (uppercase(GPU_NAME), device, types))
    end
    out
end

# Tolerances follow the type, as everywhere else in this suite: an
# absolute Float64 constant is meaningless at Float32.
gputol(::Type{T}, k=4096) where {T} = k * eps(T)

@testset "$bname: a field set is allocated where it is asked for: T=$T" for
        (bname, backend, types) in BACKENDS, T in types
    forest = Forest((2, 2); N=4, periodic=(true, true),
                    extents=ntuple(_ -> (zero(T), one(T)), 2))
    fs = FieldSet{T}(forest, 2; G=1, backend=backend)
    @test eltype(fs.work) === T
    @test typeof(get_backend(fs)) === typeof(backend)
    @test typeof(get_backend(statevector(fs))) === typeof(backend)
    # Fresh storage is zeroed through the kernel, not `fill!`.
    @test iszero(sum(Array(fs.work)))
end

@testset "$bname: a device rejects Float64 with a reason" for (bname, backend, _) in BACKENDS
    supports_float64(backend) && continue
    forest = Forest((2,); N=4, periodic=(true,))
    for T in (Float64, ComplexF64, SVector{3,Float64})
        @test_throws "no hardware Float64" FieldSet{T}(forest, 1; G=1, backend=backend)
    end
end

@testset "$bname: a schedule and a field set must agree on the backend" for
        (bname, backend, types) in BACKENDS
    bname == "CPU" && continue
    T = first(types)
    forest = Forest((2,); N=4, periodic=(true,),
                    extents=((zero(T), one(T)),))
    ops = Operators(prolongation=2, restriction=2)
    fs = FieldSet{T}(forest, 1; G=1, backend=backend)
    host = GhostSchedule(forest, ops; G=1, T=T)         # CPU stencils
    @test_throws "wrong memory" fill_ghosts!(fs, host)
end

@testset "$bname: ghost exchange is exact for polynomials: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The M2 claim, on whatever backend: a degree-(p-1) polynomial must
    # survive copy, restriction and prolongation exactly, including the
    # outer-boundary cells the cell-wise hook fills.
    p = 4
    ops = Operators(prolongation=p, restriction=p)
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> false, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)

    # Degree p-1 in each coordinate, which the operators reproduce
    # exactly. Note what the closure does *not* capture: a device kernel
    # argument has to be `isbits`, and a `Type` is not, so the element
    # type is taken from `x` rather than closed over. This is a real
    # sharp edge of writing callbacks for a device, and the reason it is
    # spelled out in the docstrings.
    poly = (x, v) -> begin
        acc = oftype(x[1], v)
        two = oftype(x[1], 2)
        for d in 1:D
            acc += x[d]^(p - 1) - two * x[d]
        end
        acc
    end

    G = 2
    fs = FieldSet{T}(forest, 2; G=G, backend=backend)
    schedule = GhostSchedule(fs, ops)
    fill_by_coordinates!(poly, fs)
    fill_ghosts!(fs, schedule; boundary=boundary_by_coordinates(poly))

    # Compare on the host against the analytic values, ghosts included.
    work = Array(fs.work)
    worst = zero(T)
    for b in 1:nblocks(fs), v in 1:2
        for idx in CartesianIndices(ntuple(_ -> forest.N + 2G, D))
            x = coordinates(T, fs, b, Tuple(idx))
            worst = max(worst, abs(work[Tuple(idx)..., v, b] - poly(x, v)))
        end
    end
    @test worst < gputol(T)
end

@testset "$bname: a staggered exchange runs on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The same claim for a vertex-like layout (M8). Two things here are
    # device-specific rather than merely centering-specific: the transfer
    # kernel now carries one stencil width *per dimension*, so its
    # `Val{Ps}` must still be `isbits` and its `CartesianIndices(Ps)` loop
    # must still compile; and the boundary kernel forms a position from
    # the centering, which must agree with `coordinates` on the host.
    ops = Operators(prolongation=2, restriction=2)
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> false, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)

    # Linear in each coordinate, which order 2 reproduces exactly. As
    # above, the element type comes from `x` rather than being closed
    # over: a kernel argument has to be `isbits`.
    poly = (x, v) -> begin
        acc = oftype(x[1], v)
        for d in 1:D
            acc += (1 + oftype(x[1], d)) * x[d]
        end
        acc
    end

    for C in (vertexcentered(D), facecentered(D, D))
        c = staggers(C)
        G = 1
        fs = FieldSet{T}(forest, 2; G=G, centering=C, backend=backend)
        schedule = GhostSchedule(fs, ops)
        fill_by_coordinates!(poly, fs)
        fill_ghosts!(fs, schedule; boundary=boundary_by_coordinates(poly))

        work = Array(fs.work)
        worst = zero(T)
        for b in 1:nblocks(fs), v in 1:2
            for idx in CartesianIndices(ntuple(d -> forest.N + 2G + c[d], D))
                x = coordinates(T, fs, b, Tuple(idx))
                worst = max(worst, abs(work[Tuple(idx)..., v, b] - poly(x, v)))
            end
        end
        @test worst < gputol(T)
    end
end

@testset "$bname: reflecting faces are filled on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # Mirrored transfers are ordinary groups with a parity factor, so on
    # a device they run in the same kernel as every other transfer, with
    # the factor table uploaded beside the storage. The NaN-prefilled
    # fill of `undefined_ghosts` over every combination of face kinds
    # checks that nothing is left unwritten or read before it is
    # written, in the device's own launch order.
    for kinds in Iterators.product(ntuple(_ -> FACE_KINDS, D)...),
        C in (cellcentered(D), vertexcentered(D))
        nnan, worst = undefined_ghosts(kinds, C; T=T, backend=backend)
        @test nnan == 0
        @test worst < 16 * gputol(T)
    end
end

@testset "$bname: bounded point values are clamped on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The clamp is a branch of the one transfer kernel, its bracket read
    # off stencil rows uploaded with the rest. On a device it must leave
    # nothing unwritten at reflecting and outflow faces, the derived wall
    # row included, and keep a surface positive through the fill.
    kinds = ntuple(d -> isodd(d) ? :reflect_hi : :outflow_lo, D)
    for C in (cellcentered(D), vertexcentered(D))
        nnan, _ = undefined_ghosts(kinds, C; T=T, backend=backend, bounded=true)
        @test nnan == 0
        forest = nested_forest(Val(D); T=T, N=8, periodic=ntuple(_ -> true, D))
        fs = FieldSet{T}(forest, 1; G=2, centering=C, backend=backend)
        # The element type comes from `x`, not a captured `T`, which is
        # not `isbits` and so cannot reach a device kernel.
        cliff = (x, v) -> x[1] < oftype(x[1], 1.3) ? one(x[1]) : oftype(x[1], 1.0e-13)
        fill_by_coordinates!(cliff, fs)
        fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4,
                                                     bounded=true)))
        lo, hi = extrema(Array(fs.work))
        @test T(1.0e-13) <= lo && hi <= 1
    end
end

@testset "$bname: stage P projects the mirror planes on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The wall plane of a vertex-like dimension is the block's own on both
    # sides (M22) and its own mirror image: the device's fill leaves an
    # even variable there as the host's does, bit for bit, and projects an
    # odd one onto zero, at every face kind and on a refined box.
    for kinds in Iterators.product(ntuple(_ -> (:outer, :reflect_both, :outflow_both),
                                          D)...)
        forest = faces_forest(kinds; T=T, N=8)
        parity = [ntuple(_ -> EvenParity, D),
                  ntuple(d -> kinds[d] === :reflect_both ? OddParity : EvenParity, D)]
        # Over a tuple, not `1:D`: `f` runs in a kernel, the CPU's too, where
        # a reduction over a range recurses, which device code may not (M18).
        f = (x, v) -> oftype(x[1], v) + sum(ntuple(d -> x[d] * x[d] / 8, Val(length(x))))
        works = map((CPU(), backend)) do be
            fs = FieldSet{T}(forest, 2; G=1, centering=vertexcentered(D), parity=parity,
                             backend=be)
            fill_by_coordinates!(f, fs)
            fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                         boundary=boundary_by_coordinates(f))
            Array(fs.work)
        end
        @test count(isnan, works[2]) == 0
        @test maximum(abs.(works[1] .- works[2])) < 16 * gputol(T)
        # The odd variable on every low reflecting wall plane, own points.
        zeros_ok = true
        for d in 1:D, b in 1:nleaves(forest)
            kinds[d] === :reflect_both || continue
            block_extent(forest, forest.leaves[b])[d][1] == forest.extents[d][1] || continue
            own = ntuple(e -> e == d ? (2:2) : (2:(size(works[2], e) - 1)), D)
            zeros_ok &= all(iszero, view(works[2], own..., 2, b))
        end
        @test zeros_ok
    end
end

@testset "$bname: the relative hook runs on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2, 3)
    # A linear case with data equal to it comes back exactly at every hook
    # ghost and to rounding everywhere, on every centering, from a kernel
    # that reads the block's own data; and nothing is left undefined.
    forest = nested_forest(Val(D); T=T, N=8)
    # The hook passes `f` to its kernel, so it takes its element type
    # from `x` rather than closing over `T`, which is not `isbits`, and
    # does its arithmetic in that type: Metal has no `Float64`.
    # And over a tuple, not `1:D` (M18).
    f = x -> oftype(x[1], 0.3) + sum(ntuple(d -> oftype(x[1], 2 + d) / 10 * x[d],
                                            Val(length(x))))
    for C in allcenterings(Val(D))
        fs = FieldSet{T}(forest, 1; G=ghosts_for(C, 4), centering=C, backend=backend)
        fill!(fs.work, T(NaN))
        fill_by_coordinates!((x, v) -> f(x), fs)
        fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                     boundary=CellBoundary(Relative(f)))
        work = Array(fs.work)
        @test count(isnan, work) == 0
        worst = maximum(b -> maximum(idx -> abs(work[Tuple(idx)..., 1, b] -
                                                 f(coordinates(fs, b, Tuple(idx)))),
                                     CartesianIndices(size(work)[1:D])), 1:nblocks(fs))
        @test worst < 16 * gputol(T)
    end
end

@testset "$bname: a rotating seam is filled on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (2, 3)
    # M12. Turned transfers are ordinary groups too, read through the
    # axis map and the variable table, both of which travel to the
    # device with the factor table; a pair's odd turns read the
    # partner's array. The NaN-prefilled fill of `undefined_rotated_ghosts`
    # checks that nothing is left unwritten or read before it is written
    # in the device's own launch order, and the polynomial data that no
    # turn, sign or variable went astray; the pair must land on the
    # CPU's numbers.
    # (The CPU runs the same fills, and more, in `rotate_tests.jl`; one
    # third dimension here, the reflecting one, which brings the parity
    # columns in beside the turns, keeps this file's cost down.)
    others = D == 2 ? (:periodic,) : (:reflect_lo,)
    for other in others, C in (cellcentered(D), vertexcentered(D))
        nnan, worst, s = undefined_rotated_ghosts(Val(D); rotating=(1, 2), other=other,
                                                  C=C, p=4, T=T, backend=backend)
        @test nnan == 0
        @test worst < 16 * gputol(T)
        @test any(g -> g.orientation != 0, s.phase1)
    end
    Ca, Cb = facecentered(D, 1), facecentered(D, 2)
    fa = (x, v) -> covariant_vector(x[1], x[2], v; poly=4)[1]
    fb = (x, v) -> covariant_vector(x[1], x[2], 3 - v; poly=4)[2]
    hook = (boundary_by_coordinates(fa), boundary_by_coordinates(fb))
    works = map((CPU(), backend)) do bk
        forest = rotating_forest(Val(D); rotating=(1, 2), T=T)
        a = FieldSet{T}(forest, 2; G=ghosts_for(Ca, 4), centering=Ca,
                        rotation=(-2, -1), backend=bk)
        b = FieldSet{T}(forest, 2; G=ghosts_for(Cb, 4), centering=Cb,
                        rotation=(2, 1), backend=bk)
        fill!(a.work, T(NaN))
        fill!(b.work, T(NaN))
        fill_by_coordinates!(fa, a)
        fill_by_coordinates!(fb, b)
        ops = Operators(prolongation=4, restriction=4)
        fill_ghosts!(RotationPair(a, b), (GhostSchedule(a, ops), GhostSchedule(b, ops));
                     boundary=hook)
        (Array(a.work), Array(b.work))
    end
    for (host, dev) in zip(works...)
        @test count(isnan, dev) == 0
        @test maximum(abs, host - dev) < gputol(T) * maximum(abs, host)
    end
end

@testset "$bname: a half-turn seam is filled on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (2, 3)
    # M14. Orientation 2 about the centre line, with the vertex-centered
    # seam slab partitioned one plane up: nothing unwritten or read before
    # it is written in the device's own launch order, and the polynomial
    # data reproduced; and interpolation beyond the seam on the host's
    # numbers.
    other = D == 2 ? :periodic : :reflect_lo
    for C in (cellcentered(D), vertexcentered(D))
        nnan, worst, s = undefined_halfturn_ghosts(Val(D); plane=(1, 2), other=other, C=C,
                                                   p=4, T=T, backend=backend)
        @test nnan == 0
        @test worst < 16 * gputol(T)
        @test any(g -> g.orientation == 2, s.phase1)
    end
    if D == 2
        f = halfturn_data(2, (1, 2), :periodic; poly=4)
        xs = [ntuple(d -> T((13j + 5d) % 97 // 97) * T(4) - T(2), 2) for j in 1:97]
        results = map((CPU(), backend)) do bk
            forest = halfturn_forest(Val(2); plane=(1, 2), other=:periodic, T=T)
            fs = FieldSet{T}(forest, 3; G=2, halfturn=vector_halfturn(2, (1, 2)),
                             backend=bk)
            fill_by_coordinates!(f, fs)
            fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                         boundary=boundary_by_coordinates(f))
            r = interpolate(fs, TreeAMR.todevice(bk, xs), Lagrange(4);
                            derivs=((0, 0), (1, 0), (0, 1)))
            Array(r.values)
        end
        @test maximum(abs, results[1] - results[2]) < gputol(T) * maximum(abs, results[1])
    end
end

@testset "$bname: interpolation through a rotating seam agrees with the host: T=$T" for
        (bname, backend, types) in BACKENDS, T in types
    # M12. The kernel folds a point beyond the seam back, reads the
    # turned variable and sign, and exchanges the derivatives for an odd
    # turn; the device must give the host's numbers over the whole
    # plane, three quarters of the points turned.
    f = rotating_data(2, (1, 2), :periodic; poly=4)
    xs = [ntuple(d -> T((13j + 5d) % 97 // 97) * T(4) - T(2), 2) for j in 1:97]
    derivs = ((0, 0), (1, 0), (0, 1))
    results = map((CPU(), backend)) do bk
        forest = rotating_forest(Val(2); rotating=(1, 2), T=T)
        fs = FieldSet{T}(forest, 3; G=2, rotation=vector_rotation(2, (1, 2)), backend=bk)
        fill_by_coordinates!(f, fs)
        fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                     boundary=boundary_by_coordinates(f))
        r = interpolate(fs, TreeAMR.todevice(bk, xs), Lagrange(4); derivs=derivs)
        @test typeof(get_backend(r.values)) === typeof(bk)
        Array(r.values)
    end
    @test maximum(abs, results[1] - results[2]) < gputol(T) * maximum(abs, results[1])
end

@testset "$bname: point interpolation agrees with the host: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # One kernel per batch, reading the leaves, the geometry, the parity
    # table and the points where the data is. The device must give the
    # host's numbers, including across a reflecting wall (the fold and
    # the parity sign) and for the excluded-region flags, and must report
    # an outside point from the host after the launch.
    kinds = D == 1 ? (:reflect_lo,) : (:reflect_lo, :outer)
    f, parity = parity_data(T, kinds, 4)
    roots = D == 1 ? 3 : 2
    xs = [ntuple(d -> T((13j + 5d) % 97 // 97) * (d == 1 ? T(roots + 1) : T(roots)) -
                      (d == 1 ? one(T) : zero(T)), D) for j in 1:97]
    derivs = (ntuple(_ -> 0, D), ntuple(d -> Int(d == 1), D), ntuple(d -> 2Int(d == 1), D))
    ball = Ellipsoid(ntuple(_ -> T(1), D), ntuple(_ -> T(1) / 2, D))
    results = map((CPU(), backend)) do bk
        fs = FieldSet{T}(faces_forest(kinds; T=T), 2; G=2, parity=parity, backend=bk)
        fill_by_coordinates!(f, fs)
        fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4));
                     boundary=boundary_by_coordinates(f))
        r = interpolate(fs, TreeAMR.todevice(bk, xs), Lagrange(4); derivs=derivs, exclude=ball)
        @test typeof(get_backend(r.values)) === typeof(bk)
        bk === backend && @test_throws "outside the domain" interpolate(
            fs, TreeAMR.todevice(bk, [ntuple(_ -> T(10), D)]), Lagrange(4))
        (Array(r.values), Array(r.excluded))
    end
    @test maximum(abs, results[1][1] - results[2][1]) < gputol(T) * maximum(abs, results[1][1])
    @test results[1][2] == results[2][2]
end

@testset "$bname: the interface fixup runs on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2, 3)
    # M8b. The fixup adds no kernel of its own — it is the transfer
    # kernel over one-plane target ranges — so what has to hold on a
    # device is that the schedule's stencils were uploaded with it and
    # that the generic per-batch `run_phase!` drives them. Two claims: a
    # linear field is *invariant* under the restriction (injection and
    # the exact two-cell average both reproduce it), and the device lands
    # on the same numbers as the CPU for data with no structure at all.
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> false, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)

    C = facecentered(D, 1)
    c = staggers(C)
    # A flux carries no ghosts, so its stored range *is* its closed
    # range: what a block computes for itself, its own high face
    # included.
    closed = CartesianIndices(ntuple(d -> 1:(forest.N + c[d]), D))

    hostfs = FieldSet{T}(forest, 2; G=0, centering=C)
    for b in 1:nblocks(hostfs), v in 1:2, idx in closed
        x = coordinates(T, hostfs, b, Tuple(idx))
        hostfs.work[Tuple(idx)..., v, b] = sum(x) + T(v)
    end
    linear = copy(hostfs.work)
    unify!(hostfs, UnifySchedule(hostfs))
    @test maximum(abs, hostfs.work .- linear) < gputol(T)

    # The same schedule over structureless data, on both backends. What
    # the numbers are does not matter; that the two agree bit for bit
    # does, so the assertion does not depend on the RNG stream.
    noise = T.(rand(MersenneTwister(42), size(linear)...))
    copyto!(hostfs.work, noise)
    unify!(hostfs, UnifySchedule(hostfs))

    fs = FieldSet{T}(forest, 2; G=0, centering=C, backend=backend)
    copyto!(fs.work, noise)
    unify!(fs, UnifySchedule(fs))
    @test Array(fs.work) == hostfs.work
end

@testset "$bname: packing and unpacking on the device reproduce the serial fill: T=$T" for
        (bname, backend, types) in BACKENDS, T in types
    # M7's exchange on a device. A pack's destination and an unpack's
    # source are a message buffer, which reaches the transfer kernel as a
    # `NamedTuple` that KernelAbstractions must adapt to device memory;
    # the buffers and slot offsets live on the backend; and the generic
    # per-group `run_phase!` drives the packs, which on the CPU are split
    # by source owner instead. Over simulated ranks in one process
    # (`exchange_tests.jl`), every rank's array must equal the serial
    # fill on the same backend bit for bit, mirrored transfers and the
    # interface restriction included.
    for (kinds, C) in (((:outer, :reflect_both), vertexcentered(2)),
                       ((:reflect_lo, :periodic), cellcentered(2)))
        same, _, nmirror, bad = lockstep_ghost_fill(faces_forest(kinds; T=T, N=8), 3, C,
                                                    PointValue, T; backend=backend)
        @test same
        @test bad == 0
        @test nmirror > 0
    end
    same, nremote, bad = lockstep_interfaces(faces_forest((:outer, :periodic); T=T, N=8),
                                             3, facecentered(2, 2), (1, 0), T;
                                             backend=backend)
    @test same && bad == 0 && nremote > 0
end

@testset "$bname: the conservative cycle conserves on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # M8b's acceptance claim, on whatever backend: the three-step
    # right-hand side of `burgers.jl` over the M3 two-level mesh keeps the
    # domain integral of `u` to within a few ulp, and the same run with
    # the fixup skipped does not.
    #
    # What is device-specific here is not the fixup — that has its own
    # test above — but the shape of the right-hand side around it: a
    # second field set per dimension with a different centering and no
    # ghosts, a kernel launched over the *closed* range, and a divergence
    # kernel whose flux argument is an `NTuple{D}` of device arrays,
    # which has to survive the adaptation of kernel arguments intact.
    ops = Operators(family=Conservative, prolongation=3, restriction=2)
    common = (; N=8, roots=4, ops=ops, fraction=0.5, limiter=:none, T=T,
              backend=backend)
    r = burgers_errors(Val(D); common...)
    control = burgers_errors(Val(D); common..., fixup=false)

    @test r.nblocks > 4^D                         # the mesh really is two-level
    @test isfinite(r.l1)
    @test r.drift <= 64 * eps(T) * r.scale
    @test control.drift > 100 * eps(T) * control.scale
    # The bounded prolongation conserves too, on the same backend.
    bounded = burgers_errors(Val(D); common...,
                             ops=Operators(family=Conservative, prolongation=3,
                                           restriction=2, bounded=true))
    @test isfinite(bounded.l1)
    @test bounded.drift <= 64 * eps(T) * bounded.scale
end

@testset "$bname: the cell hook reproduces the host hook exactly: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # `boundary_by_coordinates` used to be a host loop calling
    # `coordinates`; it is now a kernel forming the position from the
    # same origin and spacing. "Same expression" has to mean bit for
    # bit, or M5's thread-independence digests would have moved.
    ops = Operators(prolongation=2, restriction=2)
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> false, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    f = (x, v) -> sum(x) * oftype(x[1], v) + one(x[1])

    fs = FieldSet{T}(forest, 2; G=2, backend=backend)
    fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=boundary_by_coordinates(f))
    got = Array(fs.work)

    # The host formulation, spelled out here so the comparison is
    # against something independent of the implementation under test.
    hostfs = FieldSet{T}(forest, 2; G=2)
    want = zeros(T, size(got))
    schedule = GhostSchedule(hostfs, ops)
    for r in schedule.boundaries, v in 1:2, idx in r.region
        want[Tuple(idx)..., v, r.block] =
            f(coordinates(T, hostfs, Int(r.block), Tuple(idx)), v)
    end
    for r in schedule.boundaries, v in 1:2, idx in r.region
        @test got[Tuple(idx)..., v, r.block] === want[Tuple(idx)..., v, r.block]
    end
    @test !isempty(schedule.boundaries)
end

@testset "$bname: a stored-range launch reaches every ghost: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # `map_blocks!(...; stored = true)` is a third ndrange, not a third
    # kernel, so what has to hold on a device is only that the extent is
    # read off the storage that lives there. The pass is the shape its
    # consumer has: a pointwise map over every stored cell, ghosts
    # included, reading and writing the same cell.
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    G = 1
    fs = FieldSet{T}(forest, 2; G=G, backend=backend)
    fill!(fs.work, one(T))                        # ghosts included

    map_blocks!(double_stored!, fs, fs.work, Val(D); stored=true)
    want = ntuple(d -> forest.N + 2G, D)
    @test size(fs.work)[1:D] == want
    # Every stored cell of variable 1 was doubled; variable 2, which the
    # kernel does not touch, was not.
    work = Array(fs.work)
    @test all(==(T(2)), view(work, ntuple(_ -> Colon(), D)..., 1, :))
    @test all(==(one(T)), view(work, ntuple(_ -> Colon(), D)..., 2, :))
    @test count(==(T(2)), work) == prod(want) * nblocks(fs)
end

@testset "$bname: a launch with a workgroup size covers the same range: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # A device hands `workgroupsize` to the launch, the CPU keeps its
    # block-per-workgroup launch; either way every stored cell is visited
    # exactly once, including when the size does not divide the extent.
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    fs = FieldSet{T}(forest, 1; G=1, backend=backend)
    fill!(fs.work, one(T))
    map_blocks!(double_stored!, fs, fs.work, Val(D); stored=true,
                workgroupsize=(ntuple(_ -> 4, D)..., 1))
    @test all(==(T(2)), Array(fs.work))
end

@testset "$bname: the all-variables callbacks match the per-variable: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # `AllVariables` is a second kernel for each of the two coordinate
    # callbacks, with no variable axis in its ndrange and a tuple
    # unrolled over the variables at the end. Both of those are exactly
    # the kind of thing that compiles on the host and not on a device, so
    # the form runs here on whatever backend there is — and its result
    # must equal the per-variable form's bit for bit, which is the claim
    # `allvariables_tests.jl` makes on the CPU.
    ops = Operators(prolongation=2, restriction=2)
    forest = Forest(ntuple(_ -> 2, D); N=4, periodic=ntuple(_ -> false, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)

    # The element type comes from `x`, not from a captured `Type`: a
    # kernel argument has to be `isbits`.
    per = (x, v) -> sum(x) * oftype(x[1], v) + one(x[1])
    whole = AllVariables(x -> ntuple(v -> sum(x) * oftype(x[1], v) + one(x[1]), Val(2)))

    a = FieldSet{T}(forest, 2; G=1, backend=backend)
    b = FieldSet{T}(forest, 2; G=1, backend=backend)
    fill_by_coordinates!(per, a)
    fill_by_coordinates!(whole, b)
    @test Array(b.work) == Array(a.work)

    fill_ghosts!(a, GhostSchedule(a, ops); boundary=boundary_by_coordinates(per))
    fill_ghosts!(b, GhostSchedule(b, ops); boundary=boundary_by_coordinates(whole))
    @test Array(b.work) == Array(a.work)
    @test !iszero(sum(Array(a.work)))             # something was written

    # The host-side length check fires before the launch, on every
    # backend, because a kernel could not report it.
    short = FieldSet{T}(forest, 3; G=1, backend=backend)
    @test_throws "nvars = 3" fill_by_coordinates!(whole, short)
end

@testset "$bname: the WithPatch callbacks are handed the patch: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # `WithPatch` (M17) is a third and fourth kernel for each coordinate
    # callback, reading the block's patch from an uploaded `Int32` array.
    # Over two patches on one chart box, a callback that ignores the
    # patch must fill bit for bit what the form without it does, and one
    # that uses it must see 1 and 2 where the two patches are, per variable
    # and all at once alike, initial data and boundary values.
    ops = Operators(prolongation=2, restriction=2)
    half = ntuple(_ -> 2, D)
    box = ntuple(_ -> (zero(T), T(2)), D)
    forest = Forest{T}([(roots=half, extents=box), (roots=half, extents=box)]; N=4,
                       glue=[(from=(1, 1, 2), to=(2, 1, 1), map=ntuple(identity, D)),
                             (from=(2, 1, 1), to=(1, 1, 2), map=ntuple(identity, D))])
    per = (x, v) -> sum(x) * oftype(x[1], v) + one(x[1])
    blind = WithPatch((x, p, v) -> per(x, v))
    seen = WithPatch((x, p, v) -> oftype(x[1], 16p + v))
    whole = WithPatch(AllVariables((x, p) -> ntuple(v -> oftype(x[1], 16p + v), Val(2))))
    a, b, c, d = (FieldSet{T}(forest, 2; G=1, backend=backend) for _ in 1:4)
    fill_by_coordinates!(per, a)
    fill_by_coordinates!(blind, b)
    fill_by_coordinates!(seen, c)
    fill_by_coordinates!(whole, d)
    @test Array(b.work) == Array(a.work)
    @test Array(d.work) == Array(c.work)
    ps = block_patches(forest)
    @test sort(unique(ps)) == [1, 2]
    owned = ntuple(_ -> 2:5, D)
    @test all(Array(c.work)[owned..., v, k] == fill(T(16ps[k] + v), ntuple(_ -> 4, D))
              for v in 1:2, k in eachindex(ps))
    sched = GhostSchedule(a, ops)
    fill_ghosts!(a, sched; boundary=boundary_by_coordinates((x, v) -> per(x, v)))
    fill_ghosts!(b, sched; boundary=boundary_by_coordinates(blind))
    fill_ghosts!(c, sched; boundary=boundary_by_coordinates(seen))
    fill_ghosts!(d, sched; boundary=CellBoundary(WithPatch(AllVariables(
        (x, p, δ) -> ntuple(v -> oftype(x[1], 16p + v), Val(2))))))
    @test Array(b.work) == Array(a.work)
    @test Array(d.work) == Array(c.work)
end

@testset "$bname: the region hook is refused on a device, with a way out" for
        (bname, backend, types) in BACKENDS
    bname == "CPU" && continue
    T = first(types)
    forest = Forest((2,); N=4, periodic=(false,),
                    extents=((zero(T), one(T)),))
    ops = Operators(prolongation=2, restriction=2)
    fs = FieldSet{T}(forest, 1; G=1, backend=backend)
    schedule = GhostSchedule(fs, ops)
    region_form = (fs, b, key, δ, region) -> nothing
    @test_throws "CellBoundary" fill_ghosts!(fs, schedule; boundary=region_form)
end

@testset "$bname: firing_boxes matches a host sweep: T=$T, D=$D, N=$N" for
        (bname, backend, types) in BACKENDS, T in types,
        (D, N) in ((1, 8), (2, 8), (2, 20), (3, 8))
    # The block sizes cover fewer cells than the reduction has lanes, a
    # count that is not a multiple of the lane count, and one that is.
    forest = Forest(ntuple(_ -> 3, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    G = 1
    fs = FieldSet{T}(forest, 1; G=G, backend=backend)
    # A blob, so that some blocks fire in part, some wholly, some not at
    # all — the three cases the box reduction has to get right.
    centre = ntuple(_ -> T(3) / 8, D)
    width = T(0.01)
    fill_by_coordinates!((x, v) -> exp(-sum((x .- centre) .^ 2) / width), fs)

    thr = T(0.25)
    fires(work, idx, b, x) = work[idx..., 1, b] > thr
    got = firing_boxes(fires, fs)

    # The oracle: the same predicate, on the host, over the interior.
    work = Array(fs.work)
    N = forest.N
    for b in 1:nblocks(fs)
        hits = [Tuple(c) for c in CartesianIndices(ntuple(_ -> N, D))
                if work[ntuple(d -> Tuple(c)[d] + G, D)..., 1, b] > thr]
        n, box = got[b]
        @test n == length(hits)
        if isempty(hits)
            @test all(isempty, box)
        else
            for d in 1:D
                @test box[d] == minimum(h -> h[d], hits):maximum(h -> h[d], hits)
            end
        end
    end
    @test any(g -> g[1] > 0, got)                 # the test is not vacuous
    @test any(g -> g[1] == 0, got)
end

@testset "$bname: a complex and a vector-valued set agree with the host: T=$T" for
        (bname, backend, types) in BACKENDS, R in types, T in (Complex{R}, SVector{3,R})
    # The kernels accumulate in the payload and weigh in its real type
    # (M28): every one that touches a value is compiled for both kinds of
    # payload here, over a wall, whose factors are real too.
    f = payload_field(T)
    xs = [(R(2i - 9) / 10, R(mod(7i, 19)) / 10) for i in 1:9]
    tol = gputol(R)
    near(a, b) = all(c -> isapprox(component.(Array(a), c), component.(Array(b), c);
                                   rtol=tol), 1:payload_length(T))
    runs = map((CPU(), backend)) do bk
        forest = Forest{R}((2, 2); N=8, reflecting=((true, false), (false, false)))
        refine!(forest, first(forest.leaves))
        balance!(forest)
        fs = FieldSet{T}(forest, 2; G=2, centering=vertexcentered(2), backend=bk,
                         parity=[(OddParity, EvenParity), (EvenParity, EvenParity)])
        sched = GhostSchedule(fs, Operators(prolongation=4, restriction=4))
        fill_by_coordinates!(f, fs)
        fill_ghosts!(fs, sched; boundary=boundary_by_coordinates(f))
        filled = Array(fs.work)
        u = gather!(statevector(fs), fs)
        unify!(u, fs, sched)
        r = interpolate(fs, TreeAMR.todevice(bk, xs), Lagrange(4); derivs=((0, 0), (1, 1)))
        sums = (isunified(u, fs, sched), total_mass(fs), volume_weighted_norm(fs, u),
                volume_weighted_norm(fs, u; p=Inf))
        regrid!(forest, fs => sched; flags=fill(Refine, nleaves(forest)))
        (filled, r.values, fs.work, sums)
    end
    @test near(runs[1][1], runs[2][1])
    @test near(runs[1][2], runs[2][2])
    @test near(runs[1][3], runs[2][3])
    (host, dev) = (runs[1][4], runs[2][4])
    @test host[1] && dev[1]
    @test dev[2] isa T && near([host[2]], [dev[2]])
    @test dev[3] isa R && isapprox(dev[3], host[3]; rtol=tol)
    @test isapprox(dev[4], host[4]; rtol=tol)
end

@testset "$bname: regridding transfers conservatively: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # M4's conservation claim, driven by the device flagging path end to
    # end: flag on the backend, regrid, and the volume integral must
    # survive with the conservative family.
    ops = Operators(prolongation=3, restriction=2, family=Conservative)
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    fs = FieldSet{T}(forest, 1; G=2, backend=backend)
    schedule = GhostSchedule(fs, ops)
    centre = ntuple(_ -> T(1) / 2, D)
    width = T(0.05)
    fill_by_coordinates!((x, v) -> exp(-sum((x .- centre) .^ 2) / width), fs)
    fill_ghosts!(fs, schedule)

    before = total_mass(fs)
    thr = T(0.5)
    fires(work, idx, b, x) = work[idx..., 1, b] > thr
    flags = map(firing_boxes(fires, fs)) do (n, box)
        n == 0 ? Coarsen : (Refine, box)
    end
    @test regrid!(forest, fs => schedule; flags=flags)
    @test nleaves(forest) > 3^D                   # something really refined
    @test total_mass(fs) ≈ before rtol = gputol(T, 256)
end

@testset "$bname: an element set fills and regrids exactly on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (2, 3)
    # M16 on the backend: the one-stage fill writes every face ghost,
    # exact for data of degree P-1 (a coarse ghost's R loses a degree),
    # the hook's at the outer faces included, and no edge or corner ghost;
    # the regrid refines and coarsens data of degree P exactly, from owned
    # points only; and the GLL mass is the polynomial's integral
    # throughout. The node offsets go to the backend beside the origins,
    # so every position kernel reads them there. The callbacks capture
    # integers only, and form every constant from `x`.
    P, N = 3, 8
    ops = Operators(family=ElementLocal)
    forest = Forest{T}(ntuple(_ -> 2, D); N=N, extents=ntuple(_ -> (zero(T), one(T)), D))
    for _ in 1:2
        refine!(forest, first(forest.leaves))
        balance!(forest)
    end
    poly(deg) = (x, v) -> begin
        acc = oftype(x[1], v)
        for d in 1:D
            acc += (x[d] + oftype(x[1], d))^deg
        end
        acc
    end
    fs = FieldSet{T}(forest, 1; G=1, centering=elementcentered(D), P=P, backend=backend)
    sched = GhostSchedule(fs, ops)
    fs.work .= T(NaN)
    f = poly(P - 1)
    fill_by_coordinates!(f, fs)
    fill_ghosts!(fs, sched; boundary=boundary_by_coordinates(f))
    work = Array(fs.work)
    worst, edges = zero(T), true
    for b in 1:nblocks(fs), I in CartesianIndices(ntuple(_ -> N + 2, D))
        i = Tuple(I)
        if count(d -> !(2 <= i[d] <= N + 1), 1:D) >= 2
            edges &= isnan(work[i..., 1, b])
        else
            worst = max(worst, abs(work[i..., 1, b] - f(coordinates(T, fs, b, i), 1)))
        end
    end
    scale = T(1 + D * (D + 1)^(P - 1))
    @test edges
    @test worst < gputol(T) * scale

    g = poly(P)
    owned_error() = begin
        w = Array(fs.work)
        maximum(b -> maximum(I -> abs(w[(Tuple(I) .+ 1)..., 1, b] -
                                      g(coordinates(T, fs, b, Tuple(I) .+ 1), 1)),
                             CartesianIndices(ntuple(_ -> N, D))), 1:nblocks(fs))
    end
    integral = 1 + sum(d -> (big(d + 1)^(P + 1) - big(d)^(P + 1)) // (P + 1), 1:D)
    scale = T(1 + D * (D + 1)^P)
    fill_by_coordinates!(g, fs)
    @test total_mass(fs) ≈ T(integral) rtol = gputol(T)
    nb = nblocks(fs)
    @test regrid!(forest, fs => sched; flags=fill(Refine, nb))
    @test nblocks(fs) == 2^D * nb
    @test owned_error() < gputol(T) * scale
    @test total_mass(fs) ≈ T(integral) rtol = gputol(T)
    @test regrid!(forest, fs => GhostSchedule(fs, ops); flags=fill(Coarsen, nblocks(fs)))
    @test nblocks(fs) == nb
    @test owned_error() < gputol(T) * scale
    @test total_mass(fs) ≈ T(integral) rtol = gputol(T)
end

@testset "$bname: ElementPolynomial interpolation agrees with the host: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (2, 3)
    # M19's basis in its kernel, from the working array and from a state
    # vector, with a derivative, at points in located and in plain form.
    # Its weights must be inferred for the kernel to compile for a device
    # at all: a closure that captured a reassigned variable once boxed it,
    # which the CPU runs and a device refuses (CUDA) or crashes on (Metal).
    P, N = 3, 8
    forest = Forest{T}(ntuple(_ -> 2, D); N=N, extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, first(forest.leaves))
    balance!(forest)
    wave = (x, v) -> begin
        acc = one(x[1])
        for d in 1:D
            acc *= cos(x[d] * oftype(x[1], 3) + oftype(x[1], v * d) / oftype(x[1], 5))
        end
        acc
    end
    xs = [ntuple(d -> T((13j + 5d) % 97 // 97), D) for j in 1:97]
    derivs = (ntuple(_ -> 0, D), ntuple(d -> Int(d == 1), D))
    results = map((CPU(), backend)) do bk
        fs = FieldSet{T}(forest, 2; G=1, centering=elementcentered(D), P=P, backend=bk)
        fill_by_coordinates!(wave, fs)
        u = statevector(fs)
        gather!(u, fs)
        pts = TreeAMR.todevice(bk, xs)
        a = interpolate(fs, pts, ElementPolynomial(); derivs=derivs)
        b = interpolate(fs, u, locate(fs.forest, pts), ElementPolynomial(); derivs=derivs)
        @test typeof(get_backend(b.values)) === typeof(bk)
        (Array(a.values), Array(b.values))
    end
    for k in 1:2
        @test maximum(abs, results[1][k] - results[2][k]) <
              gputol(T) * maximum(abs, results[1][k])
    end
end

@testset "An element set's groups launch flat as they do shaped, bit for bit: D=$D" for
        D in (2, 3)
    # A device launches an element set's transfers flat, over the full
    # sum; the CPU launches them shaped, and skips the taps of the unit
    # rows of I at the faces (and the centre node of an even P). Every
    # group of an element fill, the mirrored copies at a reflecting wall
    # included, and of the regrid's refining and coarsening, run both
    # ways from the same finite data, must agree in every bit, or a device
    # and the CPU would disagree on an element set.
    rng = Xoshiro(20261030 + D)
    P, N = 2, 6
    ops = Operators(family=ElementLocal)
    forest = Forest(ntuple(_ -> 2, D); N=N, reflecting=ntuple(d -> (d == 1, false), D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    for _ in 1:2
        refine!(forest, first(forest.leaves))
        balance!(forest)
    end
    parity = [ntuple(d -> d == 1 ? OddParity : EvenParity, D), ntuple(_ -> EvenParity, D)]
    fs = FieldSet(forest, 2; G=1, centering=elementcentered(D), P=P, parity=parity)
    data = finite_fill!(rng, similar(fs.work))
    launch(dest, group; flat) = begin
        fill!(dest, 0)
        TreeAMR.run_group!(dest, data, group, fs.nvars, TreeAMR.CPU(); flat=flat,
                           tables=fs.tables)
        copy(reinterpret(UInt64, vec(dest)))
    end
    nsingle = nmirror = 0
    groups = Any[GhostSchedule(fs, ops).phase1...]
    old = copy(forest.leaves)
    for flag in (Refine, Coarsen)
        new = complete_marks(forest, fill(flag, nleaves(forest)))
        append!(groups, TreeAMR.transfer_groups(Float64, forest, fs.G, staggers(fs), old,
                                                new, ops, TreeAMR.CPU(); P=P))
    end
    @test Set(g.kind for g in groups) == Set((:copy, :prolong, :restrict))
    for g in groups
        dest = similar(data, size(data)[1:(D + 1)]...,
                       max(maximum(g.targetblocks), size(data, D + 2)))
        nsingle += any(s -> any(!iszero, s.single), g.stencils)
        nmirror += scales(forest, g)
        full = launch(dest, full_sum(g); flat=false)
        @test launch(dest, g; flat=false) == full
        @test launch(dest, g; flat=true) == full
    end
    @test nsingle > 0                              # the one-tap path was taken
    @test nmirror > 0                              # and the mirrored copies
end

@testset "$bname: the volume-weighted norm agrees with the CPU: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The device reduction folds each block over 256 lanes; the CPU one
    # is a host `sum` over views. They cannot be bit-identical — the
    # summation orders differ — but they must agree to the precision's
    # roundoff.
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    four = T(4)
    f = (x, v) -> sin(four * x[1]) + oftype(x[1], v)

    dev = FieldSet{T}(forest, 2; G=1, backend=backend)
    fill_by_coordinates!(f, dev)
    u = statevector(dev)
    gather!(u, dev)

    host = FieldSet{T}(forest, 2; G=1)
    fill_by_coordinates!(f, host)
    uh = statevector(host)
    gather!(uh, host)

    @test volume_weighted_norm(dev, u) ≈ volume_weighted_norm(host, uh) rtol = gputol(T)
    @test volume_weighted_norm(dev, u; p=Inf) ≈
          volume_weighted_norm(host, uh; p=Inf) rtol = gputol(T)
    @test total_mass(dev) ≈ total_mass(host) rtol = gputol(T, 65536)
end

@testset "$bname: block_mapreduce agrees with a host sweep: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The reduction an application builds its own diagnostics on. The
    # device forms the per-block values in two launches and the host in
    # threaded `mapreduce`s over views; only the association of `op`
    # differs, so `max` and an integer count must agree exactly and a
    # sum to the precision's roundoff. The host field set takes a *copy*
    # of the device's values rather than evaluating `f` again: a
    # device's `sin` may differ from the host's by an ulp (Metal does, in
    # Float32, at some points), and that would be the data disagreeing,
    # not the reduction.
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    four = T(4)
    f = (x, v) -> sin(four * x[1]) + oftype(x[1], v)

    dev = FieldSet{T}(forest, 2; G=2, backend=backend)
    fill_by_coordinates!(f, dev)
    host = FieldSet{T}(forest, 2; G=2)
    copyto!(host.work, Array(dev.work))

    half = T(1) / 2
    for vars in (1, 1:2)
        @test block_mapreduce(abs, max, zero(T), dev; vars=vars) ==
              block_mapreduce(abs, max, zero(T), host; vars=vars)
        @test block_mapreduce(x -> abs(x) > half, +, 0, dev; vars=vars) ==
              block_mapreduce(x -> abs(x) > half, +, 0, host; vars=vars)
        @test block_mapreduce(identity, +, zero(T), dev; vars=vars) ≈
              block_mapreduce(identity, +, zero(T), host; vars=vars) rtol = gputol(T)
    end

    # The state-vector form reads a different array with a different
    # ghost offset, so it is exercised separately.
    u = statevector(dev)
    gather!(u, dev)
    uh = statevector(host)
    gather!(uh, host)
    @test block_mapreduce(abs, max, zero(T), dev, u) ==
          block_mapreduce(abs, max, zero(T), host, uh)
end

@testset "$bname: a fold agrees with the host's: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # The fold over points (M15) runs over lanes on a device and in one
    # lane per block on the host: the extrema, the counts and the bins
    # must agree exactly and the sums to roundoff. The accumulator holds
    # bins chosen by position and a tag, so the geometry and the tags
    # reach the device as well as the values. No point lies near the
    # slab's edge at 0.45, so an ulp in a device position cannot move one.
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    four = T(4)
    f = (x, v) -> sin(four * x[1]) + oftype(x[1], v)
    dev = FieldSet{T}(forest, 2; G=2, backend=backend)
    fill_by_coordinates!(f, dev)
    host = FieldSet{T}(forest, 2; G=2)
    copyto!(host.work, Array(dev.work))

    edge = T(0.45)
    bin = (n = Sum(0), sq = Sum(zero(T)), peak = Max(zero(T)), low = Min(T(Inf)))
    init = (bins = (bin, bin), fine = Sum(0))
    rf(acc, p) = (bins = addto(acc.bins, p.x[1] < edge ? 1 : 2,
                               (n = Sum(1), sq = Sum(p.u[1] * p.u[2]),
                                peak = Max(abs(p.u[1])), low = Min(p.u[2]))),
                  fine = TreeAMR.combine(acc.fine, Sum(Int(p.tag))))
    fine = k -> level(k) == 1
    rd = mesh_fold(rf, TreeAMR.combine, init, dev; tag=fine)
    rh = mesh_fold(rf, TreeAMR.combine, init, host; tag=fine)
    @test rd.fine == rh.fine
    for k in 1:2
        @test rd.bins[k].n == rh.bins[k].n
        @test rd.bins[k].peak == rh.bins[k].peak
        @test rd.bins[k].low == rh.bins[k].low
        @test rd.bins[k].sq.value ≈ rh.bins[k].sq.value rtol = gputol(T)
    end
    @test isequal(rd, mesh_fold(rf, TreeAMR.combine, init, dev; tag=fine))

    u = statevector(dev)
    gather!(u, dev)
    uh = statevector(host)
    gather!(uh, host)
    @test mesh_fold(rf, TreeAMR.combine, init, dev, u; tag=fine).bins[2].peak ==
          rh.bins[2].peak
end

@testset "$bname: a device reduction returns the same bits twice: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # Two launches with a fixed lane fold and no atomics: the result may
    # differ from the host's association, but never from itself.
    forest = Forest(ntuple(_ -> 3, D); N=8, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    four = T(4)
    fs = FieldSet{T}(forest, 2; G=2, backend=backend)
    fill_by_coordinates!((x, v) -> sin(four * x[1]) + oftype(x[1], v), fs)
    half = T(1) / 2
    for (f, op, init) in ((identity, +, zero(T)), (abs, max, zero(T)),
                          (x -> abs(x) > half, +, 0))
        @test isequal(block_mapreduce(f, op, init, fs), block_mapreduce(f, op, init, fs))
    end
    @test mesh_mapreduce(identity, +, zero(T), fs) ===
          mesh_mapreduce(identity, +, zero(T), fs)
    fires(work, idx, b, x) = work[idx..., 1, b] > half
    @test firing_boxes(fires, fs) == firing_boxes(fires, fs)
end

@testset "$bname: a device reduction handles blocks of any size: T=$T, D=$D, N=$N" for
        (bname, backend, types) in BACKENDS, T in types,
        (D, N) in ((1, 4), (2, 12), (2, 20), (3, 8))
    # Fewer cells than lanes, a cell count that is not a multiple of the
    # lane count, and an exact multiple, against the host on each. The
    # host reduces a copy of the device's values, for the reason given
    # in the `block_mapreduce` testset above — this is where the ulp was
    # found.
    forest = Forest(ntuple(_ -> 2, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (zero(T), one(T)), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    four = T(4)
    f = (x, v) -> sin(four * x[1]) + oftype(x[1], v)
    dev = FieldSet{T}(forest, 2; G=2, backend=backend)
    fill_by_coordinates!(f, dev)
    host = FieldSet{T}(forest, 2; G=2)
    copyto!(host.work, Array(dev.work))
    half = T(1) / 2
    @test block_mapreduce(abs, max, zero(T), dev) ==
          block_mapreduce(abs, max, zero(T), host)
    @test block_mapreduce(x -> abs(x) > half, +, 0, dev) ==
          block_mapreduce(x -> abs(x) > half, +, 0, host)
    @test block_mapreduce(identity, +, zero(T), dev) ≈
          block_mapreduce(identity, +, zero(T), host) rtol = gputol(T)
    @test mesh_mapreduce(identity, +, zero(T), dev) ≈
          mesh_mapreduce(identity, +, zero(T), host) rtol = gputol(T)
    @test total_mass(dev) ≈ total_mass(host) rtol = gputol(T, 65536)
end

# --- the acceptance test -------------------------------------------------

@testset "$bname: M3 convergence reproduced: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # `HISTORY.md`'s M6 acceptance criterion: the M3 convergence result, on
    # a device. Order-4 operators with G = 2 over a two-level mesh give
    # 2nd order, by the interface-order rule. Cell-centered, spelled out:
    # this is the M3 study, and `wave_errors` is vertex-centered by
    # default from M8 on.
    #
    # The resolutions differ by precision, and deliberately. The error
    # measured here is a truncation error, which is the same number in
    # every precision, while the roundoff floor it has to clear moves:
    # in Float32, D = 1 at N = 64 is already at its floor (measured — the
    # rate over N = 16…128 collapses to 0.73), because the step count
    # grows with N. So Float32 is measured over the range where the
    # truncation error still dominates. This is the same caveat `CODE.md`
    # records for negative accuracy assertions, in its positive form.
    ops = Operators(prolongation=4, restriction=4)
    Ns = T === Float64 ? (8, 16, 32) : (D == 1 ? (16, 32) : (8, 16, 32))
    hs, l2 = T[], T[]
    for N in Ns
        r = wave_errors(Val(D); N=N, G=2, ops=ops, centering=cellcentered(D),
                        T=T, backend=backend)
        push!(hs, r.h)
        push!(l2, r.l2)
        @test isfinite(r.l2)
        @test r.nblocks > 2^D                     # refinement really happened
    end
    @test all(l2[i] > l2[i + 1] for i in 1:(length(l2) - 1))
    @test convergence_rate(Float64.(hs), Float64.(l2)) ≈ 2.0 atol = 0.15
end

@testset "$bname: vertex convergence reproduced: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (1, 2)
    # M8a's acceptance criterion on a device: the same 2nd-order result
    # on a *staggered* layout, at G = 1. Three things here are
    # device-specific rather than merely centering-specific — the
    # per-dimension stencil widths the transfer kernel carries as a
    # `Val` of a tuple, the exchange filling a shared plane that the
    # state vector does not hold, and the regrid-free but
    # prolongation-heavy two-level mesh — and all three run through the
    # same launches as the cell-centered study above.
    ops = Operators(prolongation=4, restriction=4)
    Ns = T === Float64 ? (8, 16, 32) : (D == 1 ? (16, 32) : (8, 16, 32))
    hs, l2 = T[], T[]
    for N in Ns
        r = wave_errors(Val(D); N=N, G=1, ops=ops, centering=vertexcentered(D),
                        T=T, backend=backend)
        push!(hs, r.h)
        push!(l2, r.l2)
        @test isfinite(r.l2)
        @test r.nblocks > 2^D                     # refinement really happened
    end
    @test all(l2[i] > l2[i + 1] for i in 1:(length(l2) - 1))
    @test convergence_rate(Float64.(hs), Float64.(l2)) ≈ 2.0 atol = 0.15
end

# A right-hand side through the whole state, written at every own point,
# the closed range (M22).
@kernel function glue_index!(du, ::Val{D}, ::Val{NV}) where {D,NV}
    I = @index(Global, NTuple)
    J = ntuple(d -> I[d], Val(D))
    b = I[D + 1]
    @inbounds for v in 1:NV
        du[J..., v, b] = v * sum(J) + 100b
    end
end

# A polynomial of degree five in each chart coordinate, different in
# each patch, in the element type of the position.
gpu_glue_poly(ξ::NTuple{2}, p) =
    (u = ξ ./ 2; one(u[1]) / 2 + p * u[1]^5 + 2u[1]^3 * u[2]^4 - (p + 1) * u[2]^5 +
                 u[1] * u[2])
gpu_glue_poly(ξ::NTuple{3}, p) =
    (u = ξ ./ 2; one(u[1]) / 2 + p * u[1]^5 + 2u[1]^3 * u[2]^4 * u[3]^2 -
                 (p + 1) * u[3]^5 + u[1] * u[2] * u[3] + u[2]^5 / 3)

@testset "$bname: ghosts across a glue and stage A run on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (2, 3)
    # M20 and M22. The glue plan's tables and stage A's travel to the
    # device at the build and their kernels run there. So the state
    # round-trips through `scatter!` and `gather!` bit for bit, the fill
    # leaves nothing unwritten and lands on the CPU's numbers, stage A's
    # means included, a fold over the primaries of the state vector or the
    # working array counts each glued face point once, a right-hand side
    # reaches every own point, and in 2D a regrid moves the closed blocks,
    # all as on the CPU.
    make() = D == 2 ? kinked_forest(2) : ball_forest(seven_ball(2, 1))
    atlas = D == 2 ? KINKED : seven_ball(2, 1)
    ops = D == 2 ? KINKED_OPS : BALL_OPS
    hook = D == 2 ? nothing : CellBoundary(WithPatch((x, p, v, δ) -> v * gpu_glue_poly(x, p)))
    out = map((CPU(), backend)) do bk
        forest = make()
        fs = FieldSet{T}(forest, 2; G=3, centering=vertexcentered(D), glue=:interpolate,
                         backend=bk)
        host = FieldSet{T}(make(), 2; G=3, centering=vertexcentered(D), glue=:interpolate)
        fill_from_owned!(host, GhostSchedule(host, ops; atlas=atlas), gpu_glue_poly;
                         boundary=hook)
        uh = statevector(host)
        gather!(uh, host)
        u = statevector(fs)
        copyto!(u, uh)
        fill!(fs.work, T(NaN))
        scatter!(fs, u)
        back = statevector(fs)
        gather!(back, fs)
        sched = GhostSchedule(fs, ops; atlas=atlas)
        fill_ghosts!(fs, sched; boundary=hook)
        count1(acc, p) = acc + 1
        folds = (mesh_fold(count1, +, 0, fs; primaries=true),
                 mesh_fold(count1, +, 0, fs, u; primaries=true),
                 mesh_mapreduce(x -> 1, +, 0, fs, u; primaries=true))
        du = statevector(fs)
        fill!(du, T(NaN))
        map_blocks!(glue_index!, fs, statearray(du, fs), Val(D), Val(2))
        regridded = nothing
        if D == 2
            rs = FieldSet{T}(kinked_forest(4), 2; G=3, centering=vertexcentered(D),
                             glue=:interpolate, backend=bk)
            ru = statevector(rs)
            copyto!(ru, T.(1:statelength(rs)) ./ T(statelength(rs)))
            scatter!(rs, ru)
            regrid!(rs.forest, rs => GhostSchedule(rs, ops; atlas=atlas);
                    flags=fill(Refine, nblocks(rs)))
            rv = statevector(rs)
            gather!(rv, rs)
            regridded = Array(rv)
        end
        return (Array(back) == uh, Array(fs.work), folds, Array(du), Array(u), regridded)
    end
    (okh, wh, fh, duh, uh, rh), (okd, wd, fd, dud, ud, rd) = out
    @test okh && okd
    @test isnan.(wd) == isnan.(wh)
    good = .!isnan.(wh)
    @test maximum(abs, wd[good] - wh[good]) < gputol(T) * maximum(abs, wh[good])
    @test fd == fh
    @test fh[1] == fh[2] && fh[3] == 2 * fh[1]
    @test !any(isnan, duh) && dud == duh
    # The regrid to rounding, not bit for bit: its prolongation is sums of
    # products, which CUDA contracts into fused multiply-adds and the CPU
    # does not. Measured on an H200 (M22 step 10, Float32): 951 of 9,072
    # entries differ, by at most 2 ulps, and the device and the host are
    # each within 2.6 ulps of the same regrid in Float64.
    if D == 2
        @test size(rd) == size(rh)
        @test maximum(abs, rd - rh) < gputol(T) * maximum(abs, rh)
    end
end

@testset "$bname: a glue_positive fill is the CPU's on the device: T=$T, D=$D" for
        (bname, backend, types) in BACKENDS, T in types, D in (2, 3)
    # AMR-18. Stencils of one point along some dimensions and two along
    # others, cell-centered: the uploaded widths must be honoured, since a
    # kernel that read two points throughout would add a weight of zero
    # times whatever lies past the first. The sources being positive, so is
    # every ghost, on the device too.
    atlas = D == 2 ? KINKED : seven_ball(2, 1)
    ops = Operators(prolongation=2, restriction=2, glue=2, glue_positive=true)
    zerohook = CellBoundary(AllVariables((x, δ) -> (zero(x[1]), zero(x[1]))))
    wh, wd = map((CPU(), backend)) do bk
        forest = D == 2 ? kinked_forest(2) : ball_forest(seven_ball(2, 1))
        fs = FieldSet{T}(forest, 2; G=1, centering=cellcentered(D), glue=:interpolate,
                         backend=bk)
        u = statevector(fs)
        copyto!(u, T.(1:statelength(fs)) ./ T(statelength(fs)))
        fill!(fs.work, T(NaN))
        scatter!(fs, u)
        sched = GhostSchedule(fs, ops; atlas=atlas)
        @test extrema(Iterators.flatten(sched.glueplan.width)) == (1, 2)
        fill_ghosts!(fs, sched; boundary=zerohook)
        return Array(fs.work)
    end
    @test isnan.(wd) == isnan.(wh)
    good = .!isnan.(wh)
    @test maximum(abs, wd[good] - wh[good]) < gputol(T) * maximum(abs, wh[good])
    @test all(>=(0), wd[good])
end

@testset "$bname: turned glue entries fill and regrid on the device: T=$T" for
        (bname, backend, types) in BACKENDS, T in types
    # M21. A brick's seams written as glue entries of the one patch they
    # are: the turned copy's variable map and sign from the set's tables on
    # the device, the corner at the axis composed, the axis projected; then
    # a regrid at the seam, which a turned glue allows. Nothing unwritten,
    # and the CPU's numbers.
    for (turn, glue, map_) in
        (((rotating=(1, 2),), [(from=(1, 1, 1), to=(1, 2, 1), map=(-2, 1), turn=1),
                                (from=(1, 2, 1), to=(1, 1, 1), map=(2, -1), turn=3)],
          (rotation=(1, -3, 2),)),
         ((halfturn=(1, 2),), [(from=(1, 1, 1), to=(1, 1, 1), map=(-1, -2), turn=2)],
          (halfturn=(1, -2, -3),)))
        f(x, v) = (sin(x[1] + 2x[2]), cos(3x[1] - x[2]), x[1] * x[2])[v]
        ops = Operators(prolongation=2, restriction=2)
        out = map((CPU(), backend)) do bk
            forest = Forest{T}([(roots=(2, 2),)]; N=4, glue=glue, turn...)
            fs = FieldSet{T}(forest, 3; G=1, centering=vertexcentered(2), backend=bk,
                             map_...)
            fill!(fs.work, T(NaN))
            fill_by_coordinates!(f, fs)
            fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=boundary_by_coordinates(f))
            filled = Array(fs.work)
            seam = [any(d -> block_extent(forest, blockkey(fs, b))[d][1] == 0, 1:2) ?
                    Refine : Keep for b in 1:nblocks(fs)]
            regrid!(forest, fs => GhostSchedule(fs, ops); flags=seam,
                    boundary=boundary_by_coordinates(f))
            fill_ghosts!(fs, GhostSchedule(fs, ops); boundary=boundary_by_coordinates(f))
            return filled, Array(fs.work), copy(forest.leaves)
        end
        @test !any(isnan, out[2][1]) && !any(isnan, out[2][2])
        @test out[1][3] == out[2][3]
        for i in 1:2
            @test maximum(abs, out[1][i] - out[2][i]) <= 16 * gputol(T)
        end
    end
end

@testset "$bname: ghosts folded beside a symmetry plane run on the device: T=$T" for
        (bname, backend, types) in BACKENDS, T in types
    # M21. The kinked strip beside its mirror and beside its half turn's
    # seam: the glue plan's per-ghost variable column and sign travel to the
    # device with its tables, and the kernels apply them there. Nothing
    # unwritten, and the CPU's numbers.
    for sym in (:mirror, :half)
        out = map((CPU(), backend)) do bk
            fs, _ = strip_set(strip_forest(sym; T=T), sym, vertexcentered(2); T=T,
                              backend=bk)
            Array(fs.work)
        end
        @test !any(isnan, out[2])
        @test maximum(abs, out[1] - out[2]) <= 16 * gputol(T)
    end
end

@testset "$bname: interpolate! folds past a symmetry plane on the device: T=$T" for
        (bname, backend, types) in BACKENDS, T in types
    # M21. Points past the strip's half turn's seam, through the atlas in
    # `T`: the per-patch fold table, the fold in the location kernel, the
    # turned variables and the folded chain rule all on the device, giving
    # the CPU's numbers.
    atlas = strip_in(T)
    xs = [(T(3.8 * ((7j) % 31) / 31 - 1.9), T(1.5 * ((11j) % 29) / 29 - 0.75)) for j in 1:40]
    out = map((CPU(), backend)) do bk
        forest = strip_forest(:half; T=T)
        fs = FieldSet{T}(forest, 3; G=1, centering=elementcentered(2), P=3, backend=bk,
                         strip_keywords(Val(:half))...)
        fill_by_coordinates!(WithPatch((ξ, p, v) ->
                                           strip_data(Val(:half),
                                                      TreeAMR.chart_map(atlas, ξ, p))[v]), fs)
        r = interpolate(fs, TreeAMR.todevice(bk, xs), ElementPolynomial();
                        derivs=((0, 0), (1, 0), (0, 1)), atlas=atlas)
        Array(r.values)
    end
    @test maximum(abs, out[1] - out[2]) <= 64 * gputol(T) * maximum(abs, out[1])
end

@testset "$bname: a group fills and unifies on the device as on the host: $name, T=$T" for
        (bname, backend, types) in BACKENDS, T in types,
        (name, make, glue) in (("a swapped glue", () -> laid_out((4, 3), ((1, 2), (2, 1)))[1],
                                :copy),
                               ("the five-patch disk", () -> ball_forest(five_disk(2, 1); N=4),
                                :interpolate))
    # M25. The edge sets of a chart one-form as a group: across a glue that
    # exchanges axes a turned transfer reads the other member's array,
    # which the device's flat launch takes from the tuple of the members'
    # arrays as the CPU's shaped one does; across the disk's kinked glues
    # stage A averages the copies over the members in one plan, its
    # kernels taking the tuples of the members' arrays and tables. Filled
    # and then unified as a state, every stored point must be the CPU's,
    # the ghosts beyond a kinked glue left unwritten alike.
    A = TensorField(:A, 1; basis=:chart)
    function members(bk)
        forest = make()
        return [FieldSet{T}(forest, 1; G=1, centering=edgecentered(2, a), components=[A[a]],
                            glue=glue, backend=bk) for a in 1:2]
    end
    host = members(CPU())
    for (a, fs) in enumerate(host), b in 1:nblocks(fs)
        c = staggers(fs)
        for I in CartesianIndices(size(fs.work)[1:2])
            own = all(d -> fs.G[d] < I[d] <= fs.G[d] + fs.forest.N + c[d], 1:2)
            fs.work[I, 1, b] = own ? T(arbitrary_value(Float64, (a, b, Tuple(I)), 1)) :
                               T(NaN)
        end
    end
    out = map((CPU(), backend)) do bk
        sets = members(bk)
        foreach((fs, h) -> copyto!(fs.work, h.work), sets, host)
        group = SetGroup(sets...)
        fill_ghosts!(group, GhostSchedule(group, PATCH_OPS))
        u = statevector((group,))
        gather!(u, (group,))
        u .+= T(1 // 1000)
        us = UnifySchedule(group)
        unify!(u, (group,), (us,))
        return map(fs -> Array(fs.work), sets), Array(u), isunified(u, (group,), (us,))
    end
    (wh, uh, okh), (wd, ud, okd) = out
    @test okh && okd
    for a in 1:2
        @test isnan.(wd[a]) == isnan.(wh[a])
        good = .!isnan.(wh[a])
        @test any(good)
        @test maximum(abs, wd[a][good] - wh[a][good]) <=
              gputol(T) * maximum(abs, wh[a][good])
    end
    @test maximum(abs, ud - uh) <= gputol(T) * maximum(abs, uh)
end

@testset "$bname: a stage on part of the mesh gives the whole mesh's values: $(D)D, T=$T" for
        (bname, backend, types) in BACKENDS, T in types, D in 2:3
    # M27. On a device a stage is one launch over a list of its points, which
    # is in the device's memory, and so are the copies between the stages. Two
    # subcycled steps, poisoned, against the same with both calculations on the
    # whole mesh, on the same backend: mirrors below and a hook that depends on
    # time above, a prescribed wall, and the relative hook, whose regions run
    # between the prolongations.
    N = D == 3 ? 4 : 8
    for (kind, hook, rate) in ((:mixed, moving_hook, nothing), (:outer, wall_hook, WALL_RATE),
                               (:outer, relative_hook, nothing))
        check_partial_step(D, :levels, kind; hook=hook, rate=rate, N=N, T=T, backend=backend)
    end
end
