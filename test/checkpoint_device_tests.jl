# Checkpoints of field sets on a device backend.
#
# The CPU backend always; a device as well when `TREEAMR_TEST_BACKEND` is
# `cuda`, `metal` or `amdgpu` and that package is in the environment,
# which `gpu_tests.jl`'s header says how to make; with
# `TREEAMR_TEST_DEVICE_ONLY=1` the device alone, and with `TREEAMR_TEST_T`
# one element type, as `gpu_tests.jl` reads them (`jobs/gate-gpu.toml`
# runs both files in a process a type):
#
#     TREEAMR_TEST_BACKEND=metal TREEAMR_TEST_DEVICE_ONLY=1 \
#         julia --project=<env> test/runtests.jl checkpoint_device_tests
#
# The names are this file's own (`CKPT_`), since `gpu_tests.jl` may run
# in the same process.

using KernelAbstractions: CPU, get_backend, supports_float64

const CKPT_GPU_NAME = lowercase(get(ENV, "TREEAMR_TEST_BACKEND", ""))

if CKPT_GPU_NAME == "cuda"
    using CUDA
elseif CKPT_GPU_NAME == "metal"
    using Metal
elseif CKPT_GPU_NAME == "amdgpu"
    using AMDGPU
elseif !isempty(CKPT_GPU_NAME)
    error("TREEAMR_TEST_BACKEND must be \"cuda\", \"metal\" or \"amdgpu\", got " *
          "\"$CKPT_GPU_NAME\"")
end

const CKPT_BACKENDS = let out = Any[]
    want = get(ENV, "TREEAMR_TEST_T", "")
    want in ("", "Float64", "Float32") ||
        error("TREEAMR_TEST_T must be Float64 or Float32, got \"$want\"")
    only_t(types) = Tuple(T for T in types if want in ("", string(T)))
    name = CKPT_GPU_NAME
    device = name == "cuda" ? (CUDA.functional() ? CUDABackend() : nothing) :
             name == "metal" ? (Metal.functional() ? MetalBackend() : nothing) :
             name == "amdgpu" ? (AMDGPU.functional() ? ROCBackend() : nothing) :
             nothing
    device !== nothing && get(ENV, "TREEAMR_TEST_DEVICE_ONLY", "") == "1" ||
        push!(out, ("CPU", CPU(), only_t((Float64, Float32))))
    if device === nothing
        isempty(name) || @info "TREEAMR_TEST_BACKEND=$name is not functional here; CPU only"
    else
        types = only_t(supports_float64(device) ? (Float64, Float32) : (Float32,))
        push!(out, (name, device, types))
    end
    out
end

# A device runs in every tier, since it runs only where it is named; the
# CPU backend is the gate's, since `checkpoint_tests.jl` covers its path
# in the quick tier.
@tier_each (bname == "CPU" ? :gate : :quick) @testset "$bname: a checkpoint round-trips through the device: T=$T" for
        (bname, backend, types) in CKPT_BACKENDS, T in types
    # M9a on a device. A save copies the state vector to the host, and a
    # load reads into a host buffer and uploads it; neither may change a
    # bit, and a file written from a device loads on the CPU as well as
    # on the device, since nothing in it depends on the backend. Both
    # forms of a field set are saved: `(fs, u)`, and the bare set, which
    # gathers on the device first. The comparison is of bytes on the host.
    forest = Forest((2, 2); N=8, periodic=(true, true),
                    extents=ntuple(_ -> (zero(T), one(T)), 2))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    four = T(4)
    f = (x, v) -> sin(four * x[1]) * cos(four * x[2]) + oftype(x[1], v)
    fs = FieldSet{T}(forest, 2; G=2, backend=backend)
    fill_by_coordinates!(f, fs)
    u = statevector(fs)
    gather!(u, fs)
    path = joinpath(mktempdir(), "device.h5")
    save_checkpoint(path, forest; fieldsets=("u" => (fs, u), "w" => fs),
                    application="Device" => 1)
    ops = Operators(prolongation=4, restriction=4)
    fill_ghosts!(fs, GhostSchedule(fs, ops))
    want = reinterpret(UInt8, Array(u))
    for bk in (CPU(), backend)
        ck = load_checkpoint(path; backend=bk)
        @test ck.forest.leaves == forest.leaves
        for name in ("u", "w")
            loaded, v = ck.fieldsets[name].fieldset, ck.fieldsets[name].state
            @test typeof(get_backend(v)) === typeof(bk)
            @test typeof(get_backend(loaded.work)) === typeof(bk)
            @test reinterpret(UInt8, Array(v)) == want
            # The ghost fill on the loaded set, on the backend it was
            # loaded to, reproduces the original's on the same backend.
            if typeof(bk) === typeof(backend)
                fill_ghosts!(loaded, GhostSchedule(loaded, ops))
                @test reinterpret(UInt8, vec(Array(loaded.work))) ==
                      reinterpret(UInt8, vec(Array(fs.work)))
            end
        end
    end
end
