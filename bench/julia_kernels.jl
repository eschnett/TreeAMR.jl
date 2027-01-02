# TreeAMR on threads without PoCL: every kernel a plain Julia loop, compiled by
# Julia, on Julia's threads. A demonstration, not a backend
# (eschnett/TreeAMR.jl#86): `include` this after `using TreeAMR`, and every
# `CPU()` launch of the process, TreeAMR's and the application's, goes this way.
# PoCL stays installed, and nothing calls it.
#
#     TREEAMR_BENCH_KERNELS=julia julia -t 8 --project=. bench/threads.jl
#
# times it, and `jobs/julia-kernels.toml` compares it with PoCL.
include("../test/wasm/hostkernels.jl")

# The launcher of the WebAssembly test, spread over threads as PoCL's launch by
# owner is: a launch's last dimension, the blocks of most, is split as TreeAMR
# splits the blocks over threads, so that a block stays on its owner's thread.
# A launch from inside a threaded loop, as the ghost fill's are, runs on the
# thread that makes it; so does a small one, for which waking the threads costs
# more than the work.
const SERIAL_LAUNCH = 4096

@inline function HostKernels.spread(f::F, R::CartesianIndices{N},
                                    args::A) where {F,N,A<:Tuple}
    parts = TreeAMR.threadchunks(length(R.indices[N]))
    if length(parts) == 1 || length(R) <= SERIAL_LAUNCH ||
       ccall(:jl_in_threaded_region, Cint, ()) != 0
        HostKernels.run(f, R, args, 1:length(R.indices[N]))
    else
        Threads.@threads :static for part in parts
            HostKernels.run(f, R, args, part)
        end
    end
    return nothing
end
