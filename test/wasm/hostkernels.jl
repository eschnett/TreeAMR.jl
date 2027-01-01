# Runs KernelAbstractions kernels as plain Julia loops, on the launching thread.
# `bench/julia_kernels.jl` adds the threads for a native run.
#
# A WebAssembly module has neither PoCL, the CPU backend of KernelAbstractions
# 0.10, nor a compiler. This file redirects every `CPU()` launch to a loop that
# is compiled ahead of time like any other Julia code. It is enough for kernels
# that use `@index(Global, …)` and `@Const`, which is all TreeAMR's use.
#
# It overrides methods of KernelAbstractions, internal ones among them, which a
# test program may do and the package may not: a backend type of its own is
# eschnett/TreeAMR.jl#86. No method of TreeAMR is overridden, which is the
# point of the test.
module HostKernels

import KernelAbstractions as KA

# What `@index` reads: the work-item's own index, not a device register.
struct HostLaunch{N}
    I::CartesianIndex{N}
    n::Int
end
@inline KA.validindex(ctx, ::HostLaunch) = true
@inline KA.global_cartesian(ctx, l::HostLaunch) = l.I
@inline KA.global_linear(ctx, l::HostLaunch) = l.n

@inline function item(f::F, I, n, args::A) where {F,A<:Tuple}
    Context = KA.CompilerMetadata{KA.NDIteration.DynamicSize,KA.NDIteration.NoDynamicCheck}
    @inline f(Context(nothing, nothing; launch=HostLaunch(I, n)), args...)
    return nothing
end

# The work-items whose index along the last dimension, a block's in most
# launches, is the `k`-th for `k` in `part`. The first dimension is the inner
# loop, so that LLVM can vectorize it; the work-items of a launch are
# independent, which is what `ivdep` says.
function run(f::F, R::CartesianIndices{N}, args::A, part) where {F,N,A<:Tuple}
    last = R.indices[N]
    n = (first(part) - 1) * (length(R) ÷ length(last))
    if N == 1
        @inbounds @simd ivdep for k in part
            item(f, CartesianIndex(last[k]), k, args)
        end
        return nothing
    end
    row = R.indices[1]
    rest = CartesianIndices(Base.tail(Base.front(R.indices)))
    @inbounds for k in part, J in rest
        @simd ivdep for i in 1:length(row)
            item(f, CartesianIndex(row[i], J, last[k]), n + i, args)
        end
        n += length(row)
    end
    return nothing
end

# How a launch is spread over threads: not at all.
spread(f::F, R::CartesianIndices{N}, args::A) where {F,N,A<:Tuple} =
    run(f, R, args, 1:length(R.indices[N]))

function KA.launch_tuple(k::KA.Kernel{KA.POCLBackend}, args::Tuple;
                         ndrange=nothing, workgroupsize=nothing)
    R = KA.cartesian(something(ndrange, KA.static_ndrange(k)))
    isempty(R) || spread(k.f, R, args)
    return nothing
end

# The two questions TreeAMR asks the CPU backend, which PoCL would answer.
KA.KI.max_work_group_size(::KA.POCLBackend)::Int = 4096
KA.KI.supports_float64(::KA.POCLBackend) = true

end
