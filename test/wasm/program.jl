# The program of the WebAssembly test: what an application calls, on a small
# refined mesh, in two dimensions cell-centered and in three vertex-centered.
# `runtests.jl` runs it natively and as a module, and compares the numbers it
# leaves in `RESULT`.
using TreeAMR
using KernelAbstractions: @kernel, @index, @Const
include("hostkernels.jl")

@kernel function wave_kernel!(du, @Const(work), @Const(h), ::Val{D}, ::Val{G}) where {D,G}
    I = @index(Global, NTuple)
    b = I[D+1]
    i = ntuple(d -> I[d], Val(D))
    c = ntuple(d -> I[d] + G[d], Val(D))
    u = work[c..., 1, b]
    laplacian = zero(u)
    for d in 1:D
        laplacian += work[Base.setindex(c, c[d] + 1, d)..., 1, b] - 2 * u +
                     work[Base.setindex(c, c[d] - 1, d)..., 1, b]
    end
    du[i..., 1, b] = work[c..., 2, b]
    du[i..., 2, b] = laplacian / (h[b] * h[b])
end

# A bump in a periodic unit box, of arithmetic only, so that no library's `exp`
# or `cos` is between the two runs.
function bump(x, v)
    s = one(x[1])
    for d in 1:length(x)
        s *= 16 * (x[d] * (1 - x[d]))^2
    end
    return v == 1 ? s : zero(s)
end

const RESULT = zeros(Float64, 12)

function cycle!(::Val{D}, centering, roots::Int, steps::Int) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=8, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    refine!(forest, forest.leaves[1])
    balance!(forest)
    fs = FieldSet(forest, 2; G=2, centering=centering)
    ops = Operators(prolongation=4, restriction=4)
    fill_by_coordinates!(bump, fs)
    schedule = GhostSchedule(fs, ops)
    fill_ghosts!(fs, schedule)
    # refine where the bump is high, coarsen where it is low
    flags = RegridFlag[]
    for b in 1:nblocks(fs)
        peak = maximum(abs, interiorview(fs, b, 1))
        push!(flags, peak > 0.9 ? Refine : peak < 0.3 ? Coarsen : Keep)
    end
    changed = regrid!(forest, fs => schedule; flags=flags, buffer=1)
    schedule = GhostSchedule(fs, ops)
    fill_ghosts!(fs, schedule)
    u = statevector(fs)
    gather!(u, fs)
    unify!(u, fs, schedule)
    du = similar(u)
    h = block_spacings(forest)
    dt = minimum_spacing(forest) / 8
    for _ in 1:steps
        scatter!(fs, u)
        fill_ghosts!(fs, schedule)
        map_blocks!(wave_kernel!, fs, statearray(du, fs), fs.work, h, Val(D), Val(fs.G))
        unify!(du, fs, schedule)
        u .+= dt .* du
    end
    scatter!(fs, u)
    fill_ghosts!(fs, schedule)
    # one fold with several results and a tag, one reduction, one interpolation
    tally(acc, p) = TreeAMR.combine(acc, (Sum(1), Sum(p.tag ? p.u[1]^2 : zero(p.u[1]))))
    count, squares = mesh_fold(tally, TreeAMR.combine, (Sum(0), Sum(0.0)), fs;
                               tag=key -> level(key) > 0, primaries=true)
    at = interpolate(fs, [ntuple(d -> 0.3 + 0.1 * d, D), ntuple(d -> 0.05 * d, D)],
                     Lagrange(4))
    RESULT[1] = nleaves(forest)
    RESULT[2] = maxlevel(forest)
    RESULT[3] = changed
    RESULT[4] = length(u)
    RESULT[5] = count.value
    RESULT[6] = squares.value
    RESULT[7] = mesh_mapreduce(abs, max, 0.0, fs; vars=1, primaries=true)
    RESULT[8] = volume_weighted_norm(fs, u)
    RESULT[9] = sum(u)
    RESULT[10] = at.values[1, 1, 1]
    RESULT[11] = at.values[1, 1, 2]
    RESULT[12] = steps
    return nothing
end

Base.@ccallable function cycle(D::Int64, roots::Int64, steps::Int64)::Float64
    if D == 2
        cycle!(Val(2), cellcentered(2), Int(roots), Int(steps))
    else
        cycle!(Val(3), vertexcentered(3), Int(roots), Int(steps))
    end
    return RESULT[1]
end
Base.@ccallable result(i::Int64)::Float64 = RESULT[i]
