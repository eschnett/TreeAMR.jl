# Complex and vector-valued field sets beside the real sets of their
# components (M28), for `payload_tests.jl` and `gpu_tests.jl`.

using StaticArrays: SVector

const PAYLOADS = (ComplexF64, SVector{3,Float64}, ComplexF32)

payload_length(::Type{<:Complex}) = 2
payload_length(::Type{<:SVector{K}}) where {K} = K
payload(::Type{T}, c) where {T<:Complex} = T(c...)
payload(::Type{T}, c) where {T<:SVector} = T(c)
component(x::Complex, c) = c == 1 ? real(x) : imag(x)
component(x::SVector, c) = x[c]

# A set of `T` and the sets of its components, over one forest, every
# stored point random, ghosts included.
function payload_sets(rng, ::Type{T}, forest, nvars; kw...) where {T}
    R, K = floattype(T), payload_length(T)
    refs = ntuple(_ -> FieldSet{R}(forest, nvars; kw...), K)
    foreach(r -> rand!(rng, r.work), refs)
    fs = FieldSet{T}(forest, nvars; kw...)
    fs.work .= joined(T, map(r -> r.work, refs))
    return fs, refs
end
joined(::Type{T}, arrays) where {T} = map((c...) -> payload(T, c), arrays...)

# Whether each component of `a` is the array of that component, bit for bit.
same_components(a, refs) =
    all(c -> isequal(component.(a, c), refs[c]), eachindex(refs))
same_sets(fs, refs) = same_components(fs.work, map(r -> r.work, refs))

# One fill, one unify of a state where the set has shared points, a regrid
# that refines and coarsens, and the fill after it. `hook(c)` is the
# boundary hook of component `c`, and `hook(nothing)` that of the set.
function payload_cycle(fs::FieldSet{T}, refs, ops; hook=c -> nothing,
                       atlas=nothing) where {T}
    forest = fs.forest
    same = Bool[]
    sched = GhostSchedule(fs, ops; atlas=atlas)
    rsched = GhostSchedule(refs[1], ops; atlas=atlas)
    fill_all!(s, r) = (fill_ghosts!(fs, s; boundary=hook(nothing));
                       foreach(c -> fill_ghosts!(refs[c], r; boundary=hook(c)),
                               eachindex(refs));
                       push!(same, same_sets(fs, refs)))
    fill_all!(sched, rsched)
    if any(==(:vertex), fs.centering)
        rng = Xoshiro(5)
        vs = map(r -> rand!(rng, statevector(r)), refs)
        v = joined(T, vs)
        push!(same, !isunified(v, fs, sched))
        # The largest distance between two copies is a payload's size.
        push!(same, unified_deviation(v, fs, sched) isa real(floattype(T)))
        unify!(v, fs, UnifySchedule(fs))
        foreach(w -> unify!(w, refs[1], UnifySchedule(refs[1])), vs)
        push!(same, same_components(v, vs), isunified(v, fs, UnifySchedule(fs)))
    end
    flags = [isodd(b) && level(blockkey(fs, b)) == 0 ? Refine :
             level(blockkey(fs, b)) > 0 ? Coarsen : Keep for b in 1:nblocks(fs)]
    changed = regrid!(forest, (fs => sched, map(r -> r => rsched, refs)...); flags=flags)
    push!(same, changed, same_sets(fs, refs))
    fill_all!(GhostSchedule(fs, ops; atlas=atlas), GhostSchedule(refs[1], ops; atlas=atlas))
    return same
end

payload_forest(roots::NTuple{D,Int}; N=8, kw...) where {D} =
    (f = Forest(roots; N=N, kw...); refine!(f, first(f.leaves)); balance!(f); f)

# A callback's function of the position, the same in every set built from
# it. Built here rather than where it is used: a closure over a type held
# in a variable is no kernel argument.
function payload_field(::Type{T}) where {T}
    K = Val(payload_length(T))
    return (x, v) -> payload(T, ntuple(c -> c * x[1] + oftype(x[1], v) - x[2] * x[2] / 2, K))
end

# A hook for the outer faces whose value is a different function per
# component.
payload_value(c, x, v) = oftype(x[1], v) + c * x[1] - x[2] * x[2] / 4
payload_hook(::Type{T}) where {T} =
    c -> c === nothing ?
         boundary_by_coordinates((x, v) -> payload(T, ntuple(k -> payload_value(k, x, v),
                                                             Val(payload_length(T))))) :
         boundary_by_coordinates((x, v) -> payload_value(c, x, v))

const PAYLOAD_OPS = Operators(prolongation=4, restriction=4)
const PAYLOAD_CONSERVATIVE = Operators(prolongation=3, restriction=2, family=Conservative,
                                       vertex_prolongation=4)
