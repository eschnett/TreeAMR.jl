# Point interpolation: the values of a field set, and their derivatives,
# at arbitrary points of the domain.
#
# Everything else in the package moves data between the mesh's own
# points; this is the one operation that answers "what is the field
# *here*" for a point the mesh did not choose — a horizon finder's
# surface, a tracer, a sampled ray. It is an analysis-cadence operation,
# batched over a whole array of points so that it runs as one launch.
# See "Point interpolation" in CODE.md for the argument; the short form:
#
#   * **Locate by one search.** A point is mapped to the finest-level
#     node containing it and the covering leaf is the last leaf not after
#     that node in curve order — one binary search, because an ancestor
#     sorts immediately before its contiguous subtree.
#   * **Read one block.** The *stencil* of a query is the `n^D` stored
#     points of the containing block the interpolant reads, ghosts
#     included. It never crosses into another block's array, so ghosts
#     must be current, as for any other stencil.
#   * **The basis is the extension point.** The kernel knows a basis only
#     through `stencilwidth`, `stencilstart` and `basisweights`; Lagrange
#     is the one implemented.
#   * **Errors after the kernel.** A point outside the domain is recorded
#     in its own slot and reported by the host once the launch is done: a
#     device cannot throw, and the CPU would wrap the exception.

# --- bases -------------------------------------------------------------------

"""
    InterpolationBasis

The one-dimensional interpolant [`interpolate`](@ref) builds its tensor
product from. [`Lagrange`](@ref) is the only one implemented.

A basis is the extension point for interpolants with other properties —
a smooth (`C¹`) one built from the same nodal data, say, where
Lagrange interpolation is only continuous. A new basis is a subtype
that is `isbits` (it becomes a kernel argument) and implements three
internal functions, which are everything the kernel asks of it:

- `TreeAMR.stencilwidth(basis)`: the number `n` of consecutive stored
  points per dimension it reads, a compile-time constant of the type;
- `TreeAMR.stencilstart(basis, t, G, c, S)`: the first of them and the
  query's offset `ξ` from it, as `(first, ξ)`, given the query's position
  `t` in spacings from the block's origin, and along that dimension the
  set's ghost width `G`, its stagger `c` (1 for vertex-like, 0
  otherwise) and the stored size `S`; `first` must lie in `1 : S − n + 1`,
  so that the stencil is inside the block's stored array;
- `TreeAMR.basisweights(basis, ξ, Val(M))`: the `n` weights and their
  first `M` derivatives at `ξ`, in spacings, as an `(M+1)`-tuple of
  `n`-tuples;

and `TreeAMR.check_derivative(basis, m)` if it cannot produce every
derivative order below `n`, and `TreeAMR.stencil_place(basis, lo, h, B,
first, Val(G), Val(C))` if its stencil points are not the stored points
of an equally spaced set — the positions an `exclude` region is tested
at, formed from the patch's anchor `lo` ([`block_lows`](@ref)), the
spacing `h` and the block's integer corner `B` as
[`nodeposition`](@ref TreeAMR.nodeposition) forms them. The
position, rather than a stored index, is what the kernel hands a basis
because an element set's stored index is not linear in it.
"""
abstract type InterpolationBasis end

"""
    Lagrange(n)

Tensor-product Lagrange interpolation through `n` consecutive stored
points per dimension: exact on polynomials of degree `n − 1` in each
dimension, error `O(hⁿ)` for the value and `O(hⁿ⁻ᵐ)` for an `m`-th
derivative along one dimension; a mixed derivative converges at the rate
of its highest single order, `∂ₓ∂ᵧ` as `O(hⁿ⁻¹)`. Near a coarse-fine face
the stencil reads ghosts, which carry the exchange's `O(hᵖ)` error, and a
derivative of total order `|m|` divides that by `h^|m|`; so the rate is
`min(n − maxₐ mₐ, p − |m|)`, and the full mixed rate needs `p ≥ n + 1`.

`n` has no default: the right order follows from what the field is used
for, as for [`Operators`](@ref). Interpolating an evolved state one order
above the scheme's accuracy keeps the interpolation error below the
solution's.

The stencil is centered on the query for even `n` and half a point off
for odd `n`, and in both cases it changes only *at a stored point*, where
every choice of stencil interpolates the same value. So the interpolant
is continuous inside a block — `C⁰`, not `C¹`: its first and second
derivatives jump at the stored points. Near the edge of the stored array
the stencil shifts inward rather than extrapolate (see
[`interpolate`](@ref)).
"""
struct Lagrange{n} <: InterpolationBasis
    function Lagrange{n}() where {n}
        n isa Int && n >= 1 || throw(ArgumentError(
            "a Lagrange basis needs at least one point per dimension, got n = $n"))
        return new{n}()
    end
end
Lagrange(n::Integer) = Lagrange{Int(n)}()

Base.show(io::IO, ::Lagrange{n}) where {n} = print(io, "Lagrange(", n, ")")

@inline stencilwidth(::Lagrange{n}) where {n} = n

# Centered for even `n` (the point lies between the two middle nodes),
# half a node low for odd `n`; either way the start moves only when `s`
# crosses an integer, i.e. a node — which is what makes the interpolant
# continuous. `floor(s − (n−1)/2)` would be the naive centering, and for
# even `n` it switches at the midpoints between nodes, where two stencils
# give different values.
#
# The position `t` in spacings becomes the continuous stored index `s = t
# + G + off`, the inverse of `nodeposition` for an equally spaced set,
# and the start is clamped into the stored array `1 : S − n + 1`.
# Clamping moves the stencil toward the point, so it never extrapolates —
# near the array's edge it shifts off center, as restriction shifts near
# an interface. `ξ` is the query's offset from the first stencil point.
@inline function stencilstart(::Lagrange{n}, t::T, G::Int, c::Int, S::Int) where {n,T}
    off = uniform_shift(t, c)
    first = clamp(floorindex(t + (T(G) + off)) - (n - 1) ÷ 2, 1, S - n + 1)
    return first, t - (T(first - G) - off)
end

# A derivative the basis cannot produce, with the reason; `nothing` when
# it can. Lagrange's `m`-th derivative through `n` points is identically
# zero from `m = n` on, which is never what a caller meant.
check_derivative(::InterpolationBasis, m::Int) = nothing
function check_derivative(::Lagrange{n}, m::Int) where {n}
    m < n && return nothing
    return "a derivative of order $m through Lagrange($n) is identically zero: " *
           "the interpolant through $n points is a polynomial of degree $(n - 1) " *
           "in each dimension. Use at least Lagrange($(m + 1))."
end

# The Lagrange basis of the nodes `0, 1, …, n−1` at `ξ`, with its first
# `M` derivatives: `w[m+1][k]` is `ℓₖ⁽ᵐ⁾(ξ)` for node `k − 1`.
#
# The numerator `∏_{j≠k} (ξ − j)` is formed as a *truncated Taylor
# series* in `ε`, `∏_{j≠k} ((ξ − j) + ε)` kept to order `ε^M`, so its
# `m`-th coefficient times `m!` is the `m`-th derivative. That never
# divides by `ξ − j` — the barycentric form's `0/0` when the query sits on
# a node, which is the first thing an exactness test does — and needs no
# rational arithmetic, unlike the schedule's weights, which are exact
# because they are built once, and cached per offset, which a stream of
# arbitrary offsets would grow without bound. The denominators are
# integers, formed exactly and converted once. No floating-point literals
# (see "Precision" in CODE.md).
@inline function basisweights(::Lagrange{n}, ξ::T, ::Val{M}) where {n,T,M}
    w = ntuple(k -> lagrange_series(Val(n), k, ξ, Val(M)), Val(n))
    return ntuple(m -> ntuple(k -> w[k][m], Val(n)), Val(M + 1))
end

# `ℓₖ` and its first `M` derivatives at `ξ`. The series is threaded
# through `series_times` rather than rebuilt by a closure in the loop: a
# variable that is reassigned *and* captured by a closure is boxed, which
# costs an allocation per update and does not compile for a device.
@inline function lagrange_series(::Val{n}, k::Int, ξ::T, ::Val{M}) where {n,T,M}
    c = ntuple(m -> m == 1 ? one(T) : zero(T), Val(M + 1))
    den = 1
    for j in 1:n
        j == k && continue
        c = series_times(c, ξ - T(j - 1))
        den *= k - j
    end
    return series_derivatives(c, T(den))
end

# `c · (a + ε)`, truncated.
@inline series_times(c::NTuple{L,T}, a::T) where {L,T} =
    ntuple(m -> m == 1 ? a * c[1] : a * c[m] + c[m - 1], Val(L))

# The derivatives `m!·cₘ` of the series, divided by the denominator.
@inline series_derivatives(c::NTuple{L,T}, den::T) where {L,T} =
    ntuple(m -> T(factorial(m - 1)) * c[m] / den, Val(L))

"""
    ElementPolynomial()

The interpolant of an element-centered set (M16; [`elementcentered`](@ref)):
the degree-`P` tensor polynomial of the element containing the point,
through its `(P+1)ᴰ` Gauss–Lobatto nodes, with `P` the field set's. It is
exact on `Q_P`, the value converges as `O(h^{P+1})` and a derivative as
`O(h^{P+1−maxₐ mₐ})`; a derivative of order above `P` along a dimension
is identically zero and refused.

It reads the element's own nodes and no ghosts, so it needs no
[`fill_ghosts!`](@ref), reads a state vector as well as the working
array (`interpolate(fs, u, xs, basis)`), and picks up none of the
exchange's error at a coarse-fine face. It is discontinuous across
element faces: the value jumps there by the solution's own
`O(h^{P+1})`, a first derivative by `O(h^P)`. A point on an element face
takes the upper element, as a point on a block face takes the upper
block.

A set without elements takes [`Lagrange`](@ref) instead, and an element
set takes this basis only. See "Interpolation on element sets and
patches" in `CODE.md`.
"""
struct ElementPolynomial <: InterpolationBasis end

# `ElementPolynomial` specialized to a field set's order and type, as the
# kernel takes it: `n = P + 1` nodes per dimension, their offsets in
# spacings from the element's low face (`nodeposition`'s, so a query at a
# node is at the node's bits) and their barycentric weights, both rounded
# once from `BigFloat` (`element_barycentric`; "Precision" in CODE.md).
struct ElementBasis{n,T} <: InterpolationBasis
    offsets::NTuple{n,T}
    λ::NTuple{n,T}
end

function ElementBasis(::Type{T}, P::Int) where {T}
    o = element_tables(T, P).offsets
    λ = element_barycentric(T, P)
    return ElementBasis{P + 1,T}(ntuple(i -> o[i], P + 1), ntuple(i -> λ[i], P + 1))
end

Base.show(io::IO, ::ElementPolynomial) = print(io, "ElementPolynomial()")
Base.show(io::IO, ::ElementBasis{n}) where {n} =
    print(io, "ElementPolynomial() of order P = ", n - 1)

# The basis a call evaluates `fs` with: `ElementPolynomial` takes the set's
# order and type; every other basis is its own. A set without elements
# leaves `ElementPolynomial` as it is, for `check_interpolation` to refuse
# where the ranks of a distributed forest agree on refusals.
specialize_basis(basis::InterpolationBasis, fs) = basis
specialize_basis(::ElementPolynomial, fs) =
    fs.P == 0 ? ElementPolynomial() : ElementBasis(floattype(eltype(fs.work)), fs.P)

# Whether a basis reads ghost points, which a state vector does not hold.
readsghosts(::InterpolationBasis) = true
readsghosts(::ElementPolynomial) = false
readsghosts(::ElementBasis) = false

@inline stencilwidth(::ElementBasis{n}) where {n} = n

# The element containing the point, `q = ⌊t/n⌋` clamped to the block's
# `E = (S − 2G)/n` elements, so that a point on an element face takes the
# upper element and one on the block's upper face the last; its first
# owned node, and the point's offset from the element's low face.
@inline function stencilstart(::ElementBasis{n}, t::T, G::Int, c::Int,
                              S::Int) where {n,T}
    E = (S - 2G) ÷ n
    q = clamp(floorindex(t / T(n)), 0, E - 1)
    return G + q * n + 1, t - T(q * n)
end

function check_derivative(::ElementBasis{n}, m::Int) where {n}
    m < n && return nothing
    return "a derivative of order $m of an element set of order P = $(n - 1) is " *
           "identically zero: the element's interpolant is a polynomial of degree " *
           "$(n - 1) in each dimension."
end

# `ℓₖ(ξ) = λₖ ∏_{j≠k}(ξ − oⱼ)` and its first `M` derivatives, by the same
# truncated Taylor products as Lagrange's (`lagrange_series`), with the
# Gauss–Lobatto offsets in place of the integer nodes and the barycentric
# weight in place of the integer denominator. Nothing divides by `ξ − oⱼ`.
@inline function basisweights(b::ElementBasis{n,T}, ξ::T, ::Val{M}) where {n,T,M}
    w = ntuple(k -> element_series(b, k, ξ, Val(M)), Val(n))
    return ntuple(m -> ntuple(k -> w[k][m], Val(n)), Val(M + 1))
end

@inline function element_series(b::ElementBasis{n,T}, k::Int, ξ::T,
                                ::Val{M}) where {n,T,M}
    c = ntuple(m -> m == 1 ? one(T) : zero(T), Val(M + 1))
    for j in 1:n
        j == k && continue
        c = series_times(c, ξ - b.offsets[j])
    end
    return element_derivatives(c, b.λ[k])
end

# The derivatives `m!·cₘ` of the series, times the barycentric weight.
# A function of `c` rather than a closure over it, which `element_series`
# reassigns in its loop: captured as well, it would be boxed, its type
# lost, and the kernel would not compile for a device (see
# `lagrange_series`).
@inline element_derivatives(c::NTuple{L,T}, λ::T) where {L,T} =
    ntuple(m -> T(factorial(m - 1)) * c[m] * λ, Val(L))

# The positions of an element stencil's nodes: node `k` (from 0) of the
# element whose first node has the integer coordinate `base` along `d`,
# at `lo + (base + o_k)·h` and the last node at `lo + (base + n)·h`,
# formed by `nodeposition` as owned index `k + 1` of a block whose corner
# is `base`, so that an `exclude` region flags a node exactly when its
# `coordinates` are inside.
struct ElementStencil{D,T,n}
    lo::NTuple{D,T}
    h::T
    base::NTuple{D,Int}
    offsets::NTuple{n,T}
end

@inline function stencil_position(s::ElementStencil{D,T,n}, d, k) where {D,T,n}
    return nodeposition(s.lo[d], s.h, s.base[d], k + 1, 0, s.offsets)
end

@inline function stencil_place(b::ElementBasis{n}, lo::NTuple{D,T}, h, B, first,
                               ::Val{G}, ::Val{C}) where {n,D,T,G,C}
    base = ntuple(d -> B[d] + ((first[d] - G[d] - 1) ÷ n) * n, Val(D))
    return ElementStencil{D,T,n}(lo, h, base, b.offsets)
end

# `floor(s)` as an `Int`, for the bounded arguments this file gives it (a
# stored index, a root position). A hardware float truncates directly.
# Another `AbstractFloat` may not convert to an integer at all —
# MultiFloats' `Float32x2` does not — but every one converts to
# `Float32`, which is exact on the small integer `floor(s)` is, and the
# exact comparisons in `T` repair the one case where it is not.
@inline floorindex(s::Base.IEEEFloat) = unsafe_trunc(Int, floor(s))
@inline function floorindex(s::T) where {T}
    f = floor(s)
    k = unsafe_trunc(Int, Float32(f))
    k -= T(k) > f
    k += T(k + 1) <= f
    return k
end

# --- excluded regions --------------------------------------------------------

"""
    Region

A region of the domain whose data an interpolation must not silently use:
[`interpolate`](@ref)'s `exclude` flags every query whose stencil has a
point inside it. [`Ellipsoid`](@ref) is the one implemented.

A new region is an `isbits` subtype implementing `TreeAMR.inside(region,
x)` for a point `x::NTuple{D,T}`, and `TreeAMR.convertregion(T, region)`
if its parameters must be brought to the positions' type. It may also
override `TreeAMR.stencil_hits(region, lo, h, base, off, Val(n))` with
something cheaper than the default, which tests all `n^D` stencil points
of an equally spaced set, point `k` (from 0) along dimension `d` at
`TreeAMR.stencil_position(lo, h, base, off, d, k)`. The arguments are
what [`nodeposition`](@ref TreeAMR.nodeposition) forms the points'
positions from, and an override should pass them on rather than read
them: `stencil_position` reproduces [`coordinates`](@ref) bit for bit.
An element set's stencil (M19), whose nodes are not equally spaced, is
tested by `TreeAMR.stencil_hits(region, place, Val(n))` at
`TreeAMR.stencil_position(place, d, k)`, whose default tests every
point.
"""
abstract type Region end

"""
    Ellipsoid(center, semiaxes)

The open axis-aligned ellipsoid `Σ_d ((x_d − c_d)/a_d)² < 1`; a ball is
`Ellipsoid(c, (r, r, r))`. Used as [`interpolate`](@ref)'s `exclude`
region, for data that is not a solution inside it — the interior of a
black hole kept only as a damping layer, say.

Testing a stencil against it costs `O(D·n)`, not `O(n^D)`, and is exact
rather than conservative: the sum is separable, so the stencil point
nearest the center in the scaled metric is the per-dimension nearest,
and the stencil reaches inside iff that one point does.
"""
struct Ellipsoid{D,T} <: Region
    center::NTuple{D,T}
    semiaxes::NTuple{D,T}
    function Ellipsoid{D,T}(center, semiaxes) where {D,T}
        all(a -> a > 0, semiaxes) || throw(ArgumentError(
            "an ellipsoid's semiaxes must be positive, got $semiaxes: a zero or " *
            "negative one would describe an empty or inverted region, and nothing " *
            "could be flagged against it."))
        return new{D,T}(map(T, Tuple(center)), map(T, Tuple(semiaxes)))
    end
end
function Ellipsoid(center, semiaxes)
    D = length(center)
    length(semiaxes) == D || throw(ArgumentError(
        "an ellipsoid needs one semiaxis per dimension of its center, got a " *
        "$D-dimensional center and $(length(semiaxes)) semiaxes"))
    T = float(promote_type(eltype(Tuple(center)), eltype(Tuple(semiaxes))))
    return Ellipsoid{D,T}(center, semiaxes)
end

convertregion(::Type{T}, ::Nothing) where {T} = nothing
convertregion(::Type{T}, r::Region) where {T} = r
convertregion(::Type{T}, e::Ellipsoid{D}) where {T,D} = Ellipsoid{D,T}(e.center, e.semiaxes)

@inline function inside(e::Ellipsoid{D,T}, x) where {D,T}
    r² = zero(T)
    for d in 1:D
        y = (x[d] - e.center[d]) / e.semiaxes[d]
        r² += y * y
    end
    return r² < one(T)
end

# The positions of a stencil's points, which an `exclude` region is
# tested at: for an equally spaced set, stencil point `k` (from 0) along
# `d` sits at `lo + ((base + k) + off)·h`, with `base = B + first − G −
# 1` the integer coordinate of the first point and `off` 0 along a
# vertex-like dimension and ½ along a cell-like one — the expression
# `nodeposition` evaluates, in the same order, so a stencil point is
# flagged exactly when its `coordinates` are inside.
struct UniformStencil{D,T}
    lo::NTuple{D,T}
    h::T
    base::NTuple{D,Int}
    off::NTuple{D,T}
end

@inline stencil_position(s::UniformStencil, d, k) =
    stencil_position(s.lo, s.h, s.base, s.off, d, k)

# The places of a basis's stencil; equally spaced unless the basis says
# otherwise.
@inline function stencil_place(basis, lo::NTuple{D,T}, h, B, first, ::Val{G},
                               ::Val{C}) where {D,T,G,C}
    return UniformStencil{D,T}(lo, h, ntuple(d -> B[d] + first[d] - G[d] - 1, Val(D)),
                               ntuple(d -> C[d] == 1 ? zero(h) : one(h) / 2, Val(D)))
end

# Whether any point of the stencil at `place` lies in the region. An
# equally spaced stencil goes to M11's six-argument form, which is the one
# a `Region` overrides (TreeGeneralizedHarmonic's horizon guard does), so
# that such an override keeps being called; an element stencil (M19) and
# a region seen through an atlas take the place itself.
@inline stencil_hits(::Nothing, place, ::Val{n}) where {n} = false
@inline stencil_hits(region::Region, s::UniformStencil, v::Val) =
    stencil_hits(region, s.lo, s.h, s.base, s.off, v)

# M11's forms: stencil point `k` (from 0) along `d` at `lo + ((base + k) +
# off)·h`, `UniformStencil`'s. `off` is zero or a half, a vertex-like or a
# cell-like dimension, and the position is `nodeposition`'s for that
# stagger, bit for bit.
@inline stencil_hits(::Nothing, lo, h, base, off, ::Val{n}) where {n} = false

@inline stencil_position(lo, h, base, off, d, k) =
    nodeposition(lo[d], h, base[d] + k, 1, iszero(off[d]) ? 1 : 0, nothing)

@inline function stencil_hits(region::Region, origin::NTuple{D}, h, base, off,
                              ::Val{n}) where {D,n}
    for J in CartesianIndices(ntuple(_ -> n, Val(D)))
        x = ntuple(d -> stencil_position(origin, h, base, off, d, J[d] - 1), Val(D))
        inside(region, x) && return true
    end
    return false
end

# The separable test. The brute-force sum at the nearest point adds the
# same per-dimension terms in the same order, and floating-point addition
# is monotone, so this agrees with the default method bit for bit.
@inline function stencil_hits(e::Ellipsoid{D,T}, origin::NTuple{D}, h, base, off,
                              ::Val{n}) where {D,T,n}
    r² = zero(T)
    for d in 1:D
        best = zero(T)
        for k in 0:(n - 1)
            y = (stencil_position(origin, h, base, off, d, k) - e.center[d]) /
                e.semiaxes[d]
            best = k == 0 ? y * y : min(best, y * y)
        end
        r² += best
    end
    return r² < one(T)
end

# The same two tests over a stencil whose points are not equally spaced,
# read through `stencil_position(place, d, k)`.
@inline function stencil_hits(region::Region, place, ::Val{n}) where {n}
    D = length(place.lo)
    for J in CartesianIndices(ntuple(_ -> n, Val(D)))
        x = ntuple(d -> stencil_position(place, d, J[d] - 1), Val(D))
        inside(region, x) && return true
    end
    return false
end

@inline function stencil_hits(e::Ellipsoid{D,T}, place::ElementStencil,
                              ::Val{n}) where {D,T,n}
    r² = zero(T)
    for d in 1:D
        best = zero(T)
        for k in 0:(n - 1)
            y = (stencil_position(place, d, k) - e.center[d]) / e.semiaxes[d]
            best = k == 0 ? y * y : min(best, y * y)
        end
        r² += best
    end
    return r² < one(T)
end

# --- point location ----------------------------------------------------------

# What locating a point needs of the forest, as an `isbits` value a kernel
# can take: the domain in the field set's real type, the brick, the face
# kinds, the rotating seam's pair of dimensions (M12; `(0, 0)` for none),
# the finest level present (an `O(nleaves)` scan, done once per batch on
# the host), and the flat index of the brick's first root less one; and
# the forward map's anchor (`patch_anchor`), its integer coordinate `m`,
# the level-0 spacing and `N`, from which `locate_leaf` forms the faces of
# the block it finds exactly as positions are formed. On a forest of
# patches (M17) it is one patch's: its box, its roots, its anchor and its
# first root, which `patch_geometry` builds in the kernel per point.
struct PointGeometry{D,T}
    extents::NTuple{D,Tuple{T,T}}
    anchor::NTuple{D,T}
    m::NTuple{D,Int}
    h0::T
    N::Int
    roots::NTuple{D,Int}
    periodic::NTuple{D,Bool}
    reflecting::NTuple{D,Tuple{Bool,Bool}}
    rotating::NTuple{2,Int}
    # Whether the seam is a half turn's (M14), about the centre plane of
    # `d2`, rather than a quarter turn's.
    half::Bool
    L::Int
    firstroot::Int
    # A forest of patches with a symmetry of its own patches (M21): a point
    # is folded through the per-patch table (`patch_fold`), never through
    # the forest-wide faces, and its derivatives are carried back in
    # physical space by the chain rule rather than flipped in chart coordinates.
    patched::Bool
end

# The brick's geometry, or on a forest of patches patch 1's, which is
# what everything but the location of a `PatchPoint` reads (the seam,
# which a forest of patches does not have).
function PointGeometry(::Type{T}, forest::Forest{D}) where {T,D}
    a, m = patch_anchor(T, forest, 1)
    return PointGeometry{D,T}(location_box(T, forest, 1), a, m, spacing(T, forest, 0),
                              forest.N, forest.roots, forest.periodic, reflecting_faces(forest),
                              hasrotating(forest) ? seam_plane(forest) : (0, 0),
                              ishalfturn(forest), maxlevel(forest), 0,
                              symmetric_patches(forest))
end

# The geometry of a location from plain positions, which a forest of
# patches refuses (M17): its coordinates are chart coordinates, patch by
# patch, so a position names a point in every patch whose box holds it. Every path
# that takes positions builds this — `locate_point`, `locate`, and
# `interpolate` serially and across ranks — and every rank holds the
# same forest, so every rank refuses together.
function plain_geometry(::Type{T}, forest::Forest) where {T}
    ispatched(forest) && throw(ArgumentError(
        "a plain position names no one point on a forest of patches: its coordinates " *
        "are chart coordinates, patch by patch, and the patches' boxes may overlap " *
        "or coincide. " *
        "Pass each point as a PatchPoint(ξ, p), a chart position in patch p, or a " *
        "physical position with the application's atlas, which maps it to one " *
        "(CODE.md, \"Interpolation on element sets and patches\")."))
    return PointGeometry(T, forest)
end

"""
    PatchPoint(ξ, p)

A point given as a chart position `ξ` in patch `p` of a forest of
patches (M17), which is how [`locate`](@ref), [`interpolate`](@ref) and
[`locate_point`](@ref) take a point there, where a plain position names a
point in every patch whose box holds it. `ξ` is located in patch `p`
alone: TreeAMR follows no glue, so a `ξ` outside the patch's box is
outside (but for the mirror at a reflecting face, which carries the
variable's parity), and a `ξ` on a glued face belongs to patch `p`, to
its last leaf there. On a brick, patch 1 is the brick.
"""
struct PatchPoint{D,T}
    ξ::NTuple{D,T}
    p::Int
    PatchPoint{D,T}(ξ, p) where {D,T} = new{D,T}(ξ, p)
end
function PatchPoint(ξ, p::Integer)
    t = float.(Tuple(ξ))
    return PatchPoint{length(t),eltype(t)}(t, Int(p))
end

# The number of coordinates of a point, plain or in a patch.
pointdims(x) = length(x)
pointdims(x::PatchPoint) = length(x.ξ)

# Each patch's box (`location_box`), roots and first root less one, as
# one isbits entry per patch for a kernel; `nothing` on a brick.
function patch_table(::Type{T}, forest::Forest{D}) where {T,D}
    ispatched(forest) || return nothing
    entries = [(location_box(T, forest, p), patch_anchor(T, forest, p)...,
                patch_roots(forest, p), patch_firstroot(forest, p)) for p in 1:npatches(forest)]
    # A symmetric forest's entries (M21) carry each patch's face folds.
    symmetric_patches(forest) || return entries
    return [(e..., face_folds(T, forest, p)) for (p, e) in enumerate(entries)]
end

# Whether a patch table's entries carry face folds (M21), from its type
# alone: a symmetric forest's entries have six elements, any other
# forest's five, and a brick has no table. A kernel chooses the fold path
# by this, so that a table without folds never compiles a read of a sixth
# element, which a device cannot compile (`CODE.md`, "Symmetries on
# patches").
has_folds(::Nothing) = false
has_folds(::AbstractVector{E}) where {E} = E <: NTuple{6,Any}

# The fold of an entry's face `i` (`2(d - 1) + side`), or `nothing` for an
# entry without folds, whose every face lets a point out.
@inline entry_fold(entry::NTuple{6,Any}, i::Int) = tuple_pick(entry[6], i)
@inline entry_fold(entry::NTuple{5,Any}, i::Int) = nothing

# How a point past one face of a patch folds (M21), plain bits for a
# kernel: `kind` 1 for a mirror of label `label`, 2 for a turned glue
# into patch `q`, by `turn` quarter turns, where the chart position is
# `base[a] ± ξ[perm[a]]` (minus where `flip[a]`), 0 for any other face.
struct FaceFold{D,T}
    kind::Int8
    label::Int8
    q::Int32
    turn::Int8
    perm::NTuple{D,Int8}
    flip::NTuple{D,Bool}
    base::NTuple{D,T}
end

# The folds of patch `p`'s faces, at `2(d - 1) + side`.
function face_folds(::Type{T}, forest::Forest{D}, p::Int) where {T,D}
    conn = patch_conn(forest)
    ext = conn.extents[p]
    w = (ext[1][2] - ext[1][1]) / conn.roots[p][1]
    return ntuple(2D) do i
        d, side = (i - 1) ÷ 2 + 1, (i - 1) % 2 + 1
        slot = glue_slot(p, d, side, D)
        entry = conn.glue[slot]
        none = FaceFold{D,T}(Int8(0), Int8(0), Int32(0), Int8(0), ntuple(e -> Int8(e), D),
                             ntuple(_ -> false, D), ntuple(_ -> zero(T), D))
        if conn.kinds[slot] == ReflectingFace
            return FaceFold{D,T}(Int8(1), conn.labels[slot], Int32(0), Int8(0),
                                 none.perm, none.flip, none.base)
        elseif entry.patch != 0 && entry.turn != 0
            eq = conn.extents[entry.patch]
            base = ntuple(D) do a
                e = Int(entry.perm[a])
                return T(eq[a][1] + w * entry.offset[a] +
                         (entry.flip[a] ? ext[e][1] : -ext[e][1]))
            end
            return FaceFold{D,T}(Int8(2), Int8(0), Int32(entry.patch), entry.turn,
                                 entry.perm, entry.flip, base)
        end
        return none
    end
end

# A chart position `ξ` of patch `p` folded into a patch's closed box
# through the per-patch table (M21), as `fold_patch_point` folds a glue
# ghost: across mirror faces and turned glues. Returns `(ξ, q, mask, turn,
# ok)`, `mask` the mirror labels as bits; `ok` is false where the point
# leaves through any other face, or does not come back in.
@inline function patch_fold(table, ξ::NTuple{D,T}, p::Int) where {D,T}
    mask, turn, q, x = 0, 0, p, ξ
    for _ in 1:(2D + 1)
        @inbounds entry = table[q]
        ext = entry[1]
        d, side = outside_face(x, ext)
        d == 0 && return x, q, mask, turn % 4, true
        f = entry_fold(entry, 2(d - 1) + side)
        if f === nothing
            return x, q, mask, turn % 4, false
        elseif f.kind == 1
            x = mirror_coordinate(x, d, side == 1 ? ext[d][1] : ext[d][2])
            mask |= 1 << (Int(f.label) - 1)
        elseif f.kind == 2
            x = hop_coordinates(x, f)
            q = Int(f.q)
            turn += Int(f.turn)
        else
            return x, q, mask, turn % 4, false
        end
    end
    return x, q, mask, turn % 4, false
end

# The first dimension along which `x` lies outside the box `ext`, and the
# side, or `(0, 0)`.
@inline function outside_face(x::NTuple{D}, ext) where {D}
    for e in 1:D
        x[e] < ext[e][1] && return e, 1
        x[e] > ext[e][2] && return e, 2
    end
    return 0, 0
end

# `x` mirrored along `d` about `wall`, and carried across a turned glue's
# fold `f`: functions of their arguments only, so that a kernel's loop
# reassigning `x` captures it in no closure, which would box it.
@inline mirror_coordinate(x::NTuple{D}, d::Int, wall) where {D} =
    ntuple(e -> e == d ? 2wall - x[e] : x[e], Val(D))
@inline hop_coordinates(x::NTuple{D}, f::FaceFold{D}) where {D} =
    ntuple(a -> f.flip[a] ? f.base[a] - x[Int(f.perm[a])] : f.base[a] + x[Int(f.perm[a])],
           Val(D))

# Entry `i` of a tuple by a run-time index, by static recursion, which a
# device compiles to selects rather than a dynamic field access.
@inline tuple_pick(t::Tuple{Any}, i::Int) = t[1]
@inline tuple_pick(t::Tuple, i::Int) = i == 1 ? t[1] : tuple_pick(Base.tail(t), i - 1)

# The fold code of a symmetric forest's point (M21): the mirror labels'
# bits where a brick's has the mirrored dimensions, and the turns.
@inline labelcode(mask::Int, turn::Int, ::Val{D}) where {D} =
    foldcode(ntuple(k -> (mask >> (k - 1)) & 1 == 1, Val(D)), turn)

# The geometry a point is located with, its position in `T`, its patch,
# and whether the patch exists: a plain point on a brick, a `PatchPoint`
# on a brick (patch 1 only), a `PatchPoint` on a forest of patches (its
# patch's box and roots, no wrap, the forest's reflecting faces, which
# are the same for every patch's unglued faces since a glued face is
# never reflecting).
@inline point_geometry(g::PointGeometry{D,T}, ::Nothing, x) where {D,T} =
    g, ntuple(d -> T(x[d]), Val(D)), 1, true
@inline point_geometry(g::PointGeometry{D,T}, ::Nothing, x::PatchPoint) where {D,T} =
    g, ntuple(d -> T(x.ξ[d]), Val(D)), x.p, x.p == 1
@inline function point_geometry(g::PointGeometry{D,T}, table, x::PatchPoint) where {D,T}
    ξ = ntuple(d -> T(x.ξ[d]), Val(D))
    p = x.p
    1 <= p <= length(table) || return g, ξ, p, false
    @inbounds entry = table[p]
    ext, a, m, roots, fr = entry[1], entry[2], entry[3], entry[4], entry[5]
    return PointGeometry{D,T}(ext, a, m, g.h0, g.N, roots, ntuple(_ -> false, Val(D)),
                              g.patched ? ntuple(_ -> (false, false), Val(D)) : g.reflecting,
                              (0, 0), false, g.L, fr, g.patched), ξ, p, true
end

# One coordinate brought into the domain: wrapped along a periodic
# dimension, mirrored once across a reflecting face it lies beyond.
# Returns `(y, folded, inside)`. A point already inside is returned
# untouched, so its interpolation does not depend on the wrap. `NaN` and
# infinities fail the final test.
@inline function fold_coordinate(y::T, lo::T, hi::T, periodic::Bool,
                                 reflecting::Tuple{Bool,Bool}) where {T}
    folded = false
    if periodic
        if !(lo <= y < hi)
            w = hi - lo
            y -= floor((y - lo) / w) * w
            # The subtraction can round onto `hi` itself, or just below `lo`.
            y >= hi && (y = lo)
            y < lo && (y = lo)
        end
    elseif y < lo && reflecting[1]
        y = lo + (lo - y)
        folded = true
    elseif y > hi && reflecting[2]
        y = hi - (y - hi)
        folded = true
    end
    return y, folded, lo <= y <= hi
end

# A point brought into the domain: each coordinate folded on its own
# (`fold_coordinate`), then, across a rotating seam (M12), the plane's two
# coordinates turned back into the quadrant. Returns `(y, folded, r,
# inside)`, with `folded` the dimensions mirrored once and `r` the number
# of quarter turns the point lay away, `y = R^{-r}` of it about the axis
# at the low corner of the plane (CODE.md, "Folding through a rotating
# seam"):
#
#   r = 1 (beyond the low face of d1 only):  (a, b) ↦ (b, −a)
#   r = 2 (beyond both):                     (a, b) ↦ (−a, −b)
#   r = 3 (beyond the low face of d2 only):  (a, b) ↦ (−b, a)
#
# with `(a, b)` the coordinates along `(d1, d2)` from the axis. Across a
# half turn (M14) a point is in orientation 2 when it lies beyond the low
# face of `d1`, whatever its `d2` coordinate, and turns about the centre
# plane of `d2`: `(a, x2) ↦ (−a, lo2 + hi2 − x2)`. The plane's
# dimensions are neither periodic nor reflecting, so the per-coordinate
# folds leave them alone and the order of the two steps is a convention.
# A point the turn takes beyond a high face is outside. The plane's
# indices are run-time values, so the tuples are rebuilt by comparison
# rather than indexed, which a device would spill; and nothing a closure
# captures is assigned twice, which would box it (see `lagrange_series`).
@inline function fold_point(g::PointGeometry{D,T}, x) where {D,T}
    f = ntuple(d -> fold_coordinate(T(x[d]), g.extents[d][1], g.extents[d][2],
                                    g.periodic[d], g.reflecting[d]), Val(D))
    y = ntuple(d -> f[d][1], Val(D))
    folded = ntuple(d -> f[d][2], Val(D))
    inside = all(ntuple(d -> f[d][3], Val(D)))
    d1, d2 = g.rotating
    d1 == 0 && return y, folded, 0, inside
    lo1, lo2 = g.extents[d1][1], g.extents[d2][1]
    a, b = y[d1] - lo1, y[d2] - lo2
    r = g.half ? (a < zero(T) ? 2 : 0) :
        a < zero(T) ? (b < zero(T) ? 2 : 1) : (b < zero(T) ? 3 : 0)
    r == 0 && return y, folded, 0, inside
    return turn_point(g, y, folded, f, d1, d2, r, a, b)
end

# The turn of `fold_point` by `r ≠ 0` quarter turns in the plane `(d1, d2)`,
# with `(a, b)` the point's coordinates from the axis.
@inline function turn_point(g::PointGeometry{D,T}, y, folded, f, d1::Int, d2::Int,
                            r::Int, a::T, b::T) where {D,T}
    lo1, lo2 = g.extents[d1][1], g.extents[d2][1]
    q1, q2 = r == 1 ? (b, -a) : r == 2 ? (-a, -b) : (-b, a)
    y1, y2 = lo1 + q1, g.half ? (lo2 + g.extents[d2][2]) - y[d2] : lo2 + q2
    in1 = lo1 <= y1 <= g.extents[d1][2]
    in2 = lo2 <= y2 <= g.extents[d2][2]
    z = ntuple(d -> d == d1 ? y1 : d == d2 ? y2 : y[d], Val(D))
    inside = all(ntuple(d -> d == d1 ? in1 : d == d2 ? in2 : f[d][3], Val(D)))
    return z, folded, r, inside
end

# The block index of the leaf containing the in-domain point `x`.
#
# The level-`L` node containing `x`, as the forward map places it (M22
# step 10b): its index along each dimension from the anchor, `s = (x −
# a)/h_L + m·2^L` spacings over `N`, and then corrected by one either way
# against the node's faces formed exactly as `nodeposition` forms them,
# `position_fma(k, h_L, a)`, so that a point on a face — a node's own position
# included — lands in the upper node, whatever the division rounded to; a
# point on the upper face of the domain lands in the last node. `h_L` is
# the level-0 spacing halved `L` times, exact, and `k` an integer `T`
# holds exactly wherever positions are exact (`nodeposition`). Returns the
# node and, as bits, the dimensions along which `x` lies exactly on the
# node's low face with a node below it (across a periodic wrap too).
@inline function locate_node(g::PointGeometry{D,T}, x) where {D,T}
    hL = g.h0 / (1 << g.L)
    found = ntuple(Val(D)) do d
        a, mL, N = g.anchor[d], g.m[d] << g.L, g.N
        last = (g.roots[d] << g.L) - 1
        b = clamp(floorindex(((x[d] - a) / hL + T(mL)) / T(N)), 0, last)
        b > 0 && x[d] < position_fma(T(b * N - mL), hL, a) && (b -= 1)
        b < last && x[d] >= position_fma(T((b + 1) * N - mL), hL, a) && (b += 1)
        onface = (b > 0 || g.periodic[d]) && x[d] == position_fma(T(b * N - mL), hL, a)
        (b, onface)
    end
    node = ntuple(d -> found[d][1], Val(D))
    face = 0
    for d in 1:D
        found[d][2] && (face |= 1 << (d - 1))
    end
    return node, face
end

# The leaf covering the level-`L` node `node`: the last leaf not after it
# in curve order — the leaves tile the domain, and an ancestor sorts
# immediately before its descendants, which are contiguous.
@inline function covering_leaf(leaves, g::PointGeometry{D,T}, node) where {D,T}
    root = g.firstroot + root_index(g.roots, ntuple(d -> node[d] >> g.L, Val(D)))
    pc = ntuple(d -> UInt64(node[d] & ((1 << g.L) - 1)) << (MAX_LEVEL - g.L), Val(D))
    # Largest `i` with `leaves[i] ≤ query`; `lo` and `hi` bracket it.
    # (Named apart from the extents above: a closure that assigned to a
    # captured `lo` would box it, and the search would infer as `Any`.)
    lo, hi = 0, length(leaves) + 1
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        k = leaves[mid]
        pk = ntuple(d -> padded_coord(k.coords[d], k.level), Val(D))
        if curve_less(root, pc, g.L, Int(k.root), pk, Int(k.level))
            hi = mid
        else
            lo = mid
        end
    end
    return lo
end

# The block index of the leaf a point is read from (M22 step 10c): the
# leaf covering its level-`L` node (`locate_node`), unless the point lies
# exactly on a face, edge or corner that a finer leaf holds too — then the
# finest leaf holding it in its closed box, as rule 1 makes the finest
# level's copy of a point its primary, so that a point on a coarse-fine
# face is read from the fine side whichever side the coarse block is on,
# and its mirror image alike. Among leaves of one level the half-open rule
# stays (the upper one): their data agree after a fill. A property of the
# tree, the same on every rank. Through a rotating seam or a glue nothing
# is looked for: a point is read on its own side of those.
@inline function locate_leaf(leaves, g::PointGeometry{D,T}, x) where {D,T}
    node, face = locate_node(g, x)
    best = covering_leaf(leaves, g, node)
    face == 0 && return best
    level_ = Int(leaves[best].level)
    for mask in 1:((1 << D) - 1)
        mask & ~face == 0 || continue
        below = ntuple(Val(D)) do d
            (mask >> (d - 1)) & 1 == 0 && return node[d]
            node[d] > 0 && return node[d] - 1
            return (g.roots[d] << g.L) - 1                      # across the wrap
        end
        j = covering_leaf(leaves, g, below)
        l = Int(leaves[j].level)
        l > level_ && (best = j; level_ = l)
    end
    return best
end

"""
    locate_point(forest, x) -> Union{Int,Nothing}

The index into `forest.leaves` of the leaf containing the point `x`, or
`nothing` when `x` is outside the domain. It is a global leaf index, as
every tree query's is: serially it is also the block index of every
[`FieldSet`](@ref) over `forest`, and over a distributed forest the
block is stored by the rank whose [`blockrange`](@ref) contains it.

A point on a face, edge or corner shared by leaves of two levels belongs
to the finest leaf holding it in its closed box, as the finest level's
copy of a point is its primary (M22, "Closed blocks" in `CODE.md`); among
leaves of one level, whose data agree after a fill, to the upper one, as
if leaves owned half-open boxes; a point on the domain's upper face
belongs to the last leaf there. Along a periodic dimension `x` is wrapped into the
domain first, beyond a reflecting face it is mirrored once, and beyond a
rotating seam (M12) it is turned back into the quadrant by as many
quarter turns as it lay away — which is where [`interpolate`](@ref)
reads its value. The search is `O(D·maxlevel + log nleaves)`, one
binary search over the sorted leaves, but each call first forms the
forest's geometry, which scans every leaf for the finest level (and on
a forest of patches tabulates the patches): to locate many points, call
[`locate`](@ref), which forms it once for all of them.

On a forest of patches (M17) a point is a [`PatchPoint`](@ref)`(ξ, p)`,
located in patch `p` alone; a plain position is refused there.
"""
function locate_point(forest::Forest{D,R}, x) where {D,R}
    length(x) == D || throw(ArgumentError(
        "a point in a $D-dimensional forest has $D coordinates, got $(length(x))"))
    g = plain_geometry(R, forest)
    xf, _, _, ok = fold_point(g, x)
    ok || return nothing
    return locate_leaf(forest.leaves, g, xf)
end

locate_point(forest::Forest{D,R}, x::PatchPoint) where {D,R} =
    locate_point(forest, PointGeometry(R, forest), patch_table(R, forest), x)

# `locate_point` of a `PatchPoint` with the forest's geometry and patch
# table given: both depend on the forest alone, and building them is
# `O(nleaves + npatches)`, so a caller locating many points builds them
# once (`locate_glue_ghosts`, a schedule's ghost by ghost).
function locate_point(forest::Forest{D}, g::PointGeometry, table, x::PatchPoint) where {D}
    pointdims(x) == D || throw(ArgumentError(
        "a point in a $D-dimensional forest has $D coordinates, got $(pointdims(x))"))
    gp, ξ, p, known = point_geometry(g, table, x)
    known || throw(unknown_patch(forest, x, 1))
    xf, _, _, ok = fold_point(gp, ξ)
    ok || return nothing
    return locate_leaf(forest.leaves, gp, xf)
end

# The refusal of point `j`, a `PatchPoint` naming a patch the forest does
# not have.
unknown_patch(forest::Forest, x, j) = ArgumentError(
    "point $j, $x, names patch $(x.p), but the forest has " *
    (ispatched(forest) ? "patches 1:$(npatches(forest))" :
     "one brick, which is patch 1") * ".")

# --- the stencil -------------------------------------------------------------

# The stencil of an in-domain query in block `b`: its first stored index
# per dimension, the query's offset `ξ` from it in spacings, and the
# places of its points. The position in spacings from the block's corner
# — `lo + B·h`, `block_origin`'s — is what the basis is handed
# (`stencilstart`), since an element set's stored index is not linear in
# it; the places are formed from `lo` and `B` as `nodeposition` forms
# them.
@inline function query_stencil(basis, x::NTuple{D,T}, lo, h, B, ::Val{G}, ::Val{C},
                               ::Val{S}) where {D,T,G,C,S}
    origin = ntuple(d -> nodeposition(lo[d], h, B[d], 1, 1, nothing), Val(D))
    t = ntuple(d -> (x[d] - origin[d]) / h, Val(D))
    fξ = ntuple(d -> stencilstart(basis, t[d], G[d], C[d], S[d]), Val(D))
    first = ntuple(d -> fξ[d][1], Val(D))
    ξ = ntuple(d -> fξ[d][2], Val(D))
    return first, ξ, stencil_place(basis, lo, h, B, first, Val(G), Val(C))
end
# The form with the block's corner alone, which TreeWaveOLDG's extraction
# calls for the stencil and its weights: the same `first` and `ξ`, since
# `lo + 0·h` is `origin` bit for bit, but places relative to the corner,
# which are not `coordinates`' bits.
@inline query_stencil(basis, x::NTuple{D,T}, origin, h, ::Val{G}, ::Val{C},
                      ::Val{S}) where {D,T,G,C,S} =
    query_stencil(basis, x, origin, h, ntuple(_ -> 0, Val(D)), Val(G), Val(C), Val(S))

# The whole of one query, written into slot `j` of the outputs.
#
# `leaves` is the whole leaf array, replicated on every rank, so the
# search answers in global leaf indices, which is what `blocks[j]`
# records. `lows`, `bases`, `spacings` and `work` are per local block, and
# `boffset` is the global index of the leaf before this rank's first
# block: zero serially, where the two coincide, and under M7 the shift a
# point routed to the owner of its block takes to reach it ("Point
# interpolation" under "Distributed meshes" in CODE.md).
#
# Across a rotating seam (M12) the point is turned back by `r` quarter
# turns (`fold_point`), and the value of target variable `v` is variable
# `rotvars[v, c]` there, times the factor at column `c` — the set's tables
# (M25), which the rotated transfers read, `c` the catalogue's column of
# the fold's mirrors and turns (`fold_tables`). A derivative
# along `d1` or `d2` turns with the point: an odd `r` exchanges the two
# (the contraction runs with `swapped`, the requested multi-indices with
# `d1` and `d2` exchanged, a constant like `derivs`), and each picks up
# the sign of the turn (`r = 1`: `∂_{d1} → −∂_{d2}`, `∂_{d2} → ∂_{d1}`;
# `r = 2`: both negated; `r = 3`: `∂_{d1} → ∂_{d2}`, `∂_{d2} → −∂_{d1}`).
# `rotvars` is `nothing` for a set that has no turn of its own — over a
# forest without a seam, where `r` is always 0, and for a set whose
# layout is not symmetric in the plane, whose value beyond the seam is
# its partner's: such a point is recorded as `-1` and refused by the host.
@inline function interpolate_point!(values, excluded, blocks, xs, leaves, lows, bases,
                                    spacings, work, factors, rotvars, vars, region, basis,
                                    g::PointGeometry{D,T}, derivs::NTuple{K}, swapped,
                                    ::Val{M}, ::Val{G}, ::Val{C}, ::Val{S},
                                    boffset, j) where {D,T,K,M,G,C,S}
    x, fold, r, ok = fold_point(g, xs[j])
    if !ok
        blocks[j] = 0
        return nothing
    end
    if r != 0 && rotvars === nothing
        blocks[j] = -1
        return nothing
    end
    b = locate_leaf(leaves, g, x)
    blocks[j] = b
    evaluate_point!(values, excluded, lows, bases, spacings, work, factors, rotvars, vars,
                    region, basis, g, derivs, swapped, Val(M), Val(G), Val(C), Val(S),
                    b - boffset, x, fold, r, j)
    return nothing
end

# The evaluation of one located query, written into slot `j`: the stencil
# in local block `b` around the folded point `x`, mirrored along `fold`
# and turned by `r` quarter turns, contracted with the basis's weights.
# Both the fused path above and the split one (`evaluate_kernel!`, which
# reads what `locate` stored) call this, so the two agree bit for bit.
@inline function evaluate_point!(values, excluded, lows, bases, spacings, work, factors,
                                 rotvars, vars, region, basis, g::PointGeometry{D,T},
                                 derivs::NTuple{K}, swapped, ::Val{M}, ::Val{G}, ::Val{C},
                                 ::Val{S}, b, x, fold, r, j) where {D,T,K,M,G,C,S}
    lo, B, h = lows[b], bases[b], spacings[b]
    n = stencilwidth(basis)
    first, ξ, place = query_stencil(basis, x, lo, h, B, Val(G), Val(C), Val(S))
    excluded[j] = stencil_hits(region, place, Val(n))
    W = ntuple(d -> basisweights(basis, ξ[d], Val(M)), Val(D))

    # Physical units, and the sign a derivative picks up from the fold's
    # map (M24): a multi-index is a symmetric tuple of indices, which the
    # map carries as it carries a component's. On a forest of patches the
    # fold is in chart coordinates and the chain rule carries the
    # derivatives back (`chain_folded_point!`), so none is applied here.
    ih = inv(h)
    mask = 0
    for d in 1:D
        fold[d] && (mask |= 1 << (d - 1))
    end
    fmap = g.patched ? identity_map() : fold_map(mask, r, g.rotating)
    scale = ntuple(Val(K)) do k
        s = one(T)
        for d in 1:D
            for _ in 1:derivs[k][d]
                s *= ih
            end
        end
        multiindex_action(fmap, derivs[k])[2] < 0 ? -s : s
    end
    col = point_fold_column(factors, mask, r, Val(D))

    # The multi-indices the map carries the requested ones onto: an odd
    # number of quarter turns exchanges the plane's two axes, which the
    # contraction needs as a constant (`swapped`), since multi-indices known
    # at run time cost 21%.
    if swapped !== nothing && isodd(r)
        contract_point!(values, work, vars, rotvars, factors, W, scale, swapped, first, b,
                        col, r, j, Val(n), Val(M))
    else
        contract_point!(values, work, vars, rotvars, factors, W, scale, derivs, first, b,
                        col, r, j, Val(n), Val(M))
    end
    return nothing
end

# The contraction of one query's stencil, for every requested variable,
# with the weights' derivatives taken by the multi-indices `derivs`.
#
# Sum factorization along dimension 1: each row of `n` points is
# contracted once per derivative order in `x₁`, and only those partial
# sums meet the other dimensions' weights. Everything that does not
# depend on the variable is formed once per point: the product of the
# outer dimensions' weights for every row and requested derivative,
# and each row's offset into the working array, which is indexed
# linearly from there. `derivs` arrives as a constant (the kernel takes
# it as a `Val`, and this is inlined): with run-time multi-indices the
# selections below are dynamic tuple indexing, which cost 21 % serially.
@inline function contract_point!(values, work, vars, rotvars, factors, W, scale,
                                 derivs::NTuple{K}, first::NTuple{D,Int}, b, col, r, j,
                                 ::Val{n}, ::Val{M}) where {K,D,n,M}
    T = eltype(values)
    vNR = rowcount(Val(n), Val(D))
    rows = rows_of(Val(n), Val(D))
    st = strides_of(size(work))
    rowoff = ntuple(jr -> row_offset(Tuple(rows[jr]), st), vNR)
    wouter = ntuple(k -> ntuple(jr -> outer_weight(W, derivs[k], Tuple(rows[jr])), vNR),
                    Val(K))
    sel = ntuple(k -> derivs[k][1] + 1, Val(K))
    corner = 1 + sum(ntuple(d -> (first[d] - 1) * st[d], Val(D))) + (b - 1) * st[D + 2]
    for iv in eachindex(vars)
        v = Int(vars[iv])
        vcorner = corner + (rotvar(rotvars, v, col) - 1) * st[D + 1]
        acc = ntuple(_ -> zero(T), Val(K))
        for jr in 1:length(rows)
            r1 = ntuple(_ -> zero(T), Val(M + 1))
            for i1 in 1:n
                # In bounds by construction: the start is clamped into
                # `1 : S − n + 1` in every dimension (`query_stencil`), and
                # `b` is a local block: a point is evaluated on the rank
                # that owns the block it lies in. As in `stencil_sum`, a CI run with
                # `check_bounds = yes` still checks it.
                @inbounds u = work[vcorner + rowoff[jr] + (i1 - 1)]
                r1 = row_update(r1, W[1], i1, u)
            end
            acc = outer_update(acc, r1, sel, wouter, jr)
        end
        σ = paritysign(factors, v, col, floattype(T))
        for k in 1:K
            values[iv, k, j] = σ * (scale[k] * acc[k])
        end
    end
    return nothing
end

# The variable a target variable `v` reads at the fold of column `col`
# (M12, M25): itself at the identity's column, and over a forest without
# a turn, where a fold only mirrors.
@inline rotvar(::Nothing, v, col) = v
@inline rotvar(rotvars, v, col) = col == 1 ? v : Int(@inbounds rotvars[v, col])

# The two accumulations of the contraction, as functions of their
# accumulators rather than closures over them, for the boxing reason in
# `lagrange_series`. `row_update` adds one point of a row to its partial
# sums, one per derivative order in `x₁`; `outer_update` adds a finished
# row, times its outer weight, to each requested derivative.
@inline row_update(r::NTuple{L,T}, W1, i1, u) where {L,T} =
    ntuple(@inline(m -> r[m] + W1[m][i1] * u), Val(L))

@inline outer_update(acc::NTuple{K,T}, r, sel, wouter, jr) where {K,T} =
    ntuple(@inline(k -> acc[k] + wouter[k][jr] * r[sel[k]]), Val(K))

# The product of the weights of dimensions `2…D` at row `J` (the stencil
# offsets along those dimensions), for derivative multi-index `m`.
@inline function outer_weight(W::NTuple{D}, m, J) where {D}
    w = one(eltype(W[1][1]))
    for d in 2:D
        w *= W[d][m[d] + 1][J[d - 1]]
    end
    return w
end

# The rows of a stencil — its offsets along dimensions `2…D` — and their
# number as a `Val`. Generated so that `n^(D−1)` is a constant: computed
# in the body, the power is not folded, and every tuple sized by it
# would be built at run time.
@inline rows_of(::Val{n}, ::Val{D}) where {n,D} =
    CartesianIndices(ntuple(_ -> n, Val(D - 1)))
@generated rowcount(::Val{n}, ::Val{D}) where {n,D} = :(Val($(n^(D - 1))))

# Column-major strides of an array of size `sz`, as a tuple.
@inline strides_of(sz::Tuple{}) = ()
@inline strides_of(sz::Tuple) = _strides(1, sz)
@inline _strides(acc, sz::Tuple{Any}) = (acc,)
@inline _strides(acc, sz::Tuple) = (acc, _strides(acc * sz[1], Base.tail(sz))...)

# The linear offset of row `J` from the stencil's corner.
@inline row_offset(J::NTuple{E,Int}, st) where {E} =
    sum(ntuple(d -> (J[d] - 1) * st[d + 1], Val(E)); init=0)

# The factor of variable `v` at the fold of column `col` — the set's
# factor table (M25), whose column for a fold of mirrors is the product of
# the variable's signs and (M12) for a turn carries its sign too. A forest
# without reflecting faces or a seam has no table and no folds.
@inline paritysign(::Nothing, v, col, ::Type{T}) where {T} = one(T)
@inline paritysign(fold, v, col, ::Type{T}) where {T} = fold.factors[v, col]

# The catalogue column of a fold of the labels in `mask` and `r` quarter
# turns, from the table `fold_tables` builds; 1, the identity, without one.
@inline point_fold_column(::Nothing, mask, r, ::Val{D}) where {D} = 1
@inline point_fold_column(fold, mask, r, ::Val{D}) where {D} =
    Int(@inbounds fold.cols[mask + (1 << D) * r + 1])

# A set's factor table with the catalogue column of every fold a point
# can take (M25), by its mirrored labels' bits `mask` and its quarter
# turns `r`, at `mask + 2^D·r + 1`: a fold names its mirrors and turns,
# and the set's tables are indexed by the forest's catalogue. A fold the
# forest cannot make has the identity's column, and is never asked for.
# `nothing` for a set without tables.
function fold_tables(fs::FieldSet{T,D}) where {T,D}
    fs.tables === nothing && return nothing
    forest = fs.forest
    labels = mirrored_labels(forest)
    Q, H = forest_turns(forest)
    turns = H !== nothing ? (0, 2) : Q !== nothing ? (0, 1, 2, 3) : (0,)
    cols = ones(Int32, 4 * 2^D)
    for r in turns, mask in 0:(2^D - 1)
        all(k -> (mask >> (k - 1)) & 1 == 0 || labels[k], 1:D) || continue
        cols[mask + 2^D * r + 1] = Int32(cartesian_column(forest, mask, r))
    end
    return (factors=fs.tables.factors, cols=todevice(get_backend(fs.work), cols))
end

@kernel function interpolate_kernel!(values, excluded, blocks, @Const(xs),
                                     @Const(leaves), @Const(lows), @Const(bases),
                                     @Const(spacings), @Const(work), factors, rotvars,
                                     @Const(vars), region, basis, g, ::Val{DV}, ::Val{DS},
                                     ::Val{M}, ::Val{G}, ::Val{C}, ::Val{S},
                                     boffset) where {DV,DS,M,G,C,S}
    j = @index(Global, Linear)
    interpolate_point!(values, excluded, blocks, xs, leaves, lows, bases, spacings, work,
                       factors, rotvars, vars, region, basis, g, DV, DS, Val(M), Val(G),
                       Val(C), Val(S), boffset, j)
end

# --- the driver --------------------------------------------------------------

# `derivs` validated into an `NTuple{K,NTuple{D,Int}}`. The machinery is
# written for any multi-index — weights to any order, the contraction, the
# `h^|m|` scaling and the mirror signs — and only this check limits it to
# second derivatives, the highest order the tests claim.
function check_derivs(basis, derivs, ::Val{D}) where {D}
    derivs isa Tuple && !isempty(derivs) || throw(ArgumentError(
        "derivs must be a nonempty tuple of multi-indices, one NTuple{$D,Int} per " *
        "requested quantity — ($(ntuple(_ -> 0, D)),) for the value alone — got " *
        "$(repr(derivs))"))
    for m in derivs
        m isa Tuple && length(m) == D && all(c -> c isa Integer && c >= 0, m) ||
            throw(ArgumentError(
                "each entry of derivs is a multi-index of $D nonnegative integers, the " *
                "derivative order along each dimension, got $(repr(m))"))
        sum(m) <= 2 || throw(ArgumentError(
            "the derivative $(repr(m)) has total order $(sum(m)), and derivatives up to " *
            "second order are implemented so far. The weights, the contraction and the " *
            "scaling are written for any order; what third derivatives still need is " *
            "the tests that would claim them."))
        for c in m
            why = check_derivative(basis, Int(c))
            why === nothing || throw(ArgumentError(why))
        end
    end
    return map(m -> ntuple(d -> Int(m[d]), D), derivs)
end

function check_stencil_fits(fs::FieldSet{T,D}, basis) where {T,D}
    n = stencilwidth(basis)
    S = size(fs.work)[1:D]
    for d in 1:D
        n <= S[d] || throw(ArgumentError(
            "$basis reads $n consecutive stored points per dimension, but along " *
            "dimension $d a block of this field set stores only $(S[d]) (N = " *
            "$(fs.forest.N), G = $(fs.G[d]), $(fs.centering[d])): the stencil must lie " *
            "inside one block's array, ghosts included, so that no query reads " *
            "another block's data."))
    end
    return nothing
end

# The refusal of point `j`, `x`, which the kernel marked: outside the
# domain after every fold, or (M12) beyond a rotating seam of a set that
# cannot turn it. Decided again here, by the same fold. A half-turn set
# (M14) turns every point, so only the first applies to it.
function outside_error(fs::FieldSet, x, j)
    forest = fs.forest
    seam = rotating_dims(forest)
    half = halfturn_dims(forest)
    if seam !== nothing
        _, _, r, ok = fold_point(PointGeometry(floattype(eltype(fs.work)), forest), x)
        ok && r != 0 && return ArgumentError(
            "point $j, $(Tuple(x)), lies $r quarter turn(s) away across the rotating " *
            "seam $seam, where this field set's value is a turn of its partner's " *
            "data: its layout (G = $(fs.G), centering $(fs.centering)) is not " *
            "symmetric in the seam's dimensions, so it turns into the set of the " *
            "exchanged layout, which interpolate does not read. Interpolate the " *
            "partner at the turned point instead, or ask for points inside the " *
            "quadrant.")
    end
    return domain_error(forest, x, j)
end

# The refusal of point `j`, `x`, outside the domain after every fold:
# what `locate` raises, which knows the forest only.
function domain_error(forest::Forest, x::PatchPoint, j)
    1 <= x.p <= npatches(forest) || return unknown_patch(forest, x, j)
    return ArgumentError(
        "point $j, $x, lies outside the box $(patch_extents(forest, x.p)) of patch " *
        "$(x.p), so no block of it holds data there. TreeAMR follows no glue: a point " *
        "beyond a glued face is a position in the patch across, which the caller, or " *
        "the application's atlas, names; beyond an outer or outflow face there is " *
        "nothing to interpolate from, and a reflecting face mirrors a point once.")
end

function domain_error(forest::Forest, x, j)
    seam = rotating_dims(forest)
    half = halfturn_dims(forest)
    facename(k) = k == ReflectingFace ? "reflecting" :
                  k == OutflowFace ? "outflow" : "outer"
    kinds = ntuple(length(forest.extents)) do d
        lo, hi = facename.(forest.faces[d])
        forest.periodic[d] ? "periodic" :
        seam !== nothing && d in seam ? "rotating seam below" :
        half !== nothing && d == half[1] ? "half-turn seam below, $(facename(forest.faces[d][2])) above" :
        lo == hi ? lo : "$lo below, $hi above"
    end
    return ArgumentError(
        "point $j, $(Tuple(x)), is outside the domain $(forest.extents) (faces " *
        "$(kinds)), so no block holds data there. A periodic dimension wraps, a " *
        "reflecting face mirrors a point once and a rotating seam turns it back by " *
        "quarter turns or a half turn; beyond an outer or outflow face there is nothing to " *
        "interpolate from, " *
        "and taking the nearest block would extrapolate without saying so.")
end

"""
    interpolate(fs, [u,] xs, basis; derivs = (value,), vars = 1:fs.nvars,
                exclude = nothing, atlas = nothing, outside = :error,
                fill = NaN) -> (; values, excluded, inside)

The variables `vars` of `fs`, and the derivatives `derivs` of them, at every
point of `xs`, by tensor-product interpolation in `basis` —
[`Lagrange`](@ref)`(n)`, or [`ElementPolynomial`](@ref)`()` for an
element set.

- `xs` is an array of points — anything indexable as `x[d]`, an
  `NTuple{D}` or an `SVector` — on the field set's backend, of any shape.
- `values[iv, k, j]` is derivative `derivs[k]` of variable `vars[iv]` at
  point `xs[j]` (linear index), so `values[:, k, j]` is contiguous. It has
  the field set's element type and lives on its backend.
- `derivs` is a tuple of multi-indices, the derivative order along each
  dimension: `(0, 0, 0)` is the value, `(1, 0, 0)` is `∂ₓ`, and the value
  with the gradient is `((0,0,0), (1,0,0), (0,1,0), (0,0,1))`, and
  `(2,0,0)` and `(1,1,0)` are `∂ₓ²` and `∂ₓ∂ᵧ`. Derivatives are in
  physical units. **Values, first and second derivatives are
  implemented**; a total order of three or more is refused.
- `exclude` is an optional [`Region`](@ref), and `excluded[j]` says
  whether any point of query `j`'s stencil lies inside it. The value is
  computed either way; what to do with a flagged one is the caller's
  decision. Without a region every entry is `false`.
- `outside = :error` refuses a point outside the domain; `outside =
  :mark` keeps it, with `inside[j] == false` and every value and
  derivative of it set to `fill`, which is converted to the set's
  element type and is `NaN` in every component by default. Under `:error`
  every `inside[j]` is `true`.
- `atlas` is the application's map between physical space and the
  forest's chart coordinates (M19; [`TreeAMR.chart_locate`](@ref) and
  its three companions). With one, `xs` are physical positions, which
  the atlas maps to a patch and a position there; `derivs` are physical
  derivatives, which the chain rule forms from every chart derivative up to
  their order through the atlas's Jacobian and Hessian; and `exclude`
  is a physical region, tested at the image of every stencil point.
  Without one, positions and derivatives are the forest's chart ones;
  on a forest of patches (M17) a point is then a
  [`PatchPoint`](@ref).

The points can be located once and evaluated many times: this call is
`interpolate(fs, locate(T, fs.forest, xs), basis; …)`, bit for bit, in
one launch rather than two (see [`locate`](@ref)), `T` being the
[`floattype`](@ref) of the set's element type.

The **stencil** of a query is the `n^D` stored points of one block the
interpolant reads: the block containing the point ([`locate_point`](@ref)),
and `n` consecutive stored indices per dimension around it, ghosts
included — so **the ghosts must be current**, filled by
[`fill_ghosts!`](@ref) with the boundary hook, as for any stencil.
Near the edge of the stored array the stencil shifts inward rather than
extrapolate: centered whenever `G ≥ n/2` in a cell-centered dimension and
`G ≥ n/2 − 1` in a vertex-like one, off center otherwise, and exact on
the same polynomials either way — which is what makes a field set with
`G = 0` interpolable at all. An element-centered set (M16;
[`elementcentered`](@ref)) takes [`ElementPolynomial`](@ref)`()`
instead, whose stencil is the containing element's own nodes; it reads
no ghosts, and so can read a state vector `u` as well, in the form
`interpolate(fs, u, xs, basis)`, which a basis that reads ghosts
refuses. On a forest of patches (M17) `Lagrange` takes a set built with
`glue = :interpolate` (M20, M23), whose ghosts across a glue are
interpolated onto each patch's own grid, and refuses one that copies
them across a glue whose maps kink, since those ghosts are another
chart's points.

A point is wrapped along a periodic dimension and mirrored once across a
reflecting face; a mirrored value takes the variable's parity sign and a
derivative across the wall its own sign too, as the ghosts beyond the
wall do — once per order across it, so `∂ₓ²` across a wall in `x` keeps
the variable's sign and `∂ₓ∂ᵧ` flips it. Beyond a rotating seam (M12;
see [`Forest`](@ref)'s `rotating`) the point is turned back into the
quadrant by the `r` quarter turns it lay away, after those folds, and
its value is the field set's `rotation` applied `r` times there — the
variable it names, with its sign — as the ghosts across the seam are;
each derivative turns with it, once per order (for `r = 1`, `∂_{d1}` is
`−∂_{d2}` there and `∂_{d2}` is `∂_{d1}`, so `∂_{d1}∂_{d2}` is
`−∂_{d2}∂_{d1}`). A set whose layout is not symmetric in the seam's
plane turns into its partner, so it refuses a point beyond the seam,
saying so. A point outside the domain after all that is an
`ArgumentError`, raised once the whole batch has run. `exclude` is
tested against the stencil's points where they are, in the block that
is read, after every fold.

Every query writes only its own slots, so the result does not depend on
the thread count. The batch is one kernel launch; see "Point
interpolation" in `CODE.md`.

**Over a distributed forest** (M7) the call is collective: every rank
calls it with the same field set, basis, `derivs`, `vars` and
`exclude`, and with *its own* points — any number, none included — and
gets the answers for its own points, in its own order. Each point is
located on the calling rank, sent to the rank that stores its block,
evaluated there by the same kernel as serially and sent back, so every
value and flag is bit for bit the serial one, whatever the number of
ranks. A point outside the domain on any rank is refused on every rank
together, before anything is sent: the rank that passed it names it,
and the others name the first rank that did. So is an argument that
some ranks' checks refuse, or `derivs`, `vars`, `exclude` or the basis
differing between ranks. A device backend's points and results go
through the host for the messages (see "Distributed meshes" in
`CODE.md`).
"""
interpolate(fs::FieldSet, xs::AbstractArray, basis::InterpolationBasis; kwargs...) =
    interpolate_points(fs, nothing, xs, basis; kwargs...)
interpolate(fs::FieldSet, u::AbstractVector, xs::AbstractArray, basis::InterpolationBasis;
            kwargs...) = interpolate_points(fs, u, xs, basis; kwargs...)

# Whether a batch goes through the fused kernel, which takes plain
# positions on a brick, refused there (or routed as M11 routes them over a
# distributed forest); everything else is located first.
fused_points(fs::FieldSet, xs, atlas, outside) =
    outside === :error && atlas === nothing && !(eltype(xs) <: PatchPoint) &&
    !ispatched(fs.forest)

# Both forms over an array of points: from the working array (`u ===
# nothing`) or from a state vector.
function interpolate_points(fs::FieldSet{T,D}, u, xs::AbstractArray, basis;
                            derivs=(ntuple(_ -> 0, D),), vars=1:fs.nvars, exclude=nothing,
                            atlas=nothing, outside::Symbol=:error,
                            fill=undefined(T)) where {T,D}
    # Points outside the domain kept, marked and filled: through a location
    # of their own, which records which points are inside.
    # So are the points of a forest of patches, and `PatchPoint`s: the
    # fused kernel takes plain positions on a brick only.
    fused_points(fs, xs, atlas, outside) ||
        return interpolate_located(fs, u,
                                   locate(floattype(T), fs.forest, xs; atlas=atlas,
                                          outside=outside, backend=get_backend(fs.work)),
                                   basis; derivs=derivs, vars=vars, exclude=exclude,
                                   fill=fill)
    basis = specialize_basis(basis, fs)
    backend = get_backend(fs.work)
    ms = if isdistributed(fs.forest)
        # Over a distributed forest a refusal must reach `interpolate!`,
        # where the ranks agree on it, rather than be raised here on some
        # ranks only while the others wait in the gather.
        try
            check_derivs(basis, derivs, Val(D))
        catch err
            err isa ArgumentError || rethrow()
            derivs isa Tuple ? derivs : ()
        end
    else
        check_derivs(basis, derivs, Val(D))
    end
    values = allocate(backend, T, (length(vars), length(ms), length(xs)))
    excluded = allocate(backend, Bool, length(xs))
    interpolate_points!(values, excluded, fs, u, xs, basis; derivs=ms, vars=vars,
                        exclude=exclude)
    # Every point is inside: one outside is refused.
    inside = allocate(backend, Bool, length(xs))
    fill!(inside, true)
    return (; values, excluded, inside)
end

"""
    interpolate!(values, excluded, fs, [u,] xs, basis; derivs, vars, exclude)

[`interpolate`](@ref) into caller-supplied outputs: `values` of size
`(length(vars), length(derivs), length(xs))` and `excluded` of length
`length(xs)`, both on the field set's backend. Collective over a
distributed forest, as `interpolate` is.
"""
interpolate!(values::AbstractArray, excluded::AbstractArray, fs::FieldSet,
             xs::AbstractArray, basis::InterpolationBasis; kwargs...) =
    interpolate_points!(values, excluded, fs, nothing, xs, basis; kwargs...)
interpolate!(values::AbstractArray, excluded::AbstractArray, fs::FieldSet,
             u::AbstractVector, xs::AbstractArray, basis::InterpolationBasis; kwargs...) =
    interpolate_points!(values, excluded, fs, u, xs, basis; kwargs...)

function interpolate_points!(values, excluded, fs::FieldSet{T,D}, u, xs::AbstractArray,
                             basis; derivs=(ntuple(_ -> 0, D),), vars=1:fs.nvars,
                             exclude=nothing, atlas=nothing, outside::Symbol=:error,
                             fill=undefined(T)) where {T,D}
    basis = specialize_basis(basis, fs)
    # The fused kernel takes plain positions on a brick; everything else
    # is located first.
    fused_points(fs, xs, atlas, outside) ||
        return interpolate_located!(values, excluded, fs, u,
                                    locate(floattype(T), fs.forest, xs; atlas=atlas,
                                           outside=outside, backend=get_backend(fs.work)),
                                    basis; derivs=derivs, vars=vars, exclude=exclude,
                                    fill=fill)
    isdistributed(fs.forest) &&
        return interpolate_distributed!(values, excluded, fs, u, xs, basis, derivs, vars,
                                        exclude)
    ms = check_interpolation(values, excluded, fs, u, xs, basis, derivs, vars)
    npts = length(xs)
    npts == 0 && return values, excluded
    blocks = launch_interpolation!(values, excluded, fs, u, xs,
                                   plain_geometry(floattype(T), fs.forest), basis, ms,
                                   vars, exclude, 0)

    # Reduced where the indices are, so that a device batch copies back one
    # flag rather than an index per point; only a batch that has an
    # outside point pays for finding which. A point beyond a rotating seam
    # of a set that cannot turn it is marked `-1` and refused the same way.
    if any(<=(0), blocks)
        j = findfirst(<=(0), tohost(blocks))
        throw(outside_error(fs, tohost(xs)[j], j))
    end
    return values, excluded
end

# Whether a set copies its ghosts across a kinked glue entry (M20, M21):
# there they are the neighbour patch's own points, off this patch's grid,
# so no stencil may read them. A set interpolated across its glues has
# them on its grid, and a turned entry, aligned by construction, is copied
# exactly for every set; a forest whose glues are all turned has none.
copiesacrosskink(fs::FieldSet) =
    ispatched(fs.forest) && haskinked(fs.forest) && fs.glue !== :interpolate

# Every argument check of `interpolate!`, returning the checked `derivs`.
function check_interpolation(values, excluded, fs::FieldSet{T,D}, u, xs, basis, derivs,
                             vars) where {T,D}
    ispatched(fs.forest) && ischartset(fs) && throw(ArgumentError(
        "this set has a component in a patch's chart basis, " *
        "$(fs.components[findfirst(ischart, fs.components)]), and interpolate! of it on " *
        "a forest of patches would give values in the basis of whichever patch a point " *
        "lies in, which differs from point to point: interpolate a set declared in the " *
        "Cartesian basis"))
    basis isa ElementPolynomial && throw(ArgumentError(
        "ElementPolynomial() interpolates the polynomial of the element containing a " *
        "point, and this field set has no elements (centering $(fs.centering)): its " *
        "points are equally spaced, which Lagrange(n) interpolates."))
    fs.P == 0 || basis isa ElementBasis || throw(ArgumentError(
        "$basis does not take an element-centered set (P = $(fs.P)): it interpolates " *
        "equally spaced points through the stored array, ghosts included, and an " *
        "element set's Gauss–Lobatto nodes are not equally spaced. Its interpolant is " *
        "the containing element's polynomial: use ElementPolynomial()."))
    readsghosts(basis) && copiesacrosskink(fs) && throw(ArgumentError(
        "$basis reads ghost points, and this field set copies its ghosts across the " *
        "forest's glued faces (glue = :$(fs.glue)): there they hold the neighbour " *
        "patch's own points, which lie on this patch's grid only where the two charts " *
        "continue each other smoothly, as a cubed sphere's do not. Build the set with " *
        "glue = :interpolate, whose ghosts across a glue are interpolated onto this " *
        "patch's grid, so that a stencil may read them; an element set's " *
        "ElementPolynomial() reads no ghosts (CODE.md, \"Interpolation on element sets " *
        "and patches\")."))
    if u !== nothing
        readsghosts(basis) && throw(ArgumentError(
            "$basis reads ghost points, and a state vector holds only the owned ones: " *
            "interpolate from the field set's working array, with its ghosts filled, " *
            "or use a basis that reads none, as ElementPolynomial() on an element set."))
        length(u) == statelength(fs) || throw(ArgumentError(
            "the state vector must have the field set's length $(statelength(fs)), got " *
            "$(length(u))"))
        samebackend(get_backend(u), get_backend(fs.work)) || throw(ArgumentError(
            "the state vector lives on $(nameof(typeof(get_backend(u)))) but the field " *
            "set on $(nameof(typeof(get_backend(fs.work)))): the interpolation is one " *
            "launch where the data is."))
    end
    ms = check_derivs(basis, derivs, Val(D))
    check_stencil_fits(fs, basis)
    all(v -> 1 <= v <= fs.nvars, vars) || throw(ArgumentError(
        "vars must name variables of the field set, 1:$(fs.nvars), got $vars"))
    npts = length(xs)
    size(values) == (length(vars), length(ms), npts) || throw(ArgumentError(
        "values must have size (length(vars), length(derivs), length(xs)) = " *
        "$((length(vars), length(ms), npts)), got $(size(values))"))
    eltype(values) === T || throw(ArgumentError(
        "values must have the field set's element type $T, got $(eltype(values))"))
    length(excluded) == npts || throw(ArgumentError(
        "excluded must have one entry per point, $npts, got $(length(excluded))"))
    backend = get_backend(fs.work)
    for (name, a) in (("values", values), ("excluded", excluded), ("xs", xs))
        name == "xs" && isgrid(a) && continue
        samebackend(get_backend(a), backend) || throw(ArgumentError(
            "$name lives on $(nameof(typeof(get_backend(a)))) but the field set on " *
            "$(nameof(typeof(backend))): the interpolation is one launch where the " *
            "data is, so the points and the outputs must be there too."))
    end
    if xs isa Array && npts > 0
        pointdims(first(xs)) == D || throw(ArgumentError(
            "a point in a $D-dimensional field set has $D coordinates, got " *
            "$(pointdims(first(xs)))"))
    end
    return ms
end

# The one launch over the points `xs`, on the field set's backend, with
# the block offset of this rank (zero serially). Returns the global leaf
# index each point was located in, `0` for a point outside the domain.
function launch_interpolation!(values, excluded, fs::FieldSet{T,D}, u, xs, g, basis, ms,
                               vars, exclude, boffset::Int) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    npts = length(xs)
    # Uploaded per call: this is an analysis-cadence operation, and on the
    # CPU the leaves are not copied at all.
    leaves = todevice(backend, forest.leaves)
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    vs = todevice(backend, Int32[v for v in vars])
    blocks = allocate(backend, Int32, npts)
    region = convertregion(floattype(T), exclude)
    M = highest_derivative(ms)
    src, G, S = stencil_source(fs, u)
    # One launch over the points. They are not blocks, so this is not a
    # by-owner launch (see `pointkernel`).
    kernel! = pointkernel(interpolate_kernel!, backend, npts)
    rotvars = seam_rotvars(fs)
    swapped = rotvars === nothing ? nothing : swapped_derivs(fs.forest, ms)
    kernel!(values, excluded, blocks, xs, leaves, lows, bases, spacings, src,
            fold_tables(fs), rotvars, vs, region, basis, g, Val(ms), Val(swapped), Val(M),
            Val(G), Val(staggers(fs)), Val(S), boffset; ndrange=npts)
    synchronize(backend)
    return blocks
end

# The highest derivative along any dimension among the multi-indices `ms`. A
# loop, not `maximum`, which Base computes for a tuple by a varargs method: a
# compiler that works ahead of time left out the one for three dimensions
# ("Rules that span several files" in `CODE.md`).
function highest_derivative(ms)
    M = 0
    for m in ms, order in m
        M = max(M, order)
    end
    return M
end

# The array a stencil reads, with its ghost width and stored size per
# dimension: the working array, or a state vector's owned points, which
# are laid out as a working array without ghosts (`statearray`), so that
# a basis reading no ghosts finds the same nodes in both, and the same
# kernel reads either.
stencil_source(fs::FieldSet{T,D}, ::Nothing) where {T,D} =
    fs.work, fs.G, size(fs.work)[1:D]
stencil_source(fs::FieldSet{T,D}, u) where {T,D} =
    statearray(u, fs), ntuple(_ -> 0, D), ownextents(fs)

# The variable table the kernel turns a point beyond a rotating seam with
# (M12): the set's own, or `nothing` where no point is turned — over a
# forest without a seam, and for a set whose layout is not symmetric in
# the seam's plane, whose value there is its partner's, so that such a
# point is refused.
seam_rotvars(fs::FieldSet) =
    seam_turns(fs) || patch_turn(fs.forest) !== nothing ? fs.tables.vars : nothing

# Whether a point beyond the seam can be answered from `fs` itself.
seam_turns(fs::FieldSet) = hasrotating(fs.forest) && symmetric_layout(fs)

# The requested multi-indices with the seam's two dimensions exchanged:
# what an odd number of quarter turns contracts with.
function swapped_derivs(forest::Forest, ms)
    d1, d2 = seam_plane(forest)
    return map(m -> ntuple(d -> d == d1 ? m[d2] : d == d2 ? m[d1] : m[d], length(m)), ms)
end

# The patch of each located point's leaf, on the backend (M21): the patch a
# symmetric forest's point was folded into. 0 for a point outside.
function folded_patches(forest::Forest, pts)
    leaf = tohost(pts.leaf)
    out = Int32[l > 0 ? Int32(patch(forest, forest.leaves[l])) : Int32(0) for l in leaf]
    return todevice(get_backend(pts.leaf), out)
end

# --- located points (M19) ----------------------------------------------------
#
# Location split from evaluation: `locate` folds and searches once, and
# `interpolate` evaluates any number of field sets at what it found. The
# leaf and the folded position do not depend on the field set, the
# stencil does, so this is the boundary between the two ("Interpolation
# on element sets and patches" in CODE.md). The fused path above and the
# split one run the same inlined functions, `fold_point` and
# `locate_leaf`, then `evaluate_point!`, and so agree bit for bit.

"""
    LocatedPoints

A batch of points located in a forest by [`locate`](@ref), for
[`interpolate`](@ref) to evaluate field sets at without searching again:
a horizon finder reads the metric with its gradient and the extrinsic
curvature without it from one location, and a viewer locates its grid
once per regrid rather than once per frame.

It holds, per point and on the points' backend, the global leaf the
point lies in (`0` for a point outside the domain), its patch, the
position as given and as folded into the domain, the fold, and whether
the point is inside; and with them the forest and its
[`generation`](@ref TreeAMR.generation), so that a batch a regrid has
made stale is refused rather than read from the wrong blocks.
`length(pts)` is the number of points, and `pts.inside` the flags.
"""
struct LocatedPoints{D,T,F<:Forest,VL,VP,VX,VC,VB,A,R}
    forest::F
    generation::Int
    leaf::VL
    patch::VP
    ξ::VX
    y::VX
    code::VC
    inside::VB
    atlas::A
    outside::Symbol
    # `nothing` serially; over a distributed forest the `Routing` both
    # sides keep, or `LocalBatch()` for points of this rank's own blocks.
    routing::R
    function LocatedPoints{D,T}(forest::F, generation, leaf::VL, patch::VP, ξ::VX, y::VX,
                                code::VC, inside::VB, atlas::A, outside,
                                routing::R=nothing) where {D,T,F,VL,VP,VX,VC,VB,A,R}
        return new{D,T,F,VL,VP,VX,VC,VB,A,R}(forest, generation, leaf, patch, ξ, y, code,
                                             inside, atlas, outside, routing)
    end
end

# The routing of a located batch over a distributed forest (M19), which
# `locate` sets up and every `interpolate` at the batch reuses: on the
# calling side, the routed points in owner order (`perm`, indices into
# this rank's points) and how many went to each rank; on the owning
# side, how many arrived from each rank and the located points
# themselves, on the backend, for the evaluation.
struct Routing{VL,VP,VX,VC}
    perm::Vector{Int}
    counts::Vector{Int}
    rcounts::Vector{Int}
    leaf::VL
    patch::VP
    y::VX
    code::VC
end

# A batch of this rank's own blocks' points (`element_lattice`), which
# needs no routing.
struct LocalBatch end

Base.length(pts::LocatedPoints) = length(pts.leaf)
KernelAbstractions.get_backend(pts::LocatedPoints) = get_backend(pts.leaf)
numbertype(::LocatedPoints{D,T}) where {D,T} = T

function Base.show(io::IO, pts::LocatedPoints{D,T}) where {D,T}
    print(io, "LocatedPoints{", D, ",", T, "}(", length(pts), " points, generation ",
          pts.generation, ")")
end

# The fold of a point packed into one byte: bit `d − 1` says it was
# mirrored along `d`, and the bits from `D` up hold the quarter turns `r`.
@inline function foldcode(fold::NTuple{D,Bool}, r::Int) where {D}
    c = r << D
    for d in 1:D
        fold[d] && (c |= 1 << (d - 1))
    end
    return UInt8(c)
end

@inline unfoldcode(c::UInt8, ::Val{D}) where {D} =
    (ntuple(d -> (c >> (d - 1)) & 0x01 == 0x01, Val(D)), Int(c >> D))

# One point located: converted to `T` as the fused path converts it,
# folded in its patch's geometry, and searched for. A point naming a
# patch the forest does not have is marked with leaf `-1`, for the host
# to refuse.
@inline function locate_one!(leaf, patch, ξs, ys, codes, inside, xs, leaves,
                             g::PointGeometry{D,T}, table, ::Nothing, j) where {D,T}
    gp, x, p, known = point_geometry(g, table, xs[j])
    ξs[j] = x
    patch[j] = Int32(p)
    if has_folds(table) && g.patched && known
        locate_folded!(leaf, ys, codes, inside, leaves, g, table, x, p, Int32(0), j)
        return nothing
    end
    y, fold, r, ok = fold_point(gp, x)
    ok &= known
    ys[j] = y
    codes[j] = foldcode(fold, r)
    inside[j] = ok
    leaf[j] = !known ? Int32(-1) : ok ? Int32(locate_leaf(leaves, gp, y)) : Int32(0)
    return nothing
end

# A point of a symmetric forest (M21) folded through the per-patch table,
# then located in the patch it lands in; `miss` is the leaf a point past
# its patch's box that does not come back in is marked with.
@inline function locate_folded!(leaf, ys, codes, inside, leaves, g::PointGeometry{D,T},
                                table, x, p, miss, j, m0::Int=0, t0::Int=0) where {D,T}
    y, q, mask, turn, ok = patch_fold(table, x, p)
    # Composed with a fold the atlas reported (M21).
    mask, turn = mask ⊻ m0, (turn + t0) % 4
    gq, _, _, _ = point_geometry(g, table, PatchPoint{D,T}(y, q))
    _, _, _, inbox = fold_point(gq, y)
    ok &= inbox
    ys[j] = y
    codes[j] = labelcode(mask, turn, Val(D))
    inside[j] = ok
    leaf[j] = ok ? Int32(locate_leaf(leaves, gq, y)) : (miss == 0 ? Int32(0) : miss)
    return nothing
end

# A physical point through the application's atlas (M19): `chart_locate`
# names its patch and chart position, which is then located as a
# `PatchPoint` is. A point the atlas puts in no patch is outside; one it
# puts outside its patch's box, past every fold, is a broken contract,
# marked with leaf `-2` for the host to refuse, naming the atlas.
@inline function locate_one!(leaf, patch, ξs, ys, codes, inside, xs, leaves,
                             g::PointGeometry{D,T}, table, atlas, j) where {D,T}
    x = ntuple(d -> T(xs[j][d]), Val(D))
    c = chart_locate(atlas, x)
    if c === nothing
        ξs[j] = x
        patch[j] = Int32(0)
        ys[j] = x
        codes[j] = 0x00
        inside[j] = false
        leaf[j] = Int32(0)
        return nothing
    end
    ξa, pa = c
    pp = PatchPoint{D,T}(ntuple(d -> T(ξa[d]), Val(D)), Int(pa))
    gp, ξ, p, known = point_geometry(g, table, pp)
    ξs[j] = ξ
    patch[j] = p % Int32
    m0, t0 = located_symmetry(c)
    if has_folds(table) && g.patched && known
        locate_folded!(leaf, ys, codes, inside, leaves, g, table, ξ, p, Int32(-2), j, m0,
                       t0)
        return nothing
    end
    # A symmetry reported where the forest has none of its patches' own is
    # a broken contract.
    if m0 != 0 || t0 != 0
        ys[j] = ξ
        codes[j] = 0x00
        inside[j] = false
        leaf[j] = Int32(-2)
        return nothing
    end
    y, fold, r, ok = fold_point(gp, ξ)
    ok &= known
    ys[j] = y
    codes[j] = foldcode(fold, r)
    inside[j] = ok
    leaf[j] = ok ? Int32(locate_leaf(leaves, gp, y)) : Int32(-2)
    return nothing
end

@kernel function locate_kernel!(leaf, patch, ξs, ys, codes, inside, @Const(xs),
                                @Const(leaves), g, table, atlas)
    j = @index(Global, Linear)
    locate_one!(leaf, patch, ξs, ys, codes, inside, xs, leaves, g, table, atlas, j)
end

# The kernel of a launch over `npts` points on `backend`, with the
# backend's own workgroup. On KernelAbstractions 0.9's CPU backend one
# default workgroup ran a batch of a few hundred points on one thread, so
# the CPU's workgroup was sized to give every thread a share of at least
# 32 points (the 496-point horizon batch: 0.29 ms at 64 threads, 0.14 ms
# at 16, `HISTORY.md`, M11). PoCL (0.10) splits a launch into about one
# workgroup per thread itself, runs a short launch on the calling task,
# and caps each kernel's workgroup at a size of its own, which an explicit
# size could exceed (M18). `npts` is kept for the call sites' sake.
pointkernel(kernel, backend, npts) = kernel(backend)

"""
    locate([T,] forest, xs; atlas = nothing, outside = :error,
           backend) -> LocatedPoints

The points `xs` located in `forest`, once, for any number of
[`interpolate`](@ref) calls over field sets on it. Each point is folded
into the domain as `interpolate` folds it — wrapped along a periodic
dimension, mirrored once across a reflecting face, turned back across a
rotating seam — and the leaf containing it found by one binary search
([`locate_point`](@ref)).

`T` is the type the points are converted to before they are folded and
which their positions are kept in; it defaults to the forest's geometry
type. `interpolate` takes a batch located in the [`floattype`](@ref) of
the field set's element type only — the element type itself where it is
real — since the conversion decides which leaf a point on a face goes
to: `interpolate(fs, xs, basis)` is `interpolate(fs, locate(T,
fs.forest, xs), basis)` for that `T`, bit for bit.

On a forest of patches a point is a [`PatchPoint`](@ref), and with an
`atlas` on either a physical position: the application's atlas maps it
to a patch and a chart position there through
[`chart_locate`](@ref TreeAMR.chart_locate), which runs for every point
in the launch, and `interpolate` then returns physical derivatives
through the chain rule. The atlas folds the global topology and
returns a position inside its patch's closed box; one outside it, but
past a reflecting face, which TreeAMR mirrors, is refused as a broken
contract, naming the atlas.

`outside` says what a point outside the domain, or in no patch, does:
`:error` refuses the batch, naming the first such point; `:mark` keeps
it, with `pts.inside[j] == false`, and `interpolate` fills its values
with its `fill`.

The points live on the backend of `xs`, and so does the result; a grid
([`UniformGrid`](@ref), [`AffineGrid`](@ref), [`PatchGrid`](@ref)),
which is computed from the index, is located on `backend`, the CPU
unless given. The location is one launch there; a regrid makes it
stale.
"""
locate(forest::Forest{D,R}, xs::AbstractArray; kwargs...) where {D,R} =
    locate(R, forest, xs; kwargs...)

function locate(::Type{T}, forest::Forest{D}, xs::AbstractArray; atlas=nothing,
                outside::Symbol=:error,
                backend=isgrid(xs) ? CPU() : get_backend(xs)) where {T,D}
    isdistributed(forest) &&
        return locate_distributed(T, forest, xs, atlas, outside, backend)
    g, table = check_locate(T, forest, xs, atlas, outside, backend)
    leaf, patch, ξ, y, code, inside = launch_location(T, forest, xs, g, table, atlas, backend)
    why = location_refusal(forest, xs, leaf, patch, ξ, inside, atlas, outside)
    why === nothing || throw(why)
    return LocatedPoints{D,T}(forest, generation(forest), leaf, patch, ξ, y, code, inside,
                              atlas, outside)
end

# Every argument check of `locate`, returning the geometry the points are
# located with and the patch table (`nothing` on a brick without patch
# points or an atlas).
function check_locate(::Type{T}, forest::Forest{D}, xs, atlas, outside,
                      backend) where {T,D}
    outside in (:error, :mark) || throw(ArgumentError(
        "outside must be :error, which refuses a batch with a point outside the " *
        "domain, or :mark, which keeps it with its inside flag false; got " *
        "$(repr(outside))"))
    if xs isa Array
        for j in eachindex(xs)
            pointdims(xs[j]) == D || throw(ArgumentError(
                "a point in a $D-dimensional forest has $D coordinates, got " *
                "$(pointdims(xs[j])) (point $j)"))
        end
    end
    patched = eltype(xs) <: PatchPoint
    if atlas !== nothing
        patched && throw(ArgumentError(
            "with an atlas a point is a physical position, which the atlas maps to a " *
            "patch: a PatchPoint names its patch already, and is located without one."))
        check_chart(chart_locate, atlas, T, Val(D), "locate with an atlas")
    end
    g = patched || atlas !== nothing ? PointGeometry(T, forest) : plain_geometry(T, forest)
    isgrid(xs) || samebackend(get_backend(xs), backend) || throw(ArgumentError(
        "the points live on $(nameof(typeof(get_backend(xs)))) but backend is " *
        "$(nameof(typeof(backend))): the location is one launch where the points are. " *
        "A grid, which is computed from the index, is located on any backend."))
    table = patched || atlas !== nothing ? patch_table(T, forest) : nothing
    return g, table
end

# The location kernel over `xs` on `backend`: per point the leaf (`0`
# outside, `-1` an unknown patch, `-2` a broken atlas contract), the patch,
# the position as given and as folded, the fold and the inside flag.
function launch_location(::Type{T}, forest::Forest{D}, xs, g, table, atlas,
                         backend) where {T,D}
    npts = length(xs)
    leaf = allocate(backend, Int32, npts)
    patch = allocate(backend, Int32, npts)
    ξ = allocate(backend, NTuple{D,T}, npts)
    y = allocate(backend, NTuple{D,T}, npts)
    code = allocate(backend, UInt8, npts)
    inside = allocate(backend, Bool, npts)
    if npts > 0
        leaves = todevice(backend, forest.leaves)
        table === nothing || (table = todevice(backend, table))
        pointkernel(locate_kernel!, backend, npts)(leaf, patch, ξ, y, code, inside, xs,
                                                   leaves, g, table, atlas; ndrange=npts)
        synchronize(backend)
    end
    return leaf, patch, ξ, y, code, inside
end

# The refusal a location calls for, or `nothing`: the first point naming
# an unknown patch or breaking the atlas's contract, then under `:error`
# the first point outside.
function location_refusal(forest, xs, leaf, patch, ξ, inside, atlas, outside)
    length(leaf) == 0 && return nothing
    hostpoint(j) = isgrid(xs) ? xs[j] : tohost(xs)[j]
    if any(<(0), leaf)
        j = findfirst(<(0), tohost(leaf))
        return atlas === nothing ? unknown_patch(forest, hostpoint(j), j) :
               broken_chart(forest, atlas, hostpoint(j), tohost(ξ)[j],
                            Int(tohost(patch)[j]), j)
    end
    if outside === :error && !all(inside)
        j = findfirst(!, tohost(inside))
        return atlas === nothing ? domain_error(forest, hostpoint(j), j) :
               atlas_outside(atlas, hostpoint(j), j)
    end
    return nothing
end

# What makes a located batch readable for `fs`: the same forest, not
# regridded since, and the same number type.
function check_located(fs::FieldSet{T}, pts::LocatedPoints) where {T}
    pts.forest === fs.forest || throw(ArgumentError(
        "these points were located in another forest than the field set's: a leaf " *
        "index names a block of the forest it was found in only. Locate them in " *
        "fs.forest."))
    pts.generation == generation(fs.forest) || throw(ArgumentError(
        "these points were located at generation $(pts.generation) of the forest, " *
        "which is now at generation $(generation(fs.forest)): a regrid has changed " *
        "the leaves since, so the leaf each point was found in may no longer exist. " *
        "Locate them again."))
    numbertype(pts) === floattype(T) || throw(ArgumentError(
        "these points were located in $(numbertype(pts)), but a field set of $T " *
        "takes positions in $(floattype(T)): the conversion of a point decides which leaf " *
        "a point on a face goes to, so a batch is evaluated only in the type it was " *
        "located in. Use " *
        "locate($(floattype(T)), forest, xs)."))
    return nothing
end

"""
    interpolate(fs, pts::LocatedPoints, basis; derivs, vars, exclude,
                fill = NaN) -> (; values, excluded, inside)

[`interpolate`](@ref) at points [`locate`](@ref) found, without searching
again: the same values and flags, bit for bit, as the form that takes the
points themselves. `inside` is `pts.inside`, and a point outside the
domain — kept by `locate(…; outside = :mark)` — has every value and
derivative set to `fill`, which a heatmap draws transparent as `NaN`,
and `excluded` false.
"""
interpolate(fs::FieldSet, pts::LocatedPoints, basis::InterpolationBasis; kwargs...) =
    interpolate_located(fs, nothing, pts, basis; kwargs...)
interpolate(fs::FieldSet, u::AbstractVector, pts::LocatedPoints,
            basis::InterpolationBasis; kwargs...) =
    interpolate_located(fs, u, pts, basis; kwargs...)

function interpolate_located(fs::FieldSet{T,D}, u, pts::LocatedPoints, basis;
                             derivs=(ntuple(_ -> 0, D),), vars=1:fs.nvars, exclude=nothing,
                             fill=undefined(T)) where {T,D}
    basis = specialize_basis(basis, fs)
    backend = get_backend(fs.work)
    ms = check_derivs(basis, derivs, Val(D))
    values = allocate(backend, T, (length(vars), length(ms), length(pts)))
    excluded = allocate(backend, Bool, length(pts))
    interpolate_located!(values, excluded, fs, u, pts, basis; derivs=ms, vars=vars,
                         exclude=exclude, fill=fill)
    return (; values, excluded, inside=pts.inside)
end

"""
    interpolate!(values, excluded, fs, pts::LocatedPoints, basis; derivs, vars,
                 exclude, fill)

[`interpolate`](@ref) at located points into caller-supplied outputs, as
`interpolate!` over an array of points.
"""
interpolate!(values::AbstractArray, excluded::AbstractArray, fs::FieldSet,
             pts::LocatedPoints, basis::InterpolationBasis; kwargs...) =
    interpolate_located!(values, excluded, fs, nothing, pts, basis; kwargs...)
interpolate!(values::AbstractArray, excluded::AbstractArray, fs::FieldSet,
             u::AbstractVector, pts::LocatedPoints, basis::InterpolationBasis; kwargs...) =
    interpolate_located!(values, excluded, fs, u, pts, basis; kwargs...)

function interpolate_located!(values, excluded, fs::FieldSet{T,D}, u, pts::LocatedPoints,
                              basis; derivs=(ntuple(_ -> 0, D),), vars=1:fs.nvars,
                              exclude=nothing, fill=undefined(T)) where {T,D}
    basis = specialize_basis(basis, fs)
    pts.routing isa Routing &&
        return interpolate_routed!(values, excluded, fs, u, pts, basis, derivs, vars,
                                   exclude, T(fill))
    check_located(fs, pts)
    ms = check_interpolation(values, excluded, fs, u, pts, basis, derivs, vars)
    atlas = pts.atlas
    # With an atlas the derivatives asked for are physical: the kernel
    # evaluates every chart derivative up to their highest order, and the chain
    # rule maps them at each point's position in its patch.
    lms = atlas === nothing ? ms : needed_chart_derivs(basis, ms, Val(D))
    atlas === nothing ||
        check_atlas_interpolation(atlas, floattype(T), Val(D), ms, exclude)
    length(pts) == 0 && return values, excluded
    chartderivs = atlas === nothing ? values :
              allocate(get_backend(fs.work), T, (length(vars), length(lms), length(pts)))
    # A batch of this rank's own blocks names them by global leaf.
    boffset = first(blockrange(fs.forest)) - 1
    status = launch_evaluation!(chartderivs, excluded, fs, u, pts,
                                PointGeometry(floattype(T), fs.forest), basis, lms, vars,
                                exclude, boffset, T(fill))
    # A point beyond a rotating seam of a set that cannot turn it, marked
    # where the kernel found it and refused as the fused path refuses it.
    if any(!=(0), status)
        hs = tohost(status)
        j = findfirst(!=(0), hs)
        hs[j] == 2 && throw(ArgumentError(
            "point $j, $(tohost(pts.ξ)[j]) of patch $(tohost(pts.patch)[j]), lies past a " *
            "mirror face or a turned glue of its patch and was folded back into the " *
            "domain, and its derivatives are asked for without an atlas: they are " *
            "carried back by the symmetry in physical space, which only the atlas's " *
            "maps give. Locate the point by its physical position with the atlas, or ask " *
            "for its value alone (CODE.md, \"Symmetries on patches\")."))
        throw(outside_error(fs, tohost(pts.ξ)[j], j))
    end
    atlas === nothing || launch_chain!(values, chartderivs, pts, atlas, ms, T(fill))
    return values, excluded
end

# The chart derivatives the chain rule needs for the physical ones `ms`:
# every one up to their highest order, each of which the basis must have.
function needed_chart_derivs(basis, ms, ::Val{D}) where {D}
    lms = multi_indices(Val(D), maximum(sum, ms))
    for m in lms, c in m
        why = check_derivative(basis, c)
        why === nothing || throw(ArgumentError(
            "with an atlas a physical derivative of total order $(sum(m)) mixes every " *
            "chart derivative of that order, and " * why))
    end
    return lms
end

# One located point evaluated into slot `j`, or filled when it is outside;
# `status[j]` is 1 for a point beyond a rotating seam that `rotvars` cannot
# turn, 0 otherwise.
@inline function evaluate_located!(values, excluded, status, leaf, ys, codes, inside,
                                   patches, atlas, lows, bases, spacings, work, factors,
                                   rotvars, vars, region, basis, g::PointGeometry{D,T},
                                   derivs, swapped, ::Val{M}, ::Val{G}, ::Val{C}, ::Val{S},
                                   boffset, fillvalue, j) where {D,T,M,G,C,S}
    status[j] = Int8(0)
    if !inside[j]
        for k in 1:size(values, 2), iv in 1:size(values, 1)
            values[iv, k, j] = fillvalue
        end
        excluded[j] = false
        return nothing
    end
    fold, r = unfoldcode(codes[j], Val(D))
    if r != 0 && rotvars === nothing
        status[j] = Int8(1)
        return nothing
    end
    # Folded through a symmetric forest's table (M21), a point's derivatives
    # are carried back in physical space, which only an atlas gives.
    if g.patched && codes[j] != 0x00 && atlas === nothing &&
       any(m -> any(!iszero, m), derivs)
        status[j] = Int8(2)
        return nothing
    end
    evaluate_point!(values, excluded, lows, bases, spacings, work, factors, rotvars, vars,
                    mapped_region(region, atlas, patches[j]), basis, g, derivs, swapped,
                    Val(M), Val(G), Val(C), Val(S), Int(leaf[j]) - boffset, ys[j], fold, r,
                    j)
    return nothing
end

@kernel function evaluate_kernel!(values, excluded, status, @Const(leaf), @Const(ys),
                                  @Const(codes), @Const(inside), @Const(patches), atlas,
                                  @Const(lows), @Const(bases), @Const(spacings),
                                  @Const(work), factors, rotvars, @Const(vars), region,
                                  basis, g, ::Val{DV}, ::Val{DS}, ::Val{M}, ::Val{G},
                                  ::Val{C}, ::Val{S},
                                  boffset, fillvalue) where {DV,DS,M,G,C,S}
    j = @index(Global, Linear)
    evaluate_located!(values, excluded, status, leaf, ys, codes, inside, patches, atlas,
                      lows, bases, spacings, work, factors, rotvars, vars, region, basis, g,
                      DV, DS, Val(M), Val(G), Val(C), Val(S), boffset, fillvalue, j)
end

# The launch over located points, as `launch_interpolation!` launches over
# points, with the leaves already found. Returns the status per point.
function launch_evaluation!(values, excluded, fs::FieldSet{T,D}, u, pts::LocatedPoints,
                            g, basis, ms, vars, exclude, boffset::Int,
                            fillvalue::T) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    npts = length(pts)
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    vs = todevice(backend, Int32[v for v in vars])
    status = allocate(backend, Int8, npts)
    region = convertregion(floattype(T), exclude)
    M = highest_derivative(ms)
    src, G, S = stencil_source(fs, u)
    rotvars = seam_rotvars(fs)
    swapped = rotvars === nothing || !hasrotating(fs.forest) ? nothing :
              swapped_derivs(fs.forest, ms)
    # A symmetric forest's point (M21) is evaluated in the patch it was
    # folded into, which its leaf names.
    patches = g.patched ? folded_patches(forest, pts) : pts.patch
    pointkernel(evaluate_kernel!, backend, npts)(
        values, excluded, status, pts.leaf, pts.y, pts.code, pts.inside, patches,
        pts.atlas, lows, bases, spacings, src, fold_tables(fs), rotvars, vs, region, basis,
        g,
        Val(ms), Val(swapped), Val(M), Val(G), Val(staggers(fs)), Val(S), boffset,
        fillvalue; ndrange=npts)
    synchronize(backend)
    return status
end

# --- over a distributed forest (M7) ------------------------------------------
#
# Each rank passes its own points. They are located on the host, against
# the replicated leaves, which gives each point's global leaf and so its
# owner; an `alltoallv` sends every point to the owner of its block, the
# owner runs the kernel above over what it received, with its block
# offset, and a second `alltoallv` — a third with an `exclude` region —
# returns the answers, which are put back in the caller's order. A point
# reaches the kernel as the `NTuple{D,T}` the serial kernel converts it
# to first, so the owner folds, locates and interpolates it exactly as a
# serial call does, and the value is the serial one bit for bit.
#
# Before anything is sent, one `allgather` agrees on what a refusal on
# some ranks would otherwise leave hanging: each rank's argument checks,
# a cheap forest check (the generation and the leaf count), a hash of
# the arguments that must agree, and the rank's first outside point.

# Fold, convert and locate this rank's points on the host: the points as
# the kernel will read them, and each one's global leaf, `0` outside.
#
# `turns` says whether a point beyond a rotating seam can be answered
# (`seam_turns`); one that cannot is marked `-1`, as the kernel marks it.
function locate_on_host(forest::Forest, g::PointGeometry{D,T}, xh,
                        turns::Bool=true) where {D,T}
    n = length(xh)
    for j in 1:n
        length(xh[j]) == D || throw(ArgumentError(
            "a point in a $D-dimensional field set has $D coordinates, got " *
            "$(length(xh[j])) (point $j)"))
    end
    pts = Vector{NTuple{D,T}}(undef, n)
    leafof = Vector{Int}(undef, n)
    leaves = forest.leaves
    locate!(j) = begin
        p = ntuple(d -> T(xh[j][d]), Val(D))
        pts[j] = p
        xf, _, r, ok = fold_point(g, p)
        leafof[j] = !ok ? 0 : r != 0 && !turns ? -1 : locate_leaf(leaves, g, xf)
        nothing
    end
    # A search is some tens of nanoseconds, so a batch the size of a
    # horizon finder's is not worth a task per thread.
    if n < HOST_LOCATE_THREADED
        foreach(locate!, 1:n)
    else
        threaded_foreach(locate!, n)
    end
    return pts, leafof
end

const HOST_LOCATE_THREADED = 4096

# The agreed verdict on outside points, from every rank's first one. A
# rank that passed one raises the serial error for it; every other rank
# names the first rank that did, so that all of them throw together.
function outside_verdict(fs::FieldSet, gathered, rank::Integer, own)
    bad = [r - 1 for r in eachindex(gathered) if gathered[r][2] > 0]
    isempty(bad) && return nothing
    which = "rank(s) $(join(bad, ", ")) of $(length(gathered))"
    if own !== nothing
        x, j = own
        throw(ArgumentError(
            outside_error(fs, x, j).msg * " The call is collective, and $which passed " *
            "a point outside the domain, so it is refused on every rank."))
    end
    r = first(bad)
    _, j, x = gathered[r + 1]
    throw(ArgumentError(
        "interpolate is refused on every rank, this one (rank $rank) included, since " *
        "$which passed a point outside the domain. On rank $r, " *
        outside_error(fs, x, j).msg))
end

function interpolate_distributed!(values, excluded, fs::FieldSet{T,D}, u, xs, basis,
                                  derivs, vars, exclude) where {T,D}
    forest = fs.forest
    comm = forest.comm
    rank, P = commrank(comm), commsize(comm)
    npts = length(xs)
    g = plain_geometry(floattype(T), forest)
    ms, layout, refusal = nothing, UInt(0), nothing
    pts, leafof = NTuple{D,floattype(T)}[], Int[]
    try
        ms = check_interpolation(values, excluded, fs, u, xs, basis, derivs, vars)
        # What every rank must pass alike, since an owner evaluates the
        # points it receives with its own arguments.
        layout = layouthash(string(basis), u === nothing, ms, collect(Int, vars),
                            string(convertregion(floattype(T), exclude)), fs.nvars, fs.G,
                            fs.centering, T, nameof(typeof(get_backend(fs.work))),
                            actionhash(fs))
        pts, leafof = locate_on_host(forest, g, tohost(xs),
                                     !hasrotating(forest) || seam_turns(fs))
    catch err
        err isa ArgumentError || rethrow()
        refusal = err
    end
    outside = something(findfirst(<=(0), leafof), 0)
    x0 = outside > 0 ? pts[outside] : ntuple(_ -> zero(floattype(T)), Val(D))
    # Not the full forest digest: its fold over every leaf is `O(nleaves)`,
    # which at analysis cadence would cost as much as the interpolation.
    digest = ForestDigest(generation(forest), nleaves(forest), UInt(0), UInt(0), layout,
                          refusal !== nothing)
    gathered = allgather(comm, (digest, outside, x0))
    digest_verdict(map(first, gathered), "interpolate", rank, refusal)
    outside_verdict(fs, gathered, rank, outside > 0 ? (tohost(xs)[outside], outside) :
                                        nothing)

    # Route: a stable counting sort by owner, so that each owner receives
    # a caller's points in the caller's order.
    nl = nleaves(forest)
    counts = zeros(Int, P)
    owners = Vector{Int}(undef, npts)
    for j in 1:npts
        o = equalsplit_part(nl, P, leafof[j])
        owners[j] = o
        counts[o] += 1
    end
    next = cumsum([1; counts[1:(end - 1)]])
    perm = Vector{Int}(undef, npts)
    for j in 1:npts
        o = owners[j]
        perm[next[o]] = j
        next[o] += 1
    end
    received, rcounts = alltoallv(comm, pts[perm], counts)

    # Evaluate what this rank received, over its own blocks.
    backend = get_backend(fs.work)
    owned = blockrange(forest)
    nv, K, nrecv = length(vars), length(ms), length(received)
    rvalues = allocate(backend, T, (nv, K, nrecv))
    rexcluded = allocate(backend, Bool, nrecv)
    if nrecv > 0
        blocks = launch_interpolation!(rvalues, rexcluded, fs, u,
                                       todevice(backend, received), g, basis, ms, vars,
                                       exclude, first(owned) - 1)
        all(b -> b in owned, tohost(blocks)) || error(
            "rank $rank received a point that it locates outside its own blocks " *
            "$owned: the ranks' forests differ, which every collective mutation is " *
            "meant to prevent")
    end

    # Answer: each owner's segment goes back to the rank that asked, which
    # receives them in owner order, the order of `perm`.
    back, _ = alltoallv(comm, vec(tohost(rvalues)), rcounts .* (nv * K))
    answers = reshape(back, nv, K, npts)
    out = values isa Array ? values : Array{T}(undef, size(values))
    for (i, j) in enumerate(perm), k in 1:K, iv in 1:nv
        out[iv, k, j] = answers[iv, k, i]
    end
    out === values || copyto!(values, out)
    if exclude === nothing
        fill!(excluded, false)
    else
        flags, _ = alltoallv(comm, tohost(rexcluded), rcounts)
        ex = Vector{Bool}(undef, npts)
        for (i, j) in enumerate(perm)
            ex[j] = flags[i]
        end
        copyto!(excluded, ex)
    end
    return values, excluded
end

# --- located points over a distributed forest (M19) ----------------------------
#
# `locate` is collective: each rank locates its own points on the host,
# against the replicated leaves and with the atlas, agrees with the other
# ranks on every refusal in one `allgather`, and sends each inside point's
# block, patch, folded position and fold to the block's owner, which keeps
# them, as the caller keeps the routing. Each `interpolate` at the batch
# is then one `allgather` of its checks and one `alltoallv` back — two
# with an `exclude` region — of chart derivatives from the serial
# kernel; the chain rule runs on the calling rank, where the atlas ran, so
# the values are the serial ones bit for bit at any rank count. An outside
# point under `:mark` is sent nowhere. ("Interpolation on element sets
# and patches" in CODE.md.)

# The agreed verdict on per-point refusals: a rank that has one raises
# it, and every other rank names the first rank that did, so that all of
# them throw together.
function point_verdict(what, flags, rank::Integer, own)
    bad = [r - 1 for r in eachindex(flags) if flags[r]]
    isempty(bad) && return nothing
    which = "rank(s) $(join(bad, ", ")) of $(length(flags))"
    own === nothing || throw(ArgumentError(
        own.msg * " The call is collective, and $which refused a point, so it is " *
        "refused on every rank."))
    throw(ArgumentError(
        "$what is refused on every rank, this one (rank $rank) included, since $which " *
        "refused a point; the error on rank $(first(bad)) names it."))
end

function locate_distributed(::Type{T}, forest::Forest{D}, xs, atlas, outside,
                            backend) where {T,D}
    comm = forest.comm
    rank, P = commrank(comm), commsize(comm)
    refusal, layout, own = nothing, UInt(0), nothing
    leaf, patch = Int32[], Int32[]
    ξ, y = NTuple{D,T}[], NTuple{D,T}[]
    code, inside = UInt8[], Bool[]
    try
        g, table = check_locate(T, forest, xs, atlas, outside, backend)
        # What every rank must pass alike, since an owner evaluates what it
        # receives as the caller located it.
        layout = layouthash("locate", T, string(typeof(atlas)), outside)
        xh = isgrid(xs) ? xs : tohost(xs)
        leaf, patch, ξ, y, code, inside = launch_location(T, forest, xh, g, table, atlas,
                                                          CPU())
        own = location_refusal(forest, xh, leaf, patch, ξ, inside, atlas, outside)
    catch err
        err isa ArgumentError || rethrow()
        refusal = err
    end
    digest = ForestDigest(generation(forest), nleaves(forest), UInt(0), UInt(0), layout,
                          refusal !== nothing)
    gathered = allgather(comm, (digest, own !== nothing))
    digest_verdict(map(first, gathered), "locate", rank, refusal)
    point_verdict("locate", map(last, gathered), rank, own)

    # Route each inside point to the owner of its block, a stable counting
    # sort by owner, so that an owner receives a caller's points in the
    # caller's order.
    nl = nleaves(forest)
    npts = length(leaf)
    counts = zeros(Int, P)
    owners = zeros(Int, npts)
    for j in 1:npts
        inside[j] || continue
        o = equalsplit_part(nl, P, Int(leaf[j]))
        owners[j] = o
        counts[o] += 1
    end
    next = cumsum([1; counts[1:(end - 1)]])
    perm = Vector{Int}(undef, sum(counts))
    for j in 1:npts
        o = owners[j]
        o == 0 && continue
        perm[next[o]] = j
        next[o] += 1
    end
    sent = Tuple{Int32,Int32,NTuple{D,T},UInt8}[(leaf[j], patch[j], y[j], code[j])
                                               for j in perm]
    received, rcounts = alltoallv(comm, sent, counts)
    routing = Routing(perm, counts, rcounts,
                      todevice(backend, Int32[q[1] for q in received]),
                      todevice(backend, Int32[q[2] for q in received]),
                      todevice(backend, NTuple{D,T}[q[3] for q in received]),
                      todevice(backend, UInt8[q[4] for q in received]))
    return LocatedPoints{D,T}(forest, generation(forest), todevice(backend, leaf),
                              todevice(backend, patch), todevice(backend, ξ),
                              todevice(backend, y), todevice(backend, code),
                              todevice(backend, inside), atlas, outside, routing)
end

function interpolate_routed!(values, excluded, fs::FieldSet{T,D}, u, pts::LocatedPoints,
                             basis, derivs, vars, exclude, fillvalue::T) where {T,D}
    forest = fs.forest
    comm = forest.comm
    rank = commrank(comm)
    atlas = pts.atlas
    r = pts.routing
    npts = length(pts)
    refusal, layout, seam = nothing, UInt(0), nothing
    ms, lms = (), ()
    try
        check_located(fs, pts)
        ms = check_interpolation(values, excluded, fs, u, pts, basis, derivs, vars)
        lms = atlas === nothing ? ms : needed_chart_derivs(basis, ms, Val(D))
        atlas === nothing ||
            check_atlas_interpolation(atlas, floattype(T), Val(D), ms, exclude)
        # What every rank must pass alike, since an owner evaluates the
        # points it received with its own arguments.
        layout = layouthash(string(basis), u === nothing, ms, collect(Int, vars),
                            string(convertregion(floattype(T), exclude)), fs.nvars, fs.G,
                            fs.centering, T, nameof(typeof(get_backend(fs.work))),
                            string(typeof(atlas)), actionhash(fs))
        # A point beyond a rotating seam of a set that cannot turn it, found
        # from the folds this rank kept, before anything is sent.
        if hasrotating(forest) && !seam_turns(fs) && npts > 0
            codes, ins = tohost(pts.code), tohost(pts.inside)
            j = findfirst(k -> ins[k] && unfoldcode(codes[k], Val(D))[2] != 0, 1:npts)
            j === nothing || (seam = outside_error(fs, tohost(pts.ξ)[j], j))
        end
    catch err
        err isa ArgumentError || rethrow()
        refusal = err
    end
    digest = ForestDigest(generation(forest), nleaves(forest), UInt(0), UInt(0), layout,
                          refusal !== nothing)
    gathered = allgather(comm, (digest, seam !== nothing))
    digest_verdict(map(first, gathered), "interpolate", rank, refusal)
    point_verdict("interpolate", map(last, gathered), rank, seam)

    # Evaluate what this rank received, over its own blocks.
    backend = get_backend(fs.work)
    nv, K, nrecv = length(vars), length(lms), length(r.leaf)
    rchartderivs = allocate(backend, T, (nv, K, nrecv))
    rexcluded = allocate(backend, Bool, nrecv)
    if nrecv > 0
        rinside = allocate(backend, Bool, nrecv)
        fill!(rinside, true)
        recv = LocatedPoints{D,floattype(T)}(forest, pts.generation, r.leaf, r.patch, r.y,
                                             r.y, r.code, rinside, atlas, :error)
        launch_evaluation!(rchartderivs, rexcluded, fs, u, recv,
                           PointGeometry(floattype(T), forest), basis, lms, vars, exclude,
                           first(blockrange(forest)) - 1, fillvalue)
    end

    # Answer: each owner's segment goes back to the rank that asked, in
    # the order of `perm`; an outside point keeps `fill`.
    back, _ = alltoallv(comm, vec(tohost(rchartderivs)), r.rcounts .* (nv * K))
    answers = reshape(back, nv, K, length(r.perm))
    full = Array{T}(undef, nv, K, npts)
    fill!(full, fillvalue)
    for (i, j) in enumerate(r.perm), k in 1:K, iv in 1:nv
        full[iv, k, j] = answers[iv, k, i]
    end
    ex = zeros(Bool, npts)
    if exclude !== nothing
        flags, _ = alltoallv(comm, tohost(rexcluded), r.rcounts)
        for (i, j) in enumerate(r.perm)
            ex[j] = flags[i]
        end
    end
    copyto!(excluded, ex)
    if atlas === nothing
        copyto!(values, full)
    else
        launch_chain!(values, todevice(backend, full), pts, atlas, ms, fillvalue)
    end
    return values, excluded
end
