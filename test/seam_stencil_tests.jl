# Closed blocks across a rotating seam (M22 step 7), the reduced domain
# against the full one: the reductions count a seam point and the axis as
# their share of the full domain, and a stencil pass followed by `unify!`
# keeps the reduced domain the full one's. The forests and the field sets
# are `helpers/seam.jl`'s; the copies, the axis and the regrid are
# `seam_tests.jl`.

@testset "A reduced domain's reductions are its share of the full one's" begin
    # Guards the counting (M22): with the trapezoid's weights a seam point
    # is half on each of its faces, so a quadrant's `total_mass` is a
    # quarter of the full plane's and a half plane's a half, with no seam
    # mask, and the normalized norm is the full plane's; a count over the
    # primaries counts each orbit once: a quadrant of a `(2n+1)²` grid
    # holds `n² + n + 1` orbits.
    n = 16                                          # nodes per quadrant side, less one
    for half in (false, true)
        reduced = half ? Forest((2, 4); N=8, halfturn=(1, 2), extents=((0.0, 2.0), (-2.0, 2.0))) :
                         Forest((2, 2); N=8, rotating=(1, 2), extents=((0.0, 2.0), (0.0, 2.0)))
        full = Forest((4, 4); N=8, extents=((-2.0, 2.0), (-2.0, 2.0)))
        # A field invariant under the turn: a function of the radius.
        f(x, v) = exp(-(x[1]^2 + x[2]^2)) + 0.25 * cos(x[1]^2 + x[2]^2)
        kw = half ? (; halfturn=[1]) : (; rotation=[1])
        fr = FieldSet(reduced, 1; G=1, centering=vertexcentered(2), kw...)
        ff = FieldSet(full, 1; G=1, centering=vertexcentered(2))
        fill_by_coordinates!(f, fr)
        fill_by_coordinates!(f, ff)
        share = half ? 1 / 2 : 1 / 4
        @test total_mass(fr) ≈ share * total_mass(ff) rtol = 64 * eps()
        ur, uf = statevector(fr), statevector(ff)
        gather!(ur, fr)
        gather!(uf, ff)
        @test volume_weighted_norm(fr, ur) ≈ volume_weighted_norm(ff, uf) rtol = 64 * eps()
        count = mesh_mapreduce(x -> 1, +, 0, fr; primaries=true)
        @test count == (half ? (n * (2n + 1) + n + 1) : n^2 + n + 1)
    end
end

@testset "A stencil pass and unify! keep a reduced domain the full one's: D=$D" for
        D in (2, 3)
    # Guards what a fill alone does not show (step 6's review found a fill
    # symmetric while its ghosts were wrong): a covariant field on the
    # quadrant and the half plane, filled, one 2nd-order Laplacian over
    # every own point, then `unify!`, against the full domain doing the
    # same, at every point of the reduced domain, to rounding; refined
    # about the axis with concave corners touching the seam and the axis.
    for half in (false, true)
        reduced = seam_forest(D; half=half)
        rootsfull = ntuple(d -> d == 1 ? 8 : (d == 2 && half ? 8 : d == 2 ? 8 : 2), D)
        extfull = ntuple(d -> d == 1 ? (-4.0, 4.0) : d == 2 ? (half ? (0.0, 8.0) : (-4.0, 4.0)) :
                              (0.0, 2.0), D)
        full = Forest(rootsfull; N=8, extents=extfull)
        # The same refinement, by the image of each block's centre in the
        # reduced domain.
        toreduced(x) = half ? (x[1] < 0 ? Base.setindex(Base.setindex(x, -x[1], 1),
                                                         8 - x[2], 2) : x) :
                       (x[1] >= 0 && x[2] >= 0 ? x :
                        x[1] < 0 && x[2] >= 0 ? Base.setindex(Base.setindex(x, x[2], 1), -x[1], 2) :
                        x[1] < 0 ? Base.setindex(Base.setindex(x, -x[1], 1), -x[2], 2) :
                        Base.setindex(Base.setindex(x, -x[2], 1), x[1], 2))
        refine_where!(full, (x, l) -> l == 0 && seam_rule1(toreduced(x), half), 1)
        refine_where!(full, (x, l) -> l == 1 && seam_rule2(toreduced(x), half), 1)
        @test nleaves(full) == (half ? 2 : 4) * nleaves(reduced)
        # A scalar and a vector, covariant under the turn.
        cen = half ? (0.0, 4.0) : (0.0, 0.0)
        function g(x, v)
            p, q = x[1] - cen[1], x[2] - cen[2]
            r2 = p^2 + q^2
            v == 1 && return exp(-r2 / 4) + 0.1 * (D == 3 ? x[3] : 0.0)
            v == 2 && return -q * exp(-r2 / 3) + p * cos(r2 / 5)
            v == 3 && return p * exp(-r2 / 3) + q * cos(r2 / 5)
            return sin(r2 / 7)
        end
        nv = D + 1
        map_ = seam_map(D, half)
        kw = half ? (; halfturn=map_) : (; rotation=map_)
        C = vertexcentered(D)
        G = ghosts_for(C, 4)
        fr = FieldSet(reduced, nv; G=G, centering=C, kw...)
        ff = FieldSet(full, nv; G=G, centering=C)
        hook = boundary_by_coordinates(g)
        sr, sf = GhostSchedule(fr, SEAM_OPS), GhostSchedule(ff, SEAM_OPS)
        for (fs, s) in ((fr, sr), (ff, sf))
            fill_by_coordinates!(g, fs)
            fill_ghosts!(fs, s; boundary=hook)
            w = copy(fs.work)
            sp = block_spacings(fs.forest, Float64)
            for b in 1:nblocks(fs), I in CartesianIndices(ntuple(d -> fs.forest.N + 1, D)),
                v in 1:nv
                i = Tuple(I) .+ G
                lap = -2D * w[i..., v, b]
                for d in 1:D
                    lap += w[Base.setindex(i, i[d] + 1, d)..., v, b] +
                           w[Base.setindex(i, i[d] - 1, d)..., v, b]
                end
                fs.work[i..., v, b] = lap / sp[b]^2
            end
            unify!(fs, s)
        end
        # The full domain's value at each own point of its finest level.
        value = Dict{Any,Tuple{Int,Vector{Float64}}}()
        for b in 1:nblocks(ff), I in CartesianIndices(ntuple(d -> 9, D))
            x = seam_position(ff, b, Tuple(I) .+ G)
            l = level(blockkey(ff, b))
            get(value, x, (-1, Float64[]))[1] <= l && (value[x] = (l, ff.work[(Tuple(I) .+ G)..., :, b]))
        end
        worst, n = 0.0, 0
        for b in 1:nblocks(fr), I in CartesianIndices(ntuple(d -> 9, D))
            x = seam_position(fr, b, Tuple(I) .+ G)
            haskey(value, x) || continue
            n += 1
            worst = max(worst, maximum(abs, fr.work[(Tuple(I) .+ G)..., :, b] .- value[x][2]))
        end
        scale = maximum(abs, ff.work)
        @test n > 0
        @test worst <= 256 * eps() * scale
    end
end
