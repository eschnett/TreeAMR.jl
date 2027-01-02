# Complex and vector-valued field sets (M28): the stored values are in the
# set's element type, and the weights, the factors and the positions in
# its real type, `floattype(T)`.
#
# The oracle is one real field set per component of the values. Everything
# the mesh does to a set is linear with real coefficients, so each
# component must be what a real set holding it alone gives, bit for bit,
# signs of zeros included: a weight or a factor that became complex, or a
# position formed in another type, differs somewhere in the last bit or
# fails to compile. The three types are the two kinds of payload, a number
# without an order and an array, and one whose real type is not the
# forest's.

using MultiFloats: Float32x2
import ForwardDiff

@testset "The real type of a payload" begin
    # A real type is its own, dual numbers included: their weights and
    # positions stay dual, so a forest of them carries derivatives with
    # respect to its extents into the positions.
    for T in (Float64, Float32, Float32x2, Int, Rational{Int},
              ForwardDiff.Dual{Nothing,Float64,2})
        @test floattype(T) === T
    end
    @test floattype(ComplexF64) === Float64
    @test floattype(Complex{Float32x2}) === Float32x2
    @test floattype(SVector{3,Float32}) === Float32
    @test floattype(SVector{2,ComplexF64}) === Float64
    @test_throws "no floattype" floattype(Tuple{Float64,Float64})

    for T in PAYLOADS
        fs = FieldSet{T}(Forest((2, 2); N=8), 1; G=2)
        @test coordinates(fs, 1, (3, 3)) isa NTuple{2,floattype(T)}
        sched = GhostSchedule(fs, PAYLOAD_OPS)
        @test all(g -> eltype(g.stencils[1].weights) === floattype(T), sched.phase1)
        # The position a callback gets is `coordinates`', bit for bit.
        fill_by_coordinates!(payload_field(T), fs)
        @test fs.work[4, 3, 1, 2] === payload_field(T)(coordinates(fs, 2, (4, 3)), 1)
    end
end

@testset "A payload is filled, unified and regridded as its components are: $T" for
        T in PAYLOADS
    rng = Xoshiro(28)
    periodic = (true, true)
    @testset "$C" for C in (cellcentered(2), vertexcentered(2), facecentered(2, 1))
        fs, refs = payload_sets(rng, T, payload_forest((3, 3); periodic=periodic), 2;
                                G=2, centering=C)
        @test all(payload_cycle(fs, refs, PAYLOAD_OPS))
    end
    fs, refs = payload_sets(rng, T, payload_forest((3, 3); periodic=periodic), 2; G=2)
    @test all(payload_cycle(fs, refs, PAYLOAD_CONSERVATIVE))
    # Elements, whose weights are not rational.
    fs, refs = payload_sets(rng, T, payload_forest((3, 3); periodic=periodic), 2; G=1,
                            centering=elementcentered(2), P=3)
    @test all(payload_cycle(fs, refs, Operators(family=ElementLocal)))
end

@testset "A payload crosses walls, seams and glues as its components do: $T" for
        T in PAYLOADS[1:2]
    # The factors of the forest's maps, a parity, a turn's sign and stage
    # P's `(1 + σ)/2`, are real too, and multiply the whole value.
    rng = Xoshiro(29)
    hook = payload_hook(T)
    wall = [(OddParity, EvenParity), (EvenParity, OddParity)]
    for C in (cellcentered(2), vertexcentered(2))
        forest = payload_forest((3, 3); reflecting=((true, false), (true, true)),
                                outflow=((false, true), (false, false)))
        fs, refs = payload_sets(rng, T, forest, 2; G=2, centering=C, parity=wall)
        @test all(payload_cycle(fs, refs, PAYLOAD_OPS))

        fs, refs = payload_sets(rng, T, payload_forest((3, 3); rotating=(1, 2)), 3; G=2,
                                centering=C, rotation=(1, -3, 2))
        @test all(payload_cycle(fs, refs, PAYLOAD_OPS; hook=hook))

        fs, refs = payload_sets(rng, T, payload_forest((2, 4); halfturn=(1, 2)), 3; G=2,
                                centering=C, halfturn=(1, -2, -3))
        @test all(payload_cycle(fs, refs, PAYLOAD_OPS; hook=hook))
    end

    # A vector whose two components are two sets, each turned into the
    # other, and written and read as one pair.
    forest = payload_forest((3, 3); rotating=(1, 2))
    a, as = payload_sets(rng, T, forest, 2; G=2, centering=facecentered(2, 1),
                         rotation=(-2, -1))
    b, bs = payload_sets(rng, T, forest, 2; G=2, centering=facecentered(2, 2),
                         rotation=(2, 1))
    for (p, k) in ((RotationPair(a, b), nothing),
                   (RotationPair(as[c], bs[c]) => c for c in eachindex(as))...)
        fill_ghosts!(p, (GhostSchedule(p.a, PAYLOAD_OPS), GhostSchedule(p.b, PAYLOAD_OPS));
                     boundary=hook(k))
    end
    @test same_sets(a, as) && same_sets(b, bs)

    # Copied across an aligned glue, and interpolated across a kinked one,
    # whose copies of a glued point become their mean.
    fs, refs = payload_sets(rng, T, patch_ring(4, (2, 2)), 2; G=1)
    @test all(payload_cycle(fs, refs, Operators(prolongation=2, restriction=2); hook=hook))
    forest = kinked_forest(4)
    fs, refs = payload_sets(rng, T, forest, 2; G=3, centering=vertexcentered(2),
                            glue=:interpolate)
    sched = GhostSchedule(fs, KINKED_OPS; atlas=KINKED)
    rsched = GhostSchedule(refs[1], KINKED_OPS; atlas=KINKED)
    fill_ghosts!(fs, sched)
    foreach(r -> fill_ghosts!(r, rsched), refs)
    @test !isempty(sched.glueplan)
    @test same_sets(fs, refs)
end

@testset "The mass and the norm of a payload: $T" for T in PAYLOADS
    R, K = floattype(T), payload_length(T)
    for (C, P) in ((cellcentered(2), nothing), (vertexcentered(2), nothing),
                   (elementcentered(2), 3))
        forest = payload_forest((2, 2); periodic=(true, true))
        fs, refs = payload_sets(Xoshiro(30), T, forest, 2; G=1, centering=C, P=P)
        m = total_mass(fs, 2)
        @test m isa T
        @test all(c -> component(m, c) ≈ total_mass(refs[c], 2), 1:K)

        u = gather!(statevector(fs), fs)
        us = map(r -> gather!(statevector(r), r), refs)
        @test same_components(u, us)
        # An entry counts by its size, once: the squares add up over the
        # components.
        n = volume_weighted_norm(fs, u)
        @test n isa R
        @test n ≈ sqrt(sum(c -> volume_weighted_norm(refs[c], us[c])^2, 1:K))
        @test volume_weighted_norm(fs, u; p=Inf) ≈
              maximum(i -> sqrt(sum(c -> us[c][i]^2, 1:K)), eachindex(u))
    end
end

@testset "A payload is interpolated as its components are: $T" for T in PAYLOADS
    R, K = floattype(T), payload_length(T)
    same(a, bs) = same_components(a.values, map(b -> b.values, bs)) &&
                  all(b -> b.excluded == a.excluded && b.inside == a.inside, bs)
    derivs = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1))
    forest = payload_forest((2, 2); reflecting=((true, false), (false, false)))
    fs, refs = payload_sets(Xoshiro(31), T, forest, 2; G=2,
                            parity=[(OddParity, EvenParity), (EvenParity, EvenParity)])
    xs = [(R(2i - 14) / 15, R(mod(7i, 29)) / 15) for i in 1:14]
    both(args...; kw...) = (interpolate(fs, args...; kw...),
                            map(r -> interpolate(r, args...; kw...), refs))
    ball = Ellipsoid((0.5, 0.5), (0.3, 0.2))
    @test same(both(xs, Lagrange(4); derivs=derivs, exclude=ball)...)
    pts = locate(R, forest, xs)
    @test isequal(interpolate(fs, pts, Lagrange(4); derivs=derivs).values,
                  interpolate(fs, xs, Lagrange(4); derivs=derivs).values)
    # A batch is located in the positions' type, not in the values'.
    other = R === Float64 ? Float32 : Float64
    @test_throws "takes positions in $R" interpolate(fs, locate(other, forest, xs),
                                                     Lagrange(4))

    # A point outside is `NaN` in every component, or the given value.
    out = [(R(0.5), R(0.5)), (R(5), R(0.5))]
    a = interpolate(fs, out, Lagrange(4); outside=:mark)
    @test a.inside == [true, false]
    @test all(x -> all(c -> isnan(component(x, c)), 1:K), a.values[:, :, 2])
    b = interpolate(fs, out, Lagrange(4); outside=:mark, fill=zero(T))
    @test all(iszero, b.values[:, :, 2])

    # The chain rule through a curved chart, and an element set's basis.
    # The test atlases are in `Float64`.
    R === Float64 || return
    brick = payload_forest((2, 2); extents=((-1.0, 1.0), (-1.0, 1.0)))
    ys = [(0.9 * sin(1.7i), 0.9 * cos(2.3i)) for i in 1:10]
    fs, refs = payload_sets(Xoshiro(32), T, brick, 2; G=2)
    @test same(both(ys, Lagrange(4); derivs=derivs, atlas=SinhAtlas{2}())...)
    fs, refs = payload_sets(Xoshiro(33), T, brick, 2; G=1, centering=elementcentered(2),
                            P=3)
    @test same(both(ys, ElementPolynomial(); derivs=derivs, atlas=SinhAtlas{2}())...)
end

@testset "What a payload cannot do is refused with the reason" begin
    forest = payload_forest((2, 2); periodic=(true, true))
    for T in PAYLOADS
        fs = FieldSet{T}(forest, 1; G=2)
        for ops in (Operators(prolongation=4, restriction=4, bounded=true),
                    Operators(prolongation=3, restriction=2, family=Conservative,
                              bounded=true))
            @test_throws "have no order" GhostSchedule(fs, ops)
        end
        # A schedule's message buffers are in its own element type.
        sched = GhostSchedule(forest, PAYLOAD_OPS; G=2)
        @test_throws "was built for Float64" fill_ghosts!(fs, sched)
    end
    # Hardware `Float64` inside the element type.
    for T in (Float64, ComplexF64, SVector{3,Float64}, ForwardDiff.Dual{Nothing,Float64,2})
        @test TreeAMR.holdsfloat64(T)
    end
    for T in (Float32, ComplexF32, Float32x2, SVector{3,Float32}, Int)
        @test !TreeAMR.holdsfloat64(T)
    end
end

@testset "A payload comes back from a checkpoint: $T" for T in PAYLOADS
    forest = payload_forest((2, 2); periodic=(true, true))
    fs, _ = payload_sets(Xoshiro(34), T, forest, 2; G=2)
    u = gather!(statevector(fs), fs)
    mktempdir() do dir
        path = joinpath(dir, "payload.h5")
        save_checkpoint(path, forest; fieldsets=("state" => (fs, u),),
                        application="Payload" => 1)
        loaded = load_checkpoint(path; types=(T,)).fieldsets["state"]
        @test eltype(loaded.fieldset.work) === T
        @test isequal(loaded.state, u)
    end
end
