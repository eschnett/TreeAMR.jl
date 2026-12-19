# Checkpoints of sets declared by their tensor components (TreeAMR's M24
# and M25): a Cartesian set keeps its components beside the keyword
# declarations they derive, which a reader without components loads as
# the same set; a set with a component in a patch's chart basis is
# declared by its components alone, and the file lists the feature
# `chart_basis`, so that a reader without it refuses the file. The
# reduced balls are TreeAMR's (`ball.jl`); what the checkpoint files
# share is `helpers/checkpoint.jl`.

using Random: MersenneTwister

# The components of every kind of index group: a scalar, a vector, a
# symmetric and an antisymmetric tensor.
function cartesian_components()
    ρ = TensorField(:ρ, 0)
    S = TensorField(:S, 1)
    g = TensorField(:g, 2; symmetric=(1, 2))
    B = TensorField(:B, 2; antisymmetric=(1, 2))
    return [ρ[], S[1], S[2], g[1, 1], g[1, 2], g[2, 2], B[1, 2]]
end

# The chart groups of `group_tests.jl` in TreeAMR: the edge sets of a
# one-form, and the face sets of a density's flux beside a Cartesian
# vector's, one member per axis.
function chart_members(forest, D; G=0, glue=:interpolate)
    A = TensorField(:A, 1; basis=:chart)
    Fρ = TensorField(:Fρ, 1; basis=:chart)
    FS = TensorField(:FS, 2; basis=(:cartesian, :chart))
    edges = Tuple(FieldSet(forest, 1; G=G, centering=edgecentered(D, a),
                           components=[A[a]], glue=glue) for a in 1:D)
    faces = Tuple(FieldSet(forest, 1 + D; G=G, centering=facecentered(D, a),
                           components=[Fρ[a]; [FS[i, a] for i in 1:D]], glue=glue)
                  for a in 1:D)
    return (("edges", edges), ("faces", faces))
end

# Structureless owned values, the same for every call with one seed.
function randomize!(rng, fs)
    u = statevector(fs)
    u .= rand(rng, eltype(u), length(u))
    scatter!(fs, u)
    return fs
end

state_of(fs) = (u = statevector(fs); gather!(u, fs); u)

@testset "A set declared by Cartesian components round-trips with them and its keywords" begin
    # The failure: a set whose components are dropped, which comes back
    # declared by keywords alone and so is refused by every `SetGroup`
    # and by anything else that reads its components; or one saved by its
    # components alone, which a reader from before components would build
    # with no parity at all. Both declarations are stored, the file lists
    # nothing new, and the components come back equal, field by field.
    forest = Forest((2, 2); N=4, reflecting=((true, false), (true, false)))
    cs = cartesian_components()
    fs = randomize!(MersenneTwister(5), FieldSet(forest, length(cs); G=2, components=cs))
    u = state_of(fs)
    dir = mktempdir()
    path = joinpath(dir, "cartesian.h5")
    save_checkpoint(path, forest; fieldsets=("U" => (fs, u),), application="Components" => 1)
    @test file_features(path) == ["brick"]
    h5open(path) do file
        g = file["TreeAMR.jl/fieldsets/U"]
        @test haskey(attributes(g), "parity")
        @test read_attribute(g, "tensor_name") == ["ρ", "S", "g", "B"]
        @test read_attribute(g, "tensor_group") == [0, 1, 1, -1, -1]
        @test read_attribute(g, "component_tensor") == [1, 2, 2, 3, 3, 3, 4]
    end
    back = load_checkpoint(path).fieldsets["U"]
    @test back.fieldset.components == cs
    @test back.fieldset.parity == fs.parity
    @test same_tables(back.fieldset.tables, fs.tables)
    @test bytes(back.state) == bytes(u)

    # The keywords beside the components are checked against them.
    flipped = edited_copy(path, "flipped.h5") do file
        g = file["TreeAMR.jl/fieldsets/U"]
        names = read_attribute(g, "parity")
        names[1, 2] = names[1, 2] == "odd" ? "even" : "odd"
        replace_attribute!(g, "parity", names)
    end
    @test_throws "holds" load_checkpoint(flipped)
end

@testset "A chart group on the half ball round-trips and unifies as it did: $what" for
        (what, _) in chart_members(reduced_forest(reduced_ball(seven_ball(2, 1), :half)), 3)
    # The failure: a chart set loaded without its components, or with a
    # basis lost, which no `SetGroup` accepts or whose tables turn the
    # wrong components at the mirror; or a file of chart sets that an
    # older reader loads as sets with no symmetry. The members come back
    # with their components and tables, form a group again, and a second
    # perturbation unified on both sides gives the same bits.
    forest = reduced_forest(reduced_ball(seven_ball(2, 1), :half))
    members = Dict(chart_members(forest, 3))[what]
    rng = MersenneTwister(8)
    foreach(fs -> randomize!(rng, fs), members)
    group = SetGroup(members...)
    unify!(group, UnifySchedule(group))
    names = ntuple(a -> "$what$a", length(members))
    states = map(state_of, members)
    path = joinpath(mktempdir(), "chart.h5")
    save_checkpoint(path, forest; fieldsets=Tuple(n => (fs, u) for (n, fs, u) in
                                                  zip(names, members, states)),
                    application="Components" => 1)
    @test "chart_basis" in file_features(path)
    ck = load_checkpoint(path)
    loaded = map(n -> ck.fieldsets[n].fieldset, names)
    for (fs, back, n, u) in zip(members, loaded, names, states)
        @test back.components == fs.components
        @test back.parity === back.rotation === back.halfturn === nothing
        @test same_tables(back.tables, fs.tables)
        @test bytes(ck.fieldsets[n].state) == bytes(u)
    end
    regrouped = SetGroup(loaded...)
    for sets in (members, loaded)
        foreach(fs -> randomize!(MersenneTwister(9), fs), sets)
    end
    unify!(group, UnifySchedule(group))
    unify!(regrouped, UnifySchedule(regrouped))
    @test all(bytes(a.work) == bytes(b.work) for (a, b) in zip(members, loaded))
end

@testset "A chart file that hides its feature or damages its components is refused" begin
    # The failure: a chart set read without the feature that says what it
    # is, or rebuilt from components that do not hold together, which
    # would give a set with tables nobody declared.
    forest = reduced_forest(reduced_ball(seven_ball(2, 1), :half))
    (_, edges), _ = chart_members(forest, 3)
    path = joinpath(mktempdir(), "chart.h5")
    save_checkpoint(path, forest; fieldsets=Tuple("A$a" => fs for (a, fs) in enumerate(edges)),
                    application="Components" => 1)
    features = file_features(path)
    set = "TreeAMR.jl/fieldsets/A1"

    unknown = edited_copy(path, "unknown.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features",
                           replace(features, "chart_basis" => "chart_basis2"))
    end
    @test_throws "the feature \"chart_basis2\"" load_checkpoint(unknown)
    unlisted = edited_copy(path, "unlisted.h5") do file
        replace_attribute!(file["TreeAMR.jl"], "features", filter(!=("chart_basis"), features))
    end
    @test_throws "does not list the feature \"chart_basis\"" load_checkpoint(unlisted)
    partial = edited_copy(path, "partial.h5") do file
        delete_attribute(file[set], "tensor_basis")
    end
    @test_throws "which are written together" load_checkpoint(partial)
    basis = edited_copy(path, "basis.h5") do file
        replace_attribute!(file[set], "tensor_basis", ["polar"])
    end
    @test_throws "not \"cartesian\" or \"chart\"" load_checkpoint(basis)
    index = edited_copy(path, "index.h5") do file
        replace_attribute!(file[set], "component_index", [4])
    end
    @test_throws "which TreeAMR refuses" load_checkpoint(index)
    counted = edited_copy(path, "counted.h5") do file
        replace_attribute!(file[set], "component_tensor", [2])
    end
    @test_throws "for its 1 variables, of 1" load_checkpoint(counted)
    declared = edited_copy(path, "declared.h5") do file
        write_attribute(file[set], "parity", fill("odd", 3, 1))
    end
    @test_throws "also a `parity`" load_checkpoint(declared)
end
