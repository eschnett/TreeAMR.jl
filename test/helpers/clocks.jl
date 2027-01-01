# The meshes two clocks are tested on, for the plan of a subcycled step
# (`clocks_tests.jl`) and for the step itself (`subcycle_tests.jl`), and the
# comparison of that step with the reference, which `gpu_tests.jl` makes too.

# `roots^D` roots with the ones at the centre refined `levels` times about
# it, each level's region a block smaller than the one before.
function clock_forest(D; N, roots=4, levels=1, center=0.5, faces...)
    forest = Forest(ntuple(_ -> roots, D); N=N, extents=ntuple(_ -> (0.0, 1.0), D), faces...)
    for l in 1:levels
        half = 1 / roots / 2^(l - 1)
        refine!(forest, filter(forest.leaves) do k
                    level(k) == l - 1 &&
                        all(e -> abs(sum(e) / 2 - center) < half, block_extent(forest, k))
                end)
        balance!(forest)
    end
    return forest
end

all_sides(D, x) = ntuple(_ -> (x, x), D)
clock_faces(D, kind) = kind === :periodic ? (; periodic=ntuple(_ -> true, D)) :
                       kind === :reflecting ? (; reflecting=all_sides(D, true)) :
                       kind === :outflow ? (; outflow=all_sides(D, true)) :
                       kind === :outer ? (;) :
                       # The downstream's: mirrors below, outer faces above.
                       (; reflecting=ntuple(_ -> (true, false), D))

function clock_set(forest::Forest{D}, G, p; bounded=false) where {D}
    parity = any(!=((false, false)), forest.reflecting) ?
             [EvenParity, ntuple(d -> d == 1 ? OddParity : EvenParity, D)] : nothing
    fs = FieldSet{Float64}(forest, 2; G=G, centering=vertexcentered(D), parity=parity)
    return fs, GhostSchedule(fs, Operators(; prolongation=p, restriction=p, bounded=bounded))
end

# The four kinds of mesh, each with its clocks: one refined region, fast;
# three levels, the refined two fast; a refined region with the roots around
# it fast as well, so that the clock changes a block away from the change of
# spacing; and a uniform mesh, its central roots fast.
function clock_case(D, name; N, faces...)
    levels, center, rim = name === :box ? (1, 0.5, 0.0) : name === :levels ? (2, 0.5, 0.0) :
                          name === :apart ? (1, 0.375, 0.3) : (0, 0.5, 0.2)
    forest = clock_forest(D; N=N, levels=levels, center=center, faces...)
    fast(k) = level(k) > 0 ||
              all(e -> abs(sum(e) / 2 - center) < rim, block_extent(forest, k))
    return forest, fast
end

# --- The step on parts of the mesh -------------------------------------------

# Hooks that depend on time, in arithmetic alone, and what a prescribed wall
# is told: the hook's rate, one number per variable.
moving_hook(t) = CellBoundary((x, v, δ) -> (1 + sum(x)) * v + t * x[1])
relative_hook(t) = CellBoundary(Relative(AllVariables(x -> (1 + sum(x) * t, 2 + sum(x)))))
const WALL_RATE = (0.5, -0.25)
wall_hook(t) = CellBoundary((x, v, δ) -> (1 + x[1]) * v + t * (v == 1 ? oftype(t, 0.5) :
                                                               oftype(t, -0.25));
                            wall=:prescribed)

"""
Two slow steps of a forced wave on the mesh `clock_case(D, name)`, by the
reference and on parts of the mesh, poisoned: whether they agree to
roundoff at every copy, and the partial step's clocks. The two start from
data with nothing in common with the hooks, so that every ghost matters.
"""
function check_partial_step(D, name, kind; order=4, tab=RK4_TABLEAU, hook=nothing,
                            rate=nothing, N=8, reach=order ÷ 2, T=Float64,
                            backend=CPU())
    # Hidden from inference, for which `D` is no constant here: compiling the
    # calls below for every type they might have took four seconds.
    hidden = Base.inferencebarrier
    forest, fast = hidden(clock_case)(D, name; N=N, clock_faces(D, kind)...)
    parity = kind in (:reflecting, :mixed) ?
             [EvenParity, ntuple(d -> d == 1 ? OddParity : EvenParity, D)] : nothing
    c = hidden(forced_clocks)(forest, fast.(forest.leaves); order=order, tab=tab, hook=hook,
                              rate=rate, parity=parity, T=T, backend=backend)
    p = hidden(PartialClocks)(c, fast; reach=reach, poison=true)
    hidden(compare_steps)(c, p, "D=$D $name $kind order=$order")
    return p
end

function compare_steps(c::TwoClocks, p::PartialClocks, what)
    fs, schedule = c.p.fs, c.p.schedule
    T = eltype(fs.work)
    u = unified_state(fs, schedule) do x, v
        return v + sinpi(2 * x[1] + oftype(x[1], 0.3)) + sum(map(abs2, x))
    end
    w, t, H = copy(u), T(0.3), T(0.4) * T(spacing(fs.forest, 0))
    unified = true
    for n in 0:1
        u = reference_step(c, u, t + n * H, H)
        partial_step!(w, p, t + n * H, H)
        unified &= isunified(w, fs, schedule)
    end
    d = variable_maxima(w .- u, fs) ./ variable_maxima(u, fs)
    showerrors() && println("partial, $what: relative difference $d, bit for bit ",
                            isequal(Array(w), Array(u)))
    @test all(<(450 * eps(T)), d)                # false for a NaN too
    @test unified
    # On a mesh this small the earlier stages may cover it: in 3D at `N = 4`
    # four of RK4's eleven are on a part.
    stages = p.plan.stages
    @test count(w -> !w.evaluate.whole, stages) >= (length(stages) == 11 ? 4 : 1)
    return nothing
end
