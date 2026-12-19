# Restarts through regrids (M9a, M12 and M14; TreeIOHDF5's from TreeAMR
# 0.2.0 to 0.4.1, back since M26): a chunked driver with regrids continues from a checkpoint
# exactly as it would have run on, and a unified state comes back
# unified.
#
# The drivers are the wave and Burgers applications of `wave.jl` and
# `burgers.jl` on a periodic line, the wave on a rotating quadrant with a
# `RotationPair` riding along, and on a half plane. Each is interrupted
# at a chunk boundary, saved, loaded and continued, and must end where
# the uninterrupted run ends, byte for byte.

# The restart drivers: `track_pulse`'s and `track_shock`'s loops, cut
# down to what a checkpoint has to reproduce. A run is a NamedTuple of
# the forest, the evolved field set, whatever is rebuilt from them, and
# the run state (`t`, the chunk index) that goes in the plain data. Each
# chunk is a fresh fixed-step `solve`, then the flags, the regrid and the
# rebuild; a checkpoint is taken at a chunk boundary, after the regrid,
# which is where `CODE.md` puts it.
const PULSE = (; D=1, N=8, G=2, roots=8, L=1.0, σ=0.05, x0=0.25, chunk=0.05, cfl=0.25,
               maxlevel=2, threshold=0.05, buffer=4,
               ops=Operators(prolongation=4, restriction=4))

function pulse_flags(fs, P)
    thr = P.threshold
    fires(work, idx, b, x) = abs(work[idx..., 1, b]) > thr
    boxes = firing_boxes(fires, fs)
    return map(1:nblocks(fs)) do b
        n, box = boxes[b]
        k = blockkey(fs, b)
        n == 0 && return level(k) > 0 ? Coarsen : Keep
        return level(k) >= P.maxlevel ? (Keep, box) : (Refine, box)
    end
end

function pulse_start(P)
    D = P.D
    forest = Forest(ntuple(_ -> P.roots, D); N=P.N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, P.L), D))
    fs = FieldSet(forest, 2; G=P.G, centering=vertexcentered(D))
    initial = pulse_exact(D, P.L, P.x0, P.σ, 0.0)
    fill_by_coordinates!(initial, fs)
    schedule, _, _ = adapt_to_initial_data!(fs, P.ops; initial=initial,
                                            flags=_ -> pulse_flags(fs, P),
                                            buffer=P.buffer, maxpasses=8)
    return (; forest, fs, schedule, t=0.0, chunk=0)
end

function pulse_chunk(run, P)
    (; forest, fs, schedule, t, chunk) = run
    stop = (chunk + 1) * P.chunk
    u = statevector(fs)
    gather!(u, fs)
    dt = P.cfl * minimum_spacing(forest)
    nsteps = max(1, ceil(Int, (stop - t) / dt))
    sol = solve(ODEProblem(wave_rhs!, u, (t, stop), WaveProblem(fs, schedule)), RK4();
                dt=(stop - t) / nsteps, adaptive=false, save_everystep=false)
    scatter!(fs, sol.u[end])
    fill_ghosts!(fs, schedule)
    if regrid!(forest, fs => schedule; flags=pulse_flags(fs, P), buffer=P.buffer)
        schedule = GhostSchedule(fs, P.ops)
        # Unified, as every stored state is: a regrid leaves the copies of
        # a shared point as the transfer left them, and the fill with the
        # new schedule makes them one value (the `regrid!` recipe).
        fill_ghosts!(fs, schedule)
    end
    return (; forest, fs, schedule, t=stop, chunk=chunk + 1)
end

# The saved form: the bare field set, whose working array was just filled,
# after the solve and after a regrid, so that its owned points are the
# unified state the next chunk gathers.
pulse_save(path, run) =
    save_checkpoint(path, run.forest; fieldsets=("pulse" => run.fs,),
                    application="PulseRestart" => 1,
                    data=(; t=run.t, chunk=run.chunk, recipe=(; cfl=1//4, σ=1//20)))

function pulse_restore(path, P)
    ck = load_checkpoint(path)
    fs = ck.fieldsets["pulse"].fieldset
    @test ck.data.recipe === (; cfl=1//4, σ=1//20)
    return (; forest=ck.forest, fs, schedule=GhostSchedule(fs, P.ops), t=ck.data.t,
            chunk=ck.data.chunk)
end

const SHOCK = (; D=1, N=8, roots=8, G=2, L=1.0, ubar=1.0, amp=0.5, chunk=0.1, cfl=0.4,
               maxlevel=1, threshold=0.15, buffer=4, limiter=:minmod,
               ops=Operators(family=Conservative, prolongation=3, restriction=2))

function shock_flags(state, P)
    boxes = firing_boxes(burgers_fires(Val(P.D), P.threshold), state)
    return map(1:nblocks(state)) do b
        n, box = boxes[b]
        k = blockkey(state, b)
        n == 0 && return level(k) > 0 ? Coarsen : Keep
        return level(k) >= P.maxlevel ? (Keep, box) : (Refine, box)
    end
end

function shock_start(P)
    D = P.D
    forest = Forest(ntuple(_ -> P.roots, D); N=P.N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, P.L), D))
    state = FieldSet(forest, 1; G=P.G)
    initial = burgers_pointwise(P.L, P.ubar, P.amp)
    fill_by_coordinates!(initial, state)
    adapt_to_initial_data!(state, P.ops; initial=initial, flags=fs -> shock_flags(fs, P),
                           buffer=P.buffer, maxpasses=8)
    return (; forest, state, p=BurgersProblem(state, P.ops; limiter=P.limiter), t=0.0,
            chunk=0)
end

function shock_chunk(run, P)
    (; forest, state, p, t, chunk) = run
    stop = (chunk + 1) * P.chunk
    u = statevector(state)
    gather!(u, state)
    dt = burgers_dt(forest, P.cfl, P.ubar + P.amp, P.D)
    u = burgers_solve!(p, u, t, stop, max(1, ceil(Int, (stop - t) / dt)))
    scatter!(state, u)
    fill_ghosts!(state, p.schedule)
    # The flux sets ride along as `fs => nothing`: resized, not moved,
    # since every right-hand side overwrites them.
    pairs = (state => p.schedule, ntuple(d -> p.fluxes[d] => nothing, P.D)...)
    if regrid!(forest, pairs; flags=shock_flags(state, P), buffer=P.buffer)
        p = BurgersProblem(state, P.ops; limiter=P.limiter, fluxes=p.fluxes)
    end
    return (; forest, state, p, t=stop, chunk=chunk + 1)
end

# The recommended form, `(fs, u)`, with `u` gathered after the regrid.
# The flux sets are not saved: they are scratch, rebuilt by
# `BurgersProblem` on the loaded mesh.
function shock_save(path, run)
    u = statevector(run.state)
    gather!(u, run.state)
    return save_checkpoint(path, run.forest; fieldsets=("u" => (run.state, u),),
                           application="ShockRestart" => 1,
                           data=(; t=run.t, chunk=run.chunk))
end

function shock_restore(path, P)
    ck = load_checkpoint(path)
    state = ck.fieldsets["u"].fieldset
    @test collect(keys(ck.fieldsets)) == ["u"]
    return (; forest=ck.forest, state, p=BurgersProblem(state, P.ops; limiter=P.limiter),
            t=ck.data.t, chunk=ck.data.chunk)
end

# Run `n` chunks without a break, and again with a checkpoint after chunk
# `k`, every object dropped, and the rest run from what was loaded.
# Returns both final runs and the uninterrupted run's leaf history.
function interrupted(start, step, save, restore, P, n, k)
    run = start(P)
    history = [copy(run.forest.leaves)]
    for _ in 1:n
        run = step(run, P)
        push!(history, copy(run.forest.leaves))
    end
    path = joinpath(mktempdir(), "restart.h5")
    broken = start(P)
    for _ in 1:k
        broken = step(broken, P)
    end
    save(path, broken)
    broken = nothing                              # nothing survives but the file
    resumed = restore(path, P)
    for _ in (k + 1):n
        resumed = step(resumed, P)
    end
    return run, resumed, history
end

@testset "A restart continues bit-identically through regrids: $name" for
        (name, start, step, save, restore, P, n, k, field) in
        (("the vertex-centered wave", pulse_start, pulse_chunk, pulse_save,
          pulse_restore, PULSE, 4, 2, :fs),
         ("the Burgers shock, with the interface fixup", shock_start, shock_chunk,
          shock_save, shock_restore, SHOCK, 6, 3, :state))
    # The failure: a restarted run that drifts from the uninterrupted one
    # — through state the checkpoint does not hold (a time rounded, an
    # integrator or regrid input left behind, a flux set assumed to carry
    # something over), or through data the load puts back wrongly. The
    # mesh has to change after the restart point, or a dependence of the
    # regrid on something unsaved would go unseen; and the Burgers run's
    # flux sets, which are not saved, are rebuilt fresh.
    run, resumed, history = interrupted(start, step, save, restore, P, n, k)
    @test any(c -> history[c + 1] != history[c], (k + 1):n)  # the mesh really moved
    @test resumed.chunk == run.chunk == n
    @test resumed.t === run.t
    @test resumed.forest.leaves == run.forest.leaves
    fs, fs′ = getfield(run, field), getfield(resumed, field)
    u, u′ = statevector(fs), statevector(fs′)
    gather!(u, fs)
    gather!(u′, fs′)
    @test length(u′) == length(u)
    @test bytes(u′) == bytes(u)
    # Every stored state is unified, the restarted run's too.
    @test isunified(u′, fs′, field === :fs ? resumed.schedule : resumed.p.schedule)
end

# The quadrant wave as a chunked driver, as `pulse_start` and
# `pulse_chunk` are the periodic one's: a ring around the axis, which the
# seam turns into itself, vertex-centered, with outer high faces whose
# ghosts the hook writes from the initial data. Beside it a `RotationPair`
# rides through every regrid unevolved, so that what a pair's fill and
# transfer do after a restart is compared too.
const QUADRANT = (; D=2, N=8, G=2, roots=4, L=1.0, σ=0.08, r0=0.45, chunk=0.04,
                  cfl=0.25, maxlevel=2, threshold=0.1, buffer=3,
                  ops=Operators(prolongation=4, restriction=4))

quadrant_ring(P) = (x, v) -> v == 1 ? exp(-(hypot(x[1], x[2]) - P.r0)^2 / (2 * P.σ^2)) :
                                 0.0
quadrant_pair(x, v) = v == 1 ? covariant_vector(x[1], x[2], 1)[1] :
                      covariant_vector(x[1], x[2], 1)[2]

struct QuadrantWave{W,H}
    wave::W
    hook::H
end

function quadrant_rhs!(du, u, q, t)
    p = q.wave
    scatter!(p.fs, u)
    fill_ghosts!(p.fs, p.schedule; boundary=q.hook)
    map_blocks!(wave_rhs_kernel!, p.fs, statearray(du, p.fs), p.fs.work, p.spacings,
                p.valD, p.valG)
    # Ends with `unify!(du, …)`, as every right-hand side does, so that the
    # state stays unified ("Copies in a state" in CODE.md).
    unify!(du, p.fs, p.schedule)
    return nothing
end

function quadrant_run(forest, fs, pair, t, chunk, P)
    hook = formula_hook(fs => quadrant_ring(P), pair.a => quadrant_pair,
                        pair.b => quadrant_pair)
    return (; forest, fs, pair, schedule=GhostSchedule(fs, P.ops),
            pairschedules=(GhostSchedule(pair.a, P.ops), GhostSchedule(pair.b, P.ops)),
            hook, t, chunk)
end

# The stored states unified, as every one is: after the initial data and
# after each regrid, which leaves the copies of a shared point as the
# transfer left them, a fill with the run's schedules.
function quadrant_unify!(run)
    fill_ghosts!(run.fs, run.schedule; boundary=run.hook)
    fill_ghosts!(run.pair, run.pairschedules; boundary=run.hook)
    return run
end

function quadrant_start(P)
    forest = Forest((P.roots, P.roots); N=P.N, rotating=(1, 2),
                    extents=((0.0, P.L), (0.0, P.L)))
    fs = FieldSet(forest, 2; G=P.G, centering=vertexcentered(2), rotation=(1, 2))
    ring = quadrant_ring(P)
    hook = boundary_by_coordinates(ring)
    adapt_to_initial_data!(fs, P.ops; initial=ring, boundary=hook,
                           flags=_ -> pulse_flags(fs, P), buffer=P.buffer, maxpasses=8)
    # The pair starts on the adapted mesh, which its regrids carry on.
    a = FieldSet(forest, 1; G=ghosts_for(facecentered(2, 1), 4),
                 centering=facecentered(2, 1), rotation=(-1,))
    b = FieldSet(forest, 1; G=ghosts_for(facecentered(2, 2), 4),
                 centering=facecentered(2, 2), rotation=(1,))
    fill_by_coordinates!(quadrant_pair, a)
    fill_by_coordinates!((x, v) -> covariant_vector(x[1], x[2], 1)[2], b)
    pair = RotationPair(a, b)
    return quadrant_unify!(quadrant_run(forest, fs, pair, 0.0, 0, P))
end

function quadrant_chunk(run, P)
    (; forest, fs, pair, schedule, pairschedules, hook, t, chunk) = run
    stop = (chunk + 1) * P.chunk
    u = statevector(fs)
    gather!(u, fs)
    dt = P.cfl * minimum_spacing(forest)
    nsteps = max(1, ceil(Int, (stop - t) / dt))
    problem = QuadrantWave(WaveProblem(fs, schedule), hook)
    sol = solve(ODEProblem(quadrant_rhs!, u, (t, stop), problem), RK4();
                dt=(stop - t) / nsteps, adaptive=false, save_everystep=false)
    scatter!(fs, sol.u[end])
    fill_ghosts!(fs, schedule; boundary=hook)
    regrid!(forest, (fs => schedule, pair => pairschedules); flags=pulse_flags(fs, P),
            buffer=P.buffer, boundary=hook)
    return quadrant_unify!(quadrant_run(forest, fs, pair, stop, chunk + 1, P))
end

quadrant_save(path, run) =
    save_checkpoint(path, run.forest;
                    fieldsets=("wave" => run.fs, "a" => run.pair.a, "b" => run.pair.b),
                    application="QuadrantRestart" => 1, data=(; t=run.t, chunk=run.chunk))

function quadrant_restore(path, P)
    ck = load_checkpoint(path)
    sets = ck.fieldsets
    return quadrant_run(ck.forest, sets["wave"].fieldset,
                        RotationPair(sets["a"].fieldset, sets["b"].fieldset), ck.data.t,
                        ck.data.chunk, P)
end

@testset "A restart of a rotating quadrant continues bit-identically through regrids" begin
    # The failure: a restarted quadrant that drifts from the uninterrupted
    # one — a seam lost or a map dropped on the way through the file,
    # which turns the ghosts across the seam into the hook's, or a pair
    # that a load cannot rebuild as it was. The mesh moves after the
    # restart point, and the ring reaches the seam, so the regrids there
    # are conforming ones; the pair is filled and transferred as a pair
    # in every regrid, before and after the restart.
    P = QUADRANT
    n, k = 4, 2
    run, resumed, history = interrupted(quadrant_start, quadrant_chunk, quadrant_save,
                                        quadrant_restore, P, n, k)
    @test any(c -> history[c + 1] != history[c], (k + 1):n)
    @test all(h -> isbalanced(Forest((P.roots, P.roots); N=P.N, rotating=(1, 2),
                                     leaves=h)), history)
    @test resumed.chunk == run.chunk == n
    @test resumed.t === run.t
    @test resumed.forest.leaves == run.forest.leaves
    for (x, y) in ((run.fs, resumed.fs), (run.pair.a, resumed.pair.a),
                   (run.pair.b, resumed.pair.b))
        u, u′ = statevector(x), statevector(y)
        gather!(u, x)
        gather!(u′, y)
        @test bytes(u′) == bytes(u)
    end
    # Every stored state is unified, the restarted run's too, the pair's
    # as a pair.
    u′ = statevector(resumed.fs)
    gather!(u′, resumed.fs)
    @test isunified(u′, resumed.fs, resumed.schedule)
    sets = (resumed.pair.a, resumed.pair.b)
    w′ = statevector(sets)
    gather!(w′, sets)
    @test isunified(w′, resumed.pair, resumed.pairschedules)
end

@testset "A unified state comes back unified, and one that is not comes back as it was" begin
    # The failure: a load that unifies, or a save that loses a copy's
    # bits, either of which would make a restart differ from the run it
    # continues. A checkpoint stores what it is given: the rotating
    # quadrant after a chunk (copies across the seam, on refined blocks,
    # a pair's turned ones), and the same states with every point moved
    # by a few ulp, which leaves no copy its primary's.
    P = QUADRANT
    run = quadrant_chunk(quadrant_start(P), P)
    sets = (run.pair.a, run.pair.b)
    u, w = statevector(run.fs), statevector(sets)
    gather!(u, run.fs)
    gather!(w, sets)
    rng = MersenneTwister(21)
    moved(x) = map(y -> y + rand(rng, 1:4) * eps(max(abs(y), 1.0)), x)
    v, z = moved(u), moved(w)
    @test isunified(u, run.fs, run.schedule)
    @test isunified(w, run.pair, run.pairschedules)
    @test !isunified(v, run.fs, run.schedule)               # the controls
    @test !isunified(z, run.pair, run.pairschedules)
    wa, wb = collect(stateview(w, sets, 1)), collect(stateview(w, sets, 2))
    za, zb = collect(stateview(z, sets, 1)), collect(stateview(z, sets, 2))
    path = joinpath(mktempdir(), "unified.h5")
    save_checkpoint(path, run.forest;
                    fieldsets=("u" => (run.fs, u), "a" => (run.pair.a, wa),
                               "b" => (run.pair.b, wb), "v" => (run.fs, v),
                               "za" => (run.pair.a, za), "zb" => (run.pair.b, zb)),
                    application="Unified" => 1, sync=false)
    ck = load_checkpoint(path)
    state(name) = ck.fieldsets[name].state
    set(name) = ck.fieldsets[name].fieldset
    pair = RotationPair(set("a"), set("b"))
    scheds = (GhostSchedule(pair.a, P.ops), GhostSchedule(pair.b, P.ops))
    schedule = GhostSchedule(set("u"), P.ops)
    @test bytes(state("u")) == bytes(u)
    @test bytes(state("v")) == bytes(v)
    @test isunified(state("u"), set("u"), schedule)
    @test !isunified(state("v"), set("v"), GhostSchedule(set("v"), P.ops))
    w′ = vcat(state("a"), state("b"))           # the pair's layout, serially
    z′ = vcat(state("za"), state("zb"))
    @test bytes(w′) == bytes(w)
    @test bytes(z′) == bytes(z)
    @test isunified(w′, pair, scheds)
    @test !isunified(z′, RotationPair(set("za"), set("zb")),
                     (GhostSchedule(set("za"), P.ops), GhostSchedule(set("zb"), P.ops)))
end

# The half-plane wave as a chunked driver: a ring about the axis, which
# the half turn turns into itself, vertex-centered, so that the seam slab
# is partitioned one plane up, with outer faces whose ghosts the hook
# writes from the initial data.
const HALFPLANE = (; D=2, N=8, G=2, L=1.0, σ=0.08, r0=0.45, chunk=0.04, cfl=0.25,
                   maxlevel=2, threshold=0.1, buffer=3,
                   ops=Operators(prolongation=4, restriction=4))

function halfplane_run(forest, fs, t, chunk, P)
    hook = formula_hook(fs => quadrant_ring(P))
    return (; forest, fs, schedule=GhostSchedule(fs, P.ops), hook, t, chunk)
end

function halfplane_start(P)
    forest = Forest((2, 4); N=P.N, halfturn=(1, 2), extents=((0.0, P.L), (-P.L, P.L)))
    fs = FieldSet(forest, 2; G=P.G, centering=vertexcentered(2), halfturn=(1, 2))
    ring = quadrant_ring(P)
    adapt_to_initial_data!(fs, P.ops; initial=ring, boundary=boundary_by_coordinates(ring),
                           flags=_ -> pulse_flags(fs, P), buffer=P.buffer, maxpasses=8)
    return halfplane_run(forest, fs, 0.0, 0, P)
end

function halfplane_chunk(run, P)
    (; forest, fs, schedule, hook, t, chunk) = run
    stop = (chunk + 1) * P.chunk
    u = statevector(fs)
    gather!(u, fs)
    dt = P.cfl * minimum_spacing(forest)
    nsteps = max(1, ceil(Int, (stop - t) / dt))
    problem = QuadrantWave(WaveProblem(fs, schedule), hook)
    sol = solve(ODEProblem(quadrant_rhs!, u, (t, stop), problem), RK4();
                dt=(stop - t) / nsteps, adaptive=false, save_everystep=false)
    scatter!(fs, sol.u[end])
    fill_ghosts!(fs, schedule; boundary=hook)
    regrid!(forest, fs => schedule; flags=pulse_flags(fs, P), buffer=P.buffer,
            boundary=hook)
    # Unified after the regrid, as in `quadrant_unify!`.
    run = halfplane_run(forest, fs, stop, chunk + 1, P)
    fill_ghosts!(run.fs, run.schedule; boundary=run.hook)
    return run
end

halfplane_save(path, run) =
    save_checkpoint(path, run.forest; fieldsets=("wave" => run.fs,),
                    application="HalfPlaneRestart" => 1, data=(; t=run.t, chunk=run.chunk))

function halfplane_restore(path, P)
    ck = load_checkpoint(path)
    return halfplane_run(ck.forest, ck.fieldsets["wave"].fieldset, ck.data.t,
                         ck.data.chunk, P)
end

@testset "A restart of a half plane continues bit-identically through regrids" begin
    # The failure: a restarted half plane that drifts from the
    # uninterrupted one, a seam or a map lost on the way through the file.
    # The ring crosses the seam, so the regrids there are conforming ones.
    P = HALFPLANE
    n, k = 4, 2
    run, resumed, history = interrupted(halfplane_start, halfplane_chunk, halfplane_save,
                                        halfplane_restore, P, n, k)
    @test any(c -> history[c + 1] != history[c], (k + 1):n)
    @test resumed.chunk == run.chunk == n
    @test resumed.t === run.t
    @test resumed.forest.leaves == run.forest.leaves
    u, u′ = statevector(run.fs), statevector(resumed.fs)
    gather!(u, run.fs)
    gather!(u′, resumed.fs)
    @test bytes(u′) == bytes(u)
end
