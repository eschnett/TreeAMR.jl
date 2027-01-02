# TreeAMR as a WebAssembly module: compiled ahead of time by Whisk, run under
# the node that comes with it, and compared with the same program in native
# Julia. Linux on x86-64, and a Julia that Whisk has a runtime for (1.13.5):
#
#     julia +1.13.5 -t 4 --project=test/wasm test/wasm/runtests.jl
#
# A job of its own in CI.yml, not a file of the suite (CODE.md, "Tests").
using Test, Whisk
include("program.jl")

# The cycles, as (D, roots, steps). The warm-up runs the first four, and the
# module holds only the methods it reached; the last two are meshes it has not
# seen.
const WARMUP = [(2, 2, 3), (2, 4, 3), (3, 2, 2), (3, 3, 2)]
const CYCLES = [WARMUP; (2, 3, 5); (2, 5, 4)]

@testset "TreeAMR computes the same as a WebAssembly module" begin
    # Guards what nothing else in the suite runs: a compiler that works ahead
    # of time, which has to resolve every call from the types alone or to have
    # seen it, in a module with no compiler and no PoCL.
    native = map(CYCLES) do (D, roots, steps)
        cycle(D, roots, steps)
        copy(RESULT)
    end
    mktempdir() do directory
        warmup = join(("cycle($D, $roots, $steps)" for (D, roots, steps) in WARMUP), "; ")
        wasm = Whisk.build(joinpath(@__DIR__, "program.jl"), directory;
                           exports=["cycle", "result"], warmup=warmup * "; result(1)",
                           project=Base.active_project())
        println("The module has ", round(filesize(wasm) / 1e6; digits=1), " MB")
        arguments = string.(collect(Iterators.flatten(CYCLES)))
        script = joinpath(@__DIR__, "run.mjs")
        command = `$(Whisk.node()) $script $directory $(basename(wasm)) $arguments`
        lines = filter(startswith("RESULT "), readlines(ignorestatus(command)))
        # a method that is missing ends the module, and the lines after it
        @test length(lines) == length(CYCLES)
        for (cycle, line, mine) in zip(CYCLES, lines, native)
            theirs = parse.(Float64, split(line)[2:end])
            @testset "D, roots, steps = $cycle" begin
                @test theirs[1:5] == mine[1:5]      # the mesh and the counts
                @test theirs[6:11] ≈ mine[6:11] rtol = 1e-12
            end
        end
    end
end
