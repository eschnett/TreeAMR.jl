# The test files and the tier of each ("Tiers" and "Processes and the
# core budget" in CODE.md, TESTING.md for the rules). Every test file runs
# on its own after the helper files, so any split of them over processes
# is a correct one: the weights below only balance it. The split itself
# is the shared module's (`suite_plan` in `shared/TreeTests.jl`).

# The helper files every test process includes, in this order: the
# oracles and the two test applications first, then the definitions split
# off from test files (`helpers/`), which call nothing at include time.
# `helpers/checkpoint.jl` loads HDF5, and with it TreeAMR's HDF5
# extension, which costs a process 0.2–0.4 s (the laptop, 2026-12-19).
const TEST_HELPERS = ["oracles.jl", "ghost_oracles.jl", "wave.jl", "burgers.jl",
                      "helpers/ghost.jl", "helpers/centering.jl", "helpers/reflect.jl",
                      "helpers/rotate.jl", "helpers/interpolate.jl",
                      "helpers/partition.jl", "helpers/exchange.jl",
                      "helpers/regrid_exchange.jl", "helpers/state.jl",
                      "helpers/walls.jl", "helpers/patch.jl", "helpers/glue.jl",
                      "helpers/ball.jl", "helpers/seam.jl", "helpers/pending.jl",
                      "helpers/tables.jl", "helpers/checkpoint.jl"]

# Every test file in the order a single process runs them, each a
# `testfile`: its seconds at one thread, the first tier that runs it, and
# whether it starts subprocesses of its own. A file in the quick tier may
# still leave testsets to a later tier (`@tier`, `@tier_each`). The seconds
# are those of the gate's bounds-checked run on Symmetry (an EPYC node,
# `--check-bounds=yes`, the files in sixteen groups, 2026-12-02), which is
# close to what a GitHub runner takes; a laptop without bounds checks
# takes a third to a half. They need refreshing only when the groups come
# out badly unbalanced. The checkpoint files (M26), `group_tests` and
# `seam_stencil_tests` are from the same run of the gate on 2026-12-19
# (eschnett/TreeAMR.jl#98, 4aaaa1c), where the last two, weighted 20 and
# 228, took 245 and 365 s and made the longest groups.
const TEST_FILES = [testfile("tree_tests", 18),
                    testfile("ghost_tests", 110),
                    testfile("centering_tests", 117),
                    testfile("element_tests", 156, :gate),
                    testfile("position_tests", 149, :gate),
                    testfile("closed_tests", 285, :gate),
                    testfile("reflect_tests", 127, :gate),
                    testfile("outflow_tests", 48),
                    testfile("rotate_tests", 172, :gate),
                    testfile("halfturn_tests", 154, :gate),
                    testfile("seam_tests", 266, :gate),
                    testfile("seam_stencil_tests", 365, :gate),
                    testfile("patch_tests", 94, :gate),
                    testfile("symmetry_tests", 91, :gate),
                    testfile("tensor_tests", 60),
                    testfile("group_tests", 245),
                    testfile("interpolate_tests", 127),
                    testfile("element_interpolate_tests", 69, :gate),
                    testfile("atlas_tests", 36, :gate),
                    testfile("glue_tests", 29, :gate),
                    testfile("glue_ball_tests", 40, :gate),
                    testfile("glue_lagrange_tests", 63, :gate),
                    testfile("glue_exchange_tests", 64, :gate),
                    testfile("glue_closed_tests", 22, :gate),
                    testfile("interface_tests", 17),
                    testfile("partition_tests", 33),
                    testfile("exchange_tests", 195, :gate),
                    testfile("regrid_exchange_tests", 161, :gate),
                    testfile("interpolate_exchange_tests", 137, :gate),
                    testfile("allvariables_tests", 49),
                    testfile("state_tests", 37),
                    testfile("fold_tests", 32),
                    testfile("regrid_tests", 60),
                    testfile("bounded_tests", 153, :gate),
                    testfile("staggered_conservative_tests", 45),
                    testfile("relative_tests", 28),
                    testfile("wave_tests", 40),
                    testfile("wave_cell_tests", 40),
                    testfile("unified_tests", 61),
                    testfile("burgers_tests", 56),
                    testfile("imex_tests", 25, :gate),
                    testfile("type_tests", 115, :gate),
                    testfile("checkpoint_tests", 210),
                    testfile("checkpoint_restart_tests", 83, :gate),
                    testfile("checkpoint_geometry_tests", 191, :gate),
                    testfile("checkpoint_components_tests", 42, :gate),
                    testfile("checkpoint_device_tests", 5),
                    testfile("checkpoint_partition_tests", 4),
                    testfile("runner_tests", 15; spawns=true),
                    testfile("thread_tests", 218; spawns=true),
                    testfile("mpi_tests", 45; spawns=true),
                    testfile("checkpoint_mpi_tests", 174, :gate; spawns=true),
                    testfile("gpu_tests", 309, :gate)]

# The cores set aside for the process that runs the files with
# subprocesses, where it runs beside the groups: the three MPI jobs' six
# ranks, the thread workload's four threads, and the two that wait.
const SPAWNING_CORES = 12

# The test files with no entry above, by intent: the device counterpart of
# the MPI tests runs in an environment of its own (CLAUDE.md, "Commands").
const UNLISTED = ["mpi_device_tests"]
