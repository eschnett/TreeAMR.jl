# Moving to KernelAbstractions 0.10 (0.4)

TreeAMR 0.4 requires KernelAbstractions 0.10 (M18 in `PLAN.md`). Its API
is 0.3's: no name, argument or keyword changed. What changed is the CPU.
KernelAbstractions 0.10's CPU backend is PoCL: a kernel on the CPU is
compiled as device code, as on a GPU, where 0.9 ran it as plain Julia. A
function that TreeAMR calls inside a kernel must therefore compile as
device code on every backend, the CPU included. Code that already runs
on a GPU needs nothing; code that has only run on the CPU may need the
changes below. This page lists them in one place.

## The versions

- KernelAbstractions 0.10.9 or later, and with it CUDA 6.5.1 or later
  (CUDACore 6.5.1), AMDGPU 2.11 or later, Metal 1.12.1 or later. Their
  earlier releases require KernelAbstractions 0.9 and no longer resolve
  beside TreeAMR.
- Julia 1.13, as before.

## The functions that run in a kernel

These take a function of yours and call it inside a kernel:

- the coordinate functions of `fill_by_coordinates!`,
  `boundary_by_coordinates` and `Relative`, and `initial` of
  `adapt_to_initial_data!`;
- the reducing function of `mesh_fold` and `block_fold`, and the mapped
  function of `mesh_mapreduce` and `block_mapreduce`;
- the criterion of `firing_boxes`;
- the kernel handed to `map_blocks!`.

Each of them must follow the rules of device code:

- **No reduction over a range.** `sum(d -> x[d]^2, 1:D)` reduces
  pairwise, by recursion, which device code may not; PoCL refuses it
  with "Recursion detected in function … `mapreduce_impl`". Reduce over a
  tuple instead: `sum(ntuple(d -> x[d]^2, Val(length(x))))`. A position
  `x` is a tuple, so `length(x)` is a constant.
- **Capture only plain values.** A closure is a kernel argument, and a
  kernel argument must be a bits type: a closure that captures a
  `Forest`, a `FieldSet`, an `Array`, a `String` or a `Symbol` is refused
  with "passing non-bitstype argument". Take the numbers it needs first
  (`R = forest.roots[1]`, then `x -> … / R`), and turn a `Symbol` into a
  number or a `Val`.
- **Arrays in a callable struct.** A function that has to read an array
  is a callable struct with `Adapt.@adapt_structure`, which
  KernelAbstractions hands to the device as it does a kernel's own
  arrays; an array captured in a closure is not handed on.
- **No allocation, I/O or task state.** No `Vector`, `println` or
  `Threads.threadid()`; `ntuple(…, Val(D))` and `ntuple(…, D)` with a
  constant `D` allocate nothing.
- **The math library is the device's.** `sin`, `exp` and the like in a
  kernel come from PoCL's library on the CPU, which may round differently
  from Julia's. A value computed in a kernel and the same expression on
  the host agree to rounding, not bit for bit; arithmetic alone still
  agrees exactly.

## `map_blocks!` kernels

- The CPU launches one block per workgroup, or a slab of a block where
  the whole is over the kernel's workgroup cap, so a `map_blocks!` kernel
  must not depend on the workgroup size, as before. From 0.4.1 that cap
  is at most 64 work-items, which `TREEAMR_CPU_WORKGROUP` changes when the
  package loads: a heavy kernel could crash PoCL in a larger workgroup,
  even one under the cap PoCL reports for it, and `POCL_MAX_WORK_GROUP_SIZE`
  is no longer needed for that.
- `workgroupsize` is still for a device only; the CPU ignores it.
