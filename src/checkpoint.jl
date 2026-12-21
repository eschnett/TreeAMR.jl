# Checkpoint and restart: the functions, declared here with their
# docstrings and implemented in the HDF5 extension,
# `ext/TreeAMRHDF5Ext.jl`, which loads when an application loads HDF5.
# HDF5 is a weak dependency, as MPI is, so that an application that
# writes no checkpoint does not load it.
#
# The file format, and every decision behind it, is `CODE.md`,
# "Checkpoint and restart". This file holds no HDF5 code: only the
# declarations, and a fallback method of each that says to load HDF5
# when the extension is not loaded (`needs_hdf5`), in place of an error
# hint, which would need `__init__` to register it.

"""
    save_checkpoint(path, forest; fieldsets, application, data = (;), filters = (),
                    sync = true, io = :node)
    save_checkpoint(f, path, forest; ...)        # do-block: f(app::HDF5.Group)

Write a checkpoint of `forest`, of the field sets over it that the
application evolves, and of the application's own plain data, to the
HDF5 file `path`, so that [`load_checkpoint`](@ref) restores them
exactly in a fresh process, on any thread count and any backend.

A checkpoint belongs at a chunk boundary, *after* the regrid: there a
fixed-step integrator holds nothing but `(t, u)`, so a restart that
restores both begins the next chunk with exactly what an uninterrupted
run began it with. Put `t`, the chunk index and any other run state in
`data`.

# Keywords

- `fieldsets` — the field sets to save, as `name => (fs, u)` or
  `name => fs` pairs, in any iterable: a tuple, a vector, a `Dict`.
  `name => (fs, u)` saves the state vector `u` and is the recommended
  form: after `solve` the working array holds whatever the last
  right-hand side scattered, which is a stage, not the solution.
  `name => fs` gathers the owned points from `fs.work` into a fresh
  state vector first, which is right for a set whose working array was
  just filled by `fill_ghosts!`: after `adapt_to_initial_data!`, or after
  a `regrid!`, the rebuilt schedule and the fill that follows it. Every
  state an application stores is unified ([`unify!`](@ref)), and a
  working array straight from `fill_by_coordinates!` or `regrid!` is not
  where a set has a vertex-like dimension: its copies of a shared point
  are as the formula or the transfer left them. A checkpoint stores what
  it is given, unified or not, and unifies nothing. Every set must be over
  `forest` itself (`===`), as for `regrid!`, and `u` must be its state
  vector: of its element type, of `statelength``(fs)` entries,
  on its backend. Scratch sets — fluxes, primitives — are left out;
  they are the application's to rebuild. Pass `()` to save none.
- `application` — `name => version`, **required**: the name of the
  application's own top-level group in the file, and the format version
  of what the application stores there. TreeAMR stores the version and
  returns it from `load_checkpoint`, and never interprets it; checking
  it is the application's business. The name cannot be `"TreeAMR.jl"`,
  which is TreeAMR's own group, and cannot contain `/`.
- `data` — the application's run state as plain data (see
  [`write_plain`](@ref)), written as the item `data` of its group. A
  NamedTuple is the natural form: it comes back as a NamedTuple, so
  keyword defaults on the application's side are how a field added in a
  later version gets its default.
- `filters` — HDF5.jl filter objects, such as `(HDF5.Filters.Shuffle(),
  HDF5.Filters.Deflate(1))`. With filters each field set is stored in
  one chunk per block and variable, so that reading a block decompresses
  that block and no other; without, contiguously. TreeAMR depends on no
  filter package.
- `sync` — whether to flush the file to stable storage before it
  replaces `path` (see "Atomicity"). On by default, since a checkpoint
  that a power loss can take with it is not one; `sync = false` is for
  files that need not survive the machine, such as a test's or a
  scratch file system's.
- `io` — over a distributed forest, how many processes write files (see
  "Over a distributed forest" below): `:node`, the default, for one per
  shared-memory node; `:all` for every rank; or an integer, at most the
  number of ranks (a larger one counts as that). Serially there is one
  whatever it says. `:node` keeps the number of files at the number of
  nodes; `:all` was the faster setting on a cluster's BeeGFS, most of
  all with a filter, since each I/O process compresses its group's
  blocks on its own (`HISTORY.md`, M7 step 6b).

The do-block form calls `f` with the application's group open for
writing, after everything else is written, for datasets of the
application's own that are not plain data.

# What is saved

What cannot be recomputed, and nothing else: the forest's parameters
(`D`, `N`, the roots, `periodic`, `reflecting`, `outflow`, `rotating` or `halfturn`, the extents
bit for bit in the geometry type; for a forest of patches, M17,
each patch's roots and extents and the glue table instead of the roots,
`periodic` and the extents) and its leaf list, in curve order; and
for each field set its element type, `nvars`, `G`, centering, the order
`P` of an element set, parity, rotation and half-turn map, and its
**own** points, in state-vector layout: each block's closed box, `N + 1`
points along a vertex-like dimension (TreeAMR 0.3). Not saved: the
ghosts, which `fill_ghosts!` rebuilds from the own points with the
application's own operators and hook;
the forest's `generation`; schedules, operators and hooks; and
a `RotationPair`, which is rebuilt from its two loaded sets, as
the operators are from the application's own. A forest with a rotating
seam (M12) is recorded by the feature `rotating` in the file, so that a
TreeAMR from before M12 refuses the file rather than load the seam as
two outer faces; a file without a seam does not list it, and stays
readable by every earlier reader of its format version. A half-turn seam
(M14) is recorded the same way, by the feature `halfturn`. Outflow faces
are recorded the same way, by the feature `outflow`, a set with a
vertex-like dimension by the feature `closed_blocks`, a set interpolated
across a glue by `interpolated_glue`, an element-centered set (M16) by the feature `elements`, and a
forest of patches by the feature `patches`, which takes the place of
`brick`: a reader from before them refuses the file rather than lose the
glue. A forest of patches is rebuilt through the patches form of
`Forest`, which checks the glue as it would a caller's.
A file written before TreeAMR 0.3 holding a set with a vertex-like
dimension stores it half-open, `N` points along that dimension, and is
refused, saying why; its other sets load on their own through
`fieldsets`.
Beside the leaf
list and each field set go CRC-32C checksums, one over the leaf list and
one per block, which `load_checkpoint` verifies (added in M7, after a
parallel file came back damaged; a file without them loads unchecked).

An element type is stored as itself when it is an HDF5 native — `Bool`,
the signed and unsigned integers, `Float16`, `Float32`, `Float64`, and
`Complex` of those — and otherwise as *limbs* when it is an `isbits`
type made of one native type throughout with no padding: MultiFloats'
`Float32x2` is two `Float32`. The geometry type is treated the same way.
Anything else is refused, before the file is created.

# Atomicity

The file is written to `path * ".partial"` and renamed over `path` only
once it is complete, and everything else a checkpoint consists of is
written before that rename. On any error, one thrown by the do-block
included, what was written is removed and the error rethrown, so a
failed or interrupted write never destroys the previous checkpoint at
`path`.

Closing a file only hands its data to the operating system, which
survives the process but not a power loss or a kernel crash — and after
one of those the rename, a separate update of the directory, can have
reached the disk before the data it points to, leaving `path` naming a
truncated file with the previous checkpoint already gone. So with
`sync = true` the partial file is flushed to stable storage before the
rename (`fsync`; on macOS `fcntl(F_FULLFSYNC)`, since `fsync` there does
not wait for the drive's own cache), and the directory after it, so
that the rename is durable too. On Windows `sync` does nothing.

# Over a distributed forest (M7)

Over a forest distributed over MPI ranks, `save_checkpoint` is
collective: every rank calls it with the same `path`, the same field
sets — each rank's own blocks of them — and the same keywords, `data`
included. No file is written by more than one process, so nothing
depends on parallel I/O or on the file system's coherence between nodes
(a shared file written from several nodes lost data on a cluster's
BeeGFS; see "Checkpoints without parallel I/O" in `CODE.md`). The ranks
form `k` groups of consecutive ranks, `k` as `io` says, and the first
rank of each group, its I/O process, receives the group's blocks from
the others and writes them into a *part file* of its own beside the
index, `path.<saveid>.<j>.h5`; rank 0 then writes the *index* at `path`,
which names every part, and its rename over the previous index is the
moment the new checkpoint replaces the old one. After it the previous
checkpoint's parts, and any part that no checkpoint at `path` names, are
removed. With one I/O process — serially, `io = 1`, or one node — the
part lives inside the index, which is then the whole checkpoint. To
keep an earlier checkpoint, save to another path, or move the index and
its parts to another directory together: a copy of the index under
another name keeps the names of its parts, which the next save to the
original path removes.

The files load on any rank count, and serially. Everything that can be
refused is checked on every rank before anything is created, and the
verdict is agreed, so a refusal — an argument or a value of `data` that
differs between ranks included — is raised on every rank together; so
is a failure of any I/O process, after which nothing is committed. The
do-block runs on every rank: on rank 0 with the index's application
group, elsewhere with a copy in memory that is discarded. A
[`write_plain`](@ref) in it agrees its value across the ranks, and a
dataset the block writes through HDF5 itself is kept from rank 0 alone,
so it must be the same on every rank. With `sync = true` every part is
flushed to stable storage by its writer before the index is written,
and the index before its rename.

Returns `path`. See `CODE.md`, "Checkpoint and restart" and "Checkpoints
over MPI", for the file layout and the reasons behind it.

```julia
using TreeAMR, HDF5
save_checkpoint("run.h5", forest; fieldsets = ("U" => (U, u),),
                application = "MyApp" => 1, data = (; t, chunk))
```

Needs HDF5: the methods are TreeAMR's HDF5 extension, which loads with
`using HDF5`; without it, a call says so.
"""
function save_checkpoint end
save_checkpoint(args...; kwargs...) = needs_hdf5(save_checkpoint, args)

"""
    load_checkpoint(path; backend = CPU(), types = (), fieldsets = nothing,
                    comm = nothing)
    load_checkpoint(f, path; ...)                # do-block: f(app::HDF5.Group)

Read a checkpoint written by [`save_checkpoint`](@ref) into fresh
objects. Returns a NamedTuple with

- `forest` — a new `Forest`, at `generation` 0, built
  through the validated `leaves` path, so a damaged or hand-edited leaf
  list is refused rather than turned into a mesh the schedule would get
  wrong;
- `fieldsets` — a `Dict{String,Any}` from each loaded name to
  `(; fieldset, state)`: a new `FieldSet` on `backend` and its
  state vector, allocated by `statevector`, so first touched by
  the block owners, and read into. The state is the saved one bit for
  bit, so a state saved unified comes back unified, at any rank count.
  The owned points are scattered into
  the working array; its ghosts and shared planes are **not** filled,
  and are zero until the caller's `fill_ghosts!(fs, GhostSchedule(fs,
  ops); boundary)`, since the operators and the hook are the
  application's own;
- `application` — `name => version`, as the application saved it;
- `data` — the application's plain data, as [`read_plain`](@ref)
  returns it;
- `provenance` — `(; treeamr_version, treeiohdf5_version, julia_version,
  created, hostname, nthreads, nranks, nparts, project, manifest)`: who
  wrote the file — the TreeAMR version, and the TreeIOHDF5 version for a
  file the companion package TreeIOHDF5 wrote, between TreeAMR 0.2.0 and
  0.4.1 —, when (UTC), on how many threads (of rank 0), ranks and part
  files, and the texts of the writer's `Project.toml` and
  `Manifest.toml` (see [`checkpoint_environment`](@ref)). A file from
  before M7 has no `nranks` and no `nparts`, which read as 1; a file
  TreeAMR wrote itself, before TreeIOHDF5 or since M26, has no
  `treeiohdf5_version`, which reads as `nothing`;
- `result` — what the do-block returned, or `nothing`. The do-block is
  called with the application's group open, for whatever it wrote there
  beside `data`.

# Keywords

- `backend` — where the field sets are allocated. A checkpoint holds
  nothing that depends on the thread count or the backend, so it loads
  on any of them, exactly.
- `types` — the element types from packages that the reader cannot name
  on its own, such as `types = (Float32x2,)`. A type stored as limbs is
  recorded by name, and matched by name against this list; its size and
  its limbs are then checked against the file's. Native types need no
  entry.
- `fieldsets` — `nothing` for every field set in the file, or a
  collection of names for a subset.
- `comm` — the communicator to distribute the loaded forest over, as for
  `Forest`: `nothing` for a serial forest, or an `MPI.Comm` such
  as `MPI.COMM_WORLD`, which needs `using MPI` (for TreeAMR's MPI
  extension, through which the checkpoints send every message; they
  never call MPI themselves). The call is then collective, with the same
  arguments on every rank. Only rank 0 opens the index; every rank gets
  a copy of it in memory, without the field data, and builds the
  replicated forest over `comm`. Each part file is opened by one rank,
  which sends its blocks to the ranks that own them now. A checkpoint
  written on any number of ranks loads on any other, or serially, since
  the partition it was written with matters only to which part holds
  which blocks, which the index records.

# Refusals

A file this version cannot interpret is refused with an `ArgumentError`
that says why: one that is not a TreeAMR checkpoint at all, a
`format_version` other than the ones this version reads (1 and 2), a
feature this version does not know (every listed feature must be
understood), an element type missing from `types` or one that does not
match the file's layout, and a field set name the file does not hold. A
leaf list or a block whose bytes do not match the checksum stored with
them is refused too: the file was damaged while or after it was written.
So is a part file that is missing, truncated, or from another save than
the index's. Over several ranks each part's reader checks it, and the
verdict is agreed, so the refusal comes on every rank. Compatibility is
decided by the format version and the features, never by package
versions. Each refusal of what a checkpoint holds names the TreeAMR
version that wrote it and points to [`checkpoint_environment`](@ref),
which recreates the environment that can read it.

No values are converted: a field set comes back in the type it was
saved in, since exactness is the point.

```julia
using TreeAMR, HDF5
ck = load_checkpoint("run.h5")
forest = ck.forest
U, u = ck.fieldsets["U"].fieldset, ck.fieldsets["U"].state
schedule = GhostSchedule(U, ops)       # then fill_ghosts!, and continue from ck.data.t
```

Needs HDF5: the methods are TreeAMR's HDF5 extension, which loads with
`using HDF5`; without it, a call says so.
"""
function load_checkpoint end
load_checkpoint(args...; kwargs...) = needs_hdf5(load_checkpoint, args)

"""
    write_plain(parent, name, value)

Write `value` as the item `name` of the HDF5 group or file `parent`,
in the closed, documented set of plain data that a checkpoint stores
for an application; [`read_plain`](@ref) reads it back exactly. [`save_checkpoint`](@ref)'s `data` is written with it.

Every item is an HDF5 dataset or group carrying a `type` attribute from
this vocabulary:

| `type` | value | stored as |
|---|---|---|
| `"number"` | `Bool`, `Int8`–`Int64`, `UInt8`–`UInt64`, `Float16`, `Float32`, `Float64`, `Complex` of those | a scalar dataset of that type, named in `eltype`; a `Bool` as a `UInt8` 0 or 1, a `Complex` as the compound `(r, i)` |
| `"rational"` | `Rational` of a native integer type | a dataset `[numerator, denominator]` of that type, named in `eltype`, so the value is exact |
| `"string"`, `"symbol"`, `"version"` | `AbstractString`, `Symbol`, `VersionNumber` | a string dataset |
| `"nothing"` | `nothing` | an empty group |
| `"array"` | an array of native numbers, or of strings | a dataset of its shape, with `eltype` (`"String"` for strings) |
| `"tuple"` | a tuple | a one-dimensional dataset when it is nonempty and all its entries have one native number type; otherwise a group of the items `"1"`, `"2"`, … |
| `"namedtuple"` | a NamedTuple | a group of the items by field name, in field order |
| `"dict"` | an `AbstractDict` with `String` or `Symbol` keys | a group of the items by key, with `keytype` `"String"` or `"Symbol"` |

Groups track the creation order of their items, which is how a
NamedTuple keeps its field order. What comes back: a NamedTuple as a
NamedTuple, a Dict as a `Dict{String,Any}` or `Dict{Symbol,Any}`, an
array as an `Array` of its element type and shape (a range becomes a
`Vector`), a string as a `String`, everything else as itself.

Anything else — a struct, a closure, a `Char`, a `BigFloat`, a
MultiFloats scalar — is an `ArgumentError` naming its type. A struct is
the application's to convert, to a NamedTuple of plain values, because a
type name in the file would tie the file to that struct's definition,
and a file has to outlive the code that wrote it: two versions of a
package cannot be loaded into one process, so a converter from an old
layout can only read the old *file*. The same holds for JLD2 and
`Serialization`, which is why neither is used. An item name must be
nonempty, cannot be `"."`, and cannot contain `/`.

A string, or a `Symbol`, that holds a NUL character is refused too:
HDF5 keeps a string as a C string, which ends at its first NUL.
Everything is checked before anything is written.

In the application's group of a checkpoint being saved over a
distributed forest (the do-block of [`save_checkpoint`](@ref)),
`write_plain` is collective: every rank passes the same `name` and the
same `value`, which is checked by a digest of what would be written,
gathered from every rank before anything is, and refused on every rank
if it differs. Rank 0's is the value the index keeps.

See `CODE.md`, "Checkpoint and restart".

Needs HDF5: the methods are TreeAMR's HDF5 extension, which loads with
`using HDF5`; without it, a call says so.
"""
function write_plain end
write_plain(args...; kwargs...) = needs_hdf5(write_plain, args)

"""
    read_plain(parent, name)

Read the plain-data item `name` of the HDF5 group or file `parent`, as
written by [`write_plain`](@ref), which lists the types and what each
comes back as. An item without a `type` attribute, or with
one outside the vocabulary, is refused.

Needs HDF5: the methods are TreeAMR's HDF5 extension, which loads with
`using HDF5`; without it, a call says so.
"""
function read_plain end
read_plain(args...; kwargs...) = needs_hdf5(read_plain, args)

"""
    checkpoint_environment(path, dir; force = false)

Write the `Project.toml` and `Manifest.toml` stored in the checkpoint
`path` into the directory `dir`, creating it, so that `julia
--project=dir` recreates the environment that wrote the file. Returns
`dir`.

This is the answer to a refusal from [`load_checkpoint`](@ref): two
versions of TreeAMR cannot be loaded into one process, so a file in a
format this version does not read is read with the version that wrote
it. That is why this function reads nothing but the provenance, and
works on a file whose `format_version` this version would refuse.

The texts are those of the writer's active project and of the manifest
beside it (`Manifest-v1.x.toml` or `Manifest.toml`), as they were when
the file was written. An environment that had no manifest, or no
project file at all, stored an empty text; the file that is missing is
then not written, and a warning says so. A path in them — a `[sources]`
entry, a developed package — still names the writer's disk.

Existing files in `dir` are not overwritten unless `force = true`. It
is not collective: it reads the file serially, on whichever process
calls it.

Needs HDF5: the methods are TreeAMR's HDF5 extension, which loads with
`using HDF5`; without it, a call says so.
"""
function checkpoint_environment end
checkpoint_environment(args...; kwargs...) = needs_hdf5(checkpoint_environment, args)

# The fallback of every checkpoint function: without the HDF5 extension,
# a call is told to load HDF5; with it, a call that no method of the
# extension takes is the `MethodError` it would have been without the
# fallback, so that a wrong argument is not blamed on a missing package.
function needs_hdf5(f, args)
    Base.get_extension(@__MODULE__, :TreeAMRHDF5Ext) === nothing &&
        throw(ArgumentError("`$(nameof(f))` is implemented in TreeAMR's HDF5 extension, " *
                            "which loads with HDF5: call `using HDF5` first (TreeAMR " *
                            "keeps HDF5 a weak dependency, so that an application " *
                            "that writes no checkpoint does not load it)"))
    throw(MethodError(f, args))
end
