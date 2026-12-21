# Moving the checkpoints into TreeAMR (0.4.2)

TreeAMR 0.4.2 holds the checkpoint functions again (M26 in `PLAN.md`):
`save_checkpoint`, `load_checkpoint`, `write_plain`, `read_plain` and
`checkpoint_environment`, as TreeAMR's own exports, implemented in
TreeAMR's HDF5 extension, which loads with `using HDF5`. From TreeAMR
0.2.0 to 0.4.1 they were the companion package TreeIOHDF5. Their
arguments, keywords and behaviour are TreeIOHDF5 0.2.14's, and so is the
file format: nothing an application stores changes. This page lists
what an application changes, and when.

## Nothing has to change at once

TreeIOHDF5's last release, 0.2.15, depends on TreeAMR 0.4.2 and HDF5
and re-exports TreeAMR's five functions under their own names. An
application that bounds TreeAMR by `"0.4"` and TreeIOHDF5 by `"0.2"` (or
`"0.2.13"`, `"0.2.14"`) resolves to both and runs unchanged: `using
TreeAMR, TreeIOHDF5` gives one `save_checkpoint`, the same binding
through either package, so there is no name clash, and
`TreeIOHDF5.save_checkpoint` names it too. Every TreeIOHDF5 release up
to 0.2.14 lists exact TreeAMR versions up to 0.4.1, so none of them can
load beside TreeAMR 0.4.2. The re-exports cover TreeAMR 0.4 only:
drop TreeIOHDF5 before TreeAMR 0.5.

## The change

In `Project.toml`, and in `test/Project.toml` where the tests load it:

- Remove `TreeIOHDF5` from `[deps]`, `[compat]` and `[sources]`.
- Add `HDF5 = "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"` to `[deps]`, if it
  is not there, with `HDF5 = "0.17"` under `[compat]`.
- Bound TreeAMR by `TreeAMR = "0.4.2"`, the first release that has the
  functions.

In the source, `using TreeIOHDF5` becomes `using HDF5`, beside `using
TreeAMR`; `import TreeIOHDF5: save_checkpoint` becomes `using TreeAMR:
save_checkpoint`; and `TreeIOHDF5.save_checkpoint` becomes
`TreeAMR.save_checkpoint` (or plain `save_checkpoint`). Without `using
HDF5` somewhere in the process, each function throws an `ArgumentError`
that says to load it.

## What stays the same

- **Files.** A file TreeIOHDF5 wrote loads, and one TreeAMR 0.4.2
  writes is a file TreeIOHDF5 0.2.14 reads: the group `/TreeAMR.jl`,
  format version 2 and the same features. TreeAMR's tests load a file
  TreeIOHDF5 0.2.14 wrote and save it again to the same file, object for
  object, but for the provenance and the save id.
- **The names a checkpoint's files get**: `path * ".partial"` while it is
  written, and a part file `path.<saveid>.<j>.h5` per I/O process beside
  the index over a distributed forest.
- **MPI.** A distributed checkpoint still goes through TreeAMR's MPI
  extension, `using MPI`, and needs no parallel HDF5.

## What differs

- `load_checkpoint(…).provenance.treeiohdf5_version` is the TreeIOHDF5
  version of a file TreeIOHDF5 wrote, and `nothing` for a file TreeAMR
  wrote, before TreeIOHDF5 or from 0.4.2 on: TreeAMR records its own
  version only, in `treeamr_version`.
- An internal name an application took from TreeIOHDF5 is now an
  internal of TreeAMR's HDF5 extension, `Base.get_extension(TreeAMR,
  :TreeAMRHDF5Ext)`, and not covered by semantic versioning; none of the
  downstreams uses one.
