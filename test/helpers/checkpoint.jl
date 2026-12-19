# What the checkpoint test files share (`checkpoint_tests.jl`,
# `checkpoint_restart_tests.jl`, `checkpoint_geometry_tests.jl` and the
# others): the packages they read files with, the extension that
# implements the checkpoints, the editing of a saved file that makes the
# refusals happen, and where a serial checkpoint keeps its data. Every
# test process includes it after TreeAMR's oracles and test applications
# (`TEST_HELPERS` in `test_groups.jl`); it calls nothing at include time
# but the loading of HDF5, which loads the extension.

using HDF5
using MultiFloats: Float32x2

# TreeAMR's HDF5 extension, whose internals and test hooks (`FAIL_PART`,
# `OPEN_LOG`, `MAX_MESSAGE`) the tests reach through it.
const CKPT = Base.get_extension(TreeAMR, :TreeAMRHDF5Ext)

# Open a copy of `path` for writing and let `edit!` change it, the way a
# newer writer, or damage, would have: this is how the refusals are made
# to happen without a second version of the package.
function edited_copy(edit!, path, name)
    copy = joinpath(dirname(path), name)
    cp(path, copy; force=true)
    h5open(edit!, copy, "r+")
    return copy
end

function replace_attribute!(obj, name, value)
    delete_attribute(obj, name)
    write_attribute(obj, name, value)
    return obj
end

bytes(a) = reinterpret(UInt8, vec(Array(a)))

# Where a serial checkpoint keeps a field set's data: in the one part,
# which lives inside the index (format version 2, M7 step 6b).
const PART = "TreeAMR.jl/parts/0000"

# The features a file lists, which say what a reader must understand to
# load it.
file_features(path) = h5open(file -> read_attribute(file["TreeAMR.jl"], "features"), path)
