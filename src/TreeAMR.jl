"""
    TreeAMR

A tree-based (octree-style) AMR discretization for Julia. Provides the
mesh, the storage, and the inter-grid operations for block-structured
adaptive mesh refinement — no physics.

See `CODE.md` in the package root for the full design document.
"""
module TreeAMR

using KernelAbstractions: @kernel, @index, @Const, get_backend, synchronize,
                          Backend, CPU, allocate, supports_float64
import KernelAbstractions
import Adapt
using PrecompileTools: @setup_workload, @compile_workload
using Base.MultiplicativeInverses: SignedMultiplicativeInverse

# Tree core (M1)
export MortonKey, MAX_LEVEL, level, parentkey, childkeys, sortedchildkeys, isancestor
export Forest, nleaves, maxlevel, root_position, root_index, alldirections, floattype
export find_leaf, isleaf, neighbor_keys, refine!, coarsen!, balance!, isbalanced, generation
export root_spacing, spacing, minimum_spacing, block_origin, block_extent,
       block_spacings, block_origins
# Positions from integer coordinates (M22 step 1): `nodeposition` is
# public, not exported, since its name is generic.
export block_lows, block_bases
public nodeposition

# Multi-patch forests (M17)
export patch, block_patches
export FieldSet, nblocks, blockkey, blockview, interiorview,
       coordinates, fill_by_coordinates!
export cellcentered, vertexcentered, facecentered, edgecentered, staggers

# Element centering (M16)
export elementcentered

# Ghost exchange and interpolation operators (M2)
export Operators, OperatorFamily, PointValue, Conservative, ElementLocal,
       check_operators, GhostSchedule, isstale, fill_ghosts!, boundary_by_coordinates,
       CellBoundary

# ODE coupling (M3)
export statelength, statevector, statearray, scatter!, gather!, map_blocks!,
       block_mapreduce, mesh_mapreduce, volume_weighted_norm

# Closed blocks (M22): the primaries of shared points
export PrimaryMask, primary_mask, isprimary, unify!, isunified, unified_deviation

# Several field sets in one state vector (for TreeGRRMHD)
export staterange, stateview

# Regridding (M4)
export RegridFlag, Refine, Coarsen, Keep, flag_blocks, buffered_flags, complete_marks,
       regrid!, adapt_to_initial_data!, total_mass
# The blocks a regrid keeps at their level beside a glue (M20)
export kept_blocks

# GPU (M6)
export firing_boxes

# Conservation at coarse-fine faces (M8)
export UnifySchedule

# The all-variables form of the coordinate callbacks (for TreeHydro)
export AllVariables, WithPatch, Relative

# Reflecting boundaries (M10)
export Parity, EvenParity, OddParity, NoParity

# Rotating symmetry (M12), and groups of sets the maps carry onto each
# other (M25)
export RotationPair, SetGroup

# Variables as tensor components (M24)
export TensorField

# Point interpolation
export locate_point, locate, LocatedPoints, interpolate, interpolate!,
       PatchPoint, InterpolationBasis, Lagrange, ElementPolynomial,
       Region, Ellipsoid, multi_indices, AbstractPointGrid, UniformGrid, AffineGrid,
       PatchGrid, element_lattice, positions
public chart_locate, chart_map, chart_jacobian, chart_hessian

# Distributed meshes (M7)
export communicator, blockrange
# The collectives an application combines its own host values with
# (AMR-13): public, but not exported, since their names are generic.
public Communicator, SerialCommunicator, commrank, commsize, allgather, allgatherv

# Two clocks (M27), experimental
export BlockClocks, SubcyclePlan, StageWork, subcycle_work
export map_points!, own_index, own_row, combine_points!, poison!

# Folds over points (M15)
export mesh_fold, block_fold, Sum, Max, Min, addto
public combine, FoldPoint

# Checkpoint and restart (M9a, back from TreeIOHDF5 in M26): declared in
# `checkpoint.jl`, implemented in the HDF5 extension
export save_checkpoint, load_checkpoint, write_plain, read_plain, checkpoint_environment

include("threading.jl")
include("device.jl")
include("communicator.jl")
include("morton.jl")
include("forest.jl")
include("geometry.jl")
include("elements.jl")
include("tensors.jl")
include("maps.jl")
include("storage.jl")
include("operators.jl")
include("glue.jl")
include("schedule.jl")
include("unify.jl")
include("ghosts.jl")
include("state.jl")
include("clocks.jl")
include("points.jl")
include("regrid.jl")
include("interpolate.jl")
include("atlas.jl")
include("grids.jl")
include("checkpoint.jl")
include("precompile.jl")

function __init__()
    init_cpu_workgroup_cap()
    return nothing
end

end
