# TreeAMR.jl — Design

TreeAMR.jl implements a tree-based (octree-style) AMR discretization for
Julia. It provides the mesh, the storage, and the inter-grid operations —
no physics.

**Status.** Milestones M0–M8, M10, M11, M9a, M7, M12–M17 and M21 are
done; the latest, M21, symmetries on patches ([Symmetries on
patches](#symmetries-on-patches)), is released in 0.3.1. M22, closed
blocks ([Closed blocks](#closed-blocks)), is released in 0.3.0, with
TreeIOHDF5 0.2 and every downstream ported; its step 3's vertex
convergence table and step 9a are open. M19, interpolation on element
sets and forests of patches, has TreeAMR's steps released (0.2.9);
TreeWaveOLDG's acceptance has not been run. M20, finite differences on
patches, has TreeAMR's side released (0.2.12) and TreeWave running on
the annulus and the seven-patch ball; TreeWaveOLDG on TreeMultiPatch and
TreeMultiPatch's registration remain. M23, `Lagrange` on a forest of
patches for a set interpolated across its glues, is implemented
([Interpolation on element sets and patches](#interpolation-on-element-sets-and-patches)).
M24, variables declared as tensor components, is released in 0.3.6,
ahead of TreeGRRMHD's AMR-16
([Variables and their symmetries](#variables-and-their-symmetries)).
M25, chart components across sets and glues, which is AMR-16, is
released in 0.3.9, and its checkpoints followed in TreeIOHDF5 0.2.9
(*Chart components and groups* in the same section).
M18 moves the package to KernelAbstractions 0.10, whose CPU backend is
PoCL, in 0.4.0: every function a kernel calls is device code on the CPU
too ([The CPU backend](#the-cpu-backend)).
M26, in 0.4.2, brings the checkpoints back from the companion package
TreeIOHDF5, which held them from 0.2.0 to 0.4.1, as TreeAMR's HDF5
extension ([Checkpoint and restart](#checkpoint-and-restart)); what an
application changes is in the [migration
note](docs/src/migration-checkpoints.md).
M27, time subcycling, has its finite-difference part on two clocks
([Two clocks](#two-clocks)): experimental, unreleased, and not yet used by
an application's released version; its conservative part is not begun.
M28, complex and vector-valued field sets ([Precision](#precision)), is
implemented and not yet released.
Next is visualization export
(M9b). The plan is in [PLAN.md](PLAN.md). How the package got here — who
decided what and when, the alternatives tried, measurements that later
ones replaced, and the milestone records — is in
[HISTORY.md](HISTORY.md); a step number such as "M7 step 6b" or "step 8"
below names a step of the milestone records there
([HISTORY.md](HISTORY.md#milestones)).

**Contents**

- [Goals](#goals)
- [Scope and non-goals](#scope-and-non-goals)
- [Core concepts](#core-concepts)
  - [Blocks](#blocks)
  - [Centerings](#centerings)
  - [Closed blocks](#closed-blocks)
  - [Tree structure](#tree-structure)
  - [Domain and boundaries](#domain-and-boundaries)
  - [Variables and their symmetries](#variables-and-their-symmetries)
  - [Data layout](#data-layout)
  - [Precision](#precision)
- [Operations](#operations)
  - [Ghost filling](#ghost-filling)
  - [What the ghost fill costs](#what-the-ghost-fill-costs)
  - [The copy kernels on a device](#the-copy-kernels-on-a-device)
  - [Operators](#operators)
  - [Conservation at coarse-fine faces](#conservation-at-coarse-fine-faces)
  - [Regridding](#regridding)
  - [Point interpolation](#point-interpolation)
  - [Interpolation on element sets and patches](#interpolation-on-element-sets-and-patches)
  - [Finite differences across a glue](#finite-differences-across-a-glue)
  - [Symmetries on patches](#symmetries-on-patches)
  - [Folds over points](#folds-over-points)
  - [Checkpoint and restart](#checkpoint-and-restart)
- [Application interface (sketch)](#application-interface-sketch)
- [Time integration](#time-integration)
  - [Two clocks](#two-clocks)
- [Parallelism](#parallelism)
  - [The CPU backend](#the-cpu-backend)
  - [Distributed meshes](#distributed-meshes)
  - [Checkpoints over MPI](#checkpoints-over-mpi)
- [Code structure](#code-structure)
  - [Rules that span several files](#rules-that-span-several-files)
  - [Index conventions](#index-conventions)
- [Tests](#tests)
- [Ecosystem integration](#ecosystem-integration)
  - [Downstream applications](#downstream-applications)
- [Open questions](#open-questions)

## Goals

- Simple design, as far as the problem allows.
- Highly efficient on HPC systems: multi-threading, GPUs, MPI (including
  MPI+GPU).
- Staged implementation: serial CPU first, then multi-threaded, then GPU,
  then MPI.
- Interoperate with standard Julia packages: time integration
  (OrdinaryDiffEq.jl), elliptic solvers, I/O, visualization.

Motivating applications (all external to this package): toy codes (wave
equation, simple hydro), the Einstein equations, relativistic GRMHD.

## Scope and non-goals

- **No physics.** The package provides the AMR mesh and its operations.
  Applications supply the equations, fluxes, and any physics-specific
  interpolation operators (see [Operators](#operators)).
- **No subcycling by default.** All cells advance with the same global
  timestep, set by the finest level. This removes time interpolation from ghost
  filling, makes the entire hierarchy a single state vector for standard
  ODE integrators, and reduces conservation at coarse-fine faces to a
  purely spatial condition. The cost is wasted coarse-level work. For
  vertex-centered finite differences an application may use [two
  clocks](#two-clocks) instead, which is experimental. Conservative schemes
  cannot.
- **Every centering.** The package does all `2^D` centerings
  at once — in 3D: cell, vertex, three faces, three edges — because once
  the storage and the one-dimensional stencil builders know about one
  staggered dimension they know about any subset of them, and
  constrained-transport MHD needs faces *and* edges. See
  [Centerings](#centerings). What the package still does not do is
  divergence-preserving (constrained-transport) prolongation of face
  fields: that operator is not a tensor product — the `x`-face
  reconstruction depends on the `y`- and `z`-face data to keep
  `∇·B = 0` — and is an application operator in the sense of
  [Operators](#operators).

## Core concepts

### Blocks

The unit of storage and computation is a **block**: a Cartesian grid of
`N^D` cells, covering a cube in physical space with uniform spacing that
halves per refinement level. Every block has the same size. A field set
over the blocks stores `G_d` ghost layers on each side in dimension `d`,
so a cell-centered field set holds `(N+2G)^D` cells per variable per
block; other centerings are one plane longer per staggered dimension
(see [Centerings](#centerings)).

- `D` is generic (1, 2, 3, ...) and compile-time (it is the array rank).
- `N` is likely 32 or 64 and belongs to the **forest**: cells are the
  tree's geometry. `G` is small (0–4) and belongs to the **field set**,
  per dimension. It says how far a stencil reaches into a neighbor's data,
  which is a property of what is stored, not of how space is cut up: a
  flux field reaches nowhere, an evolved vertex-centered field reaches
  differently from a cell-centered one at the same order, and two field
  sets over one forest with different `G` is the normal case.
  Both are runtime values (no recompilation when they change), validated
  at construction against the invariants below.

Ghosts are stored on all sides of every block. Ghost cells exist only
in the working array, not in the ODE state vector (see
[Time integration](#time-integration)).

Invariants tying the parameters together (per dimension, against that
dimension's `G_d`):

- `N` is even (a fine block covers `N/2` cells at its parent's spacing).
- Shifted restriction of order `p` reads fine interior cells up to depth
  `2G + p/2 − 1`: `N ≥ 2G + p/2 − 1` (at `p = 2` this is the basic
  `N ≥ 2G`).
- The restriction window itself must fit inside a fine block's interior:
  `N ≥ p` (binding when `G` is small).
- Symmetric prolongation of order `p` reads up to `p/2` of the source
  block's own ghost layers: `G ≥ p/2`. (Worst case is the first fine
  ghost layer: its target sits a quarter coarse cell from the interface,
  between the coarse nodes straddling it, and the node across the
  interface is already ghost layer 1.)
- The two restriction bullets and the `p/2` above are for the
  point-value family. The conservative family: prolongation orders are *odd* (the reconstruction is
  centered on a cell, not a quarter cell off one) with `G ≥ (p−1)/2` —
  one fewer ghost layer at comparable order — and restriction is the
  fixed 2-cell exact average, needing only `N ≥ 2G`.
- All of the above is for a cell-centered dimension. In a vertex-like
  dimension: the exchange region must fit
  within one ring of finer neighbors, `N ≥ 2G` as in a cell-centered one
  (a block owns both of its face planes, M22, so the high region is `G`
  points as the low one is, and `N` is even);
  restriction is injection and needs nothing further; point-value
  prolongation reads `p/2 − 1` planes beyond the shared plane, so
  `G ≥ p/2 − 1` — and nothing else, in particular neither of the two
  restriction bullets above, which are about a window that no longer
  exists. The conservative family takes point values along a
  vertex-like dimension, of the even width `vertex_prolongation`, which
  is then required (see [Operators](#operators)). Derivations under
  [Centerings](#centerings) and [Ghost filling](#ghost-filling).

### Centerings

**The model.** Per dimension, a variable lives either at **cell centers**
— `N` values per block, at half-integer positions — or at **cell
boundaries** — the integer positions, `N + 1` per block counting both
boundary planes. A centering is therefore a `D`-tuple of `:cell` /
`:vertex`, and the familiar names are spellings of tuples: in 3D, cell is
`(:cell, :cell, :cell)`, vertex `(:vertex, :vertex, :vertex)`, the
`x`-face `(:vertex, :cell, :cell)`, the `x`-edge `(:cell, :vertex,
:vertex)` — an `x`-edge runs *along* `x`, so it is cell-like there and the
complement of the `x`-face. `cellcentered(D)`, `vertexcentered(D)`,
`facecentered(D, d)` and `edgecentered(D, d)` construct them. A tuple
rather than an enumeration of the `2^D` cases because of the
tensor-product structure everything rests on: every transfer is a product
of `D` one-dimensional stencils, and the stencil for dimension `d`
depends on the centering *in that dimension* alone. A third kind,
`:element`, holds the Gauss–Lobatto nodes of a discontinuous Galerkin
element; it is all-or-nothing across the dimensions, and is described
under *The element centering* at the end of this section.

**Shared points and closed ownership** (M22 step 2; the design and what
later steps add are under [Closed blocks](#closed-blocks)). A vertex-like
dimension's boundary points are shared — block `b`'s point `N` is the
next block's point `0` — and every block owns them: its **own range** in
every dimension is its closed range, `0 … N` along a vertex-like
dimension, `N + 1` points, and `0 … N − 1` along a cell-like one. A point
on a block face is then held by every block whose closed box contains
it, as several **copies**; one of them, the copy whose class tuple is
greatest (the copy on the block lying lowest along the dimensions the
point is shared in, for which it is on high face planes; the high plane
where a block is its own neighbour across a periodic dimension of one
root), is the **primary**, and the fill gives every other copy, a
**secondary**, its value before anything reads one (stage 0, under
[Ghost filling](#ghost-filling)). Consequences:

- The state holds every copy, `∏_d (N + c_d)` values per block per
  variable, in block order: `statelength`, `scatter!`, `gather!`,
  `statearray` (a plain reshape), `map_blocks!` and the reductions run
  over the own range, and the layout stays uniform. A cell-centered or
  element set has `c = 0` and `N^D` as before.
- A right-hand side computes `du` at every copy, or at the primaries
  only (`isprimary`), and **ends with `unify!(du, fs, schedule)`**:
  every state an application stores is unified at all times, every copy
  of a shared point holding the value the fill would give it ("Copies in
  a state" under [Closed blocks](#closed-blocks)). The fill reads the
  primaries only, so the dynamics would not need it; everything that
  reads the state itself does. `isunified` checks it without a second
  state vector.
- A sum or a count over such a set says whether it takes each point once
  (`primaries = true`) or every copy (`false`), and the norms take the
  trapezoid's weights (*Norms and reductions* under [Closed
  blocks](#closed-blocks)).
- At an outer face the wall plane is an own point on both sides, evolved
  by default, the hook filling the `G` ghosts beyond; a hook may
  prescribe it (`CellBoundary(…; wall = :prescribed)`). A domain with
  outer faces is mirror-symmetric under every vertex-like centering.
- What the half-open partition needed work-arounds for — symmetric walls,
  the half turn's shifted seam slab, the appendix of a set interpolated
  across a glue — is gone, and seams and glues are rebuilt on the
  closed layout ([Closed blocks](#closed-blocks)). The sections on
  reflecting and outflow faces, seams, glues and coarse-fine faces below
  describe those features for cell-centered and element sets, and say
  where a vertex-like dimension differs.

**Stored layout.** Per dimension `d`, with `c_d = 1` for `:vertex` and
`0` for `:cell`, a field set with ghost width `G_d` stores `N + 2G_d +
c_d` points (writing `G` for `G_d`):

| stored index `i` | role | count |
|---|---|---|
| `1 … G` | low ghosts | `G` |
| `G+1 … G+N+c_d` | **own** (what the state vector holds) | `N + c_d` |
| `G+N+c_d+1 … N+2G+c_d` | high ghosts | `G` |

at positions `lo + (k + ½)·h` (cell) or `lo + k·h` (vertex), `k = B + i −
G − 1` the point's integer coordinate (*Positions* below). The **own**
range is what `interiorview` returns and `map_blocks!` launches over;
the **ghost** regions are `G` points on either side, the same partition
for every block and every centering, so a stored array of a vertex-like
dimension is symmetric under reversal, and so is the ownership drawn on
it. `coordinates(fs, b, idx)` maps a stored index to a position for any
centering; `fill_by_coordinates!` and `boundary_by_coordinates` evaluate
their callbacks at the field set's own points — face centers for a face
field.

The alternatives rejected here — closed ownership as M8 tried it, one
shape for every centering, and half-open ownership after M22 — are
recorded with their reasons in [HISTORY.md](HISTORY.md#centerings) and
under M22 there.

**Positions.** Every position is formed from integers, so that every
copy of a point — on a shared plane, in a ghost, a coarse point under a
fine one, an element's two face nodes — is at one position bit for bit.
Along each dimension a point has an integer coordinate `k`, counted from
its patch's **anchor** `lo` in units of its level's spacing `h`: `k = B +
I − 1` for owned index `I` (stored index minus `G`) of a block whose
integer corner is `B = g·N − m·2^level`, `g = (rootpos << level) +
coords` the block's integer coordinate at its level within its patch.
The anchor is zero, at `m` level-0 spacings from the patch's low face,
where zero is one of the patch's level-0 nodes along that dimension,
`lo_p + m·(hi_p − lo_p)/n` exactly for an integer `m` in `0…n` (`n` the
roots times `N`; tested in `Rational{BigInt}` of the extents in the
forest's own type, once per forest, kept in its `ForestState`); else the
patch's low corner, `m = 0` (M22 steps 10b and 10f, Erik's request and
his decision, 2026-11-27: "make it so"; `position_anchors`,
`patch_anchor`, `block_low` and `block_base` are the only places it
enters). It depends on the extents, the roots and `N` only, not on the
face kinds or a seam (tested; the checkpoints' reload test checks the same).

What holds, and its limits:

- *On zero* a position is an exact multiple of `h` rounded once, so a
  box centred on zero is antisymmetric bit for bit at any spacing, every
  centering and level, element nodes too (their offsets mirror exactly,
  `oᵢ + o_{P−i} = P + 1`, for every `P` up to 8, tested), and a
  quadrant, bitant or half-turn domain has its full box's positions.
  The two edges of a centred box are `∓(n/2)·h`, exact negatives of
  each other, and the extents `∓L` only where that rounds to them: in a
  sweep of 11,040 centred boxes (`L` over 368 values, dyadic and not,
  `n` over the roots and `N` the tests use) 6.6 % in `Float64` and
  6.0 % in `Float32` have an edge one ulp off its extent, never more
  (tested over the same sweep).
- *Off zero* the low edge is the extent exactly and every position is
  `lo + k·h` rounded once, so a point is accurate at its own magnitude:
  its error is `k` times the spacing's rounding plus an ulp of itself,
  within two ulps of itself of the exact `lo + k·(hi − lo)/n` (tested on
  `[1e-6, 100]`, `[0.1, 5.1]` and `[1e-3, 1]`). The high edge `lo + n·h`
  is within two ulps of the extent. Nothing is bit-exact under
  reflection off zero, since rounding is symmetric under negation only,
  and a half domain off zero agrees with its full box only to rounding.

Step 10d had anchored a patch without zero at a symmetry face, else at
its centre; an anchor in the middle puts an ulp *of the anchor* on every
point, `[0.1, 5.1]`'s low edge 34 ulps of 0.1 off, so it was taken out
again ([HISTORY.md](HISTORY.md#m22--closed-blocks), steps 10d–10f, has
it and the alternatives measured). `location_box` spans
the extents and the formed edges, so a point at either is inside, and
`locate_leaf` finds a point's node from the anchor and corrects it
against the node's faces formed as positions are, so the inverse agrees
with the forward map at every node, face and edge (tested). The
position is

    fma(T(k), h, lo)                  lo + k·h             (vertex-like)
    fma(T(2k + 1), h/2, lo)           lo + (k + ½)·h       (cell-like)
    fma(T(B + q(P+1)) + oᵢ, h, lo)    node i of element q

one conversion and one explicit `fma`, so that the position is `lo +
k·h` rounded once, wherever `T(k)` is exact. The cell-like form counts
half spacings, `2k + 1` of `h/2`, both exact, where `T(k) + ½` would
drop the half one bit earlier. An element's interior node rounds the sum
of its integer part and its offset `oᵢ`, which is not an integer, before
the `fma`; halving buys it nothing. `nodeposition(lo, h, B, I, c,
nodes)` is the one function that forms them, and it is `public`; the
`exclude` test's stencils call it too.

- *Why `fma`.* The rule must be one every backend keeps, and a
  multiplication then an addition is not: CUDA contracts the two into
  an `fma` of its own accord and the host does not, so the device's
  positions differed from the host's at 30–57 % of points, by up to
  13 ulps where `lo + k·h` is near zero (*On a device* below). With the
  `fma` written out, host and device round once alike, and the position
  is the correctly rounded one besides. A CPU without hardware FMA gets
  the same bits from Julia's software `fma`, correctly and slowly. On
  the H200 the explicit `fma` costs a fill of the positions nothing in
  `Float64` and in vertex-like `Float32`, and 10 % in cell-like
  `Float32` (193 µs against 175 µs over 64 blocks of `32³`, job
  612473, best of 20 in one process each). A
  type without an IEEE `fma` — `MultiFloats`' `Float32x2` and
  `Float64x2`, for which `Base.fma` is undefined — takes the product and
  then the sum (`position_fma`, a function of the package rather than a
  method of `Base.fma`); its copies of a point still agree by the
  argument below, and no device test uses one.
- *Why the copies agree.* Every block that holds a point at one level
  has the same `k`, `lo` and `h`; a level up `k` halves and `h` doubles,
  both exactly, so `T(2k)·(h/2)` is `T(k)·h` exactly before the `fma`'s
  one rounding, and the two round alike. That holds
  where `T(k)` is not exact as well — a `Float32` rounds `k` beyond
  `2²⁴`, about level 16 at eight roots of `N = 32` — since every copy
  rounds the same integer, and rounding commutes with a factor of two.
  An element's last node, offset exactly `P + 1`, is formed as the next
  element's first, from the integer `B + (q+1)(P+1)`: formed as `B + q(P+1)`
  plus the offset `P + 1`, its integer part would differ from the next
  element's by `P + 1` and round differently where `T` cannot hold it.
  `test/position_tests.jl` checks every stored point of every centering
  in `D = 1, 2, 3`, `Float64` and `Float32`, on a refined mesh with
  non-dyadic extents and on a 1D mesh refined to level 21, and that
  every one is the exact `lo + k·h` — `lo` and `h` the floating-point
  numbers they are, `k` as `T` holds it — rounded once.
- *Which `lo`, which `h`.* `h` is `spacing(T, forest, level)`, one
  number for every dimension and every patch, `root_spacing / 2ˡ` from
  patch 1's first dimension; `h_fine = h_coarse/2` exactly. `lo` is the
  anchor of the block's patch along the dimension (above), `B` an `Int` on
  the host and on a device (`MAX_LEVEL = 32` levels below a few roots
  overflow 32 bits). A block's corner is `lo + B·h` by the same rule, so
  `block_origin` is a vertex's position and `block_extent`s tile the
  domain bit for bit. The domain's faces are at `lo + (0 − m)·h` and
  `lo + (K − m)·h`, `K` the spacings across it, the same bits at every
  level; it differs from the extent the forest was given by rounding,
  where the extents are bitwise isotropic, and by up to the isotropy
  tolerance `check_brick` allows (`4096 eps`) where they are not — in
  practice a few ulps. The point interpolator locates points in each
  patch's **location box**, from the smaller of the given low extent and
  the formed low face to the larger of the given high extent and the
  formed high face, per dimension (`location_box`): the box the forest
  was given, widened where a node lies past it, so that every
  position `coordinates` returns is located and every point of the given
  box still is.
- *What a kernel sees.* `block_lows` (the patch's anchor, an
  `NTuple{D,T}`; the name is from when it was the low corner) and
  `block_bases` (`B`, an `NTuple{D,Int}`) beside
  `block_spacings`, indexed by local block, built on the host and
  uploaded per call by the setup-frequency launches and kept by the
  `BoundaryPlan` for the hooks, as the origins were. A position costs an
  integer addition more than `origin + (I − 1)·h` did. `block_origins`
  stays, now formed by the same rule, for what is not a node's position:
  `element_lattice`'s sub-cell centres. The point interpolator inverts a
  position relative to the block's corner, `t = (x − (lo + B·h))/h`, as
  before; the positions an `exclude` region is tested at
  (`stencil_position`) are `nodeposition`'s, and M11's six-argument
  `stencil_hits(region, lo, h, base, off, Val(n))` keeps its shape, its
  arguments now `nodeposition`'s pieces (`base` the integer coordinate
  of the first stencil point, `off` zero or a half).
- *On a device.* Device and host positions are `===` at every owned
  point and every hook-written ghost of the refined meshes above, for
  cell, vertex and element sets through `P = 3`: on Metal in `Float32`,
  and on CUDA (an H200, Symmetry jobs 612445 and 612473) in `Float64` and
  `Float32`. Formed as a multiplication and then an addition, they were
  `===` on Metal, which does not fuse, and differed on CUDA, which does:
  every differing device value was exactly the host's `fma` (jobs
  612315 and 612335, [HISTORY.md](HISTORY.md#m22--closed-blocks)).
- *What it does not give.* A position and its mirror image are exact
  negatives only about a plane at `lo = 0`, and positions moved in their
  last bits when this rule replaced `origin + (I − 1)·h`, and again when
  the `fma` replaced the separate product and sum (M22 step 1 in
  [HISTORY.md](HISTORY.md#m22--closed-blocks)).

**Invariant.** **`N ≥ 2G_d`** is checked when the field set is built,
in every dimension (`N` is even). A block's exchange regions are `G_d`
cells or points beyond its own range on either side, and must lie within
one ring of finer neighbors, each spanning `N/2` of the block's cells or
points. Along a stagger, stencil by stencil (M22 step 3): a coarse ghost
`g ≤ G` planes past a coarse-fine face is the fine point `2g ≤ N` past
it, the fine block's own; stage 0's injection reads the fine point a
coarse point of the closed range coincides with, its own; a halved own
range splits the closed range at the mid-plane; a prolongation into a
fine ghost reads `p/2 − 1` coarse planes past the face, `G ≥ p/2 − 1`,
and its tangential window as far into the coarse source's ghosts; and the
prescribed wall's relative hook needs `N ≥ 2`. Under half-open ownership
the high region of a vertex-like dimension was one plane longer, and the
bound was `N ≥ 2G + 2` there ([HISTORY.md](HISTORY.md#m22--closed-blocks),
step 3).

**`G` is per dimension**: an `NTuple{D,Int}`, with a plain
integer as the uniform shorthand. Nothing in the package needs the ghost
width to be the same in every dimension — every target range, stencil
and invariant is written per dimension already — so the tuple costs a
broadcast at construction and keeps the layout as general as the
centering is. Which staggered quantities use it:

- **Computed staggered quantities need no ghosts at all.** A flux `F_d`
  (face-centered in `d`) is consumed only by the divergence of owned
  cells, which reads faces `i` and `i+1` — the closed range in `d`, the
  owned range across. A constrained-transport EMF `E_d` (edge-centered) is
  consumed only by the curl at owned faces, which reads the edges
  bounding them — again the closed ranges. What makes those closed-range
  values consistent across levels is the interface restriction under
  [Conservation](#conservation-at-coarse-fine-faces), not a ghost fill.
  `G = 0` in every dimension.
- **Evolved staggered quantities need ghosts in every dimension, the
  vertex-like ones included.** A face-centered `B_d` or an edge-centered
  vector potential `A_d` is ghost-filled, and its prolongation reads the
  coarse source's exchange region *across* the shared plane: `G_d ≥ p/2 −
  1` along the stagger (zero at `p = 2`, one at `p = 4`) and `G ≥ p/2`
  across it. Independently of the mesh, an upwind constrained-transport
  scheme reconstructs `B_y` to an edge from faces `j − ½` and `j + ³⁄₂`,
  i.e. across the block's own boundary face.

So the two bounds genuinely differ by dimension for an evolved staggered
field, and a hypothetical prolongated flux would be the extreme case —
zero along, `(p−1)/2` across for a conservative tangential
reconstruction. A face field's memory is the visible payoff:
`(N+1)·(N+2G)^{D−1}` instead of `(N+2G+1)·(N+2G)^{D−1}` per block per
variable. The Burgers fluxes are the first user, with `G = 0`.

A field set is thus the unit of **(centering, `G`, operators)**, and an
application partitions its variables by that triple. This is also how
the long-deferred "per-variable operator selection" is delivered:
conservative operators for a density and point-value ones for a velocity
are two field sets over one forest, each with its own schedule.

`G` is a required `FieldSet` keyword with no default — an integer or an
`NTuple{D,Integer}`, stored as `NTuple{D,Int}` — for the same reason
`Operators` has no default order, and refusing it says so. `Forest` no
longer takes `G`, and still accepts the keyword only in order to throw a
message naming where it went; `regrid!` likewise keeps the old
three-argument form as a method that throws. Four things the design left
open, settled by the implementation:

- **`GhostSchedule` belongs to a layout, not to a forest.** The
  documented form is `GhostSchedule(fs, ops)`. The forest form survives
  as `GhostSchedule(forest, ops; G, T, backend)` because it costs nothing: it is the body, and
  the field-set form is one line spelling the triple out of `fs`, and it
  is what a caller with no field set in hand uses. `fill_ghosts!`
  compares `fs.G` against the schedule's and refuses a mismatch,
  alongside the existing forest, generation, element type and backend
  checks: every target range in a schedule is wrong for another `G`, and
  nothing else would have caught it. The check covers the centering too,
  for the same reason — the stored extent, the target ranges
  and the one-dimensional operators all differ between a cell-centered
  and a vertex-like dimension.
- **`coordinates` defaults to the `floattype` of the *field set's* element
  type**, not the forest's `floattype`, with the leading-type form
  `coordinates(S, fs, b, idx)` as elsewhere in the geometry. That is the
  type `fill_by_coordinates!` and `boundary_by_coordinates` already hand
  their callbacks, and the bit-for-bit agreement between those kernels
  and `coordinates` is under test at two ghost widths — the kernel never
  forms `G` (its index *is* the owned index) while `coordinates`
  subtracts it, so one ghost width could not have distinguished them.
- **`check_operators` takes the field set** and checks every constraint
  per dimension against that dimension's `G_d`, naming the dimension in
  the message. There is no blanket `G_d ≥ 1` (see below for why
  none is needed).
- **`regrid!` allocates per field set from that set's own `G`**, and
  fills ghosts per field set from that set's own schedule, rather than
  once from a shared one.

`centering` is a
`FieldSet` keyword defaulting to `cellcentered(D)` — unlike `G` it *does*
get a default, because cell-centered is what a field set was through M6
and what everything not deliberately staggered wants. It is validated
into an `NTuple{D,Symbol}`; `staggers` turns it into the `c_d` tuple the
arithmetic uses, and is exported so that an application can size its own
loops. `closedview` and `map_blocks!(…; closed = true)` are the closed
range's two faces. The cell-centered stencils are the same rational
weights as before.

- **There is no blanket `G_d ≥ 1` at all**. Step 1's rule — a
  dimension without ghosts has nothing to exchange, so a ghost-filled
  field set needs `G_d ≥ 1` everywhere — was M2's uniform-`G` check made
  per dimension, and it is redundant with the operator table wherever
  interpolation reads a neighbor: point-value prolongation needs
  `G_d ≥ p/2 ≥ 1`, conservative needs `G_d ≥ (p−1)/2`, which is 1 from
  `p = 3` on, and restriction never reads ghosts in either family. The
  one order it is not redundant for is conservative `p = 1`, where it
  is *wrong*: piecewise-constant prolongation reads only the coarse
  cell containing the fine one, tangentially as well as normally and in
  the regrid transfer, so a cell-centered dimension with `G_d = 0` is a
  legal layout for `Conservative` `(1, 2)` operators. That matters for
  an auxiliary field set with no ghosts that must be carried across
  regrids: `regrid!` needs a schedule, and the schedule needs
  `check_operators` to pass. Its ghost exchange is simply empty (the
  builder already skipped empty regions), and the conservative regrid
  test now runs `p = 1` at `G = 0`. Along a stagger: the block still has its shared plane, which is
  exactly the whole exchange of a second-order evolved face field —
  `G = (0, g, g)` at `p = 2` builds a schedule and fills it, and in
  `D = 1` that schedule is *entirely* injection, so the exchange is then
  exact for arbitrary data rather than to an order.
- **`N ≥ p` is a cell-centered constraint**, not a global one. It was
  checked once against the forest's `N` because it does not mention `G`;
  it is about the restriction *window* fitting inside a fine block's
  interior, and along a stagger there is no window. It moved into the
  per-dimension loop with everything else.
- **An empty target region is skipped when the schedule is built**, not
  filtered at launch. A cell-centered dimension with `G_d = 0` has no
  slab on either side, so every direction that leaves the block along it
  has nothing to fill; testing the region for emptiness before the
  neighbor search spares the tree query as well as the zero-size launch.
  (Reachable through the front door since the blanket `G_d ≥ 1` went: a
  ghost-free cell-centered set with conservative `(1, 2)` operators has
  an entirely empty schedule.)

The test wave equation is vertex-centered — `centering` is a keyword on every entry
point of `test/wave.jl`, defaulting to `vertexcentered(D)`, and the M3
study survives verbatim in `test/wave_cell_tests.jl` saying
`cellcentered(D)` out loud at every call. The measured table is under
[Operators](#operators). What follows from it:

- **Nothing in the application knows the centering.**
  `wave_rhs_kernel!` takes no `Val(C)`: it reads
  its own point and its neighbours a spacing away, which is the same
  stencil wherever those points sit. `WaveProblem` needs no centering
  either, since it carries the field set. So the whole staggered study
  is the cell-centered one with one keyword changed at the
  `FieldSet` calls — which is the claim a centering that is "a property
  of the field set and nothing else" has to make good on.
- **`wave_forest` deliberately does not take a centering**. It builds the forest, and how space is cut into blocks is
  exactly what a centering does not change; a keyword that is accepted
  and ignored would say otherwise.
- **The staggered `Float32` wave case lives in `gpu_tests.jl`, not
  `type_tests.jl`.** `wave.jl` is structurally `Float64`/`Float32` only
  — MultiFloats implements no trigonometric functions at all — and
  `gpu_tests.jl` runs its whole matrix on the `CPU()` backend in both,
  so the vertex convergence study is already measured in `Float32`
  there. `type_tests.jl`'s vertex case is the *layout* one: the
  staggered testset gained `vertexcentered(D)` beside `facecentered(D,
  1)`, which is the first case that is vertex-like in every dimension at
  once.
- **The thread workload gains two staggered cycles, not a rerun.** A
  vertex-like dimension lengthens every exchange region by the shared
  plane, replaces the restriction stencils with injection and narrows
  the prolongation window, so `run_phase!` deals out differently shaped
  slices; the D = 1 periodic cycle also regrids and transfers, and the
  D = 2 non-periodic one exercises the boundary hook on the upper
  boundary plane that belongs to nobody.

**The element centering** (`elementcentered(D)`, M16) serves
element-local discontinuous Galerkin schemes such as Miller and
Schnetter's operator-based local DG (OLDG, arXiv:1604.00075), which
TreeWaveOLDG runs. Per dimension a block holds `N/(P+1)` elements of
`P + 1` Gauss–Lobatto–Legendre (GLL) nodes each, and both face nodes of
every element are stored, so a position on an element face carries two
values, one per side. The order `P` is a property of the field set — the
`FieldSet` field and keyword `P`, required for an element set, refused
for any other, and `0` for a set without elements — because it is the
scheme's order, which the mesh cannot know, and every position, weight
and operator of the set follows from it. `:element` is accepted only in
every dimension at once: an element is a tensor product of nodes, and
its operators move whole elements between levels.

- *It stores and owns as a cell-centered set does.* `staggers` gives
  `c = 0`, so an element set has `N` owned points per dimension and no
  shared plane, and the state layout and every named range are
  unchanged. The price is that the arithmetic cannot tell the two apart,
  so **`P` is passed explicitly** to everything that builds a stencil or
  a position (`GhostSchedule(…; P)`, `kind_stencil(…; P)`,
  `regrid_stage`, `transfer_groups`), with no default where a forgotten
  `P` would build cell-centre stencils for Gauss–Lobatto nodes without a
  word.
- *Every position goes through `nodeposition(lo, h, B, I, c, nodes)`*
  (*Positions* above). `coordinates`, the four `fill_by_coordinates!`
  kernels, the six boundary-hook kernels, the glue's ghost positions,
  the flagging sweep of `firing_boxes`, the fold
  kernel and the `exclude` test's stencils (`stencil_position` for an
  equally spaced stencil and for an `ElementStencil`) all call it, and
  no other function forms a position from an
  index, so that a site which misses the element case fails rather than
  computing cell centres. For an element set owned point `I` is node `i =
  (I − 1) mod (P+1)` of element `q = (I − 1) ÷ (P+1)`, at `lo + ((B +
  q(P+1)) + oᵢ)·h` with the offset `oᵢ = (P+1)(1 + ξᵢ)/2`, the last node,
  `oₚ = P + 1` exactly, as the next element's first, so the two face
  nodes at one position get the same bits, within a block and across
  blocks. A ghost sits **at the face**, on the other side of it: `lo +
  B·h` below, `lo + (B + N)·h` above. The offsets are a small array on
  the backend, uploaded per call beside the corners and spacings and
  kept by the
  `BoundaryPlan` for the hooks: `P` is a run-time value, and a tuple of
  run-time length would be neither inferable nor kept in registers on a
  device.
- *Weights.* `volume_weighted_norm` and `total_mass` weight a node by the
  GLL tensor product, `(P+1)ŵᵢ/2` per dimension times the block's `hᴰ`,
  through `_block_fold` with a reduction that carries the weights,
  combined by `combine_blocks`, which stays the only site. The norm is
  then the one the scheme's summation-by-parts property holds in, exact
  for integrands of degree up to `2P − 1` per dimension and not `2P`.
- *Faces only.* The ghost fill writes the one plane across each face of a
  block and **never an edge or corner ghost**. Along a dimension in
  which the region's direction is nonzero, an edge or corner ghost of a
  block beside a coarser one can land on an element face inside that
  block, where two values are stored, and element-local schemes never
  read one. Those ghosts keep whatever they held, so a kernel that reads
  them, under `map_blocks!(…; stored = true)` say, reads stale data. How
  the faces are filled is under "Element sets are filled in one stage"
  in [Ghost filling](#ghost-filling) and in the element-local family under
  [Operators](#operators).
- *Refused, each with its reason:* `P < 1`, since an element stores both
  of its face nodes; a ghost width above 1, since the ghost sits at the
  face and a second layer would lie inside the neighbour's element,
  where no ghost is defined; `N` not a multiple of `2(P+1)`, since a fine
  block spans `N/2` points of its parent and must cover whole parent
  elements; a forest with a rotating seam, quarter or half turn, and so
  a `RotationPair`, since the seam's transfers are turned copies of the
  cell and vertex stencils and the element operators have no turned
  form; a `UnifySchedule`, since a conservative element scheme needs
  mortar fluxes, which it does not build; and `interpolate` with an
  equally spaced basis such as `Lagrange`, inside its collective checks,
  since Gauss–Lobatto nodes need the element's polynomial,
  `ElementPolynomial` (M19, [Interpolation on element sets and
  patches](#interpolation-on-element-sets-and-patches)).
  The boundary hooks are supported, at the face positions: refusing them
  would keep an element set out of every `regrid!` and
  `adapt_to_initial_data!` call that passes a hook for its other sets.

An element set couples across faces only, through what amounts to a
mortar, which is how multi-block DG codes are built, and why it is the
one set a cubed sphere's patch corners leave fillable (see "A
multi-patch forest" under [Domain and boundaries](#domain-and-boundaries)).

### Closed blocks

*(M22 in [PLAN.md](PLAN.md#m22--closed-blocks); the decisions, the
record of each step and the measurements of code that later steps
changed are under M22 in [HISTORY.md](HISTORY.md#m22--closed-blocks).
What a downstream changes for it is in the [migration
note](docs/src/migration.md), and the rule that every stored state is
unified in [Keeping every state unified](docs/src/unified.md).)* A
vertex-like dimension owns its closed
range, and a point on a block face is a **shared point**, with a copy on
every block holding it, made one number by the fill: across levels,
walls, rotating seams and glues alike. The paragraphs below give why, the
model, the rules that pick each point's value, the fill's stages, what
each kind of face does, and then the implementation's parts; positions
are formed from integer coordinates (*Positions* under
[Centerings](#centerings)), so that the copies of a point are at one
position bit for bit.

**Why.** Under half-open ownership a block would own the low plane of
a vertex-like dimension and not the high one. That is invisible at a
same-level face inside a patch, where the right-hand side at a shared
point is the same whoever computes it, but it shows wherever ownership
selects the *rule* that gives a point its value, and each such place
would have a rule that depends on which way an axis runs:

- at a wall, the low plane would be evolved and the high one the
  hook's, or derived, or clamped;
- at a coarse-fine face, the fine block would be the authority on its
  low face and the coarse block on its high one, so a refined region
  would not be mirror-symmetric;
- across a reversed axis — a half turn's `d2`, a glue's — the image of
  an owned range would not be owned;
- at a patch corner, some points would have no owner at all.

Each needs a work-around that adjusts target ranges case by case, and
the package had one for each until M22, about a thousand lines with
three refusals whose stated reason was ownership; HISTORY.md, M22, has
them and the asymmetries they left. Closed blocks remove the cause: the
stored array of a vertex-like dimension, `G | N+1 | G`, is symmetric
under reversal, and so is the ownership drawn on it, so every face is
treated alike on both sides and no rule needs a direction.

**The model.** In a vertex-like dimension a block's **own range** is
its closed range, `G+1 … G+N+1`: both boundary planes are the block's,
with `G` ghosts beyond each. The stored layout does not change:

| stored index `i` | role | count |
|---|---|---|
| `1 … G` | low ghosts | `G` |
| `G+1 … G+N+c_d` | **own** (what the state vector holds) | `N + c_d` |
| `G+N+c_d+1 … N+2G+c_d` | high ghosts | `G` |

A point on a block face is then held by every block whose closed box
contains it: it is a **shared point** with several **copies**. The
state vector holds every copy, `∏_d (N + c_d)` values per block per
variable, in block order, so that the layout stays uniform:
`statearray` is a plain `reshape` to `(N+c_1, …, N+c_D, nvars,
nblocks)`, `scatter!` and `gather!` are the shaped copies they are, and
no accessor type or index table stands between a kernel and its data.
Cell-centered and element sets (`c = 0`) are untouched. A face- or
edge-centered set is closed along its staggers, which is the range its
fluxes are computed over.

The price is `(1 + 1/N)` per vertex-like dimension in the state and in
the right-hand side's work, 9.7 % at `N = 32` in 3D. The alternatives
— every point once in a state of non-uniform blocks, and a mask that lets the
right-hand side skip the copies — are in HISTORY.md with the reasons
they were set aside.

**One value per point.** Every shared point has a *canonical value*,
given by a rule that does not mention the orientation of an axis, and
`fill_ghosts!` imposes it on every copy before anything reads one:

1. *The finest level wins.* Where blocks of two levels hold a point
   (2:1 balance, which counts edges and corners, allows no more), the
   copies on the coarser blocks take the fine value by the set's own
   restriction: injection along a vertex-like dimension, the
   restriction stencil along a cell-like one. So a fine block evolves
   its whole closed box, on all `2D` faces alike, reading prolongated
   ghosts beyond a coarse-fine face, and a refined region is closed and
   symmetric. Prolongation writes ghosts only.
2. *Exact copies have one primary.* Among the finest copies, those
   related by a map that carries the scheme into itself — neighbours in
   one patch, a glue that copies, a rotating seam with its variable
   map — are the same number for a covariant right-hand side. One of
   them, the **primary**, is evolved in earnest, and the others, the
   **secondaries**, are copied from it through the map. The primary is
   the copy on the finest level, then on the lowest-numbered patch, then
   the one at the greatest position in that patch (which decides a seam's
   orbit and a patch glued to itself), then the one whose class tuple is
   greatest: the copy on the block lying lowest along the dimensions the
   point is shared in. The choice
   is bookkeeping, as far as the values go: it decides which of several
   equal numbers is kept. It is local, so that every rank decides alike
   without an index, and the direction to a primary is decided per
   dimension, so that stage 0 takes a transfer group per direction
   (*What stage 0 costs*, below; HISTORY.md, M22 step 2, has the leaf
   order it replaced).
3. *A point that is its own image is projected.* A point on a mirror
   plane, or on a turn's axis, is unified with its image under the
   symmetry's variable map, the mean of `Sᵏ u` over the symmetry's
   powers, `(u + S u)/2` for a mirror: an odd
   variable is zero on its mirror plane, an even one is untouched, and
   a turned vector's in-plane components vanish on the axis.
4. *Copies across a kinked glue are averaged.* Under `glue =
   :interpolate` the patches holding a point evolve it by different
   stencils, and their copies differ by the scheme's error. Each patch's
   **within-patch primary** takes the mean over the patches holding the
   point, summed in patch order (stage A); the **primary**, which the
   mask marks and `primaries = true` counts, is the lowest patch's. This
   is the prototype's "averaged right-hand sides" coupling (M20 in
   HISTORY.md: stable at the dissipation the corners need, mirror
   asymmetry 1 × 10⁻⁷), since the dynamics of a state whose
   copies are averaged before every evaluation are those of the
   averaged right-hand side. It requires the copies to be comparable
   component by component, as the Cartesian components the patch
   systems evolve are.
5. *A prescribed wall is the hook's.* At an outer face the wall plane
   is an ordinary own point by default: in the state, evolved, with the
   hook filling the `G` ghosts beyond, on both sides alike. A hook may
   declare that it prescribes the wall plane as well (a Dirichlet
   condition), and then the fill writes it, on both sides alike: the
   hook gives the wall's primaries their values, and rules 1 and 2
   carry them to the other copies, so the copies of a prescribed point
   are one number too.

**One position per point.** The copies of a point must be at one
position, bit for bit, or a right-hand side that reads it — a source
term, a `1/r`, a gauge condition — gives them values that differ by
rounding. Positions are formed from integer coordinates counted from a
patch's anchor: from zero along a dimension where zero is a node of the
patch's level-0 grid, else from the patch's low corner (*Positions*
under [Centerings](#centerings)). Every copy of a point is formed from
the same integers, so the copies are at one position, and a reduced
domain's positions are its full box's wherever zero is on both grids
(*Seams* below). With it a deterministic right-hand side gives the
copies at a same-level face inside a patch the same `du` bit for bit,
so on a uniform brick the state stays unified without `unify!`.

**The fill.** In order, each stage reading only what earlier ones wrote:

| stage | writes | reads | messages |
|---|---|---|---|
| A (interpolated sets) | within-patch primaries at kinked glues | the same, through a buffer | one round |
| W (a hook that prescribes walls) | wall primaries | the block's own primaries | none |
| P | self-image primaries | themselves | none |
| 0 | secondaries | primaries | one round |
| 1 | ghosts: copies, restrictions | own points | one round |
| hook | outer ghosts | own points and filled ghosts | none |
| glue | ghosts across a kinked glue | own points and phase 1's ghosts | one round |
| 2 | ghosts: prolongations, by level | own points and ghosts | per group of levels |

Stage 0 is race free for the reason phase 1 is: its sources, the
primaries, are written by no transfer of the stage. Stages W and P run
before it and on primaries only, so that stage 0 carries a prescribed or
projected value to every copy, a coarse block's included. P runs after
W: at an edge where an outer face meets a reflecting one a prescribed
value lies on the mirror plane, and so does the point one plane in a
relative hook reads there, and P after W projects both, where P before W
would let a prescribed nonzero odd value stand (HISTORY.md, M22 step
4). A relative hook reads the points beside the wall along its normal,
which are held by the same blocks as the wall point, at the same
classes along every other dimension and the open interior along the
normal on each, so the rule ranks their copies as it ranks the wall
point's and they are primaries of the same block. Stages 1 and 2 write
ghosts only and read closed boxes that are final, so the old
invariant, "each reads only interior cells of other blocks", becomes
"each reads only own points of other blocks", with nothing to exclude.
Their target ranges are one symmetric partition per dimension — `1 …
G`, `G+1 … G+N+c`, `G+N+c+1 … N+2G+c` — for every block, at a wall, a
seam, a glue and a coarse-fine face alike. Stage 0's targets are the
pieces of the closed box's boundary, merged into boxes: per
vertex-like dimension the low plane `G+1`, the open interior and the
high plane `G+2 … G+N+1`, or the whole own range, not all interior. Its
transfers are the kernel's copies and restrictions, mirrored, turned or
across a glue as phase 1's are, and keyed as they are with a span per
dimension saying which part of the box is the target rather than the
region beyond it.

What stage 0 costs: in a uniform region it moves exactly the points
half-open phase 1 moved as the first plane of every high region, so the
fill copies the same number of points as before. What is new is a
stage and a message round, and its groups, one launch each on a device.
A periodic uniform mesh has one group per direction to a primary,
`2^v − 1` for `v` vertex-like dimensions, beside phase 1's `3^D − 1`;
outer faces double a direction's groups along each dimension it does
not step in, where a block with no block below writes its whole own
range, `3^v − 2^v` in all. Measured (`GhostSchedule`, `N = 8`, `G = 1`;
stage 0 / phase 1):

| set | periodic, 8, 2 or 1 roots a dimension | 8 roots, outer faces |
|---|---|---|
| vertex, D = 1 | 1 / 2 | 1 / 2 |
| vertex, D = 2 | 3 / 8 | 5 / 8 |
| vertex, D = 3 | 7 / 26 | 19 / 26 |
| face, D = 3 | 1 / 26 | 1 / 26 |
| edge, D = 3 | 3 / 26 | 5 / 26 |

The rule first chosen, the primary first in leaf order, gave 98 groups
for a vertex set in 3D (HISTORY.md, M22 step 2). Across levels stage 0
restricts too, one group per direction, child offset and span, and
copies take a second span where a coarse block's other pieces face finer
blocks (`merged_transfers`). Measured in 3D (`GhostSchedule`, `N = 16`,
`G = 2`, order 4; stage 0 copies + restrictions / phase 1 / phase 2):

| mesh | cell-centered | vertex-centered |
|---|---|---|
| periodic `4³`, one root refined | 0 / 82 / 152 | 37 + 152 / 82 / 152 |
| nested mesh of `bench/nested.jl`, outer faces, four levels | 0 / 63 / 273 | 19 + 61 / 63 / 273 |

and on the first mesh 1 + 8 for a face-centered set, 7 + 40 for an
edge-centered one. Stage 0 stays below phase 1 and phase 2 together on
both; on the small refined patch it is above phase 1 alone, where every
combination of piece and child occurs once.

**Stage 0 is a stage of its own** (Erik's decision, 2026-11-26, on the
numbers below: "yes, for now. revisit this later, after stage 9").
Measured in M22 step 9 on the finished branch (88c9425) against the
half-open baseline 02bf9d1 (step 5's numbers, at 96c24f6, are in
HISTORY.md, with every table):

- on the CPU the closed fill costs what the half-open one did: on
  `bench/nested.jl`'s mesh (232 leaves, `N = 16`, 20 variables, `G = 3`,
  order 6) on Symmetry's EPYC 7543, 602.6 → 608.1 ms at one rank
  (1.009), 0.993 at two, 0.983 at four and 0.944 at 8 ranks of 8
  threads; stage 0 37.6 ms of the 608 at one rank, stage P 7.6;
- on a device it costs more, which is stage 0's own launches: the
  nested mesh at `N = 32` on Fir's H100s 1.107 at one GPU, 1.071
  (staged) and 1.085 (direct) at two, 0.988 and 0.957 at four; the
  uniform mesh on an H200 (`bench/copies.jl`, 26 → 33 groups) 1.17,
  1.25 and 1.29 at `16³`, `32³` and `128³` blocks;
- merging stage 0's restrictions across pieces (step 5's prototype, 56
  groups for 80) changed the fill by 0.997–1.006: nothing, and it was
  not kept.

**(open)** Merging stage 0 into phase 1, every transfer reading
primaries only at the price of target ranges that depend on who is
primary around a block, is to be revisited after step 9's repeated
measurements: what it could recover is the device's 8–12 % on the
nested mesh at one or two GPUs and 18–29 % on a uniform mesh.

**Copies in a state.** Write `U` for the map that imposes the canonical
values; it is a projection, and linear but for a prescribed wall, whose
values do not depend on the state's copies at all.

- *The dynamics are the primaries'.* A right-hand side evaluation
  scatters `u`, fills, and computes `du` from the working array, so it
  sees `U u` only: `du = k(U u)`, and for the linear combinations a
  Runge–Kutta method forms, `d(U u)/dt = U k(U u)`, a closed equation
  for the unified state. Whatever the state holds in the kernel of `U`
  — a secondary's deviation from its primary — is integrated along and
  never read, so it does not feed back, and the dynamics do not depend
  on what an application does with a secondary's `du`. That is what
  was missing in the closed ownership M8 rejected, where each copy was
  read by its own block and the copies drifted with feedback.
- *A secondary does drift.* Same-level copies, whose stencils agree, stay
  equal to rounding. At a coarse-fine face each copy's `du` is its own
  block's stencil applied to unified values: the fine primary's reads a
  prolongated ghost, an error `O(h^p)` that a second difference divides
  by `h²`, and the coarse secondary's is the consistent stencil at the
  coarse spacing, an error `O(h^q)` for a scheme of order `q`. The two
  differ by `O(h^min(q, p−2))` (prolongation order `p`), and the raw
  secondary drifts from its primary linearly in time. Measured on the
  vertex sine wave (TreeWave's, a quarter period, `N = 8, 16, 32`, 1D
  and 2D): orders 0.0, 2.0 and 2.0 at `p = 2, 4, 6` (`q = 2`), the
  drift π/2 in 1D and 2.7 in 2D at `p = 2`, where the fine primary's
  second difference is `1.5 φ″`.
- *What reads a raw state reads the drift*: an error norm,
  `volume_weighted_norm` or `total_mass` of a state, an L∞, a validity
  check or a limiter, output, a checkpoint, a comparison of two states,
  a `scatter!` into a `regrid!` without a fill between. The raw state's
  L2 error carries it (rate 0.54 against 0.97 unified at `p = 2` in 1D).
  An adaptive integrator's error estimate does not see it: on the 2D
  sine wave BS3 took the same steps, 46 and 61 accepted and none
  rejected at tolerances `1e-4` and `1e-6`, raw or unified.
- **Every state an application stores is unified at all times**: every
  copy of a shared point holds the value the fill would give it (Erik's
  decision, 2026-12-01). The rule is kept by construction, in three
  parts:
  1. *Every right-hand side ends with `unify!(du, fs, schedule)`* (the
     tuple form for a state of several sets, the `RotationPair` form for
     a pair). At a prescribed wall (`CellBoundary(g; wall =
     :prescribed)`) the application first writes `du` there, the hook's
     time derivative (zero for constant data), as `CellBoundary` has
     always made those entries its own; `unify!` then makes copies whose
     positions differ in the last bit across a glue one number.
  2. *Every other writer of a state unifies after it writes*: initial
     data after `gather!`, a perturbation, a limiter or projection where
     it wrote (only there, so that a run in which it never fires stays
     bit for bit the run without it), a regrid, a restart from an older
     checkpoint. TreeAMR's own entry points that leave data for a
     `gather!` do this themselves where they hold the schedule:
     `adapt_to_initial_data!` ends with a fill of the final mesh, with
     the hook. `regrid!` does not, since the schedule of the new mesh is
     the caller's to build and building one inside it would double the
     most expensive part of a regrid; the caller's order is regrid,
     rebuild the schedule, fill (or `unify!` the working array where no
     wall is prescribed), `gather!` (*Regridding* below).
  3. *A zero-tolerance check*, `isunified(u, fs, schedule)`, the same as
     `isequal(u, unify!(copy(u), fs, schedule))` without the copy: the
     suite asserts it after every step of short integrations on every
     kind of shared point (`test/unified_tests.jl`), and a production
     run can afford it every chunk. `unified_deviation` gives the
     largest difference instead.

  *Why it is exact.* An explicit Runge–Kutta step and a linear
  multistep step form pointwise linear combinations of states and `du`,
  the same operations at every copy, so copies equal in `u` and in every
  `du` stay equal bit for bit. `unify!` is linear — a copy, an
  injection or restriction, a parity projection, a mean — and
  idempotent, which the suite asserts; and a right-hand side reads only
  the unified working array, so unifying `du` gives the trajectory that
  settling the state at the end would, to rounding, and changes only the
  copies nobody should read. An implicit stage whose solve couples
  points keeps the copies equal too, or unifies after it.

  *Why.* The earlier rule, that a reader settles a state before reading
  it, is a convention nothing enforces, and it failed downstream: on a
  refined brick with a black hole the copies of `du` at a coarse-fine
  face differ by the size of `du` itself, and every raw read of `u` saw
  coarse copies drifted by the coarse grid's truncation error
  ([HISTORY.md](HISTORY.md#m22--closed-blocks) has the evidence and the
  rule this replaces).

  *What it costs*, `unify!(du)` against the rest of a right-hand side
  (`bench/stepping.jl`, `BENCH_UNIFY`; TreeGeneralizedHarmonic's
  against one ghost fill and its kernel, at four threads):

  | mesh (3D vertex, `N = 16`) | blocks | variables | threads | fill + kernel | `unify!(du)` | share | of an RK4 step |
  |---|---|---|---|---|---|---|---|
  | uniform periodic brick | 64 | 2 | 1 / 4 | 5.58 / 2.80 ms | 0.27 / 0.20 ms | 4.8 / 7.3 % | 4.0 / 6.0 % |
  | uniform periodic brick | 64 | 20 | 1 / 4 | 58.1 / 25.1 ms | 4.83 / 2.38 ms | 8.3 / 9.5 % | 7.4 / 7.5 % |
  | refined brick, two levels | 120 | 2 | 1 / 4 | 12.7 / 6.09 ms | 0.55 / 0.46 ms | 4.3 / 7.6 % | 3.8 / 6.5 % |
  | refined brick, two levels | 120 | 20 | 1 / 4 | 124.7 / 54.0 ms | 12.9 / 4.72 ms | 10.3 / 8.7 % | 9.2 / 7.1 % |
  | seven-patch ball, interpolated glues | 56 | 2 | 1 / 4 | 56.0 / 16.5 ms | 1.31 / 0.64 ms | 2.3 / 3.9 % | 2.2 / 3.8 % |
  | seven-patch ball, interpolated glues | 56 | 20 | 1 / 4 | 498 / 156 ms | 18.8 / 5.99 ms | 3.8 / 3.8 % | 3.7 / 3.4 % |
  | TreeGeneralizedHarmonic: thirteen-patch ball, `N = 8` | | 20 | 4 | 68 ms | 1.2 ms | 1.8 % | |
  | TreeGeneralizedHarmonic: thirteen-patch ball, `N = 16` | | 20 | 4 | 201 ms | 6.6 ms | 3.3 % | |
  | TreeGeneralizedHarmonic: refined brick with a hole | | 20 | 4 | 29.5 ms | 0.6 ms | 2.0 % | |

  TreeAMR's rows are on the laptop (12 CPUs), best of 10,
  `TREEAMR_BENCH_UNIFY=1 TREEAMR_BENCH_N=16 TREEAMR_BENCH_REPS=10 julia
  -t 1 --project=test bench/stepping.jl` and the same at `-t 4`; "of an
  RK4 step" is four `unify!(du)` against IMEXRungeKutta's RK4 by owner
  with them.

  It touches the face planes only, where a fill moves `G` ghost layers
  and prolongates. Against TreeAMR's test right-hand side, a five-point
  Laplacian that costs less than the fill, the share is the largest it
  gets, up to a tenth on a brick, where a periodic wrap's copies are
  shared points too; against a real application's kernel it is a few
  percent.
- *`unify!`* applies `U` to a state-shaped vector — `u`, or `du` at the
  end of a right-hand side — with copies, injections, the parity
  projection and the kinked glue's mean, and with one message round of
  face planes over a distributed forest: `unify!(v, fs, schedule)`. The
  fill never trusts the state: `fill_ghosts!` unifies the working array
  on every call. A prescribed wall's entries are the application's to
  write (zero, or the hook's time derivative), since `unify!` runs no
  hook. On a field set's working array it is `unify!(fs, schedule)`,
  stages A, P and 0 alone, which is what a flux set needs (*Across
  levels* below). It is idempotent: on a unified vector it changes no
  bit, which the zero-tolerance check needs and the suite asserts on
  every kind of shared point.
- *Exactly or to rounding.* Where every copy of a point is one value —
  a copy, an injection along a vertex-like dimension, a parity
  projection, a glue's mean, a seam's turn — the state stays unified
  bit for bit. Where a coarse copy is the restriction of fine values
  along a cell-like dimension (a face-centered set at a coarse-fine
  face), `R(u + dt k)` and `R(u) + dt R(k)` round differently, and the
  coarse copy stays its fine primaries' restriction to rounding only:
  0.4–0.7 ulp of `u` over 40 RK4 steps of a face-centered set on the
  refined brick, integrated along and never read. A check there is
  `unified_deviation` against a few ulp, not `isunified`.

**Walls.** A reflecting face mirrors the ghosts about the wall plane,
`j* = 2(G+1) − j` below and `2(G+N+1) − j` above, and the wall is the
block's own on both sides: an even variable is evolved there by a
stencil whose two halves are images, and stage P sets an odd one to
zero. An outflow face clamps every ghost row to the wall row on both
sides. An outer face is rule 5. Every wall is symmetric.

**Stage P** writes the primary pieces of a block's closed box that lie on
a reflecting wall plane, each variable times `∏_d (1 + σ_d)/2` over the
reflecting walls the piece lies on — zero for a variable odd across any
of them, the value itself otherwise, a product since the mirrors commute
— through the column of that projection in the set's tables
(`MapTables`). Its transfers copy a block's own points onto
themselves: local, no message, disjoint targets, each reading only
itself; an even variable is multiplied by one, which keeps its bits, and
an odd one becomes `+0` (*The factor path writes `+0`* under
[Distributed meshes](#distributed-meshes)). A piece whose
variables are all even there gets no transfer, so a set of even variables
has no stage P (the schedule takes the set's parities and refuses a set
with others). A wall point is no copy of anything — no block lies across
the wall — so it stays a primary of its block, for the mask and the
reductions alike. Where the wall meets a coarse-fine line the fine copy
is the primary, which P writes and stage 0 injects into the coarse one;
at an edge shared by two blocks the class rule picks one. `unify!` runs
stage P on a field set and, shifted, on a state; a `UnifySchedule` holds
it too, so a flux normal to the wall, odd across it, is zero there.
Measured (`GhostSchedule`, 3D vertex set of three variables, `N = 16`,
`G = 2`, a reflecting `4³` box): no stage P group for even variables, 56
for a vector (one variable odd a dimension); stage 0 as the outer box's,
19 + 0 uniform and 19 + 61 with one corner refined; the build 5.3 and
7.2 ms against 5.3 and 6.9 ms (laptop). Across a glue the set is
interpolated at, every patch's copy of a point is a primary of its own,
which stage 0 does not reach from another patch, so stage P projects
each patch's copy, with the primary bits stage 0's search decides
(`acrossglue = false`): projecting only the lowest patch's let stage A
average a zero with unprojected copies, halving an odd variable on a
mirror plane at every fill instead of zeroing it, and `unify!` was not
idempotent ([HISTORY.md](HISTORY.md#m22--closed-blocks)).

**Across levels.**

- *Copies across levels.* `piece_copies(forest, j, sub, c)` lists the
  copies of a **sub-piece** of a block's closed box on the block's level
  and on a finer one; a coarser copy never wins and is left out. A
  sub-piece divides a piece where finer sources divide it: along a
  vertex-like dimension 0 the low plane, 1 the lower open half, 2 the
  mid-plane, 3 the upper open half, 4 the high plane; along a cell-like
  one 1 and 3, the halves. A finer copy is the child across a step whose
  half holds the sub-piece; at the mid-plane both children, the lower at
  its high plane, so the rule — finest level, then greatest class tuple
  — makes **the lower child the mid-plane's primary**. Every point has
  one primary: a hanging node of a fine face is held by fine blocks only,
  a coincident point by fine and coarse ones, the fine copy winning, and
  a coarse face value along a cell-like dimension, which no fine point
  coincides with, is secondary to the fine cells about it.
- *The mask keeps one bit a piece.* What is uniform along a piece is
  whether the block's copy is the primary, not which blocks hold its
  points: under 2:1 balance, counting edges and corners, the blocks
  across a face, edge or corner of a block are one block of its level or
  coarser, or finer blocks tiling the whole of what they share with it,
  so either every point of a piece has a finer copy, and it is
  secondary, or none has, and its same-level copies decide it as on one
  level. `primary_bits` decides each piece at one sub-piece.
- *Stage 0 restricts.* A secondary sub-piece whose primary is finer
  takes the set's restriction of it (`unify_stencil`, over
  `restrict_stencil_over` with the target's span): injection along a
  vertex-like dimension, the restriction stencil along a cell-like one,
  its window inside the fine block's own cells. The key is `:restrict`,
  the direction to the finer block's parent node and its child offset.
  It reads a piece of the fine primary block, which is primary along the
  whole piece, so stage 0 still reads primaries only and writes each
  secondary once, as one stage.
- *Merging* is decided in one function, `merged_transfers`: copies over
  their bounding box where they fill it, piece by piece where a coarse
  block's copies do not; restrictions only within one piece of the
  target, one transfer a child, so that their spans do not depend on
  what lies around the piece. The span codes count the five sub-classes.
- *The ghost stages on the symmetric partition.* A halved own range of a
  vertex-like dimension is `G+1 … G+1+N/2` for the lower child, the
  mid-plane included, and `G+2+N/2 … G+N+1` for the upper, the same
  choice as stage 0's, so that the keys stay regular. A restriction into
  a coarse ghost reads fine own points, final after stage 0; a
  prolongation into a fine ghost reads coarse own points and ghosts an
  earlier stage wrote, which `stage_groups` sees from the stencils as
  before. Prolongation writes ghosts only. The invariant is `N ≥ 2G`
  (*Invariant* under [Centerings](#centerings)).
- *Every stored copy of a point takes the value of the finest level
  holding it*, ghosts included. Along a tangential vertex-like dimension
  a ghost region spans the block's closed range, so its face-plane rows
  lie on the extension of the block's face planes, where a block across
  `δ ± e_d` (in 3D also `δ ± e_d ± e_d′`) may hold them as own points.
  Where the neighbour across `δ` is coarser and such a block is on the
  target's level — at a concave edge or corner of a refined region —
  those rows are a phase-1 copy from it, direction `δ` plus the step and
  span the piece, and the prolongation keeps the rest, as spans
  (`ghost_plane_parts`, `prolong_stencil_over`); otherwise a prolongated
  row would hold the coarse interpolant where the level's own value
  exists, two blocks of one level would store two values for one point,
  and a stencil pass and `unify!` would break mirror symmetry. Where the
  block sits inside the coarse neighbour along `d` the block across is
  the coarse block itself and nothing splits; none is finer than the
  target, which would face the coarse neighbour across two levels, and
  the build refuses that as a bug. Mirrored ghosts split the same way
  through `δ′`. A ghost key keeps `-1` along the dimensions its direction
  leaves by, so a key with a span along every dimension is stage 0's (or
  stage P's), `isunify`.
- *The interface restriction is `unify!`.* `UnifySchedule(fs)` holds
  stage 0 alone, takes no `Operators` and restricts by the exact
  two-cell average ([Conservation at coarse-fine
  faces](#conservation-at-coarse-fine-faces)).
- *Stage W across levels.* Where a coarse and a fine block share an outer
  wall, the wall's primary at the coarse-fine line is the fine copy, which
  stage W writes and stage 0 injects into the coarse one. The relative
  hook's point one plane in lies on the same faces of the block but the
  wall, so the same finer and same-level blocks hold it: it is a primary
  of the same block whenever the wall point is, even where a coarse copy
  drops out at a hanging node.

**Seams.** The axis map reverses a stored index as `len + 1 − k`, which
carries an own range onto an own range, so every seam region, a half
turn's slab included, has the ordinary partition, and `N ≥ 2G` is the
invariant there as elsewhere. A seam point's copies are an **orbit** —
on a quarter turn's two faces `(0, y)` and `(y, 0)`, on a half turn's
one face `(0, y)` and `(0, lo + hi − y)` — and they are one number
through the turn (rule 2):

- *The primary* is decided by `piece_primary` from the copies
  `piece_copies` lists across the seam, each with its orientation, its
  class taken back into its own block's frame (`real_classes`), and the
  real position of the point there (`real_position`): the finest level
  holding any member first, then the member at the lexicographically
  greatest real position, `d1` first, then the class rule in the real
  frame. Off the seam every copy is at one position, so the second step
  decides nothing; on it, it picks the `d2` face of a quarter turn and
  the upper half of a half turn's. The rule asks for no index and no
  frame, so every block holding a point, and every rank, decides alike.
  It only moves rounding: the two members are computed from stencils
  that are each other's images, so a covariant right-hand side evolves
  them alike to rounding, and the choice says which of the two is kept.
  Stage 0's transfers across the seam carry the orientation, so the
  kernel reads them through the axis map and their column's variables
  and factor,
  as every turned transfer does, and `ghost_plane_parts` copies a
  turned diagonal the same way.
- *What a reduced domain promises against its full one.* A quadrant,
  bitant, half-turn domain or octant and the full box it stands for have
  the same positions bit for bit wherever zero is on both grids
  (*Positions* under [Centerings](#centerings)), and the same values to
  rounding only: the reduced domain makes its seam's (or wall's) copies
  of a point one number, through the turn or the mirror exactly, where
  the full box holds independent values at `p` and its image, which a
  data or a right-hand side that is symmetric only to rounding leaves
  apart. The reduced domain is the symmetric one of the two. Measured on
  TreeGeneralizedHarmonic's spinning hole on the rotating quadrant
  against its box (M22 step 10b): the first difference appears at the
  first fill, on the seam planes only, 136–610 ulps — the analytic
  background's own quarter-turn asymmetry, which half-open ownership
  kept because it evolved both seam planes side by side — and a moving
  layer's centred time difference amplifies it to `4.65e−9` after
  sixteen steps (`1.3e−10` on 0.2.12), at rest `8.1e−13` (`4.3e−14`);
  the axis and the points off the seam agree as well as or better than
  on 0.2.12, and the mirrored quadrant and bitant, whose walls were
  already owned planes, agree to `5e−14`.
- *A limitation: copies equal to rounding where the plane is
  cell-like.* A set cell-like in both plane dimensions but vertex-like
  across them — in 3D the face set normal to the axis, `(:cell, :cell,
  :vertex)` — has its seam copies one number only to rounding, at most
  16 ulp of the data in `seam_tests.jl`, not bit for bit: where its
  primary is finer, stage 0 restricts across the seam with the
  restriction stencil along the cell-like plane dimensions, and the turn
  reverses one of them, so the turned copy sums the same window in the
  reverse order. A set vertex-like in the plane injects and agrees bit
  for bit. Making it exact would need the restriction to sum in an order
  that does not depend on the axis direction (pairwise from the window's
  ends); nothing reads the difference, which stays at rounding and does
  not grow, so it is left.
- *The axis* is its own image (rule 3): each variable there becomes the
  mean of its images under the orbit's powers of the set's map, `¼ Σ_r
  Qʳ u` for a quarter turn, `½ (u + Q u)` for a half turn, summed in
  pairs a half turn apart, `(t₀ + t₂) + (t₁ + t₃)`, so that a component
  the half turn negates cancels exactly and the projection is
  idempotent bit for bit. A scalar is untouched, a turned vector's
  in-plane components vanish, and a tensor's are averaged. It runs in
  stage P after the mirror's projection, which it commutes with, on the
  axis points the schedule records (`axis_points`: the primaries of the
  axis pieces of a set vertex-like in both plane dimensions, each with
  its orbit as members of a `MeanPoints`), reading the set's map at fill
  time, so a schedule is tied to no map; it is not launched for a set
  whose map turns nothing. Its kernel, shared with stage A (*Glues*
  below), is the one of the fill that is not `transfer_kernel!` ("One
  kernel for every transfer" under [Code structure](#code-structure)): a
  variable there is written from several, which an in-place transfer
  would race on, so it gathers into a buffer, `nvars × n`, kept with its
  points (`MeanPoints.buffer`) and grown when a set needs more, and
  writes back, behind a barrier, so that a forest without an axis
  compiles none of it. Sharing it changed no bit of step 7's axis.
- *Counting*. With the trapezoid's weights a seam point is half on each
  of its faces, and its orbit's halves make one point, so
  `volume_weighted_norm` and `total_mass` need no seam mask: a
  quadrant's `total_mass` is a quarter of the full plane's, a half
  plane's a half, and the normalized norm is the full plane's, as the
  bitant's was under a mirror. A sum or a count with `primaries = true`
  takes each orbit once, the independent values: a quadrant of a `(2n +
  1)²` grid of nodes holds `n² + n + 1` orbits, the `(n + 1)²` nodes less
  the `n` of one face, the axis counted once.
- *Pairs*. A set whose layout is not symmetric in the plane and is
  vertex-like along `d1` or `d2` has its seam plane's copies in its
  partner, `F_{d1}(0, y) = −F_{d2}(y, 0)`, and the orbit rule may make
  the partner's copy the primary. So such a set is filled, unified and
  regridded only as a `RotationPair` (`seam_partnered`), its stage 0 of
  odd orientation reading the partner through the pair's tables; a flux
  with `G = 0` included, which before closed blocks needed no partner.
  The fill, `unify!` and the lockstep helpers run stage P of both members
  before stage 0 of either: a member's seam copies on a reflecting wall
  plane read the partner's primaries there, which must be projected
  first, or the result would depend on which member is `a`.
  A member's mask marks its own primaries, so a sum over one member
  alone with `primaries = true` leaves out its seam plane where the
  partner holds the primary, and the two members' sums together count
  each orbit once.

**Glues.** A glue that copies carries a closed range onto a closed
range whatever it reverses and whichever faces it joins, so the two
ownership refusals of `check_glue_layout` are gone, and a turn need not
join a low face to a low face.

- *Copies across a glue that copies.* `piece_copies` finds a point's
  copies across a glued face as across a seam, in the asking block's
  virtual frame, and takes each one's class and position into the patch
  across by the glue's map (`real_classes`, `real_position` with the
  crossing). Among the finest copies the lowest patch's wins (rule 2):
  positions of two patches do not compare, and the lowest patch is what
  M20's fold counted. A copy or a restriction across a glue is keyed as
  a seam's is, its direction and child offset in the virtual frame.
- *The key carries the map, not the glue.* `GroupKey.axes` is the
  glue's axis map, a signed permutation coded by `axes_code` (its rank
  among the `D!` permutations times `2^D`, plus the flips; the identity
  0, at most 47 in 3D), where it held the slot of the glue's table
  entry. A copy or a restriction needs nothing else of the glue, so
  transfers across every glue with one map share a group and a launch,
  and the key does not grow with the number of patches: the seven-patch
  ball's table has 36 entries (18 glues, each in both directions) and
  the thirteen-patch ball's 72, with 13 distinct maps on each, and a
  multi-block forest of M21 has hundreds of entries, where a slot would
  overflow an `Int8` and a code cannot.
  The neighbor search's `Crossing` keeps the slot, as an `Int32`, which
  is what finds the leaf across and its map. A kinked glue's
  interpolation is per glue entry, and is kept in its `GluePlan`.
- *A kinked glue* is "Closed blocks across a kinked glue" under
  [Finite differences across a glue](#finite-differences-across-a-glue):
  stage A, the means of the within-patch primaries, in the kernel the
  seam's axis runs in.
- *Limitations*, both kept from M17 and M20, the second lifted by M21
  at a turn's axis and where four patches of a cut brick meet
  (*The corner at an axis* under
  [Symmetries on patches](#symmetries-on-patches)): **no refinement boundary at a kinked glue**,
  since the interpolation and stage A's members would then span two
  levels; and **no patch corner for a set that copies**, a region beyond
  two glued faces at once, and, for a set vertex-like along both
  dimensions there, the points of the corner line, whose copies on the
  patch across the corner one glue at a time does not reach
  (`check_patch_corners`). A kinked glue reaches them by position, and a
  set that needs patch corners is interpolated across its glues.
  Against half-open ownership (02bf9d1) this refuses, at a corner of
  two low faces, a set vertex-like along both dimensions with `G = 0`
  along either, `G = (0, 0)`, `(0, 1)` or `(1, 0)`, which filled; and it
  fills, at a corner of two high faces, a set vertex-like along one
  dimension with no ghosts along it, `(:vertex, :cell)` with `G = (0,
  1)` or `(:cell, :vertex)` with `G = (1, 0)`, which was refused. No
  test, TreeMultiPatch or downstream builds a schedule for any of them
  (HISTORY.md, M22 step 8's review).

**Regridding.** A transfer's target is the new block's closed box: a
created fine block's `G+1 … G+N+1` prolongated from its parent, a
coarsened block's closed halves restricted from its children, the
mid-plane from the lower child as in the fill (`target_range`), by
injection from the children's own even points along a vertex-like
dimension. A restriction reads a child's own points only, so it never
mirrors, and `mirror_restriction`'s closed-half rule does not arise. A
created block takes its face planes from its parent or children, and two
created blocks agree on a common plane bit for bit, bounded or not, from
different parents too, because the fill before the transfer gives every
stored copy of a point the value of the finest level holding it, own or
ghost, so both parents read the same values on the plane and along it
through the same weights; a created fine block beside a kept coarser
one is the finer, so the primary; a created coarse block beside a kept finer
one has the secondary. A created fine block beside a *kept* fine one
does not agree: at the hanging nodes of their common plane the kept
block holds evolved values and the created one interpolated ones, and
where the created block is the lower its copy is the primary, which
stage 0 would carry over the evolved one. So `regrid!` runs a second
stage after the transfer (`REGRID_KEPT_TAG`, `regrid_kept_pairs`):
wherever a kept block holds a point at the finest level holding it,
every created copy there takes the kept block's value, a same-level copy over stage
0's spans, read from the old storage as the transfer reads it. Its
targets are disjoint sub-pieces, each from one source. A created
block's pairs depend on it and the tree alone, so each rank classifies
only its candidates (`kept_candidates`): the new blocks it stores, and
the new blocks sharing a point with a kept block it stored, whose pairs
it may send; sender and receiver find the same transfers. A created
block without a kept neighbour on its level is skipped before its
sub-pieces. Measured on the laptop (3D vertex, `N = 16`, a slab of an
eighth of the blocks refined, or moved by one root), the slowest rank's
classification takes 1.0–1.1 ms at 512 → 960 leaves and 6.8–7.6 ms at
4096 → 7680 over 8 ranks, 0.2 and 1.4–1.5 ms over 64, against 3–5 ms
and 30–39 ms for one rank classifying every created block. Its
precondition, an old storage in which every copy at a level is equal
and a coarse copy is its fine primary's restriction, is `regrid!`'s own:
it fills every set it moves before the transfer, and the fill's stage 0
makes it so; a set whose copies drifted is unified then, never moved as
it is. `regrid!` runs none of stages W, P and 0 after the transfer,
which would build a second stage 0 per regrid beside the schedule the
caller rebuilds anyway, and could not write a prescribed wall without
the new schedule's stage W: the first `fill_ghosts!` with the rebuilt
schedule does, so the order is regrid, rebuild the schedule, fill (or
`unify!` the working array where no hook prescribes a wall), then
`gather!`, and the state gathered is unified, as every stored state
must be (*Copies in a state* above; `test/unified_tests.jl` checks the
recipe). A `gather!` before that takes the copies as the transfer left
them: equal on one level, a coarse copy its fine primary's restriction
only to the operators' order along a cell-like dimension (exactly along
a vertex-like one), an odd variable on a reflecting wall zero, and a
prescribed wall's points of a refined block interpolated, not the
hook's. For a vertex-centered set with no prescribed wall that is
already unified (the suite's 1D–3D refinement of a periodic brick:
`isunified` true straight after `regrid!`), but nothing promises it.
The initial-data cycle, `adapt_to_initial_data!`, does hold its
schedule, and ends with a fill of the final mesh with the hook, so a
`gather!` after it is unified. Flagging sweeps
the closed box, so a point on a face fires in every block holding it,
and along a vertex-like dimension `firing_boxes` reports the cells
touching the firing nodes, `max(1, lo − 1) … min(N, hi)`: flag boxes
stay in cell indices `1:N`, the buffer's reach test is unchanged, and
the image of a firing pattern under a mirror gives the image of its box,
which a clamp of node `N + 1` to cell `N` would not.

**Norms and reductions.** A volume-weighted reduction over a
vertex-like dimension takes the trapezoid's weights within each block:
½ at `I = 1` and at `I = N + 1`, 1 between, a product over the
dimensions. Summed over the blocks every shared point then has its
weight in the composite rule — two halves on an interior plane, a half
at a wall, the fine and the coarse block's shares at a coarse-fine
face — so `volume_weighted_norm` and `total_mass` need no mask and no
topology, a constant is its own norm, and a domain cut by a mirror
plane has exactly its share. `block_mapreduce`, `block_fold` and
`mesh_mapreduce` visit every own point, which is right as it stands for
`max`, `min` and their like; a sum or a count that must take each point
once asks for the primaries only.

**The primary mask** says which copies are primaries: one bit per piece
of a block's closed box — along each vertex-like dimension its low
plane, its open interior or its high plane, `3^D` pieces a block. One
bit is enough because whether a block's copy is the primary is the same
along a whole piece, though which blocks hold its points is not: under
2:1 balance the blocks across a face, edge or corner are one block, or
finer blocks tiling all of it (*Across levels*), and a glue
joins a whole face to a whole face. It is
built from the forest's topology and the centering once per generation
and kept in the field set, on its backend; it is also what the schedule
builds stage 0 from, and at a kinked glue it marks the copy of the
lowest patch. It has two uses, and they are the same query:

- *A reduction that takes each point once.* `block_mapreduce`,
  `block_fold` and `mesh_mapreduce` test it at each point when asked
  to. The keyword `primaries` is required for a set with a vertex-like
  dimension and has no default, since a sum that silently counts a plane
  twice is the mistake to prevent.
- *A right-hand side that skips the secondaries.* A kernel asks
  `isprimary(mask, I…, b)` and returns early; the application passes
  the mask as it passes any argument. The entries of `du` it leaves are
  then not defined until the `unify!(du, …)` every right-hand side ends
  with gives every secondary its primary's value.

**`map_blocks!` computes at every own point**, every copy; skipping the
secondaries is the caller's choice through the mask, not a default, and
has no keyword of its own (Erik's decision, 2026-11-26: "no skipping by
default"). Measured in M22 step 9 with `bench/rhs.jl`, a 20-variable
right-hand side of 540 ns a point on Symmetry's AMD node, at 88c9425:
skipping saves 3–10 % on the CPU (one thread: every point 542.4 ns a
point against 479.0–487.7 launched over the primaries, then `unify!`,
on the uniform mesh at `N = 16`; 541.9 against 497.5–511.4 on the
nested one; 8 threads 70.8 against 64.8–65.1 uniform, and 70.9 against
67.6, or 82.3 over the primaries, nested) and loses on an H200 in most
cases (uniform `N = 16` 0.540 against 0.607–0.615 ns, nested `N = 16`
0.558 against 1.006–1.212), where `unify!` costs more than the skipped
points save; `unify!` alone is 3–6 % of the every-point form at one
thread, 6–10 % at eight, 10–23 % on the H200 and 89 % on the small
nested mesh there.

**Stage 0, the mask and the hook.** The implementation's parts, by name:

- *The unify transfer's key.* Stage 0's transfers are copies keyed by
  `GroupKey.span`, per dimension a span `lo:hi` of the target's piece
  classes — 0 the low face plane, 1 the open interior (always, along a
  cell-like dimension), 2 the high face plane — coded `8lo + hi`
  (`span_code`), and `-1` everywhere for any other transfer: a flag
  alone would not say what a dimension with `δ_d = 0` writes. The classes
  are counted in sub-classes, five along a vertex-like dimension (*Across
  levels*, above), so on one level the spans that occur are `0:0` (the
  low plane, from the block below), `1:4` (the open interior and the high
  plane) and `0:4` (the whole own range, with no block below) along a
  vertex-like dimension and `1:3` along a cell-like one. The secondaries
  of a target with one source block and direction merge into one
  transfer where they form a box (`merged_transfers`), which on one level
  they always do; pieces that do not form a box stay one transfer each.
  The span is in `keyorder`, so the message layout needs nothing more.
- *Stage 0* has tag `UNIFY_TAG = 0`, before phase 1, in a schedule of a
  layout with a vertex-like dimension (`schedule.unify`; a cell or
  element schedule has no such stage and is unchanged). `stage_groups`
  runs it and phase 1 alone, in front (`phase1group`).
- *The primary* of a piece is decided by `piece_copies`, which lists
  every copy with its level, leaf, class, direction, patch and position,
  and `piece_primary`, the minimum of `(−level, patch, −position,
  −class)`, the tuples compared dimension 1 first (rule 2 below);
  `primary_bits` packs a block's `3^D` decisions, the mask's, which the
  search for stage 0's transfers decides on the way. On one level the
  copies of a piece are its own and one across each nonempty set of the faces it lies on
  that have a block across, the class flipped from 0 to 2 along each
  step, so the classes tell them apart and the greatest is the copy high
  along every shared dimension: the direction from a secondary to its
  primary is `−1` where its class is the low plane and a block lies
  below, `0` elsewhere, never `+1`. The rule asks for no index, so every
  rank decides alike by construction (`closed_tests.jl` checks it over
  simulated ranks), and a block's secondaries have at most `2^v − 1`
  directions, `v` the number of vertex-like dimensions. Copies on a finer
  level are *Across levels* above, across a seam *Seams* and across a
  glue *Glues*.
- *The mask* is `PrimaryMask` (`pieces`, one `UInt32` per local block,
  `N`, the staggers), built by `primary_mask(fs)` once per forest
  generation and kept in the field set on its backend; `isprimary(mask,
  i1, …, iD, b)` takes `map_blocks!`'s index.
- *`unify!`* on a field set runs stage 0 alone; on a state-shaped vector
  it runs `schedule.stateunify`, stage 0's transfers with every stencil
  moved down by `G`, since a state has no ghosts: the same kernels, its
  own buffers, one message round over a distributed forest.
- *The hook.* Every outer-face region is the `G` ghosts beyond the wall;
  the relative hook clamps onto the wall on both sides. `CellBoundary(g;
  wall = :prescribed)` (any form: plain, `AllVariables`, `WithPatch`,
  `Relative`; `boundary_by_coordinates` forwards it) prescribes the wall
  too: stage W writes the wall's primary pieces (`BoundaryPlan.walls`)
  before stage 0, the relative form from the point one plane in, a
  primary of the same block. `:evolved` is the default because the wall
  is in the state.
- *A set without ghosts* along a vertex-like dimension (a flux, `G = 0`)
  has no hook region there: its wall is its own, and its fill is stage 0
  alone.

**Invariants.** The high exchange region is `G` points, as the low one
is, so its condition is `N ≥ 2G` in every dimension, and nothing else
needs more along a stagger (the derivation, stencil by stencil, is the
*Invariant* under [Centerings](#centerings)). Point-value prolongation
still reads `p/2 − 1` planes past the face, `G ≥ p/2 − 1`.

**Elsewhere in the package.**

- `map_blocks!` launches over the own range, the closed box;
  `interiorview` is the closed box; `staggers` gives an application's own
  loops the `c_d` of each dimension.
- `interpolate!`'s window is clamped into the block's stored array,
  which a vertex-like dimension's `G | N + 1 | G` makes symmetric under
  reversal, so a centered window near a high face is the mirror image of
  one near a low face, and mirror-symmetric data interpolates to one
  value at a point and its image, to rounding (`interpolate_tests.jl`).
  An odd number of points sits half a node low by design. A point
  exactly on a face, edge or corner held by blocks of two levels is
  read from the finest block holding it in its closed box, as rule 1
  says, so a point and its image are read on one level; among blocks of
  one level, whose copies a fill makes one number, the half-open rule
  of `locate_point` picks the upper one. Seams and glues are not
  searched: a point is read in the patch whose box holds it.
- **The interface restriction is `unify!`**
  ([Conservation at coarse-fine faces](#conservation-at-coarse-fine-faces)):
  `unify!(flux, s)` with `s = UnifySchedule(flux)`, which holds stages
  A, P and 0 alone and takes no `Operators`; a `GhostSchedule` holds the
  same stages built with its operators' restriction, and `unify!` takes
  either.
- Downstream, every application sizes its state by `N .+ staggers(fs)`
  and forms its kernels' positions through `nodeposition`; a checkpoint
  stores `(N+c_1, …, N+c_D, nvars, nblocks)` under a format feature of
  its own, `closed_blocks`, and refuses a file of half-open blocks,
  saying why ([Checkpoint and restart](#checkpoint-and-restart); the
  [migration note](docs/src/migration.md) lists every change).
- Symmetries on patches (M21) need no shifted slab at a glued axis and
  no low-to-low rule for a turn. A turn
  written as a glue entry needs a variable map on the entry, which the
  copy and stage A's kernel would read through the set's tables as a
  seam's turn; the
  primary's rule already decides a patch glued to itself by position
  (M21, [Symmetries on patches](#symmetries-on-patches)).

The names of the half-open code are gone, not renamed: M20's appendix
(`AppendixArray`, `isowned`, `hasappendix`, `corelength`,
`appendix_entries`, `FoldMask`, and the `appendix` keywords of
`statearray` and `map_blocks!`, which are refused, saying why) is
replaced by the closed box and the primary mask, `InterfaceSchedule`
and `restrict_interfaces!` by `UnifySchedule` and `unify!`, and the
`walls` of `FieldSet` and the schedule by symmetric walls.

### Tree structure

The domain is a **forest**: a brick of `M_1 × ... × M_D` root blocks,
each the root of an octree (a single root, all `M_i = 1`, is the
simplest case). This admits non-cubic rectangular domains. Morton keys
carry the root index; neighbor finding across root boundaries is
arithmetic on the brick. A forest may instead be several such bricks,
**patches**, glued at their faces (M17, below). Refinement is
**all-or-nothing**: a block is either a leaf or is fully refined into
exactly `2^D` children of half the spacing.

- **Leaf-only data.** Only leaves carry data; the leaves tile the domain
  exactly, with no overlapping coarse data underneath refined regions.
  There is never a question of which copy of a region is valid.
- **Linear octree.** The tree is represented as a sorted flat array of
  **Morton keys** (level + interleaved coordinate bits), one per leaf —
  the p4est/Dendro model. No pointers: neighbor finding is key arithmetic
  plus binary search; refinement replaces a key by its `2^D` children;
  coarsening replaces `2^D` sibling keys by their parent; MPI
  partitioning is splitting the sorted curve into contiguous ranges.
- **2:1 balance** is enforced across faces, edges, and corners. Every
  ghost region then touches at most one level up or down, which bounds
  the ghost-filling cases and prolongation stencils.

**Key encoding**: a key is an `isbits` struct — root index
(`Int32`), level (`Int8`), and per-dimension coordinates
(`NTuple{D, UInt32}`, the block's integer position at its own level).
Curve order is root index first, then Morton order, with the bit
interleaving computed on the fly during comparison — no packed-integer
format, and no practical depth limit (32 levels). The curve is plain
Morton.

**Neighbor asymmetry**: neighbor finding is not
symmetric under reversing the direction when levels differ — a coarse
block found across a fine block's corner also spans the face beyond it,
so the reversed direction from the coarse side points elsewhere. Exact
reciprocity holds only between same-level neighbors; adjacency is always
mutually discoverable, just not necessarily across the opposite
direction. Under periodicity two blocks can additionally be adjacent in
several directions at once (a single periodic root abuts both of its own
faces). Ghost filling must therefore be formulated as each block asking
for its own ghost sources — never as reversing a neighbor lookup.

**Across a glued face** (M17, "A multi-patch forest" under
[Domain and boundaries](#domain-and-boundaries)). A forest of patches
numbers its roots flat and ascending, through patch 1, then patch 2, and
so on, each patch's roots as a brick's are, so the curve, the leaf
array, `check_leaves`' walk and the partition run over all of them
unchanged, and `patch(forest, k)` is a `searchsortedlast` on the
patches' first roots. `neighbor_anchor` takes one type test on the
connectivity: a brick goes on through `stepped_node`, the seam's
arithmetic and the periodic wrap exactly as before, and a forest of
patches through `glued_anchor`. That takes the step in the patch's own
level coordinates. A step that stays in the patch lands where it lands;
one that leaves it through exactly one face, and that face is glued,
crosses by the glue entry's affine map (`GlueEntry`: axis `a` there is
axis `perm[a]` here, reversed where `flip[a]`, shifted by `offset[a]`
roots, scaled to the level) and is checked against the bounds of the
patch across, since a tangential component may leave that one too. A
step out through an unglued face, or through two faces or more at once,
finds nothing: the same "no neighbor" an outer face gives on a brick,
so nothing downstream of the search meets a new case, and a **patch
corner** — where three or more patches meet and no one block lies
across — is told from an outer face where it matters, at schedule build
("Glued faces" under [Ghost filling](#ghost-filling)). The search returns a
`Crossing` with the keys, two `Int8`s: `turns`, a seam's quarter turns
(the `r` of "Rotating seams"), and `glue`, the index of the glued face
in the forest's table, 0 off a glue. An index, not the axis map,
because two patches glued by the identity still differ from one brick:
conformity holds across the glue. The callers that need the map look it
up (`glue_axes`), and `real_direction` and `virtual_offset` have forms
taking it, so the finer search across a glue and a restriction's child
offset go through the virtual frame as across a seam. The asymmetry
above holds across a glue as anywhere: each block asks for its own
sources.

### Domain and boundaries

The root brick maps to a rectangular physical domain: root block
`(i_1, ..., i_D)` covers the corresponding sub-box of the user-given
physical extents. Blocks are cubes (isotropic spacing), so the brick
dimensions must match the domain's aspect ratio. Boundary behavior is
declared up front:

- **Periodic** (per dimension): handled in the tree itself — neighbor-key
  arithmetic wraps modulo the brick, so periodic ghost filling is the
  ordinary copy/prolongation/restriction machinery with no special
  boundary code. With `M_i = 1` a block can be its own periodic
  neighbor; this is supported.
- **Reflecting** (per face): a face across which the solution is
  its own mirror image. That covers a symmetry plane and, equally, a
  hydrodynamic solid wall, which does the same thing to the ghosts. It is
  declared on the forest as `reflecting = ((lo, hi), …)`, one pair per
  dimension, shaped like `extents`; a dimension cannot be both periodic
  and reflecting. Every variable of a field set over such a forest has a
  **parity** per dimension, `EvenParity` or `OddParity`: a scalar is
  even everywhere, the `d` component of a vector is odd in `d` and even
  elsewhere, and a product of components takes the product of their
  parities. The parity is required, with no default, since it is physics.
  A set may declare its variables as tensor components instead, from
  which the parity, the `rotation` and the `halfturn` below follow
  ([Variables and their symmetries](#variables-and-their-symmetries)).
  `NoParity` exists for dimensions without a reflecting face and is
  refused in one that has one. A variable without a parity has
  no value beyond the wall, and ghosts without a value do not stay in the
  ghosts: the first regrid prolongation that reads them carries them into
  the interior.

  Like periodicity, reflection needs no boundary code, though it lives
  one layer up. The tree is unchanged — `neighbor_keys` still finds
  nothing across the face — and the *schedule* turns every ghost region
  crossing a reflecting face into an ordinary copy, restriction or
  prolongation from a mirrored source (see [Ghost filling](#ghost-filling)).
  So reflection runs on every backend, in the same kernel and the same
  phases as every other transfer, and the boundary hook never sees a
  reflecting face.
- **Outflow** (per face): zero-gradient extrapolation, the ghosts
  beyond the face repeating the nearest owned cell or point. It is
  declared as `outflow = ((lo, hi), …)`, shaped like `reflecting`; a
  dimension cannot be both periodic and outflow, and a face cannot be
  both reflecting and outflow. It is a reflecting face without the
  mirror: the schedule fills it by the same transfers, with the target
  rows **clamped** onto the nearest owned row rather than mirrored (see
  [Ghost filling](#ghost-filling)), and with no sign, so it needs no
  parity and runs on every backend and across ranks with nothing new
  in the kernel. It was asked for as a device-capable boundary hook that
  reads the interior (TreeGRRMHD's AMR-6), and is this instead because
  the common case is linear and the precedent was there: the hook
  stays a function of position, and a condition that is not a copy —
  forbidding inflow, say — is the application's, applied to the outer
  ghosts after the fill (a `map_blocks!(…; stored = true)` pass that
  tests the position). How the request was weighed is in
  [HISTORY.md](HISTORY.md#domain-and-boundaries).

  The zero-gradient copy is first order at the face: on a refined
  mesh a coarse block's clamped ghosts reach the tangential
  prolongation of a fine neighbor next to the face, so data varying
  along the outflow dimension are not reproduced there, as they are not
  by the condition itself. Higher-order extrapolation would be a
  stencil of its own in place of the clamped copy; it is an open
  question.

  The forest stores the kind of every face, `faces[d][side]`, an `Int8`
  enum (`OuterFace`, `ReflectingFace`, `OutflowFace`), in the bytes the
  `(lo, hi)` `Bool` pairs of `reflecting` took, so the struct did not
  grow; `reflecting_faces(forest)` and `outflow_faces(forest)` give the
  pairs back in the keywords' shape, and so do the properties
  `forest.reflecting` and `forest.outflow`, through `getproperty`, since
  physics packages read `forest.reflecting` as the field it was.
- **Rotating** (a pair of dimensions): a quarter-plane symmetry. Only one quadrant of the
  `(d1, d2)` plane is simulated, and the other three are its images
  under rotations by 90° about the line where the low faces of `d1` and
  `d2` meet. The models are Cactus's RotatingSymmetry90 and a spinning
  black hole, for which a reflection in `x` or in `y` is not a
  symmetry; together with M10's reflection at the low face of a third
  dimension it gives an octant. It is declared on the forest as
  `rotating = (d1, d2)`, default `nothing`. The rotation `R` takes
  `e_{d1}` to `e_{d2}` and `e_{d2}` to `−e_{d1}`, a quarter turn
  counterclockwise in the `(d1, d2)` plane, and leaves every other
  dimension alone; its axis is the line where the two low faces meet,
  at the domain's low corner in the plane. The order of the pair fixes
  the sense of `R`, and with it the meaning of the variable map below.
  The forest refuses, each time saying why:

  - `D < 2`;
  - `d1 == d2`, or either dimension out of range;
  - `roots[d1] ≠ roots[d2]`, since the low face of `d1` must map onto
    the low face of `d2` (once the root counts agree, the cube check
    makes the extents' lengths agree);
  - `d1` or `d2` periodic;
  - a reflecting or outflow face on either side of `d1` or `d2`. The
    two low faces are the seam, and the two high faces stay outer, the
    hook's; reflecting or outflow high faces together with the rotation
    are an open question (see [Open questions](#open-questions)).

  Every field set over such a forest declares its **rotation**, a
  signed variable map with one entry per variable, required with no
  default, since it is physics, as `parity` is. Variable `v`
  at `Rp` equals `sign(rotation[v])` times variable `|rotation[v]|` at
  `p`, of the set it rotates from: the set itself when its layout is
  symmetric under exchanging `d1` and `d2`, its partner otherwise (see
  "Rotating seams" under [Ghost filling](#ghost-filling)). For
  `(ρ, vx, vy, vz)` with `rotating = (1, 2)` it is
  `rotation = (1, −3, 2, 4)`: `ρ` and `vz` are unchanged, and the
  rotated velocity has `vx′ = −vy` and `vy′ = vx`. A 90° rotation maps
  every Cartesian tensor component, of any rank, to plus or minus
  another component, so a signed map is enough for any variable an
  application stores in Cartesian components. The field set refuses,
  saying why:

  - a map that is not a signed permutation;
  - a map of the wrong length;
  - for a set that rotates into itself, a map `Q` with `Q⁴ ≠ I`, since
    four quarter turns are the identity;
  - a map that sends a variable to one of another parity in a
    reflecting dimension. The rotation and a reflection outside its
    plane commute, so the two declarations must agree.

  The fourth-power and parity checks need the
  set the map reads from, so the field set makes them for a symmetric
  layout and `RotationPair` makes them, as `Q_a Q_b Q_a Q_b = I` and the
  parities across the pair, for an asymmetric one; a lone asymmetric
  set is checked for its shape only. Over a forest without a seam the
  map may be omitted, and if given is checked for its shape, kept and
  otherwise ignored, as `parity` is over a forest without reflecting
  faces, so the set has no tables there, as before. A `RotationPair` of two symmetric sets is refused: each turns
  into itself.

  Unlike reflection, **the tree sees the seam.** The low face of `d1`
  is glued to the low face of `d2`, and across it neighbor finding
  returns the real leaves, each with an **orientation**, the number of
  quarter turns that carry it to where the asking block sees it.
  `balance!` and `isbalanced` see the seam through the neighbor search,
  as they see a periodic wrap, and a block at the axis is its own
  neighbor in three directions of the plane, as a single periodic root
  is its own neighbor.
  Balance gains one rule, **conformity at the seam**: a leaf on the low face of `d1` and its image
  on the low face of `d2` are at the same level, so no coarse-fine face
  crosses the seam. Why, and what it leaves, is under "Rotating seams"
  in [Ghost filling](#ghost-filling). A leaf list handed to
  `Forest(roots; …, leaves)` that is not conforming is refused there,
  as an unbalanced one is.

  The forest has a field for it, `rotating`, with `(0, 0)` for none:
  two `Int8`s, which fit in the struct's alignment padding (what a
  field of `Forest` costs is under "The buffer pool" in
  [Distributed meshes](#distributed-meshes)).
- **Half turn** (a pair of dimensions): a half-plane symmetry, the
  180° counterpart of the quarter turn above, as Cactus's
  RotatingSymmetry180 is of its RotatingSymmetry90. Only the half of the
  `(d1, d2)` plane above the low face of `d1` is simulated, and the
  other half is its image under the rotation `P` by 180° about the line
  where the low face of `d1` meets the centre plane of `d2`: with
  `a = x_{d1} − lo_{d1}`, `P` takes `(a, x_{d2})` to
  `(−a, lo_{d2} + hi_{d2} − x_{d2})` and leaves every other dimension
  alone. A binary, or a spinning black hole off the octant's axes, has
  this symmetry where it has no quarter-turn one. It is declared on the
  forest as `halfturn = (d1, d2)`, default `nothing`: `d1` is the
  dimension whose low face is the seam, and `d2` the dimension the turn
  reverses. The forest refuses, each time saying why:

  - `D < 2`, `d1 == d2`, or either dimension out of range, as for
    `rotating`;
  - both `rotating` and `halfturn`: one plane, one seam;
  - an odd `roots[d2]`. The axis must lie on a root boundary, so that no
    root — and at no level any block — is its own image across the seam,
    and the image of a family of siblings is a family. Unlike a quarter
    turn, `roots[d1]` is free: the seam glues one face to itself;
  - `d1` or `d2` periodic;
  - a reflecting or outflow face on either side of `d1` or `d2`. The
    high face of `d1` and both faces of `d2` stay outer, the hook's;
    other kinds there are an open question (see
    [Open questions](#open-questions)).

  Every field set over such a forest declares its **`halfturn`** map, a
  signed variable map with one entry per variable, required with no
  default, as `rotation` is: variable `v` at `Pp` equals
  `sign(halfturn[v])` times variable `|halfturn[v]|` at `p`. A half turn
  negates both axes of its plane, so a Cartesian tensor component takes
  the sign `(−1)^k`, `k` the number of its indices in the plane, and an
  application that stores Cartesian components declares a diagonal map:
  for `(ρ, vx, vy, vz)` with `halfturn = (1, 2)` it is
  `halfturn = (1, −2, −3, 4)`. A signed permutation is accepted all the
  same, for variables stored otherwise. The field set refuses a map that
  is not a signed permutation, a map of the wrong length, a map `Q` with
  `Q² ≠ I`, since two half turns are the identity, and one that sends a
  variable to one of another parity in a reflecting dimension. The map
  has a keyword of its own rather than giving `rotation` a second
  meaning, since it is another piece of physics (Erik's decision; the
  record is in [HISTORY.md](HISTORY.md#open-questions)). Over a forest
  without a half turn it may be omitted, and if given is checked for its
  shape, kept and otherwise ignored, as `rotation` is over a forest
  without a quarter turn — a half-turn forest included.

  A half turn exchanges no dimensions, so it maps every layout onto
  itself: every field set turns into itself, whatever its centering and
  ghost widths, and there is no pair. A `RotationPair` over a half-turn
  forest is refused.

  The tree sees the seam as it sees a quarter turn's: the low face of
  `d1` is glued to itself, reversed along `d2`, and across it neighbor
  finding returns the real leaves in **orientation 2**, the only one a
  half turn has. **Conformity at the seam** is the same rule: a leaf on
  the low face of `d1` and its image, on the same face, are at the same
  level. How the schedule fills across the seam is under "Rotating
  seams" in [Ghost filling](#ghost-filling), *Half turns*.

  The forest keeps the half turn in its `rotating` field, as
  `(d1, −d2)`: a third `Int8` would not fit in the padding at `D = 2`,
  where the struct has none left. `hasrotating` is true for either seam,
  `ishalfturn` tells them apart, `seam_plane` gives `(d1, d2)` for
  either, `rotating_dims` and `halfturn_dims` give the keyword's pair or
  `nothing`, and `seam_keywords` both, as the keywords that rebuild the
  forest.
- **A multi-patch forest** (M17): several root bricks, **patches**, glued
  at their faces, for a domain no one brick covers — an annulus of four
  patches around a ring, a cubed sphere of six. TreeWaveOLDG asked for
  it, for the scalar wave on curvilinear multi-patch domains with
  uniform meshes; it is the conforming multi-block forest that "The
  multi-block check" under [Distributed meshes](#distributed-meshes)
  watched for. It is declared by a second form of the constructor,

      Forest(patches; N, glue, reflecting, outflow, rotating, halfturn, leaves, comm)
      Forest{T}(patches; …)

  with `patches` a vector, or a nonempty tuple, of
  `(roots = (…), extents = (…))`, each patch's extents defaulting to
  `(0, roots[d])` as a brick's do, and `glue` a vector of
  `(from = (p, d, side), to = (q, d′, side′), map = σ)`, side 1 for the
  low face and 2 for the high one. `σ` is a signed permutation of the
  axes in *scatter* form, `σ[e] = ±a` sending axis `e` of patch `p` to
  axis `a` of patch `q`, reversed for a minus, as in `(2, −1, 3)`. Both
  directions of every gluing are listed, and checked to be each other's
  inverse, so that a step from either side finds its neighbor by the
  same table. Without `T` the geometry type is promoted over every
  patch's extents. The brick form `Forest(roots; …)` is what it was,
  bit for bit. The shape is Erik's (the alternatives are in
  [HISTORY.md](HISTORY.md#domain-and-boundaries)):
  - *Bricks glued at faces.* Each patch has its own `roots` and its own
    `extents` in chart coordinates. Inside a patch neighbor finding
    stays a brick's index arithmetic, and only a step that leaves a
    patch consults the glue table (see "Across a glued face" under [Tree
    structure](#tree-structure)), so the common case pays one type test.
  - *The coordinates are chart coordinates.* The map from a patch's box to
    physical space is the application's, with its Jacobian, its metric,
    its physical CFL and its `√g`-weighted norms, which it forms through
    `block_fold` ([Folds over points](#folds-over-points)), handing
    `block_patches` to `map_blocks!` as an argument where a kernel needs
    the patch; `volume_weighted_norm` keeps weighting by chart volume.
    So patch extents need not be distinct, nor disjoint: a cubed
    sphere's six patches may all be `[−1, 1]² × [r₀, r₁]`, their natural
    box. Nothing in the package maps a coordinate back to a block except
    point location, which on a forest of patches takes a `PatchPoint` or
    a physical point through the atlas
    ([Point interpolation](#point-interpolation)); everything else that
    carries a position gets it from a block. So the patch reaches a
    callback as a **number**: `patch(forest, k)` and `patch(forest,
    root)`, and `block_patches(forest)`, one `Int32` per local block in
    the shape of `block_origins` and `block_spacings`, all ones on a
    brick, which `WithPatch` hands to the coordinate callbacks ("The
    patch of a point" under
    [Application interface](#application-interface-sketch)). The patches
    still tile the domain, each chart point belonging to one patch's
    mesh; overlapping patches in the overset sense are out of scope.
    The cube check applies per patch, in chart coordinates, and every patch
    has the one cell size of each level (`root_spacing` reads patch 1's,
    which is every patch's), so a glued face meets the face across it
    cell for cell.
  - *Uniform meshes only.* No coarse-fine face crosses a glued face
    (**conformity at the glue**, as at a seam): `balance!` refines a
    leaf across a glued face that is coarser by any amount, and
    `isbalanced` and the checked `leaves` path enforce the same rule, the
    latter with a message naming both faces. So the interface
    restriction never crosses a glue, and `piece_copies` treats a copy
    across one as a bug until M22 step 8. Edges and corners across a
    glue keep ordinary 2:1 balance and may meet a difference of one
    level; their transfers are prolongations and restrictions through
    the axis map, which the virtual frame builds like any other.
    Refinement across a glued face itself — oriented prolongation,
    restriction and interface restriction there — is not in the design.
  - *The seams stay as they are.* `rotating` and `halfturn` are not
    re-expressed as glue entries: the connectivity is a second mechanism
    beside them that reuses the same pieces, and a forest of patches
    takes no seam. M21 keeps it so, and puts turns into glue entries on
    patches only (M21, "The brick's seams stay" under
    [Symmetries on patches](#symmetries-on-patches)): moving the seams
    into the table would first need `RotationPair` across a glue.

  The forest refuses, each time saying why:

  - `rotating` or `halfturn` with the patches form but no turned glue
    entry: on patches they name the plane of a turned entry (M21,
    "Turns" under [Symmetries on patches](#symmetries-on-patches)), whose
    own refusals are there;
  - any `true` in `periodic`, glue or not: a wrap is a patch glued to its
    own opposite face, `(from = (p, d, 2), to = (p, d, 1), map =
    (1, 2, …))` and its reverse, which the tests check against a
    periodic brick;
  - the `extents` keyword: a patch's extents are its own;
  - patches that differ in cell size;
  - a glued face pair whose root counts along the face disagree under
    the map;
  - a map that is not a tuple of integers, has the wrong length, is not
    a signed permutation, or sends two axes onto one; and a map that
    does not carry the face's normal onto the normal of the face across
    with the sign that makes a step out of the one a step into the other
    (`σ[d] = +d′` for a high face glued to a low one or a low face to a
    high one, `−d′` for two low or two high faces);
  - a reverse entry that is missing or not the inverse, and a face glued
    twice;
  - a glued face that is reflecting or outflow. The forest-wide kinds
    are per `(dim, side)` and apply to the unglued faces of every patch
    at once, so they cannot be set where some patch is glued; a patch
    gives its own faces kinds instead (M21, "Mirror planes" under
    [Symmetries on patches](#symmetries-on-patches)), with their own
    refusals;
  - more than 127 patch faces, `2D × npatches` (21 patches in 3D, 31 in
    2D; see the glue table below);
  - and the shapes: an empty list, a patch that is not a named tuple of
    `roots` and `extents`, roots of different lengths or not positive,
    extents of the wrong shape, a face that is not three integers in
    range.

  There is no refusal of overlapping extents.

  The forest holds the connectivity in a tenth field, `conn`,
  abstract-typed (`Connectivity{D}`) as `comm` is, so that `Forest{D,T}`
  keeps its two parameters and no signature downstream changes:
  `OneBrick()`, a singleton, for a forest built from `roots`, and a
  `Patches{D,T}` for one built from `patches`. It is immutable and
  covered by the forest's digest, which is why it is a field and not
  part of `ForestState`; what the field costs is under "The buffer
  pool" in [Distributed meshes](#distributed-meshes). `Patches` holds
  each patch's `roots` and `extents`, its first root (patch `p` owns the
  flat roots `firstroot[p] .+ (0 : prod(roots[p]) − 1)`), the glue
  table, and `corners`: whether some patch is glued along two different
  dimensions, so that some step leaves it through two glued faces at
  once. That is a property of the table alone, computed once at
  construction, and the schedule's patch-corner refusal reads it. The
  glue table is **dense**: one `GlueEntry` per patch face, at
  `glue_slot(p, d, side, D)`, `patch = 0` for a face that is not glued,
  holding the map in *gather* form — axis `a` across is axis `perm[a]`
  here, reversed where `flip[a]`, offset by `offset[a]` roots — which is
  the form `RotatedSource` reads a turned source by. Dense, so that a
  step finds its face's entry by arithmetic, and so that the index is
  canonical whatever order the caller listed the glue in: the same on
  every rank, which `GroupKey` and so the message layouts rely on. The
  price is the 127-face limit, since the index travels as an `Int8` in
  `Crossing` and in `GroupKey`; lifting it means widening both. A cubed
  sphere has 36 faces.

  On a forest of patches `forest.roots` and `forest.extents` are patch
  1's, and everything that needs a patch goes through the accessors
  (`patch_roots`, `patch_extents`, `patch_firstroot`, `npatches`,
  `nroots`, `ispatched`), and the connectivity itself through
  `patch_conn`, never `forest.conn` tested or asserted against
  `Patches` or `Patches{D}`. The field is typed `Connectivity{D}`, and
  against a `UnionAll` the test is a subtype check and the field read a
  lookup by name at run time, about 100 ns each against under one for
  the concrete `Patches{D,T}` the forest always holds, which the
  per-point loops of a schedule's build pay millions of times
  ([Finite differences across a glue](#finite-differences-across-a-glue),
  *What the build costs*). `root_position(forest, root)` is the position
  within the root's own patch; `root_index(forest, pos)` refuses on more
  than one patch, where a position names a root in each of them, and
  `root_index(forest, p, pos)` names the patch; `block_origin` reads its
  block's patch. The digest's brick term covers the patches and the
  glue table, and a brick's hashes as it did. `patch_keywords(forest)`
  gives the arguments of the patches form back, the glue in its
  canonical order, and `nothing` on a brick, as `seam_keywords` gives a
  seam's; a checkpoint's load and the tests rebuild a forest through it.
- **Physical** (per face, neither periodic, reflecting, outflow, a
  rotating seam nor glued): ghost cells are filled by a user-supplied boundary
  condition hook. For a vertex-like dimension both wall planes are the
  block's own (M22), and the hook fills the `G` ghosts beyond each (see
  [Centerings](#centerings)).

### Variables and their symmetries

*(M24, released in 0.3.6; how the design came about is
under "Domain and boundaries" in
[HISTORY.md](HISTORY.md#domain-and-boundaries), the record under M24 in
[HISTORY.md](HISTORY.md#m24--variables-as-tensor-components).)*

Each map TreeAMR applies exactly — a mirror at a reflecting face, a
quarter or half turn at a seam or a turned entry, and, for components
along a patch's chart axes, a glue — carries a variable at one point
onto a variable at another. A field set may declare what each map does
to each variable by hand (`parity`, `rotation`, `halfturn`, under
[Domain and boundaries](#domain-and-boundaries)). For a tensor
component it is geometry: once a variable is named as a component, its
behaviour under every map follows. So TreeAMR owns tensor types, a set
may declare its variables as components, and the per-variable keywords
stay as they are.

**Terms**, each with one meaning in this document:

- A **field** is a physical quantity with a tensor type and a basis:
  `ρ`, `S_i`, `g_ij`, `B_ij`.
- A **tensor type** is a rank and its index symmetries, groups of
  indices under which it is symmetric or antisymmetric.
- The **basis** is the **Cartesian** one, the physical axes every patch
  shares, or a patch's **chart** basis, along its chart axes, which an
  edge's circulation and a face's flux need (*Chart components and
  groups*, below).
- A **component** is a field and an index tuple, each index `0 … 3`,
  `0` being time.
- A **variable** is a stored component, slot `v` of a field set. A field
  set is storage, one centering and one layout, and may hold components
  of several fields; a field's components may lie in several sets, as a
  `RotationPair`'s do.
- A **map** is a signed permutation `P` of the axes, applied to
  positions and components alike; older text calls it an orientation, a
  turn, an axis map, `σ`, or `perm`/`flip`. Its **action** on a field
  set gives each variable the variable it reads and a sign.
- A **member** is only a copy in stage A's mean
  ([Closed blocks](#closed-blocks)).

**The maps are signed permutations the forest already knows.** On a
brick, dimension `d` is axis `d`: a mirror negates its axis, the quarter
turn of `rotating = (d1, d2)` takes `e_{d1}` to `e_{d2}` and `e_{d2}` to
`−e_{d1}`, the half turn negates both. On a forest of patches a
mirror's label is the axis its plane is normal to, and a turned entry
turns in the plane of the labels `turnplane`
([Symmetries on patches](#symmetries-on-patches)). A glue is the
identity on Cartesian components, and a transfer mirrored and turned at
once applies the product. `P` is orthogonal and `|det P| = 1`, so upper
and lower indices transform alike and a density weight drops out: a
component `T_{i₁…i_k}` goes to the one component `T_{π(i₁)…π(i_k)}`,
signed, which the type's symmetries bring to the stored order (`g_zx`
to `+g_xz`, `B_zy` to `−B_yz`). Indices `0` and past `D` are left alone,
for a three-component vector on a 2D mesh and the time index of
`Φ_{iab}`. The image must be a variable of the set, or of its partner;
a set not closed under the forest's maps is refused. A component that is
not stored is given by the index symmetries or is never an image. None
is declared zero: a map relates two components exactly, `c(Px) =
±c′(x)`, so one carried onto a component that is zero everywhere is zero
everywhere too, and a zero declaration could not loosen the closure; it
would serve only code that rebuilds a full tensor, which TreeAMR does
not have.

**Axial vectors are antisymmetric tensors**, so that no pseudo-tensor is
declared: `B_{jk} = ε_{jki} B^i`, and `B^x` is declared as `B_yz`. The
stored number does not change, since the Cartesian frame is fixed and
right-handed, and `ε`, which carries the orientation, is never stored;
`B_jk = (dA)_jk` needs no orientation either, so a face flux in the
chart basis transforms by `P` across a glue that reverses one. **A field
does not choose its behaviour under a map**: a configuration that a map
does not carry onto itself cannot use that map, and a map composed with an
internal symmetry, such as ideal MHD's `B → −B`, is not provided.

**The tables have a column per map the forest applies** (M25). Every
transfer of the fill — a copy across a glue or a seam, a mirrored copy, a
stage-P projection, a stage-0 copy, a member of stage A or of a seam's
axis, a fold of an interpolated ghost or of `interpolate!` — applies a
**map pair**: a signed permutation of the chart axes, which moves the
point, one of the Cartesian axes, which moves the variables, and the
projection stage P applies on wall planes, each named by its chart
dimension and its mirror label, so that a variable's factor there is the
product of its chart indices' parity under the dimension and its
Cartesian indices' under the label. The forest lists every map pair it
can apply, its **catalogue** (`map_catalogue`): the chart maps its glue
entries and reflecting faces generate, by the Cartesian maps its turns
and mirrors generate, and for each pair of mirror products the same with
some of one patch's wall planes that it does not mirror projected, since
a transfer either mirrors a wall or projects on it; on a brick the two
parts are equal. A
superset of what the transfers use, complete by construction, since a
transfer that crosses two entries at a corner, or a mirror and a glue at
once, applies a product of generators; sorted, the identity first, the
same on every rank without a message, and built once per forest from
its connectivity, which no regrid changes (`ForestState`). Its size:
one entry on a brick without symmetries, 27 for mirrors in three
dimensions (the `3^D` states of the old table), 10 for a quarter turn
with a mirror, 48 on the seven-patch ball, whose glues turn its chart
axes and none of its Cartesian ones.

A set's tables, `MapTables`, hold a column per catalogue entry: for each
target variable the variable it reads, the member it reads it from (the
set itself, another member of its group, or none), and the factor — a
mirror's parity, a turn's sign, a projection's `(1 + σ)/2`, each −1, 0 or
1, so the product is exact. A schedule stores only the entry each
transfer applies (`TransferGroup.mapcol`, formed from its `GroupKey` by
`key_mappair`), so a schedule stays a function of the layout and serves
every set of it, and the tables say what each map does to the set's
variables and nothing about transfers. A set over a forest whose
catalogue is the identity alone has no tables, its cheapest path
unchanged; a set that every map carries onto itself owns its tables, and
a group (`SetGroup`, a `RotationPair` among them) owns its members'
(members numbered across the group).

The tables are built from what each generator does to the variables:
an entry's Cartesian part is written as `r` quarter turns after the
mirrors of some labels (`turn_and_mirrors`, unique since no mirror lies
in the turn's plane), and its factor is the product of the parity
states and the turn's sign, its variable the turn's (`keyword_tables`).
They are not built from the action of each composed map, since stage P's
projection of a wall plane, `(1 + σ)/2` per mirrored dimension, needs
each mirror's sign by itself. So components compile into the three
generator actions, exactly the values a keyword declaration gives, and
the tables are the keywords'; a set declared both ways is checked to
agree. A transfer multiplies by its column's factor only where the map
changes the Cartesian axes or projects (`scaled`): a glue's turn of the
chart axes alone copies, so that the sign of a zero is what it was. The
action of any signed permutation on components, which derives the
generators' and a chart set's tables (`component_tables`), is one
function, `act` on a map pair, and `variable_action` over a set; a consistent keyword
declaration need not be any tensor's components, so a set declared by
keywords alone has only its generators'. `interpolate!`'s derivatives at a folded point are the
same action on a multi-index, a symmetric tuple of indices
(`multiindex_action` of the fold's map, `fold_map`), on a brick and,
after the chain rule, on a forest of patches.

**The declaration.** A field set takes `components`, one per variable,
beside or instead of `parity`, `rotation` and `halfturn`; given
together, they must agree:

```julia
ρ = TensorField(:ρ, 0)                              # a scalar
S = TensorField(:S, 1)                              # S_i
g = TensorField(:g, 2; symmetric = (1, 2))          # g_ij
B = TensorField(:B, 2; antisymmetric = (1, 2))      # B^x stored as B_yz
U = FieldSet(forest, 5; G, components = [ρ[], S[1], S[2], S[3], B[2, 3]])
```

The basis belongs to the field, as the keyword `basis`: `:cartesian`,
the default and the package's standing contract for components (Erik's
decision), or `:chart` (M25), per index where they differ.

**Every rank declares the same.** Building a schedule is collective,
and the ranks compare a hash of what they were given before any search
([Distributed meshes](#distributed-meshes)). Each set's action enters
that hash, for both kinds of declaration: a set declared differently on
two ranks would exchange messages that match and fill ghosts with
different signs, without an error. The number is `actionhash`, over the
three generator actions, and `GhostSchedule`, `UnifySchedule`, `regrid!`
and `interpolate` fold it into what they compare.

*Chart components and groups* (M25, TreeGRRMHD's AMR-16, released in
0.3.9; the decisions are under "Domain and boundaries" in
[HISTORY.md](HISTORY.md#domain-and-boundaries), the record under
[M25](HISTORY.md#m25--chart-components-across-sets-and-glues)). The chart basis, a
chart set's tables and declaration fields, `actionhash` and the refusal
of `interpolate` are built, and so are groups — `SetGroup`, its checks,
its tables, its schedules, its fill and its `unify!`, its `regrid!`,
its `adapt_to_initial_data!` and its place in the state functions, a
`RotationPair` as a group of two — and a chart set across a glue,
copied or interpolated, tested on a brick cut into two patches, on the
kinked layouts of the five-patch disk and the seven- and thirteen-patch
balls, on their halves by a mirror and quarters by the quarter turn,
over ranks and on a device. A number that is
an integral over a mesh element — the circulation of a one-form along
an edge, a flux through a face, each per unit chart length or area —
belongs to the element, and on a forest of patches it is a component in
the patch's chart basis: TreeGRRMHD's `A_d` and `EMF_d` are the chart
components of one-forms, `F_d` a flux whose face index is a chart index,
one component a set, since each has a centering of its own along its
index. A glue between two shells of a ball exchanges a radial chart axis
with a tangential one, so the image of `A_1` here is `±A_2` there, a
variable of another set, and on the glued face an edge or a face is one
element of both patches, one number up to that sign. A Cartesian
component, interpolated across a kinked glue, cannot stand in for it.

- *The chart basis.* A field's `basis` is `:cartesian`, `:chart`, or a
  tuple naming one per index: a conserved vector's flux through a chart
  face is `TensorField(:FS, 2; basis = (:cartesian, :chart))`. An index
  symmetry across two bases is refused. Every map acts on the two kinds
  of index separately. A glue entry permutes the chart indices by its
  signed permutation and leaves the Cartesian ones alone; a turned entry
  permutes the chart indices by its chart permutation and turns the
  Cartesian ones by its turn; a reflecting face of a patch reverses the
  chart dimension it is normal to and mirrors the Cartesian indices by
  its label ([Symmetries on patches](#symmetries-on-patches)). On a
  brick the chart axes are the Cartesian ones, and a chart set is the
  Cartesian set. A flux through a chart face is a vector index, defined
  by the direction it counts, and the curl's flux the antisymmetric
  pair `𝔅_{bc}`, so neither needs a rule of its own; index variance and
  density weights enter only with a Jacobian that is not a signed
  permutation, which is AMR-17's interpolation beyond a kinked glue and
  not this.
- *A group* (`SetGroup(sets...)`) is a collection of sets that every
  map of the forest carries onto itself, variable onto variable, with
  each image set's layout the map's image of the source set's. It may
  hold several fields: TreeGRRMHD's face set along `a` holds `Fρ_a` and
  `FS_{ia}`. The components determine the group, so the explicit group
  is a statement checked against them. Its members share the forest,
  the element type, the backend, the element order and the `glue`,
  since a transfer reads one member and writes another; each is
  declared by `components`, the only declaration that says which member
  holds an image; a component is held by one member. A group that is
  not closed is refused naming the component, the map and where its
  image is — in no member, or a member's components carried into two
  (`check_group_closed`); a member whose layout the map does not carry
  onto its image's is refused with both layouts (`check_group_layout`:
  through a glue's axis map on patches, `check_glue_layout` asked of the
  members, and through the quarter turn on a brick, as a pair is). The
  catalogue is closed under composition, so closure on every column is
  closure under the generators, and the check takes every column.
  `GhostSchedule(group, ops)` builds a tuple of schedules, one per
  member, each for its member's layout, whose glue layout the group has
  checked; a patch corner is the member's own layout's, checked as for a
  set alone, since a corner line's copies are the member's whichever
  member they lie in across the glue. A `RotationPair` holds the group
  of its two sets (`pair.group`; `a`, `b` and their tables are read
  through it), built with the pair's own checks and messages and from
  keywords or components alike; a `SetGroup` of two sets declared by
  components has the pair's tables. An edge or a face set that is in
  no group, across a glue that exchanges its axes, is refused as since
  0.3.5 (`check_glue_layout`), the message naming the group as the way.
- *The group's fill* (`fill_ghosts!(group, schedules)`, `exchange_group!`)
  is the pair's fill for any number of members, with what the pair
  skipped added: stage A, joint over the members (below); stage W, P
  and the axis of every member; stage 0 and phase 1 of each member in
  turn; the hooks; each member's glue stage; each phase-2 level of each
  member in turn. A transfer into a member reads the member its column
  names from the tuple of the members' arrays, so the members are one
  fill, and a stage's tag is shared, its messages matched in the order
  sent. A pair is filled by it, bit for bit as before. Each member's
  step is a function of its own, not inlined into the fill's body, which
  otherwise took three times a pair's old fill to compile ([HISTORY.md,
  M25](HISTORY.md#m25--chart-components-across-sets-and-glues)).
  `unify!` of a
  group runs stage A once, then every member's stage P, then each
  member's stage 0 (`unify_group!`), and `isunified` and
  `unified_deviation` take a group as they take a pair;
  `UnifySchedule(group)` builds one schedule per member, as
  `GhostSchedule(group, ops)` does. Every member holds as many
  variables, since the members are images of each other, component for
  component; stage A's buffers are one per group.
- *Tables by map pair*, as they are for every set (*The tables have a
  column per map the forest applies*, above): a chart component's image
  depends on the patch — the mirror at `z = 0` reverses chart axis 3 of a
  ball's cube and whichever chart axis runs along `z` in each shell it
  cuts — and the catalogue's chart part says which. A chart set's
  columns are built from the action of each entry on its components,
  into its pair's or group's (`component_tables`), a column whose images
  lie in no one member naming none, and a transfer multiplies where the
  map changes the chart axes too. A group owns its members' tables, as a
  `RotationPair` does, which on a brick holds chart sets with the
  Cartesian pair's tables. A chart set's seam axis is projected whatever
  its map, which leaves a point the turn does not change as it is.
- *At a kinked entry* a chart set takes `glue = :interpolate`, as a
  Cartesian set does there, and owns every point on the glued face. An
  element there, a patch corner's line included, is averaged over its
  copies in stage A, `x₁ + Σ (x_m − x₁)/M` in member order, each copy
  read through the column of the map from the target's frame — the
  glues' chart maps composed with the turns' Cartesian map — beside a
  symmetry as M21's classes of exact copies, so that copies that agree
  stay as they are, one number up to the sign. In a group a copy lies
  in the member that column names, so stage A is one plan over the
  members (`glue_means` over their layouts and the group's tables, kept
  with the group and rebuilt after the forest changes, `group_means`),
  with one message round, a value keyed by the target's member and the
  sender's; a member's own schedule marks only that there is one
  (`GROUP_STAGE_A`), and refuses a fill of the member alone. An image is
  a copy where the member its map names holds a point there
  (`copy_filter`): for a set alone, where it is a point of the set, so
  that an image with another centering is none, as before; for a member,
  where the member the group's tables name holds one. The primary mask
  marks one copy, the lowest by patch and position whichever member
  holds it, which a count over a group's primaries finds once
  (`glue_lowest_bits`). A set's mask follows the group it was last made
  a member of, which `SetGroup` records on the set (`FieldSet.group`,
  untyped, as the mask's cache is). A chart
  component is not a scalar across the kink, so its ghosts beyond a
  kinked entry are not written until AMR-17: a chart set's schedule has
  no glue plan, and so needs no atlas and no glue order (`chart`, which
  `check_fill` compares, since a Cartesian set's schedule of the same
  layout has one). Nothing in the fill reads them: stage 0 and phase 1
  copy no point across a kinked entry, and no prolongation reaches
  them, since a set interpolated across a glue has every block within
  reach of the glue at one level (`check_glue_levels`), so a refinement
  boundary is at least a block from the kink and its stencils `N ≥ 2G`
  points away. The application must not read them either: it writes
  them, or the set has none (`G = 0`). Under `glue = :copy` and across a
  turned entry the ghosts are copies through the rule. `regrid!`'s
  guard holds for a group as for a set alone: no refinement boundary
  at a kinked entry, the leaves its members' glue stencils read kept.
- *Regridding and the state.* `regrid!` takes `group => schedules`,
  one per member, as it takes a pair (`regrid_steps`): the group filled
  before its first member moves, each member moved with its own
  schedule, and the kept blocks' copies over the created ones through
  the group's tables and the members' new arrays; `group => nothing`
  resizes the members only. A group whose members have boundary
  conditions of their own brings them in its element, `group =>
  (schedules, hooks)`, and a pair as `pair => ((schedule_a, schedule_b),
  hooks)`: the fill before the transfer is `fill_ghosts!(x, schedules;
  boundary = hooks)`, and a member whose hook is `nothing` takes the
  call's `boundary` (`members_schedules_hooks`, TreeGRRMHD's AMR-22).
  `adapt_to_initial_data!` takes a group, its cycle the pair's
  (`adapt_members!`), and its tuple form takes one as an element beside
  other sets, `group => operators` or `group => (operators, hooks)`
  (TreeGRRMHD's AMR-23; "Regridding"). A group or a pair inside a tuple of sets stands
  for its members, in order, in every tuple form of the state functions
  (`member_sets`), a set index counting members, and `unify!`,
  `isunified` and `unified_deviation` of such a tuple take the group's
  tuple of schedules and unify it as a whole.
- *A chart set's declaration fields.* No keyword declaration can say
  what a patch-dependent mirror does, so a set with a chart index is
  declared by `components` only, and its `parity`, `rotation` and
  `halfturn` hold `nothing`: a downstream that rebuilds a set from them
  is refused rather than given a wrong table. A Cartesian set's hold
  what they hold since M24. A checkpoint saves the components of every
  set declared by them ([Checkpoint and restart](#checkpoint-and-restart)).
- *Ranks.* A chart set's components, with each index's basis, enter
  `actionhash` in place of the keyword fields it does not have; a
  group's members' layouts and actions, in order, are the group's
  `actionhash`, which each member's schedule takes with its member's
  number, so the ranks compare the whole group and a schedule serves its
  own member only.
- *Refused*: `interpolate` of a chart-basis set on a forest of patches,
  whose values would be in no one patch's basis.

*The code*: `src/tensors.jl` — `SignedPerm` with `mirror_map`,
`quarter_turn`, `half_turn` and `fold_map`, `TensorField` and its
components, `act`, `variable_action`, `multiindex_action`, and
`derived_declarations` with the generators of a forest (`forest_turns`);
`declarations_from` in `src/storage.jl`, which `FieldSet` calls, the
pair's check of its partner's components, and `SetGroup` with its checks
(the layout through a glue in `check_glue_layout`, `src/schedule.jl`).
`exchange_group!`, `unify_group!` and the group's forms of `fill_ghosts!`
and `unify!` are in `src/ghosts.jl`; the joint stage A (`glue_means` over
a group's layouts, `group_means`, `run_group_stage_a!`) in
`src/glue.jl`. `test/group_tests.jl` holds the group's refusals, its
tables across a swapped glue and a cyclic one, whose direction a
backwards check would get wrong, and the pair as a group of two; the
fill of an edge group and a face group on the brick cut into two
patches with every axis map of `PATCH_LAYOUTS`, against the brick, bit
for bit up to the sign; stage A of an interpolated group and of a chart
one-form alone, as the mean of the copies in the brick's frame, with
`isunified`, a second `unify!` and the count over the primaries; the
unwritten ghosts beyond the kink; stage A over two and three
simulated ranks; and on the five-patch disk and the seven- and
thirteen-patch balls, edge and face groups with and without ghosts, every
element one number up to the sign the charts give, on the lines where
three and four patches meet too, a fill and a second `unify!` changing
none, the count over the primaries the charts' count of distinct
elements (on the disk in closed form too), and a flux's divergence over
the cells its outward flux through the outer sphere; and on those
layouts' halves, by a mirror through a mid-plane given as the patches'
own faces, and quarters, by the quarter turn about the axis given as
turned entries (`reduced_ball` and `reduced_forest` in
`helpers/ball.jl`), over data exactly symmetric and perturbed patch by
patch, every stored point of both groups, unified or filled, the full
layout's, bit for bit, and on the mirror plane the odd chart components
zero and the even ones kept from data with no symmetry; regridded about
the centre, the own points bit for bit and the ghosts beyond a cut to
rounding, the prolongation summing in the mirrored or turned order there;
a group inside a tuple for the state functions and `unify!`;
`adapt_to_initial_data!` of a group; and a group as an element of its
tuple form beside a vertex set, on the disk (and the seven-patch ball in
the gate tier) against the one-set forms bit for bit, on a brick against
its members as elements with every form of the hooks, and with a
criterion that reads the members' ghosts beyond the outer sphere, which
hold `NaN` without the hooks. `test/mpi_workload.jl`'s `C2` and
`test/thread_workload.jl`'s `C2` fill, unify and regrid the disk's edge
group over ranks and threads, and `test/gpu_tests.jl` a group across a
swapped glue and on the disk on a device. The other tests are
`test/tensor_tests.jl`: the documented maps, the old hand-written folds
of a multi-index against the action for every mirror, turn and order,
the refusals, every downstream's shape of declaration on every symmetric
forest against the keywords written as the downstreams write them, a
fill and `unify!`, a pair, the ranks' comparison, and a vector's and a
symmetric tensor's second derivatives at folded points on a brick and
through a turned glue.

### Data layout

Two arrays exist:

- the **state vector**: a flat vector of length `∏_d (N + c_d) · nvars ·
  nblocks` holding every block's own points, no ghosts — this is what
  ODE integrators see; along a vertex-like dimension that is both face
  planes, every copy of a shared point (M22, [Closed
  blocks](#closed-blocks));
- the **working array**: one big persistent `(D+2)`-dimensional array
  holding all leaf blocks including ghosts:

      work :: Array{T, D+2}   # size (N+2G₁+c₁, ..., N+2G_D+c_D, nvars, nblocks)

  with `c_d = 1` in a vertex-like dimension and `0` in a cell-centered
  one, and `G_d` the field set's ghost width in dimension `d` (see
  [Centerings](#centerings)). The state vector holds `∏_d (N + c_d)` per
  block per variable: `N^D` for a cell-centered or element set.

- One array for all variables of one field set, not per-variable
  arrays. Variables that differ in centering, ghost width, or operator
  choice go in different field sets.
- Cell indices vary fastest (GPU coalescing); blocks are ordered by
  Morton key.
- Element type `T` is generic; `Float64` default, `Float32` relevant for
  GPUs. See "Precision" below for what carries `T`.
- Block slots are compacted at each regridding; block indices are **not**
  stable across regridding, and no stable region identifiers are offered
  (applications refer to space via keys or coordinates, not block
  slots).

Applications can allocate additional **field sets** — further block
arrays with the same layout over the same forest — for non-evolved data:
analysis quantities (constraint monitors), background/coordinate fields,
ghost-bearing temporaries. Field sets are transferred across regridding
(or re-evaluated, at the application's choice) but are not part of the
ODE state vector.

### Precision

**The mesh is generic in its floating-point type, and the arithmetic is
generic, not just the storage**.

A generic storage type alone is too weak, since fp64 is exactly what a device may not have; how that was found is in [HISTORY.md](HISTORY.md#precision). So:

- **`Forest{D,T}` carries the geometry type**, and every geometry
  function computes in it from the first operation. Each takes an
  optional leading type, defaulting to the forest's, so a caller can ask
  for something else without the intermediate ever being `Float64`.
- **`FieldSet` and `GhostSchedule` default their element type to the
  forest's.** They remain free to differ — storing `Float32` fields over
  `Float64` coordinates is a legitimate mixed-precision configuration —
  but the two must agree with *each other*, which `fill_ghosts!` enforces
  with a message rather than a `MethodError`.
- **Only the stored values are in the element type** (M28). Weights,
  factors and positions are in the real type that goes with it,
  `floattype(T)`; see *Complex and vector-valued sets* below. The two
  differ only for a `T` that is not real.
- **No floating-point literal may appear in per-cell arithmetic.** `0.5`
  is an fp64 operand and drags the expression with it; `1//2` converted
  to the working type is exact and folds at compile time. This is what
  makes `fill_by_coordinates!` reproduce `cell_center` bit for bit at
  every type, rather than only when both happened to be `Float64`.
- **Interpolation weights are computed exactly and rounded once.** Every
  position a stencil is evaluated at is an integer or a quarter integer,
  so the Lagrange products are exact in `Rational`; the single conversion
  into `Stencil1D{T}` is the only rounding in the construction.
  `Rational{BigInt}`, not a fixed width: the running products outgrow a
  64-bit numerator at order 16 (measured: 5.79e20 there, 1.78e17 at order
  14), and a bignum removes the ceiling rather than moving it, at a cost
  paid once per stencil entry at schedule-build time. It also buys
  correct rounding on the way out, since `T(::Rational{BigInt})` divides
  through `BigFloat` instead of rounding numerator and denominator to `T`
  first.
- **The element tables are built in `BigFloat` and rounded once.** The
  Gauss–Lobatto nodes of the element centering are irrational from
  `P = 3` on, so its tables (`element_tables` in `src/elements.jl`: the
  nodes and weights, the node offsets, the per-node quadrature weights,
  the two halves of `I`, `R` and the coarsening, see
  [Operators](#operators)) are built in 512-bit `BigFloat` and rounded
  once into the working type, memoised per `(P, T)` under the lock of
  the Lagrange tables. Every type rounds from the same `BigFloat`
  tables. The nodes come from the algorithm and the precision of
  TreeWaveOLDG's `gll_nodes_weights`, so that the two packages place
  every node at the same bits (checked for `P = 1 … 8` in `Float64` and
  `Float32`). They are symmetrized, with the face nodes set to `±1` and
  the centre node of an even `P` to `0`, and a Lagrange product at a
  node is a product of exact factors, so the exact `0` and `1` entries
  of `I` — its face rows, and its centre row for an even `P` — stay
  exact, and `Stencil1D`'s `unit` and one-tap paths still apply. The
  coarsening's Legendre moments use the `(P+1)`-point Gauss rule, exact
  for their degree-`2P` products. `M_c R = Iᵀ M_f` holds to `1e-140` in
  `BigFloat` and to `8 eps(T)` after rounding to `Float64`, `Float32`
  and `Float32x2`.

Two things this bought beyond portability. The conservative family's
defining property — the two subcell weight vectors average to the unit
vector on the center cell, so children always average back to their
parent — is now an algebraic identity that holds *exactly* at every
order, where it was previously only assertable to `atol = 1e-12`. And
tolerances that were `Float64`-calibrated constants became type relative:
the cube check's `rtol = 1e-12` is `4096·eps(T)` (1e-12/eps(Float64) ≈
4500), which reproduces the old behavior at `Float64` instead of sitting
below `eps(Float32)`.

Exercised in the test suite at `Float64`, `Float32`, and `Float32x2` —
MultiFloats.jl's double-`Float32`, a software type with no hardware
support at all, and therefore the strongest available evidence that no
fp64 path is load-bearing. The two non-default types catch opposite
faults: `Float32` is the leak detector, since a stray `Float64` operand
widens the result, while `Float32x2` promotes `Float64` *downward* and so
absorbs leaks silently — it tests instead that nothing depends on a
hardware float at all. Note that `eps(Float32x2) = 1.4e-14` is *coarser*
than `Float64`: it is not an "at least as accurate" drop-in.

One consequence worth stating: a negative accuracy assertion ("order `p`
does *not* reproduce degree `p`") does not rescale with the type. It
measures a truncation error, which is the same number in every
precision, while the roundoff floor it must clear moves. At `Float32`
and order 4 the two are only a decade apart, so the sharp
order-boundary claims stay in the `Float64` tests and the type-generic
tests assert a ratio instead.

**Complex and vector-valued sets** (M28). A field set stores any `isbits`
type that is a vector space over a real one: a real type, a complex
number, a quaternion, StaticArrays' `SVector{3,Float64}`. `floattype(T)`
is that real type: `T` itself for a real `T`, `real(T)` for any other
number, and the components' for an array. An application adds a method for
a type of its own; any other type is refused by name where its real type
is first needed.

- *In `floattype(T)`*: the weights of `Stencil1D`, `TransferGroup` and
  `GluePlan`; the factors of `MapTables` and the stand-in for them in
  stage A; the corners, spacings and node offsets; the element tables;
  the points, weights and chart factors of `interpolate`; and the
  position every callback, hook and fold gets.
- *In `T`*: the working array, the state vector, every message and means
  buffer, and the accumulators of the kernels.

With one type for both, a complex set had complex weights, so that every
product was a complex one, and complex positions, which cannot be
compared, so that it could not be interpolated; and an `SVector` set
could not build a schedule, since no weight converts to an `SVector`.

- *A schedule belongs to `T`, not to `floattype(T)`.* Its message buffers
  are in `T`, and their type is part of the schedule's. One schedule for
  every payload of a real type would have to find its buffers by type at
  each fill, and `GhostSchedule(fs, ops)` hides the question.
- *A dual number is real*, so its weights and positions stay dual. A
  forest of dual numbers then carries derivatives with respect to its
  extents into the positions; the price is a dual product where a real
  factor would do.
- *Reductions.* `total_mass` is a `T`. A norm is real and takes an entry
  by its size, `magnitude`: the modulus of a number, the Euclidean length
  of an array, which counts as one entry. Counting components instead
  would make the norm of an `SVector` set that of the same data stored as
  three variables, but it is not invariant under a rotation of the vector
  for `p ≠ 2`. `unified_deviation` uses the same size. A block's weight in
  `combine_blocks` is in the accumulator's real type.
- *What is not there is `NaN` in every component*: `interpolate`'s `fill`
  for a point outside is `zero(T) · NaN` where `T` is not real.
- *Bounded operators need an order*, so `GhostSchedule` refuses them
  unless `T <: Real` (`check_bounded`).
- *A map of the forest multiplies the whole value* by one parity or sign,
  so the components of a value must be scalars under it. A physical vector
  is stored as `D` variables with `components`
  ([Variables and their symmetries](#variables-and-their-symmetries)),
  not as an `SVector`. Turning the components inside a value would need a
  second table of factors per component in every transfer, for what
  `components` already gives.
- *Hardware fp64* is asked for by any `Float64` inside `T`, a
  `ComplexF64`'s included (`holdsfloat64`, in `check_floattype`).

Everything is linear in the values with real coefficients, so each
component of a set is, bit for bit, what a real set holding it alone
gives; `payload_tests.jl` is built on that.

## Operations

### Ghost filling

Under 2:1 balance there are exactly three cases per ghost region:

1. **Same-level neighbor:** direct copy.
2. **Coarser neighbor** (fine ghosts): **prolongation** — interpolation
   from coarse cells.
3. **Finer neighbor** (coarse ghosts): **restriction** — interpolation
   from fine cells.

**In a vertex-like dimension** (see
[Centerings](#centerings)) the three cases keep their names and change
their one-dimensional stencils. A copy is a shift by `N` as before; on
closed blocks every ghost region is `G` points, and the copy reads the
neighbour's own points beside the shared plane. Restriction is **injection**: a coarse point at
position `X` coincides with fine point `2X`, the stencil has width one and
weight one, it is exact for any data, carries no order, and never has to
shift — the circularity that forces cell-centered restriction to shift
its window cannot arise, because the coincident fine point is always an
own point of the fine block (the `N ≥ 2G` invariant). Prolongation puts
fine point `φ` at coarse coordinate `φ/2`: an integer for even `φ`, where
the Lagrange weights through any window containing that node are the unit
vector *exactly* (they are built in rational arithmetic), and a
half-integer for odd `φ`, where a symmetric window of even width `p`
applies — the same builder serves both. It reads the coarse source's
exchange region *across* the shared plane: the fine ghost nearest the
interface sits at coarse `−1/2`, its upper nodes are `0, 1, …, p/2 − 1`,
so the source's high exchange region (`G + 1` points) must hold `p/2` of
them, `G ≥ p/2 − 1`, against `G ≥ p/2` for cell centering. Tangentially
the window is clamped inward at the source's edges exactly as today.

**Stencil widths are per dimension**: the transfer kernel
takes a `Val{NTuple{D,Int}}` where it took one `Val{P}`. Not cosmetic —
an injection padded to width `p` with zero weights reads `p − 1` slots
that need not hold data (a `G = 0` face field has no slot at all beyond
its high face), and `0 × NaN = NaN`. The interface restriction under
[Conservation](#conservation-at-coarse-fine-faces) is width one normally
and width two tangentially and needs this in any case. Within a width,
a column whose one nonzero weight is the coincident node's takes that
single tap on the CPU, and a device takes the full sum (see "A column
with one nonzero weight takes one tap" under
[What the ghost fill costs](#what-the-ghost-fill-costs)).

Ghost filling is **phased**. For a layout with a vertex-like dimension
(M22) it begins with stage W, where a hook that prescribes the wall
writes the wall's primaries, and **stage 0**, which gives every
secondary copy of a shared point its primary's value: copies into pieces
of the closed box from the primaries, which no transfer of the stage
writes — race free — with one message round (see [Closed
blocks](#closed-blocks)). Phase 1: all same-level copies and all
restrictions (each reads only own points of other blocks, final after
stage 0 — race free). Phase 2: prolongations, swept **level by level, coarsest targets
first**. The sweep is required because a prolongation stencil may read
the coarse source block's own ghosts, which may themselves be
prolongated from a still-coarser block (levels l−2, l−1, l side by side
are legal under 2:1 balance). Each phase/sweep step is an embarrassingly
parallel loop over blocks, with barriers in between.

**Element sets are filled in one stage** (M16, *The element centering*
under [Centerings](#centerings)). A cell or vertex prolongation needs
the sweep because it reads its coarse source's ghosts. An element
prolongation reads the coarse element's nodes, owned points only, and
every element transfer writes only ghosts, which is phase 1's
invariant. So an element set's prolongations run in phase 1 with its
copies and restrictions: the fill is one stage and one message round,
and `phase2` and `levels` are empty. `transfer_stage(key, P)` is the one
place a transfer's stage is decided; the local groups, the messages and
`stage_groups` all ask it. The schedule builder drops every direction
but the `2D` faces for an element set, one filter that covers the local
search, the transfers sent for other ranks' blocks and the hook regions.
The hook runs after phase 1, which is now after every transfer, and the
nearest evolved point of a relative hook's face region is the block's
own. Reflecting and outflow faces need nothing new: with faces only a
wall is a self-copy whose tangential stencil is the identity, its rows
mirrored or clamped onto the face node — at a low wall `j* = 2G + 1 −
j` takes the one ghost to the face node, so an odd variable's ghost is
`−ψ` there and the face average vanishes.

**Levels that do not depend on each other run together.** The sweep's
order matters only where a level-`ℓ` prolongation reads a point that
the level-`(ℓ − 1)` step writes. Where none does, as on a nested mesh
whose shells are two blocks thick, the two steps can be one. Under MPI
each level's prolongations are packed where their sources live, and a
level's shell is one stretch of the curve, so mostly on one rank: in
sequence the fill's critical path is the sum over the levels, together
it is one level. So the schedule records which
runs of consecutive levels may run as one *group of stages*
(`GhostSchedule`'s `stagegroups`), and a group runs as one parallel
loop, its messages in flight together, with one wait (see "Stages"
under [Distributed meshes](#distributed-meshes)). On the downstream's
nested mesh at four ranks of one thread (`bench/nested.jl`, `N = 16`,
one EPYC 7543 core a rank) phase 2 takes 143 ms grouped against 253 ms
in sequence ([HISTORY.md](HISTORY.md#m13--nested-mesh-ghost-fill) has
the tables). The test is on the
points, per local block, from the host stencils at schedule build, in
one pass over the transfers and the hook regions (`stage_groups`):

- a level *writes* the target boxes of its local groups and its
  unpacks, and the regions of the relative hook that run after it (their
  `slot` is its tag): those run after the whole group, so a level above
  that read them would read them unfilled;
- it *reads* each local group's and each pack's source window on the
  source block — along each dimension from the first column's start to
  the last one's end, at the kernel's width (half the rows of a bounded
  point-value stencil) — and the hook regions' nearest evolved points;
- a level joins the group below it when it is the next level up on this
  rank, when it conflicts with no level of the group — no point one of
  them writes is read or written by the other — and when none of its
  prolongations is rotated or across a glue: such a window is in the
  virtual frame, which the axis map turns into the real source's only
  at the launch, and a turned transfer of a group (a `RotationPair`'s
  odd orientation among them) reads another member's array, which a
  rank's boxes do not describe. Phase 1 is always alone, since
  the hook runs after it.

Only the level just below can write what a level reads, but the test
asks every pair of the group, which costs the same and needs no
argument. Mirrored and clamped transfers keep their image's source
columns, which are in the source's frame, so their windows are found
the same way. Every write to a block is made on the block's own rank, so each
rank decides alone, from what it holds; ranks may decide differently,
which the messages allow (see "Deadlock freedom and message matching").
A group is permission, not obligation: its stages run one after another
are the same fill, which is how the merged stages of a `RotationPair`
and of a `SetGroup` (M25, `exchange_group!`) still run, one stage at a
time and member by member within it, and the tests check it — a grouped fill against the same groups
run in reverse level order and against every stage alone, from `NaN`
ghosts, bit for bit. **(open)** Whether any mesh under the package's
2:1 balance, which counts edge and corner neighbours, has a level that
reads what the level below writes: a prolongation's source window
reaches the source's ghosts only next to the fine block, where every
block that fills them touches the fine block and so is within one level
of it, and no mesh the tests build, nested, side by side, mirrored,
clamped or rotated, has one. The check does not rely on the argument.

Periodic boundaries need no special handling here — the tree wraps
around (see [Domain and boundaries](#domain-and-boundaries)). Physical
(outer) boundaries are filled by the user-supplied boundary hook,
invoked per outward-facing ghost region (faces, edges, and corners)
**between phase 1 and the prolongation sweep**, because a block
at the domain edge has prolongation stencils that reach *tangentially*
past the edge into the coarse source's own outer ghosts, so running the
hook last would feed unwritten memory into the interpolation. The hook
may therefore read its block's interior (as extrapolating conditions
do) but not other blocks' ghosts, and not ghosts that prolongation has
yet to fill.

**The relative hook** (`CellBoundary(Relative(f))`, TreeGRRMHD's AMR-7)
reads the block's own data and so has to run later in places. A ghost
becomes `f(x_g) + (u(x_r) − f(x_r))`, `x_r` the nearest evolved point:
clamped onto the block along each component of the region's direction
that leaves the domain through an outer face (`G + N + c` or `G + 1`,
the wall itself along a vertex-like dimension), and the ghost's own index along every
other one. In a corner region beyond an outer face along one dimension
and across a block face along another, `x_r` is therefore the block's
own ghost across that face, which a transfer fills — not the block's
last column, which made a point two blocks share depend on which block
filled it (7.1 × 10⁻⁶ of mirror symmetry lost in a closed 32² box, and two
blocks computing different fluxes at their common face, measured by
TreeGRRMHD with a region-form hook). Those ghosts are filled at phase 1
— a copy, a restriction, a mirror or a clamp — or, from a coarser
neighbour, by the prolongations onto the block's level. So each hook
region records the stage it waits for (`BoundaryRegion`'s `slot`, found
by the same neighbour search, `boundary_region`) and the clamped
indices (`clamps`), and the plan batches the regions by slot as well as
shape; `exchange_ghosts!` runs the relative hook's phase-1 batches where
every hook runs and the others after their stage
(`boundary_after_stage!`), every other hook form all at once after
phase 1, bit for bit as before. Running the corner rows after *all* the
prolongations, as first asked for, would starve a reader: a finer
block's prolongation reads a coarse block's corner ghosts beyond the
outer face in the stage after the coarse block's level, so the corner
must be filled by then; under 2:1 balance it is, since its own source
is at most one level coarser. `x_r` never lies in a region the same
launch writes — an evolved point, or a ghost transfers filled — so the
kernel reads `work` where it writes it without a race. Every fill
applies the whole condition, `regrid!`'s and `adapt_to_initial_data!`'s
included, since they go through the same exchange: one fill is the
condition's fixed point, which the tests check on NaN-prefilled data,
where the same hook run after phase 1 alone leaves ghosts undefined.

**Reflecting faces** are transfers, not hook calls. A ghost region
in direction `δ` that crosses reflecting faces in the dimensions of a
mask `m` is the mirror image of a region that lies inside the domain.
Zero the masked components of `δ` to get `δ′`. The mirror image is then
the block's own interior next to the wall when `δ′ = 0`, and otherwise
it lies in the node adjacent to the block in direction `δ′`, at the
block's own extent along every masked dimension. The source is whatever
the ordinary search finds in `δ′`:

- the block itself (a copy);
- a same-level neighbor (a copy);
- a coarser one (a prolongation);
- finer ones (a restriction, from the children on the wall side only:
  the others cover the half of the tangential extent that the mirror
  image does not reach).

If `δ′` leaves the domain through an outer face, the region is the
hook's, as before.

Along each masked dimension, the one-dimensional stencil is the ordinary
*tangential* one (the `δ_d = 0` stencil of the same kind and child
offset) with its **target rows remapped** by the mirror `j ↦ j*`:

| | low wall | high wall |
|---|---|---|
| cell-centered | `j* = 2G + 1 − j` | `j* = 2(G + N) + 1 − j` |
| vertex-like | `j* = 2(G + 1) − j` | `j* = 2(G + N + 1) − j` |

The source windows and weights are the ordinary ones, so `Stencil1D`
and the transfer kernel do not change. The kernel only multiplies the
result by a per-variable factor, the product of the variable's parities
over the masked dimensions. It keeps a table of these factors on the
field set, not in the schedule: a schedule still belongs to a layout,
and parity belongs to the variables. The mirror image of a ghost slab
lies inside the own range and within its wall-side half, since
`G ≤ N/2`, which is `N ≥ 2G`, asserted when the field set is built.
Along a vertex-like dimension the mirror is about the wall plane, the
block's own on both sides (M22): its image `2(G+1) − j ≤ 2G + 1` lies in
the wall-side half of the closed range under the same bound. A mirrored
restriction along such a dimension reads its finer source over the
child's closed half, mid-plane included (`mirror_restriction`): at
`N = 2G` the outermost ghost beyond a high wall mirrors onto the
mid-plane, which the halved range of phase 1 gives the lower child,
while the wall-side source is the upper one; that child holds the point
at its low plane, a secondary, final after stage 0, and the read is in
the stencil, where `stage_groups` sees it.

Phasing needs no new rule. A mirror copy or restriction reads interiors
only and joins phase 1; a mirror prolongation targets the block's own
level and joins the sweep at that level. This is what the hook could not
do. At a mixed edge or corner region whose tangential neighbor is
coarser, the mirrored values are the block's *own* prolongated ghosts,
and the hook, which runs before the sweep, would have read them stale.

**Outflow faces** are the same transfers with the target rows
**clamped** instead of mirrored: every ghost row beyond the face takes
the tangential stencil's row at the nearest owned row,

| | low face | high face |
|---|---|---|
| every centering | `j* = G + 1` | `j* = G + N + c` |

over the whole ghost slab. Along a vertex-like dimension the wall row is
the block's own on both sides, evolved, and the ghosts beyond it take
its value. The source search, the
wall-side children of a restriction and the phasing are the
reflecting face's, unchanged — `wall_direction` returns the kind of
each wall a direction crosses, `mirror_sources!` records a clamped
dimension as mirror state 3, and `clamp_rows` builds its stencil beside
`mirror_rows`. A clamped dimension takes no sign, so it counts as
unmirrored in its map pair: a transfer that is only clamped applies the
identity, column 1, and is an ordinary one to the kernel, and one that is also
mirrored in another dimension carries that dimension's parity. A corner
region crossing an outflow face and an outer one is the hook's, as for
a reflecting face.

**The wall plane in a vertex-like dimension** is the block's own on both
sides (M22, "Closed blocks"), evolved, and the mirror maps it onto
itself. Stage P makes it its own image: an odd variable is set to zero
there, an even one is left as the state holds it — the projection `(1 +
σ)/2` on the wall's primaries, before stage 0 carries it to every copy
(*Stage P* under [Closed blocks](#closed-blocks)). A box is symmetric
under exchanging its walls without a keyword. Half-open ownership
derived the high wall point instead, by the folded interpolant `(4u₁ −
u₂)/3` at order 4, and evolved the low one ([HISTORY.md](HISTORY.md#m22--closed-blocks)).

**Rotating seams.**
A rotating seam (see [Domain and boundaries](#domain-and-boundaries))
is harder than a reflecting face in two ways. It is **non-local**: the
low face of `d1` is glued to the low face of `d2`, so the source of a
ghost lies elsewhere in the tree and can be at another level. And it
**mixes variables**: `vx′ = −vy` and `vy′ = vx`. The transfer kernel as
M10 left it can express neither. Its stencils are separable — the
source index along `d` depends on the target index along `d` alone —
so it cannot exchange axes, and it reads target variable `v` from
source variable `v`. The design keeps the stencils, the phases and the
kernel's arithmetic, and changes only where the kernel loads from.

*Orientation.* A ghost region of a block lies in the image `R^r` of
real data, `r ∈ {0, 1, 2, 3}`: `r = 1` when it lies beyond the low face
of `d1` only, `r = 3` beyond the low face of `d2` only, `r = 2` beyond
both, and `r = 0` otherwise. Since `u(R^r q) = Q^r u(q)`, with `Q` the
field set's rotation map, the ghost at `p` is `Q^r` applied to the data
at `R^{−r} p`. In global level coordinates `g` — a node's integer
position at its level, counted across the brick, with the axis at 0 —
the naive neighbor that the brick arithmetic gives maps back to a real
node as follows, every other coordinate unchanged:

| `r` | the naive neighbor `(g_{d1}, g_{d2})` | the real node |
|---|---|---|
| 1 | `g_{d1} < 0 ≤ g_{d2}` | `(g_{d2}, −1 − g_{d1})` |
| 3 | `g_{d2} < 0 ≤ g_{d1}` | `(−1 − g_{d2}, g_{d1})` |
| 2 | both negative | `(−1 − g_{d1}, −1 − g_{d2})` |

A real node beyond a high face leaves the domain, and the region is the
hook's, as for M10's `δ′`: the hook sees outer faces only, never the
seam. All the neighbors of one block in one direction share one `r`,
since the seam lies on a root boundary at every level, so the
orientation belongs to a (block, direction) pair and the neighbor
search returns it with the keys. In the real frame the search runs in
the rotated direction `R^{−r} δ`, and a finer neighbor's child offset,
which a restriction's stencils depend on, is taken back into the
virtual frame by the same permutation and flip as the coordinates.
With `(a, b)` the components
along `(d1, d2)`, the direction from the real leaves (`real_direction`)
and the virtual child offset of a real offset `o` (`virtual_offset`)
are

| `r` | `R^{−r} δ` | virtual offset |
|---|---|---|
| 1 | `(δ_b, −δ_a)` | `(1 − o_b, o_a)` |
| 2 | `(−δ_a, −δ_b)` | `(1 − o_a, 1 − o_b)` |
| 3 | `(−δ_b, δ_a)` | `(o_b, 1 − o_a)` |

The offset follows because the parent of a node maps to the parent of
its image (`−1 − g` halves to `−1 − ⌊g/2⌋`), so a child turns about its
parent's centre. The test derives both from turned `Rational` boxes,
not from these formulas. Where the step finds no leaf, the search
still returns the orientation of the region it stepped into, the one
the hook's region lies in.

*The virtual frame.* A transfer's stencils are built exactly as though
the source sat at its **virtual position**, where the asking block sees
it across the seam, with the target's layout. A same-level source is
then a copy, a coarser one a prolongation and finer ones a restriction,
with the ordinary one-dimensional stencils for that kind, direction
and child offset, so the stencil builders do not change. What is left
is to read the virtual source's points out of the real array.

*The axis map.* The kernel turns a source point's virtual stored index
`k` into the real stored index with an `AxisMap`, a permutation of the
dimensions and a flip per dimension, applied in the source load. Along
a flipped dimension `k ↦ n_d + 1 − k`, with `n_d` the source array's
stored size along `d`. One formula serves cell and vertex centering
alike, because the flip reverses the stored array, ghosts onto ghosts
and the closed range onto itself. In the plane:

| `r` | real index along `d1` | real index along `d2` |
|---|---|---|
| 1 | `k[d2]` | `n + 1 − k[d1]` |
| 2 | `n + 1 − k[d1]` | `n + 1 − k[d2]` |
| 3 | `n + 1 − k[d2]` | `k[d1]` |

and the identity elsewhere. The flipped dimensions are always the real
source's dimensions normal to the seam. The variable map is applied in
the same load: for target variable `v` the kernel reads source variable
`σ_r(v)`, from the set's tables (`MapTables`) at the column of the turn,
which hold the composed map per orientation beside the parity factors
and move to the device with them.

*Why no fix-up pass.* Filling the seam ghosts as ordinary copies and
then mixing them by a second pass is not needed. A 90° rotation of any Cartesian tensor component is a **signed
permutation** of components, so `Q^r` splits into two halves, each of
which goes where M10 already put something:

- the **permutation** is a variable remap on the source load, beside
  the axis map;
- the **sign** is the factor of the transfer's column on the target,
  where M10 puts the parity. A column is a map pair, turns after mirrors
  (*The tables have a column per map the forest applies* under
  [Variables and their symmetries](#variables-and-their-symmetries)), so
  a seam transfer that is also mirrored (a reflecting low face in `z`
  with the rotation in `xy`) multiplies one factor, the parity times the
  rotation's sign.

So a rotated transfer is part of one replay of the schedule, in the
ordinary phases, on every backend; no ghost is written twice, and none
is read in a provisional state. A fix-up pass would have had to run
inside the phases, not after them, since a prolongation may read a
coarse source's rotated ghosts. The kernel reaches a rotated source
through an accessor, as it reaches M7's packed buffers, and an ordinary
group launches it unchanged. Under MPI the pack applies the axis map
and the permutation and computes the unscaled sum, and the unpack
applies the sign through its column's factor, as it applies the parity,
so the unpacked value is the serial kernel's bit for bit (see "The parity
factor is applied when unpacking" under
[Distributed meshes](#distributed-meshes)).

*Conformity*. Leaves across a seam face
are at the same level: `balance!` refines a leaf across a seam face
that is coarser by any amount, not only by two levels or more, and the
checked `leaves` path and `isbalanced` enforce the same rule. A family
on one seam face is coarsened only together with its image, since
completion undoes any other coarsening there, as it undoes every
coarsening balance cannot support. Two things follow:

- No coarse-fine face crosses the seam, so the interface restriction
  never does (see [Conservation](#conservation-at-coarse-fine-faces)).
  Otherwise it would have to overwrite a block's owned seam plane from
  the rotated image of a finer neighbor's, a transfer with no other
  use.
- The two owned seam planes of a vertex-like set (below) are evolved at
  one resolution, from same-level ghosts that are each other's images,
  so the objection M8 raised against two copies of a point — at a
  coarse-fine face their ghosts differ and they drift apart — does not
  arise.

The cost is that refinement at one seam face refines its image at the
other, which a problem with this symmetry wants anyway: a feature at
the seam is at both faces. Edge and corner regions across the seam,
such as a block on the low face of `d1` asking in direction `(−1, +1)`
in the plane, are not covered by the rule, and can still meet a
difference of one level. They are prolongations and restrictions
through the rotation, which the virtual frame builds like any other.
A single regrid still moves a block by at most one level. Before it the
forest is conforming, so a leaf and its image are at one level; the
marks move each of them by at most one; and the seam rule raises a
leaf only to its image's new level, at most one above its own old one.
The transfer asserts this, as it does today, and a test exercises it.

*Phase 1 stays race free.* A rotated copy or restriction reads only the
real source's **owned** points, as an ordinary one does. The flipped
dimension is the real source's dimension normal to the seam, and the
target reads the virtual source's points nearest itself, which are the
real source's points nearest the seam: its low owned points. In a
vertex-like set the virtual source's high shared plane, flipped, is the
real source's owned seam plane. It lies where the target's own owned
seam plane lies, which is not a ghost, so no copy targets that position
and none reads the plane. The tangential dimension is not flipped by a
quarter turn and is read as an ordinary transfer reads it; a half turn
flips it, and *Half turns* below says what that takes. That was checked by hand in the
design, and the `NaN` test checks it again. Phase 2 needs no new rule: a
rotated prolongation targets the block's own level and joins the sweep
there. The ghosts it reads in its coarse source are the virtual
source's, which the flip maps to the real source's ghosts — the virtual
high ghosts facing the target are the real low ghosts beyond the seam —
and these are filled in phase 1 or in an earlier step of the sweep, as
for any prolongation.

*The seam planes on closed blocks*. In a vertex-like set the low plane
of `d1` and the low plane of `d2` are both own planes, every face plane
being a block's own, and they are the same points under `R`: copies,
one number through the turn after every fill, as *Seams* under
[Closed blocks](#closed-blocks) says, the axis projected onto the turn's
invariant part. The wave test measures the two planes 0 apart, and a
quadrant's norm a quarter of the full plane's.

*Asymmetric layouts, and pairs*. The virtual frame needs the rotated source to have the target's
layout. A set whose layout is symmetric under exchanging `d1` and `d2`
— `G[d1] == G[d2]` and `c[d1] == c[d2]`, which holds for cell- and
vertex-centered sets and for any set staggered alike along `d1` and
`d2`, such as the `z`-face and the `z`-edge, at equal ghost widths
there — rotates into itself. One that is not has its rotated image
in the set with the swapped layout: `B_x`, face-centered in `x`, takes
the value `−B_y` across the low face of `x`. Two cases:

- **`G = 0` in both plane dimensions**, as for TreeHydro's and Burgers'
  fluxes: the set has no seam ghost region at all. None of its
  exchange regions has a negative component in the plane — along its
  stagger the one region is the shared plane at a block's high face —
  so none crosses the seam. An asymmetric layout
  with `G = 0` along both plane dimensions is cell-centered along one
  of them, and `check_operators` refuses `G = 0` along a cell-centered
  dimension for every point-value order and the conservative family
  along a vertex-like one, so no ghost schedule serves such a set: it
  is never ghost-filled, and is regridded as `fs => nothing`, as the
  fluxes are today. The field set takes it without a partner.
- **Otherwise**, as for `B_x` and `B_y` of constrained transport with
  `G > 0` in the plane: the two sets are filled as a
  **`RotationPair(a, b)`**, each from the other across the seam. An
  orientation of 1 or 3 reads the partner's working array, and 2 reads
  the set's own, since two quarter turns map a layout onto itself.
  `RotationPair` is an exported immutable value: two field sets over
  one forest with each other's swapped layout, the same `nvars`,
  element type and backend, and maps with `Q_a Q_b Q_a Q_b = I`; it
  refuses anything else, with the reason. It builds the composed tables
  — for `a`'s targets `Q_a`, `Q_a Q_b` and `Q_a Q_b Q_a` for
  `r = 1, 2, 3`, the first and last reading `b` — and symmetrically for
  `b`. `regrid!` swaps `work` in place, so a pair stays valid across
  regrids. Each set keeps its own schedule and operators; a transfer's
  stencils are its target's.

  `fill_ghosts!(pair, (sa, sb); boundary)`, with one hook for both sets
  or one each, runs the two schedules' stages merged by (stage,
  member): phase 1 for `a` and then `b`, then the hooks, then each
  phase-2 target level for `a` and then `b`. A prolongation may read
  its partner's coarser ghosts, which an earlier step of the merged
  sweep has filled. Under MPI each stage completes before the next
  starts, so the two members share a stage's tag, MPI's
  non-overtaking order keeping their messages apart. What a stage
  completes before the next is its receives — its sends are waited on
  at the end of the fill, as in every fill since M7 — and that is
  enough. A stage sends at most one message to each peer, and every
  rank runs the merged stages in one order, so between two ranks `a`'s
  message of a tag is sent before `b`'s, and `a`'s receive of it is
  posted, and completed, before `b`'s is posted; MPI matches two
  messages of one tag between one pair of ranks in the order they were
  sent, so `a`'s receive takes `a`'s message. The regrid's transfers of
  the two members share tag 50 for the same reason, as several field
  sets' have since M7. A
  plain `fill_ghosts!` on an asymmetric set whose schedule has odd
  orientations refuses, saying to fill it as a `RotationPair`.
  The schedule records nothing for
  it. The fill decides from the layout, `G[d1] > 0 || G[d2] > 0`,
  which holds exactly when the serial schedule has transfers of odd
  orientation — every block on a seam face then has a nonempty region
  beyond it — and is the same on every rank, where a schedule's own
  groups are not: a rank whose blocks are off the seam has none, and a
  refusal on some ranks only would leave the others waiting in the
  exchange.
  `regrid!` takes the element
  `pair => (sa, sb)` beside `fs => schedule` and `fs => nothing`, fills
  the pair once before either set moves, and moves each set with its
  own schedule's operators; the transfers themselves are
  `δ = 0` and never cross the seam. A plain `fs => schedule` of an asymmetric
  set with ghosts in the plane is refused there, among the collective
  checks, with the pair named, since its fill would be refused further
  down on every rank alike; `fs => nothing` fills nothing and is
  allowed. `adapt_to_initial_data!` builds its schedules itself, so its
  pair element takes operators, not schedules: alone, through its pair
  form, `adapt_to_initial_data!(pair, operators; initial, flag | flags,
  …)`, with `initial` and `boundary` one for both sets or a tuple of
  two, `flags` called with the pair, and the two schedules returned;
  beside other sets, as `pair => operators` or `pair => (operators,
  hooks)` in its tuple form ("Regridding"). It fills ghosts before it
  flags, for a criterion that reads them, which is why it needs the
  pair at all.

*Half turns*. A half-turn seam (see
[Domain and boundaries](#domain-and-boundaries)) has orientation 2
only. The machinery above serves it unchanged:
- the kernel;
- the axis map, which flips both dimensions of the plane and exchanges
  none;
- the tables: the half turn's column holds the set's `halfturn` map
  itself, its variables and its signs;
- the MPI path, and conformity's rule.

What changes is where a step lands and which target points a source
covers:

- *The real node.* A naive neighbor with `g_{d1} < 0` lies in
  orientation 2, whatever its `g_{d2}`, and maps to
  `(−1 − g_{d1}, n₂ − 1 − g_{d2})`, with `n₂ = roots[d2]·2^l` the
  nodes along `d2` at the level. A step beyond a face of `d2` is an
  ordinary step beyond an outer face. The real direction and the
  virtual offset are those of `r = 2`: the seam is a root boundary at
  every level and the axis lies on one (`roots[d2]` even), so the
  parent of a node maps to the parent of its image (`n₂ − 1 − g` halves
  to `n₂/2 − 1 − ⌊g/2⌋`), and all the neighbors of a block in one
  direction share the orientation. Conformity is the same
  `balance_slack` rule, a face direction across the seam; here it
  relates a leaf to one on its own face.
- *The flipped tangential dimension.* A quarter turn flips only
  dimensions normal to the seam, which is why a rotated copy reads only
  the real source's points nearest the seam (*Phase 1 stays race free*
  above). A half turn also flips `d2`, which is tangential to the seam.
  The flip `k ↦ n + 1 − k` maps a block's own range onto itself, the
  closed range along a vertex-like `d2` (M22) as the cell range along a
  cell-like one, so the seam slab takes the ordinary partition: a copy
  reads the real source's own points, final after stage 0, and a
  restriction, injection along a vertex-like `d2`, its children's, both
  inside the own range by `N ≥ 2G`. A prolongation runs in phase 2 and
  reads filled ghosts anyway. (Under half-open ownership the flip did
  not carry owned points onto owned points, and the slab was shifted one
  plane, `seam_shift`; closed blocks removed it, HISTORY.md, M22 step 2.)

- *Hook regions.* A region whose image leaves the domain leaves through
  a face of `d2` (the low or the high one, since `P` exchanges them) or
  through the high face of `d1`, and all three are outer. So the hook
  still sees outer faces only. It is evaluated at the virtual position,
  outside the half plane, and a hook covariant under the half turn,
  such as `boundary_by_coordinates` of covariant data, gives there what
  the image would get, as for a quarter turn.
- *The seam half-planes on closed blocks.* In a vertex-like `d1` the
  seam plane `a = 0` is own to the blocks on it, and its points at
  `x_{d2}` and `lo_{d2} + hi_{d2} − x_{d2}` are an orbit: copies, one
  number through the half turn, the upper one the primary; the axis
  line, `a = 0` on the centre plane of `d2`, is its own image and is
  projected (*Seams* under [Closed blocks](#closed-blocks)). The wave
  test measures the two halves 0 apart on the refined half plane (9 ×
  10⁻⁶ under half-open ownership), and the full plane is an oracle to
  rounding for a vertex-like `d2` as for a cell-like one.

A periodic `d2` would be consistent with the flip, which is a symmetry
of the torus, and reflecting or outflow faces of `d2` or the high face
of `d1` with it; they are refused, and open (see
[Open questions](#open-questions)).

**Glued faces** (M17; the forest is "A multi-patch forest" under
[Domain and boundaries](#domain-and-boundaries)). A glued face is a seam
in general position: the source of a ghost lies in another patch, at the
same level across the face, which conformity keeps so, and possibly at
another level across an edge or a corner, with its axes permuted and
reversed by the glue's map. The machinery of the rotating seams serves
it unchanged — the virtual frame, the stencils built there, the
kernel's oriented read through `RotatedSource`, the phases and the MPI
path, where the pack applies the axis map on the sender and the unpack
is the plain copy it always is. What is new:

- *The axis map comes from the table, and travels by value.* `GroupKey`
  carries `axes`, an `Int8`: the code of the glue's axis map
  (`axes_code`), 0 for the identity and off a glue, ordered after
  `orientation` in `keyorder`, so both ends of a message derive one
  layout. The code is a function of the map alone, so nothing is
  deduplicated during the schedule build, which would have obliged every
  rank to do it in the same order. Until M22 it was the slot of the
  glue's table entry; the map serves a copy or a restriction as well,
  merges the groups of glues with one map, and does not grow with the
  number of patches (*Glues* under [Closed blocks](#closed-blocks)).
  `TransferGroup` carries the axis map itself, `perm::NTuple{D,Int8}`,
  `flip::NTuple{D,Bool}` and `turned::Bool`, computed on the host when
  the group is built (`group_axes`): `axismap` of the orientation across
  a seam, the glue entry's own map across a glue, the identity
  otherwise. `rotated_source` reads them and `run_group!` dispatches on
  `turned`, not on `orientation ≠ 0`: a glued group has orientation 0
  and may still be turned, and one glued by the identity is not turned
  and runs as an ordinary copy. `RotatedSource`'s type and the kernel
  are unchanged, so the device path compiles what it compiled before.
- *No variable map*, but across a turned entry (M21, "Turns" under
  [Symmetries on patches](#symmetries-on-patches)), which applies the
  set's `rotation` or `halfturn` map. Across a glue an application that stores physical,
  Cartesian components needs the identity: the ghost is a single-valued
  field at a point both patches have a name for. So a glue's column
  carries every variable of a Cartesian set onto itself, the oriented
  read takes that identity map, and the transfer is not scaled unless it
  is also mirrored (*The tables have a column per map the forest
  applies* under [Variables and their
  symmetries](#variables-and-their-symmetries)). There is no per-interface
  variable map, for an application that stores patch-local components:
  across field sets whose ghost geometry differs — an element scheme's
  gradient sets, `G = e_d` each — neither the field set nor a pair could
  express one. The way around it is the application's: store Cartesian
  components in one set with faces-only ghosts, and contract with the
  Jacobian in the kernel.
- *A patch corner is refused where it would be read*, unless its two
  glued faces compose (M21, *The corner at an axis* under
  [Symmetries on patches](#symmetries-on-patches)). A ghost region
  beyond two glued faces at once has no one block across it, and the
  search finds nothing there, which `block_sources!` would hand to the
  hook as though it lay beyond an outer face. So `GhostSchedule` refuses
  it, among its collective checks and before any search, from the
  connectivity's `corners` flag and the layout (`check_patch_corners`):
  for every patch glued at faces of two dimensions, a set whose target
  range beyond both faces is nonempty. An element set never reaches one:
  it is filled on faces only, and the faces-only filter removes every
  edge and corner direction before the search. So on a cubed sphere an
  element set fills and a cell- or vertex-centered set is refused,
  except one whose ghost widths leave the corner region empty — a set
  with `G = 0` along one of the two dimensions — and that is not
  vertex-like along both: such a set holds points on the corner line
  itself (M22), shared by three or more patches, whose copies one glue
  at a time does not reach, and is refused whatever its ghost widths.
  Patch corners for cell and vertex sets that copy are not in the
  design; a set interpolated across its glues fills them.
- *The layout must survive the map* (`check_glue_layout`, also among
  the collective checks). A turned source is read with the target's own
  stored size and offsets through the axis map, so along axis `a` of the
  patch across a layout must hold its points as along `perm[a]` here:
  the same ghost width and the same centering, as `symmetric_layout`
  asks of a set that turns into itself across a seam. Unlike a seam's,
  a glue has no partner set for a layout that does not, unless the set
  is in a group (below); it is refused, saying why. A reversed vertex-like axis, refused under half-open
  ownership, carries a closed range onto a closed range (M22) and fills
  as any other. A set interpolated across its glues
  ([Finite differences across a glue](#finite-differences-across-a-glue))
  is checked too, at a turned entry in full, since it copies there, and
  at a kinked one for the centering alone: its ghosts there are
  interpolated in its own layout, so the ghost widths may differ, but a
  set whose stagger the map carries onto a dimension held otherwise has
  points on the glued face that are no points of the patch across, but
  of another set, which stage A could not read. Such a
  set, an edge or a face set across a glue that exchanges its axes,
  holds a component along a logical axis, which the glue carries onto
  another set; alone it is refused, copied or interpolated, the message
  naming a group as the way. In a group of sets that the maps carry onto
  each other (M25, *Chart components and groups* under
  [Variables and their symmetries](#variables-and-their-symmetries)) the
  same check is asked of the members: along axis `perm[a]` here a target
  holds its points as the member it reads, the one its tables name for
  the entry's map, holds them along `a` across, the axis correspondence
  the tables' `index_action` gives, so the two agree. One function asks
  both, a set alone being a group of one that reads itself.
  `UnifySchedule` makes the same check, since its stage 0 copies across
  a glue and its stage A averages, and a flux with no ghosts builds no
  `GhostSchedule`. It refuses a patch corner's line as well, for a set
  that copies and is vertex-like along both glued dimensions there: it
  has no ghost region to refuse, but its stage 0 reaches the corner
  line's copies one glue at a time, as the fill's does.
- *Phase 1 stays race free*, by the seam's argument: a copy or a
  restriction across a glue reads the real source's owned points nearest
  the face, and the layout refusals above are what keep that true along
  a reversed axis. A prolongation across a glue edge or corner reads its
  coarse source's ghosts, filled in phase 1 or an earlier step of the
  sweep. `stage_groups` lets no level with a prolongation across a glue
  join a group, turned or not: conservative, since only edges and
  corners can be coarse-fine across a glue, and correct for the seam's
  reason.
- *The hook sees outer faces only.* A glued face has a block across it
  — `wall_direction` keeps the component of a step through it, and the
  search finds the patch across — so its ghosts are transfers, and the
  hook's regions are those beyond the unglued faces. The hook can be
  handed the patch of its block ("The patch of a point" under
  [Application interface](#application-interface-sketch)): the boundary
  plan holds `block_patches`, uploaded at schedule build, so a hook does
  no tree query per fill.

`show` of a schedule says how many of its transfers are turned across a
glue. The tests compare a brick cut into patches glued as it was, and
patches laid out with their axes swapped and reversed, against the brick
over every stored point, uniform and refined beside the glue (see
[Tests](#tests)).

Edge and corner ghost regions are always filled — some stencils don't
need them, but filling unconditionally is simpler, and cross-derivative
stencils do. Application kernels are strictly block-local: neighbor data
is visible only through ghost cells.

Transfers are **batched by stencil**: everything sharing a kind, a
direction, a child offset, a mirror state per dimension — none,
mirrored rows, the vertex-like upper wall row, or clamped rows — and an
orientation and a glued face shares one set of one-dimensional stencils
and so one kernel launch. The orientation and the glue join `keyorder`
as well, so both ends of an MPI message still derive one layout. A group
carries its orientation, an `Int8`, and its axis map by value, computed
when the group is built — the identity for an ordinary group — and
its catalogue entry, `mapcol`, an `Int32`. The axis map takes `2D + 1` bytes, so a group
is larger than it would be without it (160 bytes at `D = 3`); that does
not matter, since a schedule holds groups by the hundred, not by the
block, and a group never reaches a kernel whole. Prolongations are
additionally batched by *target level*: the batch is
the unit the phase-2 sweep
schedules, so a batch spanning two levels would be filed under one of
them and the coarsest-target-first order would be quietly lost wherever
three levels meet. Batching is an implementation detail of a
phase, not the unit of parallelism: see
[Parallelism](#parallelism) for how a phase is actually run.

Neighbor finding is a regridding-frequency operation; ghost filling runs
at every RHS evaluation. The ghost-fill **exchange schedule** — the flat
list of copy/prolongation/restriction source–target region pairs — is
therefore precomputed whenever the tree changes and cached;
`fill_ghosts!` only replays it. Tree queries (`neighbor_keys` and
friends) must never appear in the per-evaluation path. The forest
carries a generation counter, bumped on every leaf-array change, so a
stale schedule is detected in O(1) — a leaf count is not enough, since a
refine-then-coarsen returns to the same size with different leaves.

Restriction is otherwise only needed when coarsening during regridding
and for analysis/output — there is no periodic "restrict fine onto
coarse" step, since no overlapping coarse data exists.

### What the ghost fill costs

The downstream profile that led to the changes below, and their before-and-after numbers, are in [HISTORY.md](HISTORY.md#what-the-ghost-fill-costs). The kernel's costs, and what was done about each:

**Bounds checking was the largest cost.** `checkbounds_indices` and its `size` calls were 15 % of
the uniform fill's self time and 25 % of the two-level one — more than
the interpolation arithmetic. Every index the transfer kernel forms is
constructed by the schedule, whose whole job is to guarantee it: a
target offset runs over the stencil's own `ntarget`, a source window is
clamped into the stored extent when the stencil is built, and
KernelAbstractions guards a partial workgroup's items with a bounds check,
so the global index never leaves the `ndrange`. So the kernel's reads and
writes are `@inbounds`. That is an assertion, and it is checked rather
than believed: CI runs `julia-runtest` with its default
`check_bounds=yes`, which overrides `@inbounds` package-wide, so a
stencil that walks out of its block fails there. The user's boundary
hook is deliberately left outside the `@inbounds` region — whatever it
indexes is checked as it would be anywhere else.

**The launch is over the target box, not over a flattened copy of it.**
The kernel took `ndrange = (prod(boxlen), nvars, ntransfers)` and
recovered the per-axis position with an integer `div` and `rem` per
dimension, per ghost point, per variable — 9 % of the uniform fill's
self time, and the largest entry after the bounds checks. It is now
`ndrange = (boxlen…, nvars, ntransfers)`, so the backend supplies the
position and no division happens at all. `map_blocks!` already launched
a `D + 1`-dimensional ndrange, so this is not new ground for the device
backends; on a GPU it does not
belong in KernelAbstractions' own `expand`. KernelAbstractions forms the index with run-time 64-bit
divisions, emulated in software, and that held the fill and the scatter
to a fifth of an H200's bandwidth; a device now launches flat and
divides by precomputed inverses, while the CPU keeps this launch — see
[The copy kernels on a device](#the-copy-kernels-on-a-device). The two boundary kernels launch the same way.

**The tensor-product sum is generated, not iterated.** `for m in
CartesianIndices(Ps)` cost its trip count in `__inc` even though `Ps` is
a compile-time constant, and it recomputed the full `D`-fold weight
product at every stencil point. The sum is a generated loop nest with
literal trip counts, which hoists `D − 1` of the `D` weight loads out of
the inner loops. Its order is fixed, not merely its accuracy: `m_1` runs
innermost, as column-major `CartesianIndices` iteration does, and the
weight product is formed as `((w₁ · w₂) · …) · w_D`, since
floating-point multiplication does not associate. Only the loads move.

**A column with one nonzero weight takes one tap**, on the CPU. In
vertex-centered refinement every other fine point along a dimension
coincides with a coarse node, and the prolongation's column there is the
unit vector exactly ([Ghost filling](#ghost-filling)). `Stencil1D`
records, per column, the row of its only nonzero weight, or zero
(`single`, decided on the host from the weights, as `unit` is, and
uploaded with them), and along each dimension wider than one point the
nest branches on it: the one tap, or the loop over the window. So a
dimension whose targets alternate averages `(p + 1)/2` taps at order `p`
instead of `p`, and the nest holds up to `2^D` copies of its innermost
body. A cell-like dimension has no such column, in either family, and
takes the loop. On one EPYC 7532 thread, at `N = 16`, this took each
prolongation stage of the downstream's nested mesh from 368 to 100 ms.

A device takes the full sum. The flat launch passes `singles = nothing`,
and for that type `stencil_sum` is generated without the branches, so
the device's kernel is the plain nest; the CPU's shaped launch keeps its
argument types and stays type-stable. With the branches, each
prolongation stage of the same mesh on an H200 (`N = 32`, 20 variables,
`G = 3`, order 6, vertex-centered) went from 1.8 to 4.1 ms, while the
copies and restrictions of phase 1 were unchanged (Symmetry jobs 578815
and 578817, 2026-10-19). Neighbouring lanes along dimension 1 alternate
between the one tap and the loop, so a warp takes both paths, and the
`2^D` bodies cost the unrolled nest its registers. With the full sum
each stage takes 1.81 ms again, and one H200's fill 7.90 ms, as on
0.2.3 (2026-10-20). A device-friendly form of the skip —
launching each parity class of a group separately, for example, so that
a warp's lanes agree — is **(open)**.

The skip is exact for finite data, so the choice by backend changes no
result. A skipped term is `0 · u = ±0`; the accumulator starts at `+0`,
and in round-to-nearest a sum is `−0` only when both addends are, so it
never becomes `−0` and adding `±0` leaves it as it was; and the terms
that remain are the same products, summed in the same order. What
differs is a `NaN` or an infinity under a zero weight, which the full
sum carries into the result and the skip does not — the choice the
per-dimension widths make for the slots outside a window — so there a
device's fill shows a non-finite value the CPU's does not. The bounded
point-value sum (`bracket_clamp_sum`) does not skip, and is the same sum
for finite data by the same argument. The suite
compares every group of a range of schedules with the skip and without
it, shaped and flat, bit for bit ("Skipping zero-weight taps fills bit
for bit"), so the flat form the suite runs on the CPU tests the device's
sum.

**The per-launch allocation is KernelAbstractions', not ours.** Rebuilding the geometry tuples costs
nothing measurable; what allocates is the argument tuple that
`Kernel{CPU}`'s varargs call boxes on the way into KA's `__run`
inference barrier — 672 B per launch, of which the group geometry
accounted for 32. Passing a slice as an offset into the group's block
lists instead of as two `SubArray`s, and dropping the two box-shape
tuples the flat launch needed, brings it to 416 B. The rest is KA's and
would take either fewer launches or a leaner launch path to remove;
neither is worth doing for allocation alone, since at ~200 launches per
fill it is well under a microsecond of time.

**The exact rational weights are memoised.** Building them in
`Rational{BigInt}` is deliberate — it is what makes them exact before
the single rounding into `T` (see [Precision](#precision)) — and it was
never in the per-evaluation path. It *is* in the per-schedule path,
which a regridding run pays at every regrid and a test suite pays once
per problem it builds, and it was recomputing the same few weight
vectors thousands of times: 39 MiB of bignums for one `p = 4` schedule,
104 MiB at `p = 6`. Lagrange weights are translation invariant — shift
every node and the target together and every difference is unchanged,
which in exact rational arithmetic is an identity — so a window of `p`
consecutive integer nodes is fully described by `p` and by where the
target falls inside it, and the package only ever asks for integer or
quarter-integer targets. A cache keyed on that pair (and one on `p` for
the conservative subcell weights) cuts a `p = 6` schedule build by 21x
and its allocation by 17x, with the weights unchanged to the last bit
because nothing about the arithmetic changed.

What is left, at one thread, is loads, floating-point work, and
KernelAbstractions' own iteration over the workgroup — which was the
single largest entry in a copy-dominated fill on KernelAbstractions
0.9's CPU backend, where each ghost point does exactly one stencil point
of work. Under PoCL (0.10) the workgroup loop is PoCL's, and this
breakdown has not been measured again.

### The copy kernels on a device

TreeGeneralizedHarmonic made its
right-hand-side kernel 8× faster on an H200, 8.5 → 1.1 ns a point, and
then found what was left of an evaluation to be TreeAMR's: `scatter!`
and `fill_ghosts!` were 0.73 of its 1.81 ns a point at `32³`, and 1.39 of
2.61 at `16³` (its `CODE.md`, "Upstream prerequisites", item 5, and "The
right-hand side on an H200"). The scatter ran at 0.96 TB/s and the
transfer kernel at 0.65, of the H200's 4.8.

**The index was the cost.** Both kernels launched over a `D + 2`-axis
ndrange with run-time extents and read `@index(Global, NTuple)`. On a
device KernelAbstractions forms that by indexing two `CartesianIndices`
— the workgroup's place in the grid, the item's in the workgroup — with
linear ids (`expand` in its `nditeration.jl`): two integer divisions per
axis, in 64 bits, which a GPU emulates in software. The downstream
counted about 1200 SASS instructions to copy one value. On the CPU none
of this happens: the backend iterates a workgroup's `CartesianIndices` by
incrementing.

**A device launches flat; the CPU keeps the shaped launch.** One kernel
serves both (`launch_positional!` and `kernel_position` in
`threading.jl`). On a device the ndrange is one axis, which `expand`
forms without dividing, and the kernel recovers its position by
multiplying with each extent's precomputed inverse
(`Base.MultiplicativeInverses.SignedMultiplicativeInverse`, the
arithmetic a compiler applies to a division by a constant), carried in a
`LinearShape` kernel argument built at each launch (about 9 ns an
extent). Its arithmetic is `Int32` when the launch has at most 2³¹ − 1
items and `Int` otherwise. On the CPU the launch is the shaped one by
owner, as before, because a flat launch there cost the scatter 2.3×
(38.8 → 89 ns a point at `16³`, 20 variables, one thread): half of that
was the inverses, and half was stores that no longer ran along a row.
Under PoCL, KernelAbstractions 0.10's CPU, it costs more (Symmetry,
pinned, `jobs/pocl-forms.toml`, at the sizes of "What it buys on an
H200" below): the scatter 36 → 193 ns a point at one thread and 2.2 →
3.1 at 64, the fill 396 → 714 and 9.9 → 12.9, and every transfer group
1.3–3 times as long (`bench/copy_groups.jl`). The
suite runs the flat form on the CPU too (`flat = true`), since CI has no
device, and requires it to fill bit for bit as the shaped form does
with the full sum, from data that hold a `NaN` and an infinity, which
the shaped form's one-tap skip drops under a zero weight (see "A column
with one nonzero weight takes one tap" under
[What the ghost fill costs](#what-the-ghost-fill-costs)). Bit for bit
but for *which* `NaN` a result is: the two forms are separate
compilations of the same sum, and where two `NaN`s meet in an addition,
x86 returns the first operand's while LLVM picks the operand order
freely. On x86 `0 · ∞` gives a `NaN` with the sign bit set, which the
data's `NaN` has not, and on a Sapphire Rapids the two forms disagree
on which `NaN` a result is in a quarter of the `D = 3` groups; nothing
in IEEE 754 or LLVM makes either one right. On ARM the default `NaN` is
the data's.
So the test compares every `NaN` as one pattern and every other value,
`±0` included, by its bits
([HISTORY.md](HISTORY.md#the-copy-kernels-on-a-device)).

**A copy skips its weights.** `Stencil1D` records whether it is one point
of weight exactly one (`unit`, decided on the host from the weights), and
the kernel of a group whose stencils are all unit takes a branch, chosen
by a run-time flag that is the same for every item of a launch: one
load, no `D` weight loads, no product. It computes `0 + x`, not `x`,
because the general sum starts from zero and `0 + 1·x` turns `−0` into
`+0`; so fills are bit-identical to 0.1.7, which was checked by digest of
the whole working array (ghosts included) over `D = 1, 2, 3`, both
centerings, both operator families, reflecting walls and rotating seams,
in `Float64` and `Float32`, and by `thread_workload.jl` and the serial
`mpi_workload.jl`, whose outputs are unchanged. `unit` comes from the
weights, not from the kind: a mirrored copy at a vertex-like high wall
interpolates the wall plane it does not own (`wall_stencil`), and a
vertex-centered `PointValue` restriction is an injection, so it is unit.

**Every run-time choice of type is compiled at every launch site.**
Inference follows each member of a union at every call site. So the copy is a
`Bool` argument (folded away for any stencil wider than one point, `Ps`
being a type parameter), the CPU's shaped launch is type-stable, and
only the flat launch hides its kernel from inference
(`Base.inferencebarrier`), which costs one dynamic call in a launch that
KernelAbstractions already dispatches dynamically. A barrier on every
launch had doubled the CPU fill's allocation, and a closure over the
launch's arguments raised it further; the form kept allocates what 0.1.7
did, plus the flag (11312 B a uniform fill against 10896). Compilation
is 65.4 s against 63.0, within its noise, and the workload's output is
unchanged.

**Element-only code goes behind a barrier, on the CPU too.** The same
effect made the element centering (M16) compile about 5 % more of the
serial `test/mpi_workload.jl` on its cell and vertex sets alone, for
two reasons: the `BoundaryPlan` held the node offsets as `nothing` or a
vector, so `GhostSchedule(fs, ops)` inferred as a `Union` of two schedule
types and every caller of a schedule was compiled for both; and every
run-time branch on `P` — the offsets passed to the position kernels as
a `Union{Nothing,Vector}`, `kind_stencil`'s `element_stencil`, the GLL
quadrature of the norm and the mass — compiled the element variant
beside every cell and vertex launch. Hence two rules. **A schedule's
type does not depend on `P`**: the plan always holds a vector, empty
without elements, and an `@inferred` test checks that the schedule's
type is the same for every layout. **Element-only code is reached
through `Base.inferencebarrier`**, with its result type-asserted: the
offsets (`with_nodes`, which passes a set without elements an inferred
`nothing`), `element_stencil`, `element_quadrature` and
`element_tables`. An element set pays one dynamic dispatch per launch,
on the CPU as well, and its variants compile when an element set first
reaches them; the cell and vertex path stays type-stable and takes no
barrier. Measured on an Apple M3 Pro under Julia 1.13 with
`--trace-compile-timing`, serially, in three alternating rounds:
`main`'s workload, which has no element set, compiles in 47.9, 47.4 and
47.3 s against this package and in 47.1, 46.1 and 46.5 s against
`main`'s, about 2 % more. The remainder is the `P` keyword of
`kind_stencil` (304 ms → 324 ms) and small amounts of inference. The
workload with its element section, three element sets with their fills,
folds and regrids, compiles in 50.6–51.7 s and runs in 49.7–50.8 s
([HISTORY.md](HISTORY.md#the-copy-kernels-on-a-device) has the numbers
before the barriers).

**What the stage groups and the one-tap nest cost to compile.** The
serial `test/mpi_workload.jl` of 0.2.3 compiles in 82.3–82.6 s with 969
compiled roots against that release (one EPYC 7543, Symmetry job
579285, three alternating runs each, the workload's output identical).
Against a build of the stage groups and the one-tap nest that also held
the since-parked per-class partition ([HISTORY.md](HISTORY.md#m13--nested-mesh-ghost-fill)),
it compiled in 86.4–86.8 s with 995 roots, and in 85.3–86.0 s with the
shaped launch passing `singles = nothing`, so the `2^D` bodies of the
one-tap nest are about 1 s of the difference, the price of its 3.7
times faster prolongations on the CPU; the rest was spread over the new
code on the default path, with no call tree standing out. A second
driver for groups, with an iterator over the stages' locals, compiled
in 88.6–89.5 s with 1034 roots, which is why there is one ("Stages"
under [Distributed meshes](#distributed-meshes)). Without the
partition, as the package is, the same workload compiles in 115.4–115.8
s with 991 roots against 110.9–111.7 s and 969 for 0.2.3, 4 % more (one
EPYC 7532, a slower node than the one above, Symmetry job 579510,
2026-10-20, three alternating runs each, the workload's output
identical).

**What it buys on an H200** (job 570290, `bench/copies.jl`, now run
by `jobs/copies.toml`: a uniform periodic mesh, 20 variables,
`G = 3`, vertex-centered, `Float64`; 0.1.7 measured in the same job
reproduces the downstream's numbers to the digit):

| ns per owned point | 512 × `16³` | 512 × `32³` | 8 × `128³` |
|---|---|---|---|
| `scatter!`, 0.1.7 → now | 0.358 → **0.182** | 0.335 → **0.140** | 0.329 → **0.116** |
| `gather!` | 0.382 → **0.147** | 0.441 → **0.136** | 0.330 → **0.134** |
| `fill_ghosts!` | 1.031 → **0.816** | 0.399 → **0.296** | 0.081 → **0.060** |
| a linear copy of the state, the floor | 0.100 | 0.093 | 0.093 |

On a two-level mesh (960 blocks of `32³`) the fill went 0.481 → 0.362.
The scatter reaches the downstream's static-stride prototype (0.14 at
`32³`) without a block size in the type. On Metal (Apple M3 Pro,
`Float32`, 64 blocks of `16³`) the scatter went 12.4 → 3.1 ns a point
against a floor of 1.9, and the fill 38.9 → 11.8. On the CPU the shaped
launch is kept, and the copies still gained, from reading the state
vector linearly and `@inbounds` (re-timed 2026-10-06 on a quiet machine,
alternating with 0.1.7; Apple M3 Pro, `bench/copies.jl` at 64 blocks of
`16³`, ns a point):

| CPU | scatter | gather | fill | copy floor |
|---|---|---|---|---|
| one thread, 0.1.7 → now | 35.8 → **11.2** | 38.2 → **11.4** | 175 → **138** | 3.0 |
| six threads | 6.7 → **6.0** | 7.0 → **4.5** | 46.7 → **44** | 2.5 |

`bench/ghosts.jl` (10 variables, `8³`): the uniform fill 2.78 → 1.98 ms at
one thread and 0.64 → 0.41 at four; the two-level fill 14.2–15.1 → 12.8
and 4.1–4.6 → 3.73. The full suite took 9m49 for 0.1.7 and 9m57 here at
one thread (1627 more tests), and 9m20 against 8m00 at eight.

**How the index is formed no longer matters** (`bench/copy_index.jl`,
the scatter's copy written seven ways, H200, `16³`, `Float64`): the
`NTuple` index 0.341 ns a point, 64-bit inverses 0.232, 32-bit inverses
0.181, the same with the store's linear index in 32 bits 0.181, shifts
and masks for a power-of-two `N` 0.181, and no arithmetic at all, the
store index read from a table, 0.189; a plain copy 0.100. At `32³` the same
seven are 0.395, 0.225, 0.140, 0.139, 0.139, 0.148 and 0.093. So a
power-of-two block size would buy nothing, and the remaining 1.8× is the
store pattern: rows of `N` values written at an offset of `G` into rows
of `N + 2G + c`. That is the layout's, an open question below
([Open questions](#open-questions), "The working array's layout").

**The fill gained less, and the layout is why** (job 570298,
`bench/copy_groups.jl`: each of the 26 groups of the uniform fill alone,
flat, shaped as through 0.1.7, and through its weights). By the length
of a group's innermost run, which is what the memory system sees:

| H200, `Float64`, 20 variables | 512 × `16³` | 512 × `32³` |
|---|---|---|
| innermost run `N` (faces and edges along the first dimension) | 579 µs, 1.24 TB/s | 1690 µs, 1.54 TB/s |
| innermost run `G + 1` = 4 | 637 µs, 0.54 TB/s | 1562 µs, 0.64 TB/s |
| innermost run `G` = 3 | 619 µs, 0.42 TB/s | 1862 µs, 0.40 TB/s |
| the whole fill | 1716 µs | 4969 µs |

- The groups with long rows are where the index cost was: shaped, the
  `16 × 16 × 4` face took 281 µs, flat 126, and the `32 × 32 × 4` one 1009
  against 424. They now run at a third to a half of the floor.
- The groups with short rows took as long shaped as flat — the index was
  hidden behind their memory traffic — and run at a tenth of the floor.
  They are two thirds of the fill. A warp's 32 values there lie in about
  eleven rows a whole stored row apart, 24 or 32 bytes of each, on both
  the read and the write side, so most of every sector moved is not
  wanted. No way of forming the index changes that; a different layout
  could, which is the open question.
- Skipping a copy's weights is worth 3–10 % of a group (`16 × 16 × 4`: 131
  through the weights, 126 without).

So the downstream's "a fill at copy bandwidth, about 4× faster" is not
reachable by the kernel alone: what the kernel could gain it has, 1.26×
on the fill at `16³` and 1.35× at `32³`, and the rest is the layout's.

### Operators

Both families' weights are built in exact rational arithmetic and rounded
once into the stencil's element type; see "Precision" above for why, and
for what that makes exact.

Prolongation and restriction are **symmetric**: both are interpolation
operators with a configurable accuracy order, matched to the
application's discretization order. Plain `2^D` averaging is a valid
restriction only at 2nd order — it is exact for finite-volume cell
*averages*, but only 2nd-order accurate for point values at cell
centers; high-order finite differencing (e.g. for the Einstein
equations) needs correspondingly high-order restriction at coarse-fine
interfaces, which are everywhere on a tree mesh. Whether an operator is
conservative is a property of the operator, not of the mesh.

The package defines the operator **interface** and is required to ship
two operator families:

- **Polynomial point-value interpolation** (finite-difference semantics:
  data are point samples at cell centers), order configurable. Order 2
  is linear interpolation, whose restriction counterpart is the `2^D`
  average.
- **Conservative prolongation/restriction** (finite-volume semantics:
  data are cell averages). Restriction is the exact volume average — it
  is exact for *any* field, so it carries no order knob (implemented as
  the fixed 2-cell stencil the point-value family shares at order 2).
  Prolongation reconstructs a polynomial over each coarse cell,
  constrained to preserve that cell's average, and evaluates fine values
  as subcell averages — locally conservative by construction because the
  two subcell weight vectors average to the unit vector on the center
  cell, independent of the data. Orders are **odd** (`1` is piecewise
  constant, `3` the familiar `±1/8` slope), built via the primitive
  function so reconstruction-from-averages reduces to ordinary Lagrange
  interpolation. Both operators are still *linear* with per-cell
  weights, so they run through the same tensor-product stencil
  machinery; the family-specific invariants are under
  [Blocks](#blocks). How the interface-order rule below transfers to
  this family is predicted and measured below.

**Bounded prolongation.** The order-3 conservative prolongation
overshoots a discontinuity by an eighth of the jump, so across a shock,
or a stellar surface where the density drops by orders of magnitude, a
fine ghost or a child the regrid makes can leave the range of the data
around it — a density below the atmosphere, or negative. Order 1 does
not, but costs the interface its order. `Operators(…; bounded = true)`
bounds it; with `Conservative` it is allowed at `prolongation = 3` or `1`
(the point-value family's bound is "Bounded point values" below).
At order 1 there is nothing to do — a child is a copy of its parent — and
the flag is accepted only so that an application can switch between the
two orders without touching it; the schedule then builds the ordinary
order-1 groups, bit for bit the unbounded ones. At order 3, per
variable, for a parent cell with average `ū`, one-sided differences
`a = ū₊ − ū`, `b = ū − ū₋` along each dimension, the monotonized central
slope `s_d = minmod(2a, 2b, (a + b)/2)`, and a child on sides
`σ_d = ±1`:

    child = ū + φ Σ_d σ_d s_d / 4,   φ = min(1, (M − ū)/S, (ū − m)/S),
    S = Σ_d |s_d| / 4,

with `M`, `m` the extremes of `ū` and its `2D` face neighbours (`φ = 1`
where every slope is zero). So every child lies in `[m, M]`: no new
extrema. The bound comes from `φ`, whatever the slope, so the slope is a
matter of accuracy alone, and there is no choice of it to offer: the MC
slope is the central one wherever the data are monotone, and it kept the
interface order where minmod did not (the tables below; the minmod
measurements are in [HISTORY.md](HISTORY.md#operators)). The children of
a cell still average to it, to roundoff — opposite children's sums are
exact negatives — so the transfer stays conservative, and linear data
are reproduced (`φ = 1` for them when `D ≤ 3`). It is not a tensor
product: it drops the mixed terms of the unbounded `3^D` stencil, so on
smooth data it differs from the unbounded operator by `O(h²)` in
`D ≥ 2`, still second order; in 1D, on smooth monotone data, it is the
order-3 operator itself. `bounded = false`, the default, is the
tensor-product operator, bit for bit as before. The bound holds
everywhere the prolongation runs — the ghost fill, the regrid transfer
and the fill the regrid does first.

*Where the mesh stops.* The bound is a property of the interpolation, as
conservation is, and needs nothing but the values. Whether a state is
physically *admissible* — a positive pressure, an entropy inside the
equation of state's window, a con2prim that succeeds — is not: it is a
joint condition on all of a cell's variables, which no per-variable
bound on conserved variables implies. That is the application's, applied
cell by cell after the mesh has done its part: over the ghosts after the
fill (`map_blocks!(…; stored = true)`), and over the new children after
a regrid. The use this is built for, TreeGRRMHD with EntropyEOS for
con2prim and admissibility, prolongates the *primitive* variables in the
ghost fill, bounded, and the conserved ones only in the regrid. For
primitives the per-variable bound has the right shape: the density and
the electron fraction stay within their neighbours' range and so within
the table's, rapidity components need no bound, and only the entropy
window, which depends on the other two, can still be missed — which the
application's projection after the fill catches. The projection is no
substitute for the bound: at a surface with coarse densities `10⁻²`,
`10⁻³` and `10⁻¹³`, the unbounded child next to the atmosphere is about
`−2.5·10⁻⁴`, which a projection resets to the atmosphere, ten orders
below the cell beside it; the bounded children are `5·10⁻⁴` and
`1.5·10⁻³`. A primitive set needs no conservation from its ghosts —
the flux fixup conserves at coarse-fine faces whatever they hold — but
the conservative family is still the one for it: its restriction is the
plain average, a convex combination, so the coarse ghosts stay bounded
too, where an order-4 point-value restriction has negative weights.

It enters the one transfer kernel rather than a kernel of its own. A
`TransferGroup` carries a `bounded` mode, `BOUNDED_CONSERVATIVE` only on
a prolongation built from bounded order-3 operators (`boundedmode`): the
schedule's local groups, its packs —
the sender computes, so the pack bounds and the unpack stays a copy —
and the regrid's groups. The mode reaches `transfer_kernel!` as a `Val`,
in the same run-time dispatch the stencil orders already go through, so
a bounded kernel is compiled only where one runs, and the unbounded path
is the code it was. The bounded sum reads the parent at the centre of
the order-3 window and its face neighbours through `transfer_load`, and
the child's side off its stencil column — `(1/8, 1, −1/8)` is the low
child, `(−1/8, 1, 1/8)` the high one — not off the target position; so a
mirrored, clamped or rotated row, whose column is its image's, and a
pack, which keeps the serial columns, need nothing of their own. The
parity or rotation sign comes afterwards, as for every transfer, and
commutes with the bounded sum, which is odd. A `NaN` neighbour would
vanish into a zero slope through `minmod`'s comparisons, so the result
carries `0 · (M − m)`, keeping an undefined source as visible as the
stencil sum keeps it. `φ` is formed where `S > eps(zero(S))`, the
smallest positive number, rather than where `S > 0`: dual numbers compare
by their derivatives where their values are equal, so on flat data whose
derivatives are not flat `S > 0` holds with the value zero, and `φ` would
be `0/0`. For floating-point data the result is the same. At such a point
the bound has no derivative, and the one given is that of `φ = 1`.
The operators' `bounded` joins what the ranks
agree on, for the schedule and for the regrid. How it came to be a
property rather than a choice of limiters is in
[HISTORY.md](HISTORY.md#operators).

**Measured** with TreeHydro (2026-10-13, its `main` against this
checkout, prolongating the *conserved* variables, which is what
TreeHydro does; deterministic counts and errors, not timings). The
static Sedov blast whose shock crosses a coarse-fine face
(`sedov_static`, `refined = :center`, the same step count for every row,
L1 against the uniformly fine run by TreeHydro's `l1_difference`, energy
drift relative to its scale):

| prolongation | `D` | floor / reset / ghost hits | L1 | energy drift |
|---|---|---|---|---|
| 3 | 2 | 0 / 4136 / 40 | 4.4066e-2 | 1.2e-5 |
| 3, bounded | 2 | 0 / 0 / 0 | 4.4117e-2 | 1.1e-15 |
| 1 | 2 | 0 / 0 / 0 | 4.4272e-2 | 1.9e-15 |
| 3 | 3 | 89 / 24576 / 4786 | 2.313e-3 | 4.3e-5 |
| 3, bounded | 3 | 0 / 0 / 0 | 1.717e-3 | 1.9e-15 |
| 1 | 3 | 0 / 0 / 0 | 1.808e-3 | 1.7e-15 |

So the bound buys order 1's freedom from floors and resets — energy
conserved to roundoff — at almost all of order 3's accuracy in 2D, and
better accuracy than either in 3D, where the unbounded prolongation's
floors and resets cost more than its order gains. TreeHydro's
interface-order study (smooth entropy wave across a static coarse-fine
face, reconstruction unlimited) measures the price on smooth data:

| prolongation | L∞ rate `D = 1` | L∞ rate `D = 2` | L1 rate `D = 1` | L1 rate `D = 2` |
|---|---|---|---|---|
| 3 | 2.034 | 2.041 | 1.971 | 2.009 |
| 3, bounded | 2.034 | 2.027 | 1.987 | 2.013 |
| 1 | 0.963 | 0.925 | 1.966 | 1.900 |
| *unrefined control* | 2.024 | 2.029 | 2.015 | 2.021 |

The bounded prolongation keeps the interface order: its finest 2D L∞
error is within 3 % of the unbounded one's. These are conserved
variables; prolongating primitives, as TreeGRRMHD will, has yet to be
measured.

**Bounded point values.** TreeGRRMHD prolongates its primitive variables
in the ghost fill and builds the conserved ghosts from them, keeping the
conservative family for the regrid of the conserved variables (its
AMR-10). The primitives are point values, and the order-`p` Lagrange
interpolant overshoots a surface as the conservative reconstruction does.
So `bounded = true` is allowed with `PointValue` at any order, and keeps
every value it interpolates within `[m, M]`, the extremes of the `2^D`
source points that enclose it — its *bracket*, the points multilinear
interpolation reads (one point along a dimension where the target
coincides with a source point). Asked for as `u_lin + φ(u_w − u_lin)`,
with `u_w` the order-`p` value, `u_lin` the multilinear one and `φ ∈
[0, 1]` the largest that stays in range, it is simply `u_w` clamped to
`[m, M]`, because `u_lin` lies in that range; that is how it is computed.
Linear data are reproduced, monotone data stay monotone, and where no
clamp acts the value is the unbounded one, bit for bit (but for `-0`), so
smooth monotone data keep order `p`. At a smooth extremum the clamp cuts
the order to first locally, as any bound must. The bound applies to
every operator that interpolates: the prolongation, in the fill and the
regrid; the restriction along a cell-like dimension at `restriction > 2`
(at 2 it is the average, a convex combination, and along a vertex-like
dimension it is injection), in the fill and in the regrid's coarsening.
Width 2 is bounded
already and takes the plain kernel, as conservative order 1 does
(`boundedmode`), so an application can switch orders without touching
the flag.

The bracket's position in the window varies by column — a shifted
restriction window, a prolongation window clamped near the stored edge —
so it cannot be read off the order-`p` weights. Each stencil of a bounded
point-value group (`BOUNDED_POINTVALUE`) therefore stacks the
multilinear weights below its own, over the same window (`stack_linear`):
rows `1:p` and `p+1:2p` of one weight matrix. The bracket always lies
inside the window — `p` consecutive integer nodes containing the target
contain the integers either side of it — so the second set needs no
window of its own, and everything that remaps target rows (mirrors,
clamps, packs) moves whole columns and carries both. The kernel
(`bracket_clamp_sum`) forms the order-`p` sum exactly as `stencil_sum`
does and, beside it, the extremes of the points whose multilinear weight
is nonzero in every dimension, then clamps; `run_group!` halves the row
count to get the order. A `NaN` source stays visible through `min`, `max`
and `clamp`, and the result carries `0 · (M − m)` as the conservative
bound's does. Admissibility stays the application's, as above: the bound
keeps each primitive within its bracket, which is what keeps a density
positive and an electron fraction inside the table.

There is **no default order**: the
right order depends on the application's differencing order via the
interface-order rule below, which the mesh library cannot know, so
`Operators` requires both orders explicitly. The application chooses
`G`; the package verifies at construction that `N`, `G`, and the
requested operator orders satisfy the invariants listed under
[Blocks](#blocks). Physics stays out of the operators: the bounded
operators above keep values within their neighbours' range, which
needs nothing but the values, while admissibility — and the choice of
which variables to prolongate — is the application's (see "Where the
mesh stops" above).

Operators are configured per field set, not per variable — and that
*is* per-variable selection: a field set is the unit of
centering, ghost width and operators alike, so conservative operators for
a density and point-value ones for a velocity are two field sets over one
forest, each with its own schedule (see [Centerings](#centerings)). The
schedule is built from a field set, `GhostSchedule(fs, operators)`, and
records the layout it was built for; field sets with the same layout may
share it, and `fill_ghosts!` checks.

**Interface-order rule:** the interpolation order `p`
must exceed the application's differencing order by two, for *both*
operators. A ghost filled by an order-`p` operator carries an `O(hᵖ)`
error; a second-derivative stencil divides it by `h²`, leaving an
`O(h^{p−2})` truncation error along the interface, so the global rate is
`min(interior order, p − m + 1)` with `m` the highest derivative order.
The M3 wave equation (2nd-order Laplacian) measured L2 rates of 1.0 /
0.9 / 1.0 / 2.0 for (prolongation, restriction) orders (2,2) / (4,2) /
(2,4) / (4,4): raising one operator alone does not help, because each
side of the interface gets its ghosts from a different one. The same
mesh unrefined converges at 2.0 with order-2 operators, which pins this
on the interface rather than the scheme. The tests assert all four
rates.

**The same rule along a stagger.** Repeating
that study on a **vertex-centered** field set — same equation, same
Laplacian, same two-level mesh, values moved from the cell centers to
the cell boundaries — changes the table in exactly the way the vertex
row of the operator table predicts, and in no other way. Restriction is
injection, which has no order, so only the prolongation order enters;
`min(2, p − 1)` is then 1 at `p = 2` and 2 at `p = 4`:

| prolongation | restriction | L2 rate, `D = 1` | L2 rate, `D = 2` |
|---|---|---|---|
| 2 | 2 | 0.99 | 1.01 |
| 2 | 4 | 0.99 | 1.01 |
| 4 | 2 | 1.99 | 1.99 |
| 4 | 4 | 1.99 | 1.99 |

all at **`G = 1`**, where the cell-centered study needs `G = 2` and
`check_operators` refuses one less; the unrefined control converges at
2.00 in both dimensions. The rows come in pairs because the two runs
are *the same computation*: a vertex-like restriction stencil is width
one with weight one whatever order is asked for, so the errors agree bit
for bit, and the tests assert that identity rather than the two rates —
it is the claim that would break first if a builder ever started using
`p` along a stagger. `G = 2` at `p = 4` likewise reproduces `G = 1` bit
for bit: the relaxed bound is not "nearly enough", it is the whole
requirement. The cell-centered study is kept verbatim beside it
(`test/wave_cell_tests.jl`) so the M3 numbers above stay under test.

**(open)** Those rates are half-open ownership's. On closed blocks (M22
step 3), with the fine block evolving both of its faces at a coarse-fine
face and the final state unified before it is measured, the same study
gives `0.97 / 0.97 / 1.92 / 1.92` in `D = 1` and `1.04 / 1.04 / 1.95 /
1.95` in `D = 2`, against the table's, which the half-open checkout
reproduced the same day. The order has not moved, only the fit over `N =
8 … 32`: continued to `N = 256` in `D = 1` the local rate reaches 0.996
at `p = 2` and 1.993 at `p = 4` (half-open: 0.999 and 1.998), and to `N =
64` in `D = 2`, 1.014 and 1.981 (1.003 and 1.995). What moved is the
error's size, in opposite directions:

- at `p = 2`, where the interface limits the rate, the L2 error is
  larger at every resolution, by 1.41 in `D = 1` and 1.46 in `D = 2`,
  and the L∞ error is the same (within 1 % in `D = 1`, to five digits in
  `D = 2`): both faces of the refined region now carry the fine face's
  Laplacian defect next to a prolongated ghost, where one did, and two
  equal errors are `√2` of one in L2 and no more than one in L∞;
- at `p = 4`, where the interior limits it, the L2 error is *smaller*
  on coarse meshes (by 12 % at `N = 8` and 3 % at `N = 32` in `D = 1`,
  8 % and 2 % in `D = 2`) and the same within 0.4 % at `N = 256`, so the
  fitted rate is lower because its coarse end improved.

The rows still come in identical pairs, and `G = 1` is still the whole
requirement. The table takes these numbers once Erik has reviewed them;
the tests assert the same tolerances on either.

The `+2` is the second-derivative case, `m = 2`. A flux divergence has
`m = 1`, so a first-order-in-derivatives scheme needs `p` to exceed its
order by *one* only — the caveat on Erik's list that the rule "is only
true if second derivatives are taken". For the conservative family, whose
orders are odd, the prediction is therefore rates **1, 2, 2** for
prolongation orders `p = 1, 3, 5` under a second-order finite-volume
scheme, and `p = 3` is the first order that does not degrade it.

**Measured** with the Burgers study of `test/burgers.jl`:
the smooth sine run to half its breaking time on the M3 two-level mesh,
unlimited linear reconstruction, Rusanov flux, `SSPRK33`, conservative
restriction (which is exact and therefore never enters), over
`N = 8 … 64` in `D = 1` and `N = 8 … 32` in `D = 2`:

| prolongation | L∞ rate, `D = 1` | L∞ rate, `D = 2` | L1 rate, `D = 1` | L1 rate, `D = 2` |
|---|---|---|---|---|
| 1 | **1.00** | **0.84** | 1.98 | 1.79 |
| 3 | 1.97 | 1.81 | 1.96 | 1.88 |
| 5 | 1.97 | 1.77 | 1.97 | 1.88 |
| *unrefined control* | 1.93 | 1.76 | 1.97 | 1.90 |

The prediction holds: order 1 costs a full order, order 3 recovers the
scheme's own rate, and order 5 buys nothing further — the refined runs at
`p = 3` and `p = 5` land on the *unrefined control's* rate, which is the
sharper statement that the interface has stopped being what limits them.

**The norm is part of the result**. The rule shows in `L∞` and **not** in an integral
norm: every L1 column above is the scheme's own rate, `p = 1` included.
An order-`p` prolongation leaves a flux defect on the coarse-fine face
and nowhere else, and the solution error it causes stays in a
neighbourhood of the face whose measure shrinks with `h`; a
volume-weighted norm multiplies the two and sees `O(h²)` whatever `p` is,
while `L∞` sees the defect's own `O(h^p)`. M3's wave study measured the
same rule in L2 because a second-derivative stencil divides the ghost
error by `h²` and radiates it over the whole domain; there the choice of
norm did not matter, and here it decides whether the effect is visible at
all. Both norms are asserted in `burgers_tests.jl`, in both directions,
precisely because picking one and believing it is the easy mistake.

**Why the defect stays local is conservation, not the flux-divergence
form.** The residual the defect
creates is a *dipole*: after the fixup both sides of the face use the
same flux, so the fine cell loses exactly what the coarse cell gains and
the residual has zero net mass. A first-order hyperbolic operator carries
a zero-mean residual nowhere — the contributions injected at successive
steps travel the same characteristic and telescope — which is what
leaves an `O(h)` bump on an `O(h)` neighbourhood and nothing downstream.
Without the fixup the fine flux error is `O(h)` at `p = 1` while the
coarse side's is `O(h²)`, so the residual has net mass `O(h)` per unit
time (the leak the drift test measures), and the equation transports it
downstream as an `O(h)` plateau. Measured: the order-1 L1 rate **falls
from 1.98 to 1.12** in `D = 1` and **from 1.80 to 1.25** in `D = 2` when
the fixup is skipped, while `L∞` stays at 1.0 either way; at `p = 3` the
leak is `O(h³)` and the rate does not see it (2.00 without the fixup).
So "the rule shows only in `L∞`" is a property of a *conservative*
scheme: a non-conservative flux-divergence scheme radiates its interface
defect as the wave equation does, and its L1 rate says so. The negative
control on the rate is asserted alongside the one on the drift.

**Interface stencils:** near a coarse-fine interface the
symmetric restriction window cannot exist — fine data across the
interface would itself be prolongated coarse data, a circularity.
Restriction therefore **shifts** its window inward (by `p/2 − 1` fine
cells at the ghost layer nearest the interface). Shifting preserves
polynomial exactness (Lagrange interpolation through any `p` distinct
nodes is exact for degree `< p`) and keeps the target inside the node
hull — interpolation, never extrapolation; the implementation asserts
this. 

Prolongation, by
contrast, stays symmetric: it may read the source block's ghosts (that
is what the level-ordered sweep guarantees), at the cost of `G ≥ p/2`.
The conservative family never shifts at all: its restriction window is
exactly a cell's own children, and its prolongation *cannot* shift —
an off-center reconstruction would no longer preserve the containing
cell's average, so the `G ≥ (p−1)/2` bound has no shifted fallback.
Stability does not discriminate between the choices here
(global `dt`, 2:1 balance); damping high-frequency interface modes
remains the job of the application's usual Kreiss–Oliger dissipation.

(Why the order is not reduced instead is in [HISTORY.md](HISTORY.md#operators).)

**Operators per centering**. Because the operator is a tensor
product, a family is a rule giving one-dimensional operators per
dimension's centering, and every constraint is checked per dimension
against that dimension's `G_d`:

| centering of `d` | family | restriction | prolongation | needs, in `d` |
|---|---|---|---|---|
| cell | `PointValue` | shifted Lagrange, even `p` | Lagrange at quarter offsets, even `p` | `G ≥ p/2`, `N ≥ 2G + p/2 − 1`, `N ≥ p` |
| cell | `Conservative` | 2-cell average | subcell averages of the reconstruction, odd `p` | `G ≥ (p−1)/2` |
| vertex | `PointValue` | injection | Lagrange at integers / half-integers, even `p` | `G ≥ p/2 − 1` |
| vertex | `Conservative` | injection | Lagrange at integers / half-integers, even `vertex_prolongation` | `G ≥ vertex_prolongation/2 − 1` |

The first two rows are the cell-centered ones; the third follows from
[Ghost filling](#ghost-filling) and is measured twice — as exactness to
degree `p − 1` and no further, over all `2^D` centerings in `D = 1, 2, 3`
at `p = 2` and `p = 4`, with `G = p/2 − 1` accepted where `G = p/2 − 2`
is refused; and as the convergence rate of an application
that reads those ghosts, in the vertex-centered wave table under
[the interface-order rule](#operators) above.

**Staggered conservative sets.** What a face- or edge-centered quantity
stores is an *average* along its cell-like dimensions and a *point
value* along its vertex-like ones: a magnetic flux through a face
divided by its area, a vector potential's line integral along an edge
divided by its length. So the conservative family on such a set is the
tensor product of the two rules, the last row: conservative along the
cell-like dimensions, point values along the vertex-like ones, at an
even width that the family's odd `prolongation` does not name, so it is
a keyword of its own, `vertex_prolongation`, required — with no default,
as for every order — wherever a conservative set has a vertex-like
dimension, and refused without it. The restriction needs nothing new:
the point-value builder at width 2 is already the two-cell average along
a cell-like dimension and injection along a vertex-like one, and the
prolongation chooses its builder per dimension in `prolongation_stencil`,
the one place both the schedule and the regrid take it from. A coarse
edge's line integral is then the sum of its two fine edges' after a
restriction (the average), a prolongation (subcell averages along the
edge, which average to it) and so a ghost fill and a regrid; the fine
edges strictly inside a coarse face cancel in its circulation, so the
circulation around a coarse face is the sum around its fine faces, and
with `B = curl A` the flux through it the sum of theirs. A face set's
flux is conserved the same way. The point-value family interpolates along
the edge instead, which is what TreeGRRMHD measured as a drift of the
flux across levels (its AMR-9): 5.8 × 10⁻⁴ of its scale in an eighth of
a period of an oblique Alfvén wave on a two-level box, against
5 × 10⁻¹⁷ uniformly. The tests check the stronger per-edge statement,
on data with no structure, with the point-value family as the negative
control (`test/staggered_conservative_tests.jl`). A cell-centered set
ignores the keyword, bit for bit. `bounded = true` is not implemented
together with it: the bounded conservative kernel assumes an order-3
cell stencil in every dimension, and nothing needs the combination yet.
Fluxes and EMFs are still never ghost-filled or transferred, and
constrained-transport `B` evolved as a face set still needs a
divergence-preserving prolongation that is not a tensor product; an edge
potential `A`, transferred conservatively, gives `B = curl A`
divergence-free by construction.

**The element-local family** (`ElementLocal`, M16) is the one family of
an element set (*The element centering* under
[Centerings](#centerings)), and no other set takes it:
`check_operators(N, G, centering, P, ops)` requires it exactly for
element sets, both ways, since an equally spaced family would
interpolate Gauss–Lobatto nodes as if they were equally spaced and the
element family has no operators for equally spaced data. It takes no
orders. `Operators(family = ElementLocal)` checks for the family before
the missing-order check and refuses `prolongation`, `restriction`,
`bounded` and `vertex_prolongation`: every operator follows from `P`,
which is the set's, and bounding one would break the compatibility
below. `ghost_layers_read` is 0 for it. The operators are tensor
products of one-dimensional ones as for every family, so `Stencil1D` and
the transfer kernel are unchanged; only the weights are new, and how
they are built is under [Precision](#precision).

- *Normal to the face*, for every kind of transfer — copy, prolongation
  and restriction — the ghost is the neighbour's face-adjacent owned
  plane: injection, the copy's stencil whatever the two levels. The ghost
  sits at the face and so does that plane, on the other side; the two
  face nodes are one point, and the ghost takes the neighbour's value
  there.
- *Tangentially*, a copy is the identity. A fine ghost from a coarser
  neighbour is `I`, the coarse element's degree-`P` polynomial at the
  fine nodes: a row of width `P + 1`, **exact to degree `P`**. A coarse
  ghost from finer neighbours is the lumped compatible restriction
  `R = M_c⁻¹ Iᵀ M_f`, `R[k, j] = ŵⱼ ℓₖ(ξⱼ′)/(2ŵₖ)` over the `2(P+1)`
  nodes of the two fine elements that cover coarse element `k`'s,
  `ξⱼ′` a fine node in the coarse element's coordinate: width `2(P+1)`,
  conserving `Σŵu`, and **exact to degree `P − 1`, not `P`**.
- In 1D the face is a point and all three kinds are injection, exact for
  any data.
- Every window lies inside the source's owned range — the operators read
  whole elements, and `N mod 2(P+1) = 0` keeps those inside a block —
  which is asserted when the stencil is built, and is what makes every
  element transfer phase 1's ([Ghost filling](#ghost-filling)).

*Why the coarse ghost is `R`.* An element-local summation-by-parts
derivative is `D_d = d − ½(b − F)` per element, `F` the coupling to the
neighbouring element's face values. The own-element part `W(d − ½b)` is
skew by the GLL summation-by-parts property, so the energy
`E = ½Σw(v² + Σ_d (D_d u)²)` is an exact invariant of the semi-discrete
system when the coupling blocks across every face satisfy
`W_c D_cf = −(W_f D_fc)ᵀ`. Across a coarse-fine face normal to `d`, with
the face quadratures `M_c` and `M_f` (the tensor GLL weights of the
tangential dimensions), the fine side reads the coarse values through
`I` and the coarse side the fine ones through `R`, and the condition
becomes `M_c R = Iᵀ M_f`: the coarse ghost is the adjoint of the fine
one in the GLL inner products. Given `I`, that defines `R`; any other
coarse ghost, the exact `L²` projection included, breaks the skew
symmetry and the energy argument with it. The price is one degree
tangentially. The same `R` serves a field's exchange and that of each
of its gradients. The tests check the adjoint identity
`Σ W_c c g_c = Σ W_f f g_f` across every coarse-fine face to `1e-14`
relative. A regrid coarsens by the exact projection instead
([Regridding](#regridding)). **(open)** Whether the coarse ghost's
degree `P − 1` costs a scheme accuracy in `D ≥ 2` is TreeWaveOLDG's to
measure; if it does, a degree-preserving compatible operator through a
finer mortar is the remedy.

### Conservation at coarse-fine faces

With a global timestep, conservation requires only that the flux a
coarse cell sees on a coarse-fine face equals the area-weighted sum of
the `2^(D-1)` fine-face fluxes — a purely spatial condition, enforced
within a single RHS evaluation. No flux registers or time-accumulated
corrections are needed (they only exist to bridge subcycled timesteps).

Mechanically this makes a conservative RHS **three steps**: (i) all blocks
compute face fluxes, (ii) fluxes at coarse-fine faces are restricted
onto the coarse side, (iii) all blocks apply the flux divergence.

**The fixup is `unify!` on the flux set** (M22 step 3). A flux set is
face-centered: vertex-like along the face's normal, so on closed blocks
every block owns both of its face planes, and a face value on a block
face has a copy on each block that holds it.
Step (ii) is stage 0 of a fill on that set, rule 1 and rule 2 of *One
value per point* under [Closed blocks](#closed-blocks):

    s = UnifySchedule(flux)                  # rebuilt when the tree changes
    unify!(flux, s)

At a coarse-fine face the coarse copy takes the restriction of the fine
ones — injection along the normal, the exact two-cell average along each
cell-like dimension across it, weights `1/2^{D−1}`, exact in binary — and
at a same-level face the two blocks' copies become one number, the
primary's. It is a transfer between own points only: nothing else is
touched and no ghosts are needed, which is what lets a flux field have
`G = 0`. A cell-centered set has no shared point, and the constructor
says so rather than silently building nothing.

- **The schedule takes no `Operators`.** The restriction is not
  interpolation: injection and the exact two-cell average are fixed by
  the geometry, and the point-value builder at `p = 2` *is* the exact
  average, which is also the conservative family's restriction.
  `UnifySchedule(fs)` is the whole signature. A `GhostSchedule` holds
  the same stage built with its operators' restriction, and `unify!`
  takes either; a flux set takes the `UnifySchedule`.
- **One stage.** Every secondary is written once, from its primary, which
  no transfer of the stage writes, so the result does not depend on the
  order the groups run in or on how `run_phase!` deals out their slices,
  and over a distributed forest it is one message round. The interface
  restriction it replaced ran one phase per face dimension and wrote a
  point on the line where two coarse-fine faces of a block meet twice,
  which was order-independent only because the two fine blocks had
  computed the same value there.
- **Both sides of a face alike.** The fine copy is the primary on every
  face of a fine block; under half-open ownership the low side wrote an
  owned plane and the high side a shared one.
- **Every edge, a diagonal one included.** For constrained transport an
  EMF on an edge is used by every face that has the edge on its
  boundary, and a coarse face shared by two coarse blocks evolves as one
  only if both use one EMF there. Where a finer block touches the edge,
  rule 1 gives every coarse copy of it the fine value — across a
  coarse-fine face, whose boundary lines the interface restriction
  covered, and where only a *diagonal* finer block touches the edge,
  which it left out because the coarse blocks around such an edge
  computed the same EMF from the same data. That holds only to the
  extent their stencils read the same numbers; after `unify!` every
  block around the edge holds one EMF by construction, so the face
  between two coarse blocks there is updated by one number on both
  sides (TreeGRRMHD's note on an edge owned by the diagonal coarse
  block).
- **Same-level copies are exact.** Two blocks that computed the flux
  through their common face from their own cells and their ghosts hold,
  after `unify!`, the same bits, so conservation at a same-level face no
  longer rests on the two computations agreeing bit for bit; the copy is
  new work on a uniform mesh, a plane per face.

**Why conservation follows, exactly.** For a finite-volume update
`h^D·∂ₜū_i = −h^{D−1} Σ_d (F_{d,i+½} − F_{d,i−½})` the total `Σ h^D ∂ₜū`
telescopes to face fluxes at block boundaries with alternating signs, and
vanishes iff the two sides of every shared face agree on the
*area-weighted* flux. Same level: after `unify!` both blocks hold the
primary's flux. Coarse-fine: the coarse flux is the average of the
`2^{D−1}` fine ones, and `h_c^{D−1}·F_c = Σ h_f^{D−1}·F_f` by
construction of the weights. Periodic faces are same-level or
coarse-fine faces like any other; physical faces carry whatever boundary
flux the application computes. Hence the domain integral of every
conserved variable changes only by roundoff per RHS evaluation, in any
Runge–Kutta stage. No flux registers, no time accumulation: that is what
the global `dt` bought. The application's obligation is what makes the
flux *accurate*, not conservative: `G` of the state set at least the
flux stencil's half-width (2 for a linear reconstruction), so that the
two sides of a face reconstruct from the same numbers.

**Across a rotating seam** (M12) and **across a glue** (M17), which are
conforming, every face is a same-level face, and the two sides compute
each other's image of the flux; a flux in Cartesian components is
covariant under the turn, so the mass that leaves through one face enters
through the other. On closed blocks the two seam planes are copies under
the turn (rule 2), which `unify!` makes one number through the set's
variable map in M22 step 7; until then a flux set over a seam or a glue
is refused. Under the interface restriction the advection test of M12
conserved to a relative 6e-15 over 102 SSPRK3 steps while 55 % of the
mass crossed the seam, and drifted by 1.9 % without the fixup (M14's
half-turn test likewise; [HISTORY.md](HISTORY.md#m22--closed-blocks)).

**Construction.** `UnifySchedule` comes out of stage 0's own search
(`unify_sources!`, the same as `GhostSchedule`'s), batched, sliced and
replayed by the same `TransferGroup` / `run_phase!` machinery on any
backend, in `src/unify.jl`. It records the forest generation and the
field set's layout, and refuses to run stale or on a different layout,
as the ghost schedule does. A linear field is *invariant* under it —
injection reproduces it, and so does the two-cell average, the coarse
point being the midpoint of the two fine ones — which is the analytic
claim the device test rests on; it adds no arithmetic beyond the
average.

**Measured.** Burgers' equation (`test/burgers.jl`) is the
application that puts a number on all of this, and every number below has
its negative control — the identical run with step (ii) skipped, which is
a keyword on the test problem and the *only* difference between the two.
Mass is `Σ hᴰ u`, and the domain integral is exactly 1 here, so an "ulp"
below is `eps(T)` of the answer itself.

| configuration | mass drift | without the fixup |
|---|---|---|
| static two-level mesh, smooth, `D = 1` (62 steps) | 1.1e-16 (0.5 ulp) | 3.2e-4 |
| the same, `D = 2` (123 steps) | 0 | 4.4e-5 |
| the same, `D = 3` (92 steps) | 1.1e-16 (0.5 ulp) | 6.1e-5 |
| shock tracked through regrids, `D = 1` (242 steps) | 3.3e-16 (1.5 ulp) | 3.8e-5 |
| the same, `D = 2` (337 steps) | 5.6e-16 (2.5 ulp) | 5.1e-5 |
| the same in `Float32`, `D = 1` (146 steps) | 1.2e-7 (1 ulp) | 2.5e-5 |

The static rows are `unify!`'s on closed blocks, the same numbers to the
last digit as the interface restriction's; the rows through regrids are
the same on closed blocks, bit for bit.

Three things in that table are worth saying out loud. The drift is one or
two ulp of the total mass and does **not** grow with the step count, so
`c·eps(T)·Σ hᴰ|u|·nsteps` is a bound the runs sit ten orders inside
rather than a rate they approach. The leak without the fixup is a
*discretization* error, hence the same number in `Float64` and in
`Float32` (2.466e-5 against 2.468e-5 in the same configuration) — which
is why the separation is eleven orders of magnitude in double precision
and a factor of 207 in single, and why the Float32 assertion has to be
written against `eps(T)` rather than against a constant. And the
**uniform** mesh conserves to roundoff with or without the fixup, since
every face there is a same-level face: that is the control that pins all
of the above on the coarse-fine faces rather than on the scheme.

The application's obligation becomes concrete in Burgers: `G = 2` on the
state, because the linear reconstruction at a block's own boundary face
reads cells `i-2 … i+1`, and with one ghost the two sides of that face
would reconstruct from different numbers — which `unify!` would then
reconcile, but to the primary's less accurate one. On Metal in `Float32` the whole
three-step right-hand side reproduces the CPU bit for bit — the drift,
the control's drift and the error norms are the same numbers — which is
the strongest available statement that nothing in it is fp64-dependent.

### Regridding

1. The application supplies a flagging function marking each block
   `Refine`, `Coarsen`, or `Keep` (per block; per-cell criteria are
   reduced to a block verdict inside the application's flag function —
   the same shape the device-side flagging kernel takes in M6).
2. **Buffering**: a flagging function may report, with **any**
   flag, the **bounding box of the cells where its criterion fired**
   (interior indices). A block is a **dilation source** iff it
   explicitly reports a box — with a bare flag, only `Refine` is a
   source (box defaulting to the whole interior, the conservative
   isotropic case); a bare `Keep` never is, else quiescent blocks would
   recruit their neighbors and coarsening would die globally; `Coarsen`
   is never a source. Each source has a **requested level** `L`
   (`Refine` → `l+1`, `Keep` → `l`). Its box, dilated by `buffer`
   *cells* at the block's own resolution, reaches a direction only when
   it exits the block along all of that direction's nonzero components
   (the edge/corner conjunction comes from the geometry); every leaf
   reached joins the buffer — promoted to `Refine` if its level is
   below `L`, and its `Coarsen` demoted to `Keep` if its level is at or
   below `L` (an over-fine neighbor may still coarsen toward `L`). A
   feature-holding block at target level thus returns `(Keep, box)` and
   holds an equal-level margin that travels with the feature — the
   proactive margin the original Refine-keyed rule could not provide
   (measured: buffers narrower than most of a block width were inert,
   because a freshly refined block's box hugs the face the feature
   entered through). `buffer ≤ N`: recruitment is a single pass reaching
   one ring, the cap is rejected loudly rather than silently truncated,
   and one ring covers any sane regrid cadence. The *width* is the
   application's choice (feature speed × regrid cadence — physics the
   mesh cannot know); the margin arithmetic and neighbor lookup are the
   mesh's job. Measured guidance: the width must *exceed* the feature's
   travel per regrid interval (in cells at the feature's level) — a
   margin narrower than the motion it must cover measured slightly
   worse than no buffer at all. The box costs the application only a
   min/max reduction over firing cells — the same shape the M6
   device-side flagging kernel produces. Accepted approximation: the box is convex, so disconnected
   flagged clusters within one block inflate it. 2:1 completion (next
   step) independently adds a graded one-level-coarser ring; the buffer
   provides the equal-level margin that keeps a feature away from the
   coarse-fine interface. Buffers exist here only for feature motion and
   interface distance — the subcycling rationale for Carpet-style buffer
   zones does not apply under a global `dt`.
3. Marks are requests, not commands: they are completed to maintain 2:1
   balance (refinement ripples outward; coarsening happens only when all
   `2^D` siblings ask for it, and is undone where balance cannot support
   it).
4. The new sorted key list is built; a new data array is allocated.
5. Data transfer: same-level blocks are copied (bit for bit), newly
   refined blocks are prolongated from their parent, coarsened blocks
   are restricted from their children — the `δ = 0` cases of the same
   stencil machinery ghost filling uses. Ghosts must be filled
   immediately before the transfer, because prolongation from a parent
   reads that parent's ghost layers. Each field set moves
   with its own schedule — `regrid!(forest, (state => schedule, aux =>
   aux_schedule); flags, …)` — since operators are per field set; a set
   paired with `nothing` is **resized without transfer**, which is what
   flux sets want (fluxes are recomputed at the next RHS evaluation).
   The pre-transfer fill uses the call's `boundary` hook unless a set
   brings its own, `fs => (schedule, hook)`: an `AllVariables` hook is
   checked against its set's `nvars`, so sets of different `nvars`
   cannot share one, and sets of different physics have different
   boundary data. A group or a pair brings its members' hooks the same
   way, in its own element ("Chart components and groups"). The call's
   `boundary` is one hook: a tuple of them would be handed to every set
   without one of its own, which it fits none of, so it is refused.
   Whether a set or a member has its own hook is part of what the ranks
   agree on. `fs => (nothing, hook)` and `group => (nothing, hooks)` are
   refused, since a set only resized is never filled.
   For a staggered field the target of every transfer is the own range,
   closed along a vertex-like dimension, and a second stage gives a
   created block's copies of a point a kept block holds at the finest
   level the kept block's value ("Regridding" under
   [Closed blocks](#closed-blocks)); the ghosts of a fresh block are left
   to the next `fill_ghosts!`, as ghosts are today, and so are stages P
   and 0. Coarsening a vertex-like dimension is injection from the
   children's even points, all own.

A single regrid moves a block by **at most one level**: marks move a
block by one, and balance completion against an already-balanced tree
adds at most one more, never two. This is what makes parent/child-only
transfer sufficient; the transfer asserts it rather than trusting the
argument.

**Conservation of the transfer**: coarsening conserves
the volume integral of *any* field exactly when restriction is the
order-2 average; untouched blocks are copied bit for bit; refinement
conserves exactly those fields the operators reproduce exactly, and
**not** others — prolongation is not locally conservative, and at a
refinement boundary the fine region draws on neighbor values through the
parent's ghosts without those neighbors giving anything up
(percent-level drift measured for a field discontinuous across a
periodic seam). Selecting the **conservative operator family** (see
[Operators](#operators)) makes the transfer exactly conservative for
any field; that family is verified exactly
conservative for random data under random regrids where the point-value
family drifts at the percent level.

**Element sets** (M16) refine by `I`, the coarse element's polynomial at
the fine nodes, and coarsen by the exact `L²` projection of the two fine
elements' polynomials onto the coarse element's, evaluated at its nodes
(width `2(P+1)`; `kind_stencil(…; regrid = true)`). Both are exact to
degree `P`, the coarsening is a left inverse of the refinement, and both
conserve the GLL `total_mass` for any data. The coarsening is
deliberately not the ghost fill's `R` ([Operators](#operators)): `R`
exists for the energy argument across a face, energy is not conserved
across a regrid anyway, and `R` would lose a degree for nothing. Both
read owned points only, so an element set is **not filled before its
transfer** and needs no hook there. The choice is the layout's, and `P`
is part of the layout every rank agrees on in `check_regrid_set!`, so no
rank waits in a fill that the others skip. `adapt_to_initial_data!`
evaluates the initial data at the nodes, so it ends with data equal to
the initial data there bit for bit.

**Initialization** iterates the same machinery: fill initial data →
flag → regrid → *re-evaluate* the initial data on the new mesh (rather
than prolongating it) → repeat until the hierarchy stops changing.
Several field sets over one forest adapt together through the tuple
form, `adapt_to_initial_data!((fs₁ => ops₁, fs₂ => (ops₂, hook₂), fs₃ =>
nothing); initial = (init₁, init₂, nothing), flag | flags, …)`: every set
with operators is refilled and has its ghosts filled (with its own hook,
if it has one) in every pass, the criterion `flags` receives the tuple
of sets, so it may read any of them, and a set paired with `nothing` —
a flux — is only resized, its `initial` entry `nothing`. One schedule
comes back per element, `nothing` for a set only resized. Adapting one
set and filling the others on the final mesh afterwards gives the same
mesh only while the criterion reads that set alone.

A `SetGroup` or a `RotationPair` is an element too (TreeGRRMHD's
AMR-23), since across a glue that exchanges axes, or across a rotating
seam, a member alone cannot be filled: `group => operators`, `group =>
(operators, hooks)` with one hook for every member or a tuple of one per
member, or `group => nothing`; its `initial` entry is one callback for
every member or a tuple of one per member. The members are refilled
from their callbacks, the group is filled as a whole with
`fill_ghosts!(group, schedules; boundary = hooks)`, a member whose hook
is `nothing` taking the call's `boundary` as in `regrid!`, and a tuple
as the call's `boundary` is refused, as `regrid!` refuses it. The
criterion receives the group or the pair itself in its slot, not its
members spread as the state functions spread them: slot `i` is element
`i`, in the order of `initial` and of the schedules returned, the
group's its tuple of schedules. The cycle's `regrid!` runs without a
transfer, so the hooks act in the cycle's own fills only, the one before
the criterion and the last. On a forest whose glues exchange no axes a
group element gives each member what the member as an element of its
own gets, bit for bit.

When driven by an ODE integrator, regridding changes both the size and
the meaning of the state vector. DiffEq callbacks support `resize!`, but
multistep history and dense output become invalid when entries are
reinterpreted, and `u_modified!` must be signaled; in practice
regridding means stop → rebuild → `reinit!` for anything beyond simple
Runge–Kutta schemes.

### Point interpolation

(`src/interpolate.jl`.) Everything above
moves data between the mesh's own points. An analysis needs the other
direction as well — the field, and its gradient, at points the mesh did
not choose: a horizon finder's trial surface, asked for some 500 points
about 55 times per find; a tracer; a sampled ray. `interpolate(fs, xs,
basis; derivs, vars, exclude)` answers that for a whole batch in one
launch on the field set's backend, and `locate_point(forest, x)` is its
first step on its own.

- **The stencil of a query** is the `n^D` stored points of one block the
  interpolant reads: `n` consecutive stored indices per dimension, in the
  block containing the point, **ghosts included**. It never crosses into
  another block's array, which keeps a query a gather from one block, so
  the ghosts must be current, filled with the boundary hook, as for any
  stencil. Every stored point is exchange- or hook-filled (see
  [Blocks](#blocks)), so a stencil may use all of `1 : N + 2G_d + c_d`.
- **Location is one binary search.** The point is mapped to the node at
  the finest level present that contains it — the root brick position,
  then the node's coordinates bit by bit from the fraction within the
  root, doubling being exact in any binary type, so `2^L` never has to be
  an integer in `T` — and the covering leaf is the *last leaf not after
  that node* in curve order. That is correct because the leaves tile the
  domain and an ancestor sorts immediately before its contiguous subtree,
  so no leaf lies between the covering leaf and the node. The
  comparison is `curve_less` on `(root, padded coordinates, level)`, the
  same function `isless` on keys now calls, because the checking key
  constructor cannot run in a kernel. A point exactly on a face, edge
  or corner of its node (`locate_node` reports which) is also held by
  the nodes below it along those dimensions, across a periodic wrap
  too; `locate_leaf` searches each of them, at most `2^D − 1` more
  searches, and keeps the finest covering leaf, so a point on a face
  that leaves of two levels share is read from the finer, rule 1 of
  "One value per point" under [Closed blocks](#closed-blocks). Among
  leaves of one level the first search's, the upper, stays. A rotating
  seam or a glue is not searched across.
- **Folding at faces.** Along a periodic dimension the point is wrapped
  into the domain — and the *wrapped* point is what the stencil is built
  from. Beyond a reflecting face it is mirrored once, `x →
  2w − x` (a symmetric run's horizon finder queries
  across the wall), and the value takes the variable's parity sign from
  `fs.factors` — the table the mirrored transfers already multiply by —
  and each derivative across the wall one sign more. A point outside the
  domain after that is refused rather than taken from the nearest block,
  which would extrapolate without saying so.
- **Folding through a rotating seam**. After
  the periodic and reflecting folds, a point beyond the seam, in
  `R^r` of the domain, is rotated back, `q = R^{−r} p`, and the stencil
  is built at `q`. The rotating dimensions are neither periodic nor
  reflecting, so the folds act on different coordinates and their order
  is a convention. The value of variable `v` is variable `σ_r(v)` at `q`
  times the factor at the fold's column of the set's tables
  (`fold_tables`), the tables the rotated transfers use. Each first derivative is remapped as well, by the
  chain rule through `R^{−r}`: for `r = 1`, `∂_{d1}` at `p` is
  `−∂_{d2}` at `q` and `∂_{d2}` is `∂_{d1}`; for `r = 2` both are
  negated; for `r = 3`, `∂_{d1}` is `∂_{d2}` and `∂_{d2}` is `−∂_{d1}`.
  A derivative of any order turns once per order, so a second one
  takes the product of its two signs: for `r = 1`, `∂_{d1}∂_{d2}` is
  `−∂_{d2}∂_{d1}` and `∂_{d1}²` is `∂_{d2}²`; the kernel's sign is per
  order, and `rotate_tests.jl` checks the Hessian of the metric's
  `g_xz` beyond the seam bit for bit.
  `PointGeometry` carries the rotation, so `locate_point` and M7's host
  routing share the fold, and a point that the rotation takes beyond a
  high face is outside and refused. A set with an asymmetric layout,
  one of a `RotationPair` or a ghost-free flux set, refuses a point
  beyond the seam with the reason: its value there is its partner's,
  which the kernel does not read (an open question, see
  [Open questions](#open-questions)).
  `fold_point` returns the orientation with the folded point, and the
  turn is taken about the low corner of the plane, `(a, b) ↦ (b, −a)`,
  `(−a, −b)` and `(−b, a)` for `r = 1, 2, 3`. Under a half turn a point
  with `a < 0` lies in orientation 2 whatever its `d2` coordinate, and
  turns about the axis on the centre plane of `d2`,
  `(a, x_{d2}) ↦ (−a, lo_{d2} + hi_{d2} − x_{d2})`; its derivatives
  take the signs of `r = 2`. An odd `r` contracts with
  the requested multi-indices with `d1` and `d2` exchanged, a second
  compile-time tuple beside `derivs`, so that the selections stay
  static (run-time ones cost M11 21 %); each derivative takes the turn's
  sign `(−1)^{m_{d1}}`, `(−1)^{m_{d1}+m_{d2}}` or `(−1)^{m_{d2}}`, which
  holds at any order, so second derivatives need nothing more here. A set that cannot turn a point — an asymmetric layout — gets no
  variable table in the kernel, which marks such a point `−1` beside an
  outside point's `0`; the host decides which refusal it is with the
  same fold (`outside_error`, whose face labels now name the seam). M7's
  host routing marks it the same way. `exclude` is tested where the
  stencil is read, as for a mirrored point. One finding about the
  comparison, not the fold: the full plane agrees with the quadrant at a
  turned point to roundoff for cell centering, but only to
  interpolation accuracy for vertex centering, since a vertex-like full
  plane is not itself covariant under the turn where levels meet — its
  ghost stencils depend on the side, half-open ownership putting the
  shared plane on a block's high one — while the quadrant is covariant
  by construction. The test therefore compares with the full plane at
  the preimage, turned; the numbers are under step 5 of M12 in [HISTORY.md](HISTORY.md#m12--rotating-symmetry).
- **The basis is the extension point.** `Lagrange(n)` is one of them.
  The kernel knows a basis only through `stencilwidth`, `stencilstart`
  (which `n` points and the query's offset `ξ` from the first, from its
  position in spacings from the block's origin; see
  [Interpolation on element sets and patches](#interpolation-on-element-sets-and-patches))
  and `basisweights` (the weights and their first `M` derivatives at
  `ξ`), so a smooth basis built from the same nodal data — Lagrange
  interpolation is only `C⁰` — is a new type and three methods.
  `stencil_place` gives the positions of the stencil's points for the
  `exclude` test, equally spaced unless the basis says otherwise.
- **Lagrange's stencil changes only at stored points.** It starts at
  `floor(s) − floor((n−1)/2)`: centered for even `n`, half a point off for
  odd `n`. The naive centering `floor(s − (n−1)/2)` switches between
  nodes for even `n`, where the two stencils disagree, and the
  interpolant jumps there; switching *at* a node, where every stencil
  interpolates the same value, makes it continuous inside a block. The
  start is then clamped into the stored array, which moves the stencil
  *toward* the point, so it never extrapolates and only goes off center
  at the array's edge — never when `G ≥ n/2` (cell) or `G ≥ n/2 − 1`
  (vertex), and exact on the same polynomials either way, which is what
  makes a `G = 0` field set interpolable at all. The same idea as
  point-value restriction's shift.
- **Weights by truncated Taylor products.** The numerator `∏_{j≠k}(ξ −
  j)` is carried as a series in `ε`, `∏_{j≠k}((ξ − j) + ε)` to order `M`,
  so derivatives come with it; the denominators are integers. Nothing
  divides by `ξ − j`, so a query on a node is exact (the barycentric
  form's `0/0` there is the first thing an exactness test hits). The
  schedule's exact rational weights do not serve: they are cached per
  offset, and a stream of arbitrary offsets would grow the cache without
  bound.
- **Derivatives as multi-indices, up to second order**. `derivs` is a tuple of
  `D`-component multi-indices in physical units. The weights, the
  contraction, the `h^{|m|}` scaling and the mirror signs are all
  written for any order; one check refused `|m| ≥ 2` until tests
  claimed it, and now refuses `|m| ≥ 3` for the same reason. Second
  derivatives needed no change of interface and none of the kernel:
  only the check moved. A derivative across a reflecting wall takes one
  sign per order across it, so `∂ₓ²` across a wall in `x` keeps the
  variable's parity and `∂ₓ∂ᵧ` flips it. The rate of an `m`-th
  derivative is **`min(n − max_a m_a, p − |m|)`**: `Lagrange(n)` loses
  one order per derivative along a dimension, so a mixed `∂ₓ∂ᵧ` keeps
  `n − 1`, but near a coarse-fine face the stencil reads ghosts with
  the exchange's `O(hᵖ)` error, which any derivative of total order
  `|m|` divides by `h^{|m|}`. So the full mixed rate through
  `Lagrange(n)` needs `p ≥ n + 1`, and a pure second derivative
  `p ≥ n`; the usual `p = n` for even `n` holds `∂ₓ∂ᵧ` to `n − 2`
  (measured below, under M11).
- **Sum factorization along dimension 1.** Each row of `n` points is
  contracted once per derivative order in `x₁`, and only the partial
  sums meet the other dimensions' weights, whose products — one per row
  and requested derivative — are formed once per point rather than once
  per variable. For the value and gradient in 3D at `n = 6` that is 16
  multiplications per row and variable instead of 72. Both were
  measured to matter, on the M11 benchmark below: forming the outer
  products per variable took 1.9 ms per batch against 1.2, and a
  reassigned tuple captured by an `ntuple` closure (boxed, so one
  allocation per update, and not compilable for a device) made the first
  version take 505 ms.
- **Excluded regions flag, they do not throw.** An optional `exclude`
  region marks every query whose stencil has a point inside it; the
  value is computed either way and the caller decides. A sampler may want to ignore the flag. The region is an
  axis-aligned `Ellipsoid` (a ball is the round case), and its test is
  exact and `O(D·n)` rather than `O(n^D)`: the scaled distance is a sum
  of per-dimension terms, so the stencil point nearest the center is the
  per-dimension nearest, and the stencil reaches inside iff that point
  does. It agrees bit for bit with enumerating the stencil, since the
  sum at the nearest point adds the same terms in the same order.
  `Region` is abstract, with enumeration as the default for other
  shapes. Stencil positions are those `coordinates` gives, evaluated by
  the same expression.
- **Errors after the launch.** A point outside the domain writes block
  `0` into its own slot, and the host reports the first such point once
  the batch is done. A device kernel cannot throw, and on the CPU an
  exception would arrive wrapped in a `TaskFailedException`.
- **One launch over points.** Points are not blocks, so this is a plain
  launch, not a by-owner one; on the CPU the workgroup is sized to give
  every thread a share, since a batch of a few hundred points would
  otherwise fit one default workgroup and run on one thread. Every query
  writes only its own slots, so the result is bit-identical across
  thread counts (a line of `test/thread_workload.jl` says so). The
  leaves, origins and spacings are uploaded per call, which at analysis
  cadence costs nothing that matters.

Over a distributed forest the leaves a rank holds are its own, so a
query must first be routed to the rank that owns its block. The
location already produces exactly the block index that routing needs:
the location stays on the host against the replicated leaves, two
`alltoallv`s route the points to their owners and the values back, and
the kernel is unchanged except for one argument, the block offset,
which is 0 serially (see [Distributed meshes](#distributed-meshes)).
Over a distributed forest an outside point is found on the host before
anything is routed, and refused on every rank there, rather than after
the launch. A device batch goes through the host for the messages.

An element set (M16) takes `ElementPolynomial()`, whose stencil is the
element's own nodes, and `check_interpolation`, inside the collective
checks, refuses `Lagrange` on it and `ElementPolynomial` on any other
set (see [Interpolation on element sets and patches](#interpolation-on-element-sets-and-patches)).

On a forest of patches (M17) a plain position is refused by
`plain_geometry`, which every path that takes positions builds —
`locate_point`, `locate`, `interpolate` serially, and `interpolate`
across ranks, before anything is gathered, so that every rank refuses
together. Its coordinates are chart coordinates, patch by patch, and the
patches' boxes may overlap or coincide, so a position names no one
point. A point there is a `PatchPoint(ξ, p)`, a chart position in a
named patch, or a physical position, which the application's atlas maps
to one ([Interpolation on element sets and
patches](#interpolation-on-element-sets-and-patches)). This is the only
coordinate-to-block path in `src/`, and so the only thing disjoint patch
extents would have served. The refusal covers a forest of one patch
built through the `patches` form as well — a self-glued wrap among them,
whose wrap the patch's geometry would not see. Such a forest names one
point by a position, but nothing needs it located: one patch without
glue, or wrapped onto its opposite face by the identity, is a brick the
brick form builds and locates in, and a twisted wrap has no user. The
brick form is unaffected.

### Interpolation on element sets and patches

M19 in [PLAN.md](PLAN.md#m19--interpolation-on-element-sets-and-patches),
built in TreeAMR (its steps 1–7); TreeWaveOLDG's acceptance remains;
`Lagrange` on a set interpolated across its glues is M23
([PLAN.md](PLAN.md#m23--lagrange-on-sets-interpolated-across-a-glue)). It
extends [Point interpolation](#point-interpolation)
to the two things that refuses, element sets and forests of patches,
for two uses on TreeWaveOLDG's annulus and seven-patch ball:

| | horizon finder | viewer |
|---|---|---|
| points | about 500 on a trial surface, new on each of about 55 iterations per find | 10⁵–10⁶ on a line, plane or box; the same at every output while the mesh is unchanged |
| coordinates | physical | physical |
| what | `γ_ij` with its first derivatives, and `K_ij` | one or a few variables, values only |
| outside points | rare (an overshooting surface); detected, not fatal | many (an annulus's hole, the corners of a ball's bounding box); expected |

The API, beside M11's, whose calls keep working:

```julia
pts = locate([T,] forest, xs; atlas = nothing, outside = :error)   # ::LocatedPoints
r = interpolate(fs, pts, basis; derivs, vars, exclude, fill = T(NaN))  # (; values, excluded, inside)
r = interpolate(fs, u, pts, basis; …)        # from a state vector, for a basis that reads no ghosts
interpolate!(values, excluded, fs, [u,] pts, basis; …)
r = interpolate(fs, [u,] xs, basis; atlas, outside, derivs, vars, exclude, fill)

PatchPoint(ξ, p)                  # a chart position in patch p
UniformGrid(lo, hi, dims)         # isbits AbstractArrays of points, computed from the index
AffineGrid(origin, axes, dims)
PatchGrid(grid, p)
element_lattice(fs, k)            # LocatedPoints: kᴰ points in every element, without a search
positions(pts)
ElementPolynomial()               # element sets: the containing element's polynomial

TreeAMR.chart_locate(atlas, x)      -> (ξ, p) or nothing     # the application's methods
TreeAMR.chart_map(atlas, ξ, p)      -> x
TreeAMR.chart_jacobian(atlas, ξ, p) -> J,  J[i][a] = ∂xⁱ/∂ξᵃ
TreeAMR.chart_hessian(atlas, ξ, p)  -> H,  H[i][a][b] = ∂²xⁱ/∂ξᵃ∂ξᵇ
multi_indices(Val(D), maxorder)
```

- **Location is split from evaluation.** `LocatedPoints` holds, per
  point and on the points' backend, the global leaf (0 if outside), the
  patch, the position as given and after any fold, the fold (one byte:
  a mirror bit per dimension and the quarter turns above them), and an
  inside flag; with them the forest and its `generation(forest)`, so
  that `interpolate` refuses points from another forest or a regrid has
  made stale, the atlas, and over a distributed forest the routing. A horizon finder reads `γ` with its gradient and `K`
  without from one location, and a viewer locates its grid once per
  regrid rather than once per frame. The leaf and folded position do
  not depend on the field set and the stencil does, so `LocatedPoints`
  is the boundary between the two; the split costs one more launch and
  `O(D)` numbers per point. Whether a point beyond a rotating seam can
  be answered does depend on the set (a set that turns into its
  partner cannot), so `locate` records the turn and the evaluation
  refuses it, as the fused path does.
- **The location has a type.** `locate(T, forest, xs)` converts each
  point to `T` before folding it and keeps its positions in `T`; `T`
  defaults to the forest's geometry type, and `interpolate` takes a
  batch located in the `floattype` of the field set's element type only,
  which is the element type itself unless that is complex or a vector. The
  conversion decides which leaf a point on a face goes to, so a batch
  located in `Float64` and read by a `Float32` set would not be what
  M11's path gives that set, which converts first; refusing the mismatch
  keeps `interpolate(fs, xs, basis)` and `interpolate(fs, locate(T,
  fs.forest, xs), basis)` the same bit for bit (Erik's choice over
  converting at the evaluation).
- **One launch without an atlas.** The form that takes the points
  themselves, serially and under `outside = :error`, stays M11's one
  fused launch, which runs the same inlined functions as the split
  path — `fold_point` and `locate_leaf`, then `evaluate_point!` — so the
  two agree by construction, and the tests check it for every centering,
  fold and turn. With `outside = :mark` it is `locate` then
  `interpolate`.
- **What a point can be.** On a brick without an atlas, a position as
  in M11, folded as there, or a `PatchPoint(ξ, 1)`. On a forest of
  patches without an atlas, a `PatchPoint(ξ, p)`, located in patch `p`
  alone: its roots are contiguous flat roots and the curve order sorts
  by flat root first, so M11's binary search runs unchanged from the
  root `ξ` lies in, offset by the patch's first root, a field of
  `PointGeometry` that is zero on a brick. The kernel builds patch `p`'s
  geometry per point from a table of each patch's box, roots and first
  root (`patch_table`, `point_geometry`): no wrap, no seam, the
  forest's reflecting faces, which are the same for every patch's
  unglued faces since a glued face is never reflecting. A plain
  position there is refused; a patch the forest does not have is
  refused naming the range; a `ξ` outside its patch's box, after the
  mirror at a reflecting face, is an outside point. On the four-patch
  annulus, chart points give the values of the brick of four times
  the roots bit for bit (`patch_tests.jl`). The fused kernel takes plain
  positions on a brick only; `PatchPoint`s, and every point of a forest
  of patches, go through `locate`. With an atlas, on either, a physical
  position, which `chart_locate` turns into `(ξ, p)` in the locate
  kernel, and which is then located as that `PatchPoint` is.
- **The atlas folds, TreeAMR does not.** The atlas handles the global
  topology, wrapping an angle or choosing a ball's patch, and returns a
  `ξ` in patch `p`'s closed box; a `ξ` outside it is refused as a
  broken contract, naming the atlas, not taken as an outside point.
  TreeAMR follows no glue for a `ξ` just outside the box: that would be
  a second fold mechanism in chart coordinates, with corners where two
  glues apply, while clamping inside the atlas is one line. The one fold
  TreeAMR keeps on a patch is the mirror at a reflecting face, because
  it carries the variable's parity, which the atlas does not know; on a
  brick the brick's own folds apply to a `ξ` from an atlas as to a
  position without one. A `ξ` on a face between two leaves of the patch
  goes to the upper one, as M11's half-open ownership has it, and on the
  patch's own upper face to its last leaf there, not across the glue.
- **Outside points.** `outside = :error` is M11's refusal after the
  launch, raised by `locate` for a located batch. `outside = :mark`
  sets `inside[j] = false` and fills the values and derivatives with
  `fill`, which a heatmap draws transparent as NaN, and the `excluded`
  flag with `false`. Every form returns `inside`, all `true` under
  `:error`.
- **An atlas is recognised by its methods alone,** with no supertype.
  Before a launch the host checks with `hasmethod` that the atlas has
  every method the call needs, `ξ` passed as an `NTuple{D,T}` and `p`
  as an `Int`, so that a missing one is an error naming it rather than a
  failure inside a kernel's compilation (`check_chart`): `chart_locate`
  for `locate`, `chart_jacobian` for any derivative, `chart_hessian`
  only for second derivatives, and `chart_map` for an `exclude` region.
  A value alone needs `chart_locate` only. In the locate kernel a result
  of `nothing` is an outside point, and a `p` that is not a patch or a
  `ξ` outside its closed box after the folds is marked with leaf `-2`
  and refused by the host as a broken contract (`broken_chart`), naming
  the atlas and what it returned. The methods run on the host when a distributed
  batch is located and inside a kernel otherwise, so they must be isbits
  and compile on a device. The position comes before the patch, as
  `WithPatch` hands them to a callback ("The patch of a point" under
  [Application interface](#application-interface-sketch)). Inverting the
  map is the atlas's job: TreeAMR offers no Newton helper, since a map
  without a closed-form inverse is a problem for the package that owns
  the patch system, which also knows which patch to start from.
- **Derivatives are physical with an atlas,** in chart coordinates
  without one. The kernel evaluates every chart derivative up to the
  highest order asked for, `multi_indices(Val(D), order)`, each of which
  the basis must have (so a physical second derivative of an element set
  needs `P ≥ 2`), and the calling rank maps them in a second launch over
  the points (`chain_kernel!`), `∂ᵢu = Kᵃᵢ ∂ₐũ` and `∂ᵢ∂ⱼu = Kᵃᵢ Kᵇⱼ
  ∂ₐ∂ᵦũ − (Kᵃₖ Hᵏ_bc Kᵇᵢ Kᶜⱼ) ∂ₐũ` with `K = J⁻¹` inverted in `T` in
  closed form for `D ≤ 3`. A multi-index's order is known at run time
  only, so the kernel compiles every order's branch: below order 2 it
  takes a zero Hessian and below order 1 the identity (`chain_factors`),
  never `nothing`, whose indexing in a dead branch compiles to a
  `MethodError` that no device compiles. The map is exact, so the rates
  are the chart ones: on Q₃ data through affine maps in 2D and 3D, `xᵢ = sinh ξᵢ` and
  a shear `x₂ = ξ₂ + cξ₁²`, against the inverse map differentiated by
  hand, the value agrees to `1e-15`, the first derivatives to `2e-14`
  and the second to `1e-12` (`atlas_tests.jl`). A fold's signs apply to
  the chart derivatives first, and `J` and `H` are evaluated at the
  atlas's `ξ`, the one `LocatedPoints` keeps; the identity atlas gives
  the values without one exactly, beyond a reflecting wall too. Each
  variable is taken as a scalar, right for a Cartesian component; a
  component in a patch's chart basis is the application's to transform,
  from `chart_jacobian` at the located `ξ`. With an atlas an `exclude`
  region is physical, and every stencil point is mapped through
  `chart_map` and tested (`MappedRegion`), `nᴰ` evaluations per query,
  since a curved chart breaks the ellipsoid's separable test.
- **`ElementPolynomial()`** evaluates the degree-`P` tensor polynomial
  of the element containing the point through its `(P+1)ᴰ` owned nodes.
  `P` is the field set's: at the call the basis is specialized
  (`specialize_basis`) to an isbits `ElementBasis{P+1,T}` carrying the
  node offsets and barycentric weights, built in `BigFloat` and rounded
  once ([Precision](#precision); `element_barycentric` memoises the
  weights beside the element tables). The offsets are `nodeposition`'s,
  so a query at a node evaluates the polynomial where it interpolates
  the node, and reproduces it to a few roundings — for a node not on
  the block's upper face where the block above is of the same level,
  which reads it there, as every such face point does; where the levels
  differ a face point is read from the finer block, and interpolated
  there to that block's accuracy. The element is `q = ⌊t/(P+1)⌋`, with `t` the
  position in spacings from the block's origin, clamped to the block's
  elements, so a point on an element face takes the upper element. The
  weights `ℓᵢ(t) = λᵢ ∏_{j≠i}(t − oⱼ)` are M11's truncated Taylor
  products with the Gauss–Lobatto offsets in place of integers, never
  dividing by `t − oⱼ`. It is exact on `Q_P` (to `1e-13` for the value
  through `D = 3`, `P = 4`), the value converges as `O(h^{P+1})` and a
  derivative as `O(h^{P+1−maxₐ mₐ})`; an order above `P` is refused, and
  a total order above 2 as in M11. Measured on `sin(2x+v)cos(3y−½)`
  over three levels, `N = 2(P+1)` against `4(P+1)`: the value at 1.88,
  2.92, 3.90 and 5.02 for `P = 1…4`; `∂ₓ` at 0.94, 1.98, 3.00 and 4.13;
  `∂ₓ²` at 1.05, 2.08 and 2.94 for `P = 2…4`; `∂ₓ∂ᵧ` at 0.89, 2.17,
  2.86 and 4.07. The `exclude` test reads the nodes' positions through
  `ElementStencil`, formed by `nodeposition`.
- **It reads no ghosts,** so it needs no `fill_ghosts!`, reads a state
  vector as well as the working array, and picks up none of the
  exchange's error at a coarse-fine face. The state-vector form,
  `interpolate(fs, u, xs, basis)`, runs the same kernel over
  `statearray(u, fs)`, the owned points laid out as a working array
  without ghosts, with `G = 0` and the stored size `N` handed to the
  basis; an element stencil starts at `G + q(P+1) + 1`, so both sources
  give the same nodes and the same bits. A basis that reads ghosts
  (`readsghosts`) is refused with a state vector. It is discontinuous across
  element faces: the value jumps by the solution's own `O(h^{P+1})`, the
  derivatives by `O(h^P)`, which a horizon finder flows through and a
  viewer shows as part of the data.
- **On a forest of patches a stencil reads ghosts only where they lie on
  its patch's grid.** A set interpolated across its glues (`glue =
  :interpolate`, [Finite differences across a glue](#finite-differences-across-a-glue))
  has them there: every ghost across a glue — beyond a face, an edge or
  a patch corner — is interpolated in the patch across at the physical
  point this patch's own map names, so `Lagrange` reads it as it reads
  any filled ghost, and the window near a glued face needs nothing new.
  So does a set that copies on a forest whose glues are all turned,
  since a turned entry is aligned and its copies exact (*Turns: glue
  entries with a frame turn* under
  [Symmetries on patches](#symmetries-on-patches)); `Lagrange` there is
  the brick seam's bit for bit (`symmetry_tests.jl`). A set that copies
  across a kinked glue is refused, naming `glue = :interpolate`
  (`copiesacrosskink`): its ghosts there hold the neighbour patch's own
  points, which lie on this patch's grid only where the charts continue
  each other smoothly, as the annulus's do and a cubed sphere's do not,
  and TreeAMR cannot tell which. Refusing only the points whose stencil
  reaches a glue would keep `Lagrange` inside each patch, but a grid
  would then fail at scattered points along every glue. The ghosts must
  be filled, with the atlas's schedule and the boundary hook, as for any
  stencil; the rate is then `Lagrange`'s, `min(n, k)` for the value and
  `min(n, k) − 1` for a first derivative with the glue interpolated at
  order `k` (its ghosts' error divided by `h`), the same arithmetic as at
  a coarse-fine face. Measured at `G = n/2` and `k = n`, as
  TreeGeneralizedHarmonic's `G = q/2 + 1` and `Lagrange(q + 2)`, by the
  largest error at the test's random physical points near the glues,
  through the atlas, the resolution doubling at each step
  (`glue_lagrange_tests.jl`; the suite asserts the first step on the
  balls, the second and third on the torus):

  | layout, points | `n` | value | gradient |
  |---|---|---|---|
  | kinked torus, 80 near both glues and the wrap, roots 1 → 2 → 4 → 8 | 4 | 3.99, 3.87, 3.96 | 2.66, 2.84, 3.25 |
  | kinked torus, the same | 6 | 5.90, 5.90, 5.93 | 4.78, 4.84, 5.14 |
  | seven-patch ball, 5 × 10, `N` 8 → 16 → 32 | 6 | 5.81, 7.11 | 5.15, 4.09 |
  | thirteen-patch ball, 7 × 10, `N` 8 → 16 → 32 | 6 | 5.57, 6.18 | 4.58, 4.99 |
  | seven-patch ball, 241 at a shell corner, `N` 8 → 16 → 32 | 6 | 6.10, 6.05 | 5.22, 5.04 |

  The balls' points are ten within 0.15 of each of the cube's corner,
  edge and face, the shells' edge and corner and, on the thirteen-patch
  ball, the middle sphere and the outer shells' edge, inside the outer
  sphere. The largest error over ten points is noisy: the seven-patch
  ball's 4.09 is its shell corner's, which over 241 points converges at
  5.04, maximum and root mean square alike; the thirteen-patch ball's
  first step is its middle sphere's, not yet asymptotic at `N = 8`. A
  point on a glue is
  answered by either patch to the interpolation error, each reading its
  own points and its ghosts interpolated from the other (on the torus
  the gradients of the two sides differ by `1.7 × 10⁻³` and `6.6 ×
  10⁻⁵` at roots 2 and 4, the gradient's own error).
- **The basis interface takes a position.** An element set's stored
  index is not linear in position, so the kernel gives a basis `t`, with
  the set's ghost width, stagger and stored size along the dimension,
  `stencilstart(basis, t, G, c, S)`, instead of M11's continuous stored
  index, and asks for the first stored index, already clamped into the
  array, and the offset within the stencil. `Lagrange`'s method is M11's
  expressions in M11's order, so its values are bit for bit what they
  were (the thread workload's digests match `main`'s), and
  `basisweights` is unchanged. The positions an `exclude` region is
  tested at come from the basis too, `stencil_place`, whose default is
  the equally spaced `UniformStencil` and which an element basis
  overrides (`ElementStencil`). An equally spaced stencil is tested by
  M11's six-argument `stencil_hits(region, lo, h, base, off,
  Val(n))`, its shape unchanged (its arguments are `nodeposition`'s
  pieces since M22 step 1), because that is the method a `Region` overrides —
  TreeGeneralizedHarmonic's horizon guard does — and an element stencil
  by `stencil_hits(region, place, Val(n))`, the `Ellipsoid`'s separable
  test included, which reads the nodes through `stencil_position(place,
  d, k)` and so holds for unequal spacings as well.
- **Grids are computed from the index.** `UniformGrid` and `AffineGrid`
  are isbits `AbstractArray`s (`AbstractPointGrid`), `origin + Σₖ (iₖ −
  1) axes[k]` with `K ≤ D` axes, or `lo + (i_d − 1)·step_d` with the step
  `(hi − lo)/(n − 1)` formed once, so a line, plane or box at any
  orientation reaches a device kernel without an array of points, and
  the values come out in the grid's order. They are `IndexLinear`, the
  subscripts formed by division (`grid_subscripts`), so a kernel's
  linear index needs no `CartesianIndices`; `PatchGrid(grid, p)` gives
  the same points as `PatchPoint`s. A grid is located on any backend:
  `locate` takes it on `backend`, the CPU unless given, and
  `interpolate` on the field set's. Their points are located like any others, through
  the atlas and then M11's binary search in the patch: a path in which
  each leaf claims the grid points in its box would cost
  `O(nleaves + npoints)` on a brick against about 15 comparisons per
  point at 30,000 leaves, and through a curved chart a leaf's image is
  not a box. `element_lattice(fs, k)` places the `kᴰ` centres of a
  `k`-fold subdivision of every local element (of every cell, for a set
  without elements), so no point is on a face and no search is needed:
  a kernel writes each point's block, its position `origin + h·W(2s −
  1)/(2k)` with `W` the element's width in spacings, and no fold.
  `positions` gives the located positions of any batch, physical through
  `chart_map` with an atlas, and an outside point's as it was given; the
  lattice's leaves are the ones the search finds for its positions, and
  its values those at the positions passed as an array.
  These are point sets for `interpolate`; visualization export (M9b)
  writes what they sample.
- **Distributed.** `locate` is collective: each rank locates its points
  on the host, against the replicated leaves and with the atlas, by the
  serial location kernel on the CPU, agrees with the other ranks on
  every refusal in one `allgather` of a `ForestDigest` and a flag, and
  sends each inside point's block, patch, folded position and fold to
  the block's owner (a stable counting sort by owner, one `alltoallv`),
  which keeps them, as the caller keeps the routing (`Routing`: `perm`
  and the counts both ways). Each `interpolate` at the batch is then one
  `allgather` of its checks — the arguments hashed as M11's, and a point
  beyond a rotating seam of a set that cannot turn it, which the caller
  finds from the folds it kept — and one `alltoallv` back, two with an
  `exclude` region, of chart derivatives from the serial kernel; the
  chain rule runs on the calling rank, where the atlas ran, so the
  values are the serial ones bit for bit at any rank count, and a batch
  is evaluated any number of times without locating again. Under
  `:error` an outside point, an unknown patch or a broken atlas contract
  is refused on every rank at `locate`: the rank that has it raises the
  serial error, the others name it; under `:mark` an outside point is
  sent nowhere. `element_lattice` needs no routing: its batch
  (`LocalBatch`) names this rank's blocks by global leaf, evaluated with
  the block offset and no message. The form that takes plain positions
  without an atlas keeps M11's routing, one `allgather` and two
  `alltoallv`s per call, and its refusals word for word; everything else
  goes through `locate`. `test/mpi_workload.jl`'s `L2` lines — the
  annulus through a polar atlas, with physical gradients, an excluded
  region and outside points, then `PatchPoint`s and the element
  lattice — are the serial ones at 3 ranks.
- **Refused**, each with its reason: `Lagrange` on an element set and
  `ElementPolynomial` on any other set, naming the basis to use;
  `Lagrange` on a set that copies across a kinked glue, naming `glue =
  :interpolate`; a plain position on a forest of
  patches without an atlas; a `chart_locate` result whose `p` is not a
  patch or whose `ξ` is outside its box, except past a reflecting face;
  a `LocatedPoints` from another forest or an earlier generation; a
  state vector with a basis that reads ghosts; an atlas without a method
  the call needs; and M11's own refusals.

Not part of it, until an application asks:

- a per-variable rank table, so that TreeAMR transforms a component in
  a patch's chart basis, as the per-interface variable map M17 leaves
  open would let the glue do;
- a stencil clamped to the owned points next to a glued face, as an
  opt-in;
- averaging over shared nodes, which makes an element set's value, not
  its derivatives, continuous across faces (TreeWaveOLDG's "The
  averaging"). Face ghosts do not suffice: a node on a block's edge or
  corner is shared with an element across that edge or corner, which
  element sets never hold, and at `E = 4` elements per block side half
  the elements in 3D have one. Averaging one dimension at a time needs a
  ghost fill between passes and assumes four elements around every edge
  and axes that continue across faces, which the seven-patch ball's
  cube edges, three elements around each, and its axis-swapping glues
  break. The sharers would have to be found by walking across faces and
  read from their owners, which leaves coarse-fine faces, where no
  nodes are shared, and distributed forests, where the owners of a
  point's sharers depend on `P`, which `locate` does not know.

### Finite differences across a glue

*(M20 step 4. The decisions behind it, the prototype's measurements and
the record of each slice are under M20 in
[HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches);
the plan is in [PLAN.md](PLAN.md#m20--treemultipatch-and-finite-differences-on-patches).)*

A finite-difference scheme cannot take its ghosts across a glue by the
copy of "Glued faces" under [Ghost filling](#ghost-filling): on a cubed
sphere the maps join with a kink, `∂x/∂ξ` jumping at every glue, and a
stencil that reads copied points differentiates a function with a kink
in its own coordinate. The prototype measured an L2 error of 0.12 at
every resolution. A field set built with **`glue = :interpolate`** is
instead filled across a glue by interpolation in the patch across, at
the physical point the target's own map names, and it owns every point
on a glued face on each patch holding it. Element sets keep the copy,
which their face nodes need; a cell or vertex set keeps it unless it
asks for interpolation, and on a brick the keyword changes nothing.

**What the caller passes.** `FieldSet(…; glue = :interpolate)`, a
property of the set as `walls` is, because it changes the state's
layout (below), and refused for an element set, saying why.
`Operators(…; glue = k)`, the order of the interpolation across a glue,
in the sense of `prolongation`'s, with no default: what a derivative
stencil of order `p` needs from its ghosts is the scheme's to say (a
second derivative of order 4 needs 6). `GhostSchedule(fs, ops; atlas)`,
the application's atlas ("Interpolation on element sets and patches"),
since only the map knows where a ghost lies; `regrid!`'s callers pass it
again when they rebuild the schedule. An interpolated set refuses a
missing order or atlas, and the collective checks compare the order and
`hash(atlas)` across ranks with the rest of the layout. So an atlas must
hash by value: one holding an array or mutable state hashes by identity,
differently in every process, and needs a `Base.hash` method over its
values (TreeMultiPatch's layouts are `isbits`).

*Implemented* (M20 step 4): the keywords, the refusals at schedule build,
the location with `chart_aligned`, the stage, the folds and norms
counting each point once, and `regrid!`'s guard, serially and over a
distributed forest, on the CPU and
on a device: `src/glue.jl`, tested in `test/glue_tests.jl`, on the
seven- and thirteen-patch balls in `test/glue_ball_tests.jl`, over
simulated ranks in `test/glue_exchange_tests.jl`, through MPI in
`test/mpi_workload.jl`'s `G2`, on a device in `test/gpu_tests.jl` and
through MPI on a device in `test/mpi_device_workload.jl`'s `G2`.
Reflecting and outflow faces beside a kinked glue are M21's fold
(*The fold* under [Symmetries on patches](#symmetries-on-patches)).
`interpolate`'s `Lagrange` stencils read these ghosts as a derivative
stencil does (M23, under
[Interpolation on element sets and patches](#interpolation-on-element-sets-and-patches)).

**Where a ghost lies, and what fills it.** A ghost of block `b` of
patch `p` beyond a glued face of `p` — across a face, an edge or a
patch corner, which no longer needs refusing — sits at the chart
position `nodeposition` gives it, past `p`'s box. `chart_map(atlas, ξ,
p)` takes it to a physical `x`, so **the atlas's maps must be defined
past each patch's box** by the widest exchange region, `G_d + c_d`
spacings, which M19's contract did not ask; a cubed sphere's maps
continue naturally. `chart_locate(atlas, x)` names the patch `q ≠ p` and
the chart position `ξ′` there, and the search of M19's location step
(`fold_point`, `locate_leaf`) the block `s` of `q` holding `ξ′`. A
ghost region that leaves its patch through an outer face too, beside a
glued one, is the boundary hook's, as beyond an outer face of a brick;
the forest's topology says so, not the atlas. A ghost that crosses
glued faces only and that `chart_locate` places outside every patch is
refused at schedule build, since no stencil reaches it and no outer
face makes it the hook's. On the balls that bounds the cube's
resolution: its corner ghosts, `G` spacings out along the diagonal,
lie at `√3 Lc (1 + 2G/(nN))` from the center, which must be inside the
sphere the inner shells reach; at `G = 3`, `N = 8` and `R1 = 2.5 Lc`
one root per cube side is too coarse (`3.03 Lc`) and two suffice
(`2.38 Lc`).

The value is a tensor product of one-dimensional Lagrange stencils of
`k` points at `ξ′`, centered where they fit and clamped, per dimension
of `q`, into `q`'s closed box at that level: its points `0 … n`, both
face planes included, every block's own (M22). So near `q`'s faces the
stencil is lop-sided, which cost no measurable accuracy in the
prototype. It reads `s`'s stored array: its own points, final after
stage 0, and its ghosts inside `q` — never a
ghost of `s` across a glue, which is interpolated from `p` in turn. Two
conditions keep that true, both checked at schedule build: `k ≤ 2(G_d
+ c_d)` along every dimension, so that a centered stencil about a point
of `s` stays inside `s`'s stored array; and every ghost of `s` it reads,
the high plane of a vertex-like dimension included unless `s` owns it
or it is an outer face's, has a neighbor within `q` at `s`'s level or
finer in that direction, whose copy or restriction phase 1 has
finished. A coarser neighbor's ghosts are prolongated in phase 2, after
this stage, and are refused rather than read a fill behind. The source
itself is at the target's level, by **no refinement boundary at a
glue** (below).

**Aligned coordinates.** Some patch systems share a coordinate across a
glue exactly, and then the interpolation must not reach along it. On
the thirteen-patch ball the outer shells are `x = r(ξ_k) c/|c|`: between
two of them a ghost has the radius of a node of the shell across, so
the interpolation is two-dimensional, in the angles only; across the
middle sphere an inner and an outer shell over one cube face share both
angles, `c/|c|`, and it is one-dimensional, in the radius. The atlas
declares this, since only the maps know it: an optional method
`chart_aligned(atlas, p, q) -> NTuple{D,Bool}` says along which
dimensions of `q` a point at a node of `p`'s grid lands on a node of
`q`'s at the same level; without the method nothing is aligned. An
annulus's atlas declares both dimensions, its maps joining smoothly with
nodes on nodes. At schedule build TreeAMR checks every interpolated
ghost against it: along a declared dimension `chart_locate`'s `ξ′_e`
must lie within a thousandth of a spacing of a node, far above any
rounding of the map and its inverse and far below what a wrong
declaration gives across a kink, or the build is refused, naming the
patches, the ghost and where it landed. Then it takes that node exactly,
and the stencil along `e` has width one: no read along that dimension,
by construction rather than by a weight that happens to be zero.
Rounding to a nearby node without the declaration would not guarantee
this: it would depend on how well the atlas inverts its map, and would
also round ghosts that are near a node by coincidence.

**Weights that are not negative.** `Operators(…; glue = 2, glue_positive =
true)`, for TreeGRRMHD's AMR-18. A patch's cell centres end half a cell
short of its faces, so where the two patches' spacings differ, or the
kink shifts a ghost, it lies past the last centre of the patch across,
and the stencil, clamped into that patch, extrapolates with a negative
weight, at two points too. With the keyword the stencil along such a
dimension is the nearest centre alone, a width of one as along an aligned
dimension: the field is taken as constant from there to the face. Along
the other dimensions nothing changes, so a ghost between the points it
reads, and every ghost of a vertex-centered set, whose points reach the
face, is the plain one bit for bit.

- *What it promises*: every weight is at least zero and they sum to one.
  To rounding, then, a ghost lies in the range of its sources, what is
  nowhere negative stays so, and the fill is monotone and does not enlarge
  a difference: raising the sources by at most `δ` raises no ghost by more
  than `δ` and lowers none. An iteration that takes a minimum over
  neighbours, an optical depth's sweep, settles by that. The promise is
  about the stencil: a variable that a fold negates is negated after it.
- *Why not a clamp of the value* into the range of its sources, as the
  bounded point values have it: a value inside the range is still formed
  with the negative weight, so raising a source can lower the ghost, and
  sweeps over it did not all settle ([HISTORY.md](HISTORY.md#operators)
  has the measurement).
- *Why only `glue = 2`*: a wider Lagrange stencil has negative weights
  between its points as well, so the keyword is refused there.
- *The price* is first order at the ghosts concerned, and they are most of
  those nearest a glue: 6344 of the 8216 of a one-layer cell set on
  `SevenPatchBall(1, 3, (2, 1))` at `N = 8`. No monotone rule that reads
  one patch's points does better past the last of them: with points at 1
  and 2 and a ghost at ½, exactness for linear data takes the values
  `(1, 2)` to ½ and `(1, 1)` to 1, so lowering a source raises the ghost.
  So the keyword is `false` by default and separate from `bounded`. It is
  for a set whose scheme is first order at the glue anyway or needs the
  monotonicity; a second-order scheme's matter would want a stencil that
  also reads the target patch's own cells on the near side of the gap,
  which is not built **(open)**.

The choice is made where the stencil is built (`glue_stencil!`), on the
target's rank and again on the source's owner, so the kernels, the
messages and the device path are untouched, and the ranks agree on the
keyword as they do on the order.

**Closed blocks across a kinked glue** (M22; the record of the appendix
it replaced is under M20 in
[HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches)).
Every patch holding a point of a glued face holds a copy of it, on each
of its blocks holding it, as every block holds its closed box
([Closed blocks](#closed-blocks)). Inside a patch the copies are one
number by stage 0, from the **within-patch primary**, the copy rule 2
picks among that patch's blocks; across the glue they are not copies,
since the patches evolve the point by different stencils, and **stage
A** makes them their mean (rule 4) before stages W, P and 0, which carry
it to the other copies inside each patch. On the seven-patch ball that
covers the corner lines where three shells meet, which half-open
ownership left to no shell. The state is the closed boxes, as on a
brick; `scatter!`, `gather!`, `statearray`, `map_blocks!` and the folds
need no keyword, and `appendix` is refused, saying why.

- *The members* of a point are the within-patch primaries of every
  patch holding it, one a patch, or two where a patch is glued to
  itself: found by following the glues of every glued face the point
  lies on (`glue_copies`), in each patch's integer coordinates, so
  exactly, and ordered by patch and then by position (`glue_members`).
  Each is read through the catalogue column of the map from the
  target's frame to its own — the glues' chart maps composed along the
  way, with the turns' Cartesian map — so a chart component is read as
  the component the glue carries it to (M25), and a Cartesian set's
  column reads its variables as stored. In a group the member holding a
  copy is the one that column names in the group's tables, in that
  member's layout, and the plan is the group's (*Chart components and
  groups* under
  [Variables and their symmetries](#variables-and-their-symmetries)).
  The torus has 2 members a point and 4 at its corners (two patches,
  each glued to itself), the seven-patch ball 2, 3 along the corner
  lines and 4 at the cube's corners, the brick cut into four patches 2
  and 4.
- *The mean* is `x₁ + Σ_{m≥2} (x_m − x₁) / M` in member order, the same
  on every rank, which is `x₁` exactly when the members are equal,
  whatever `M`, so that a second fill changes no bit; `(x₁ + x₂ + x₃)/3`
  is not, three equal values summing with rounding. It runs in the
  kernel the rotating seam's axis runs in (`mean_gather_kernel!`, the
  axis's paired rule selected by a flag), gathering every target's mean
  into a buffer and writing it back, behind a barrier: a forest without
  a kinked glue compiles none of it.
- *Between ranks* the members another rank holds come in one round
  under `GLUE_MEAN_TAG`, before stage W: each rank packs its members'
  values unchanged, a point's variables together, in the order both ends
  derive from the tree — per peer, by the receiving member's group
  member, global leaf and stored index, then the sending member's — and
  forms the means
  itself once its receives are in, so that no second round carries a
  mean back. The buffers (the means, `nvars × n`, and what is sent and
  received) are made on the first fill, kept with the plan
  (`GlueMeans`), remade when the variable count changes and freed with
  the schedule, as the glue plan's are.
- *Counting.* The mask marks the lowest patch's within-patch primary,
  then the greatest position within it (`glue_lowest_bits`), so that
  `primaries = true` takes each point once; on the seven-patch ball that
  is its number of distinct nodes. The norms take each patch's
  trapezoid weights, a face point half on each patch's side, so a
  constant is its own norm, with no mask.
- *`unify!`* runs stage A too, on a working array and on a state, with
  a `GhostSchedule` or a `UnifySchedule`.

**Stages.** An interpolated transfer reads what phase 1 and the
boundary hook write — the hook's outer high face plane where a stencil
reaches an outer face, so a fill of such a set without its hook leaves
the ghosts near that face reading a stale plane — and writes ghosts across a glue only, which nothing
in phase 1 reads. So it runs as a stage of its own after the hook and
before phase 2, with a message round of its own. Phase 2's
prolongations never read it: a coarse-fine face never touches a glue,
and a prolongation reads its coarse source's ghosts within one block of
that face.

**Between ranks the sender computes.** At schedule build, each rank
locates its own blocks' interpolated ghosts on the host — the atlas,
then the search against the replicated leaves, no communication — and
builds every one's stencil, which is where the refusals of the location
and the stencil fire; they depend on the blocks a rank holds, so they
go through `collective_checks`, and every rank refuses with the one
that found it rather than wait in what follows. It then sends each
ghost whose source another rank owns, as a `GlueGhost` — target leaf,
stored index and patch, source leaf, `ξ′` — to the source's owner in
the build's one `alltoallv`, in the order located (block by block,
region by region, point by point), grouped by owner. The owner builds
those stencils again with the same function, `glue_stencil`, a
function of the record and the replicated tree alone, so bit for bit
what the target's rank checked. Each fill, in a round of its own under
`GLUE_TAG` between phase 1 and phase 2: every rank posts its receives,
evaluates what it owes others into its send buffer, a point's variables
together, and sends one message per peer; fills its own ghosts in place
with the same arithmetic (`glue_value`); then copies the received
values into the ghosts in the order it located them. Its sends are
waited for within the round, which cannot deadlock, since every rank
posts its receives before it waits. Nothing in that order comes from a
`Dict`, and `fill_ghosts!` makes no collective call (the in-process
test counts them). Over three ranks the kinked torus's fill sends 1299
ghosts and comes out bit for bit the serial one, under MPI as over
simulated ranks.

**What the build costs.** The plan is built again with every schedule,
so after every regrid ([Regridding](#regridding)), and on a large
patched mesh it is most of a schedule's build. The location and the
stencils run in threaded chunks of regions, stage A's search in
threaded chunks of blocks, each chunk into its own buffer, concatenated
in chunk order, so that the plan is the same at any thread count. Each
chunk forms the forest's `PointGeometry` and patch table once and
locates every ghost against them; `locate_point(forest, ::PatchPoint)`
forms both for its one point, a scan of every leaf and every patch, and
is not for a loop. Every read of the connectivity goes through
`patch_conn` and `ispatched` ([Domain and
boundaries](#domain-and-boundaries) says why). On the thirteen-patch ball with one
root refined (1632 leaves, 3D vertex-centered, `G = 2`, `p = 4`, glue
order 6, the CPU back end, Apple M3 Pro while other work ran):

| `N` | threads | `GhostSchedule` | of it, stage A |
|---|---|---|---|
| 8 | 8 | 0.64 s | 0.05 s |
| 12 | 8 | 0.99 s | 0.11 s |
| 16 | 8 | 1.62 s | 0.17 s |
| 16 | 1 | 2.97 s | 0.36 s |

What is left is the location and the stencils, per ghost, at about
`G·(N + 1 + 2G)²` ghosts a glued block face. Whether to carry the
located ghosts over a regrid rather than locate them again is open
([Open questions](#open-questions)); [HISTORY.md](HISTORY.md#what-the-ghost-fill-costs)
has the downstream measurement that found the cost and the numbers
before.

**The kernel** sums the tensor product of `D` weight vectors, one
dimension at a time, each loop as long as the stencil's width there:
`k`, or one along an aligned dimension, so that a ghost between the
thirteen-patch ball's outer shells costs `k²` taps and one across its
middle sphere `k`, not `k³`. The weights are stored per point with the
widths, the source block and the base stored index. On the CPU it runs
by owner, a workgroup per block over that block's entries and every
variable — the target's block for a ghost filled in place or received,
the source's for one evaluated into a message; on a device flat, one
work item per point and variable. Measured on the seven-patch ball at
`k = 6` (Apple M3 Pro, one thread): 106 ns per ghost and variable for
216 taps, 24 ns for 36 and 7.5 ns for 6; the first form, a loop over
`K^D` taps that skipped those past the width, took 545 ns at every
width. On a device the plan's tables are
uploaded once, at the build, and its message buffers live there, with
host mirrors where the communicator is not handed device memory, as the
stages' are. It is element-like in one
respect: a set without interpolated ghosts compiles none of it. The
point lists have one concrete type whether empty or not, and the launch
sits behind `Base.inferencebarrier`, so the brick's and the copy's
launch paths keep their types (compare `--trace-compile-timing` of
`test/mpi_workload.jl` against `main`).

**What a set without a glue compiles of it.** Everything only an
interpolated set runs is reached through `Base.inferencebarrier`, as
element-only code is, because the switch is a run-time field of the set,
not its type: the glue plan's build, its checks and its fill (the fill
not even entered for an empty plan), stage A's build and run, the mask's
lowest-patch bits, and `regrid!`'s guard. The neighbor search takes the
interpolated mode as a `Bool` and an always-present region list, one
specialization rather than two.

**No refinement boundary at a glue.** A coarse-fine face, edge or
corner touching a kinked glued face is refused by `GhostSchedule` for an
interpolated set, and `regrid!` keeps every block touching a kinked
glued face at its level: their own flags are dropped, and a change that
2:1 balance would carry into one of them is refused, saying which block
and why. So are the blocks the schedule's glue stencils read: their
sources and the neighbors whose copies or restrictions fill the ghosts
they read (`GluePlan.reads`, gathered over the ranks), so that whatever
`regrid!` accepts, the schedule builds again. So every block within
reach of a glue, on either side, is at one level, the interpolated
ghosts never interpolate across levels, and stage A's members are on
one level. A turned face and a mirror keep nothing (*Regridding* under
[Symmetries on patches](#symmetries-on-patches)). The guard is on
whenever a set `regrid!` moves is interpolated across a glue; it drops
the marks after the buffer has recruited, so a buffer reaching a glued
face is dropped there too. The faces are `kinked_faces`, shared by the
schedule's refusal (`check_glue_levels`) and the regrid's
(`check_glue_kept`), and the kept blocks `glue_kept_mask`, from which
both `regrid!` and the public `kept_blocks` take them: an application
that keeps its refinement clear of the glues, as one following a
feature must, asks `kept_blocks` rather than restating the rule, since a
restated rule that treated every face of a reduced ball's cube as glued
froze its mirror plane and its seam. Lifting
this — interpolating from a leaf at another level, which a located
point finds anyway, and a mean over copies of two levels — is not in
M22; it is a limitation M21's multi-block forests inherit.

`fill_by_coordinates!` fills every own point, the face planes
included, and `adapt_to_initial_data!` takes the `atlas` its schedules
need. A checkpoint saved the appendix as a dataset of its own, under the
format feature `interpolated_glue`; on closed blocks the state is the
closed boxes, and a file of the old layout is refused
([Checkpoint and restart](#checkpoint-and-restart)).

### Symmetries on patches

*(M21. How the design came about, the first implementation on half-open
ownership that it replaces, and the measurements are under M21 in
[HISTORY.md](HISTORY.md#m21--symmetries-on-patches).)*

*The code*: a patch's own faces and their labels, parity per label, and
the `GroupKey`'s `labels`, for sets that copy; the turned entries, their
copies and stage 0, `acrossglue` per entry (`iskinked`), the self-image
points from the table (`patch_axis_points`), the corner at an axis
(`corner_composes`, `Crossing`'s `glue2`), and `regrid!`'s guard narrowed
to kinked entries; stage A over classes (`glue_copies`, `glue_members`,
the mean kernel turning a member, received ones included), the fold of
interpolated ghosts (`fold_patch_point`, `reported_symmetry`, the plan's
`fold` columns, the outflow clamp, the window past a symmetry face,
`check_overhang` across mirrors and turned entries), and the fold in
`interpolate!` (`patch_fold`, `chain_folded_point!`). The tests:
`test/symmetry_tests.jl` (bit for bit against the brick's seams, over
simulated ranks too, and the kinked strip against the full one),
`patch_tests.jl`'s cut, the glue and interpolation exchange tests over
simulated ranks, the MPI workload's `T2` and the device suite.

A brick has its symmetries: mirror planes at reflecting faces, and a
quarter turn and a half turn about a line ("Domain and boundaries").
A forest of patches has none of them. Its face kinds are per `(dim,
side)` and apply to every patch at once, so a mirror plane that is a
different chart face on each patch cannot be said, and it refuses
`rotating` and `halfturn`. This section adds both, for the seven- and
thirteen-patch balls cut to a half, a quarter or an eighth, with a
spinning black hole at the centre in mind.

The decisions of the first design (eschnett/TreeAMR.jl#50) carry over:
per-patch face kinds with mirror labels and parity per label, turns as
glue entries, the fold of interpolated ghosts and of `interpolate!`, the
layout declaring the symmetry, and the brick's seams kept. What closed
blocks add: the primary rule and stage 0 across a turned entry, also
for a set interpolated across its kinked glues (*Copies across a turned
entry*); points that are their own image found from the table (*Points
that are their own image*); the corner at an axis (*The corner at an
axis*); stage A's members as classes of exact copies (*Stage A beside a
symmetry*); and a ghost beyond an outflow face and a kinked glue located
at its clamp (*The fold*).

**The geometry the design relies on.** Both balls are symmetric under
the reflections through the coordinate planes and the turns about `z`
(step 5 of M20 measured the mirror and the inversion to rounding), and
every symmetry plane is a patch mid-plane: the cube's, or a shell's
tangential one. So a reduced ball is a set of sub-boxes of the full
ball's patches, cut at root boundaries when the root counts across the
cuts are even, with the full patches' maps unchanged. A mirror plane is
then a *face* of each patch it cuts. A turn identifies two cut faces —
two faces of one patch about the axis (the cube's quarter, and the `z`
shells' quarters, each glued to itself), or faces of two patches (the
`+x` and `+y` half shells under a quarter turn) — and those faces meet
**aligned**: the turn carries one grid onto the other node for node, so
a copy is exact there, as at a brick's seam. The octant, for one, is the
cube's octant and three quarter shells; the 90° turn the cube's quarter,
the `+x` and `+y` half shells glued to each other through the turn, and
the two `z` shells' quarters, each glued to itself.

A symmetry face may be any face of a patch. Under half-open ownership a
turn had to join a low face to a low face, so that both seam planes were
owned, and the layout oriented every reduced patch so; closed blocks own
both planes of every block, and a glue carries a closed range onto a
closed range whatever it reverses (*Glues* under [Closed
blocks](#closed-blocks)). Where a cut is at zero of the chart
coordinates of the full patch — the cube's and the shells' tangential
coordinates on both balls — positions in the reduced patch and the full
one are formed from zero alike, and agree bit for bit (*Positions* under
[Centerings](#centerings)).

**Mirror planes: face kinds per patch face.** A forest of patches stores
a kind for every patch face, in its connectivity rather than in a new
field of `Forest` ("Every forest mutation is collective" under
[Rules that span several files](#rules-that-span-several-files)):
`Patches` gains, per glue slot, the face's kind (`OuterFace`,
`ReflectingFace`, `OutflowFace`; a glued face is its entry's) and, for a
reflecting face, its **mirror label**. The patches form takes them per
patch, beside `roots` and `extents`:

    (roots = (…), extents = (…), mirror = ((k_lo, k_hi), …), outflow = ((lo, hi), …))

with `k` the label of a reflecting face, 0 for none. The forest-wide
`reflecting` and `outflow` keywords keep their meaning on patches —
every unglued face of that `(dim, side)`, label `d` — which is what the
annulus's walls use; a face set both ways, or reflecting and glued, is
refused, saying why. Inside the package every read goes through
`facekind(forest, p, d, side)` and `mirror_label(forest, p, d, side)`;
`wall_direction` reads the block's patch. `reflecting_faces(forest)`
and the property `forest.reflecting` keep returning the forest-wide
pairs, which is what physics packages read. The same per-patch kinds
give the balls a reflecting or an outflow outer sphere, which M20 left
out.

*Parity is per label.* A set's `parity` keeps its shape, one entry per
dimension for each variable, but on a forest of patches entry `k` is the
variable's parity under the mirror labelled `k`, not along chart
dimension `k`. The states hold Cartesian components (M20's global
components), so the label of a mirror is the physical axis its plane is
normal to, and a vector's `k` component is odd under label `k`, whatever
chart dimension the face is on each patch. On a brick, and for the
forest-wide keywords, label and dimension coincide. A group's factor
column is taken from its blocks' labels, which the `GroupKey` gains
(`labels`, the label of each mirrored dimension, 0 elsewhere), so that
blocks on two patches whose walls mirror the same chart dimensions
under different labels do not share a group; a brick's keys are
unchanged. A component in a patch's chart basis is
mirrored by the chart dimension the face is normal to, not by its
label, and turned by a turned entry's chart permutation, so its parity
differs from patch to patch and no keyword can declare it (*Chart
components and groups* under
[Variables and their symmetries](#variables-and-their-symmetries),
M25).

Everything else of a reflecting face is per face already and carries
over to a patch face: the mirrored transfers through `δ′`, the wall
plane an evolved own plane, stage P's projection of the self-image
primaries on it with the label's parity, outflow's clamp to the wall
row, stage W where a hook prescribes an outer wall, and the hook seeing
outer faces only (*Walls*, *Stage P* under
[Closed blocks](#closed-blocks)).

**Turns: glue entries with a frame turn.** A glue entry gains `turn`, an
`Int8`: 0 for an ordinary glue, `r ∈ {1, 2, 3}` for one that carries a
point to its image under `R^r`, with `R` the forest's quarter turn, or
2 alone for a half turn. The forest declares which on the patches form
by the brick's own keywords, `rotating = (k1, k2)` or `halfturn = (k1,
k2)`, naming **labels** rather than dimensions: the physical plane of
the turn, from which the field sets' checks against the parities follow
as on a brick. It is kept in `Patches`, not in `forest.rotating`, so
that the brick seam's neighbor arithmetic never runs on patches. The
glue list's entries take `turn` as a fourth field, `(from, to, map,
turn)`, and the reverse of an entry turned by `r` must be turned by
`−r mod 4`.

*Copies across a turned entry.* A copy or a restriction across a turned
entry is the glue's with the set's variable map applied: the oriented
read through `RotatedSource` with the entry's axis map (the key's
`axes`), and the source variable and the sign from the set's tables at
the column of the turn after the mirrors (the key's `orientation` and
mirror state), so
that a turned copy that is also mirrored — the bitant's `z` mirror with
a turn about `z` — multiplies one factor. A step across a turned entry
is a `Crossing` with both its `turns` and its `glue` set. A field set
over such a forest declares `rotation` or `halfturn` exactly as over a
brick, and the same refusals apply. No `RotationPair` is needed, and
one is refused: `check_glue_layout` already refuses a layout that does
not survive the glue's axis map, so every set that fills across a
turned entry turns into itself, and the partner a brick seam reads for
a set asymmetric in its plane does not arise.

The copies of a seam point are an orbit, as at a brick's seam, and
`piece_copies` finds them across the turned entry as across any glue,
each with its class and position taken into the patch across by the
entry's map (`real_classes`, `real_position` with the crossing). The
primary is decided by the rule as it stands, unchanged: the finest
level, then the lowest patch, then the greatest position, which decides
a patch glued to itself, then the class (rule 2 of *One value per
point* under [Closed blocks](#closed-blocks)). Stage 0's transfers
across the entry carry the turn, so the kernel reads the primary
through the axis map and the column's variables and factor, and
`ghost_plane_parts`
copies a turned diagonal the same way.

**A turned entry is copied for every set.** A set interpolated across a
glue (`glue = :interpolate`) interpolates across the **kinked** entries
only, those with `turn = 0`, whose maps join with a kink, and copies
across a turned one, which is aligned by construction. So `acrossglue`,
today one `Bool` per set, becomes a property of the entry: the
neighbour table, the primary mask, stage 0 and the schedule's ghost
search follow a turned entry for every set and a kinked one for a
copying set only. A turned entry never enters the glue plan, needs no
atlas, and needs no `chart_aligned` declaration; a forest whose glues
are all turned is filled as a brick with seams, with no stage A.

**Points that are their own image.** On a brick the axis is found from
`seam_plane` (`axis_points`). On patches it is found from the table: a
point is its own image where `piece_copies` lists a copy of it on its
own leaf, at its own class and stored index, under a nonzero turn — the
cube's quarter at its axis edge, where two faces glued to each other
meet; a half turn's axis in the middle of the face glued to itself; a
`z` shell's quarter at its corner line. Its members are the turns that
reach it, and stage P projects it, the mean of `Sʳ u` over them (rule
3), in the kernel the brick's axis runs in (`mean_gather_kernel!`).
Derived this way, the brick's axis is the same set of points, which is
the test of the rule; the brick keeps `axis_points` as it is.

**The corner at an axis.** A ghost region beyond two glued faces of one
patch at once is a patch corner, which "Glued faces" under
[Ghost filling](#ghost-filling) refuses for a set that copies
(`check_patch_corners`), since across a cubed sphere's corner there is
no one block, and since the corner line's copies on the patch across
the corner are not reached one glue at a time. Across a turn's axis
there is one block: the region's image under `R²`. The neighbor search
**composes** the two entries: a step across two glued faces at once is
taken across one and then the other, in both orders, and is a neighbor
when both orders reach the same block with the same axis map and turn —
which holds about a turn's axis, and at the point where four patches of
a cut brick meet, and fails at a cubed sphere's corner, where the
refusal stays. The `Crossing` of such a step carries the two slots in
order, and its key the composed map's code. The same composition gives
`piece_copies` the corner line's copies, the axis's own image under `R²`
among them, so that a set vertex-like along both dimensions there is
unified rather than refused. This is the brick seam's `r = 2` case,
found from the table instead of the level coordinates.

**Regridding.** A turned entry keeps the conformity every glue has
(M17): `balance!` refines the coarser of a leaf and its image across
the face, and edges and corners across it keep 2:1 balance, through the
rotated prolongations and restrictions the virtual frame already
builds. So the central box regrids as a brick with seams does: Erik's
decisions of 2026-11-25 — mirror planes restrict nothing, turn seams
keep conformity, the central box regrids freely. `regrid!`'s guard,
which keeps every leaf on a glued face at its level for a set
interpolated across a glue (*No refinement boundary at a glue* under
[Finite differences across a glue](#finite-differences-across-a-glue)),
is narrowed to the kinked entries: a turned face, and the leaves its
copies read, regrid freely. Mirror faces are not glues and restrict
nothing. Prolongation across a seam face, which would let a coarse-fine
face lie on a seam, is left out (*Refinement* under M21 in
[HISTORY.md](HISTORY.md#m21--symmetries-on-patches) says why).

**A kinked glue beside a symmetry.** On the reduced balls every glue
between the cube and a shell, and between two shells, is kinked, and
meets the mirror planes and the turns' seams along lines. Two things
change there.

*Stage A beside a symmetry.* Rule 4 averages the copies of a point
across a kinked glue, one member per patch holding it. Beside a
symmetry a patch may hold several copies that are exact images of each
other — the cube's quarter holds `(L, 0, z)` and, through its turned
entry, `(0, L, z)`, as the `+x` and `+y` half shells hold their images —
and a point of the full ball is then a class of exact copies in the
reduced one. So the members are the **classes**: the copies of a point
found by following its glued faces (`glue_copies`), joined where a step
is a turned entry or stays in one patch, and split where it crosses a
kinked one. A class's member is its primary under rule 2; the mean is
formed by each class's primary in its own frame, every other member
read through the composed turn's variable column and sign, and stage 0
carries it through the class. A signed permutation of the variables
commutes with the mean's arithmetic bit for bit (a negated sum is the
sum of the negated terms), so the class primaries hold exact images of
one mean. The members are ordered by their primaries' patch and
position, and the mask's primary is the first member's. That is the
full ball's mean, member for member: at `(L, 0, z)` on the quarter-turn
ball the classes are the cube's two copies and the shells' two, two
members, as the full ball has the cube and the `+x` shell. Stage P runs
after stage A, and commutes with it, since the mirror's and the turn's
maps are the same on every patch.

*The fold.* A ghost of a set interpolated across a kinked glue, beyond
the target's face and near a mirror plane or a seam, can lie outside the
reduced domain, and the stencil at its point can reach across the plane.
Both are handled by folding into the domain and reading the source's
symmetry ghosts, as #50 designed:

- *The atlas may return a point past a symmetry face.* TreeAMR folds the
  position in chart coordinates, through the forest's own faces:
  mirrored across a reflecting face, carried across a turned entry by
  its axis map and offset into the patch across. The fold is exact,
  since both maps are signed permutations of chart coordinates, and it
  collects the symmetry that carried the point: a mirror mask over
  labels and a turn `r`.
- *Or the atlas folds the point itself* (Erik's decision for #50, for
  extraction spheres at large radius): a point in the wedge of a patch
  the reduction removed lies past no kept patch's cut within reach of
  its map, so `chart_locate` may return `(ξ, p, (mirrors, turn))`, the
  position of the point's image in a kept patch and the symmetry that
  carries it back, which TreeAMR composes with any fold of its own. An
  atlas returns one shape for every point, so that a kernel sees one
  type, and a report on a forest without a symmetry of its own patches
  is refused as a broken contract.
- *A ghost beyond an outflow face and a kinked glue* is located at its
  clamp: its chart position, clamped along the target patch's outflow
  normal onto the face plane, is mapped and located as any interpolated
  ghost, which is the outflow condition's "repeat the nearest owned
  point" taken before the glue rather than after it. A ghost beyond an
  outer face and a kinked glue stays the hook's.
- *A ghost carries its symmetry.* The glue plan gains a column per
  ghost, the catalogue column of the symmetry its fold collected
  (`fold_column`), 0 for a ghost not folded. A ghost's value is the
  stencil's for the column's source variable, times its factor; the sender
  applies both, so a received value is copied as it is.
- *The stencil may read symmetry ghosts.* The stencil's window runs on
  past the source's closed box across a reflecting face or a turned
  entry, into ghosts phase 1 fills at the source's level before the glue
  stage, rather than being clamped to the box, so that it is centred as
  the full ball's is: clamped, #50 measured the reduced strip 1 × 10⁻⁷
  off the full one, the interpolation's own error, rather than rounding.
  The overhang check accepts such a direction when its source is a
  same-level block, as it accepts one inside the patch; `k ≤ 2(G + c)`
  keeps the window within the ghosts.

With these, the refusal of a set interpolated across a glue over a
forest with reflecting or outflow faces (`check_glue_interpolation`) goes.

**`interpolate!` on symmetric patches.** On a forest with a symmetry of
its own patches (a turned entry, or a patch's own face kinds) a located
point past its patch's box is folded through a per-patch table in the
location kernel — mirrored across a mirror face, carried across a turned
entry — and searched for in the patch it lands in, a point on a face
shared by leaves of two levels going to the finer (rule 1, as
`locate_point` decides elsewhere). The fold's code holds the mirror
labels and the turns, from which the evaluation takes the variable
column and the sign. Derivatives are carried back in physical space: the
chain rule runs at the folded position, in the patch the leaf names, and
each requested multi-index is permuted and signed by the fold's
symmetry, a signed permutation of the physical axes built from the
mirror labels and the turn in its plane. A transform in chart
coordinates would need the multi-indices permuted per point across a
turned entry between two patches, where a brick seam's are a constant of
the forest. A `PatchPoint` located without an atlas gets its value
there, and its derivatives at a folded point are refused, saying why:
only the atlas's maps give the physical frame they are carried back in.
A forest whose only mirrors are the forest-wide keywords keeps the
brick's fold in chart coordinates. The basis enters only through the
stencil it builds at the folded point: an element set's polynomial reads
no ghost, and `Lagrange` on a set interpolated across its glues (M23;
*On a forest of patches a stencil reads ghosts only where they lie on
its patch's grid* under [Interpolation on element sets and
patches](#interpolation-on-element-sets-and-patches)) reads the ghosts
the symmetry fills beside the plane and those interpolated across the
kinks, so a horizon finder on a symmetric ball of a finite-difference
code gets the full ball's answers. On the kinked strip, past the mirror
(forest-wide or a patch's own) and past the half turn's seam, through an
atlas that returns positions past the plane and through one that folds
them itself, the value and its first and second physical derivatives at
`n = 6` are the full strip's to `10⁻¹⁰` of the largest
(`glue_lagrange_tests.jl`). Off the stored nodes, that is: on a node
along the plane's normal an even-`n` stencil, which switches at the
node, takes the upper side's points and its image the lower side's, so
the derivatives along the normal differ there by their interpolation
error, as at a brick's mirror (`2 × 10⁻⁶` on the strip).

**A forest without folds compiles no fold.** Only a symmetric forest's
patch table carries the face folds, as a sixth element of each entry; a
forest of patches without a symmetry of its own patches, the full ball,
has entries of five. Which entries a table has is known from its type
(`has_folds`), and the location kernel takes the fold path by that,
never by the geometry's run-time `patched` flag alone, while
`patch_fold` reads an entry's folds through `entry_fold`, which is "no
fold" for an entry without them. A run-time choice compiles both
branches: reading a sixth element that is not there compiled on the CPU
to a boxed tuple and a checked field access that never ran, since such
a forest's points never reach the fold, and no device compiles that
(`ijl_get_nth_field_checked`). The full ball could not locate a point
on a device while the reduced balls could. `interpolate_tests.jl` reads
the LLVM code of `patch_fold` and of both `locate_one!` methods, with a
table of folds and without, for any dynamic field access, allocation or
dynamic call, which needs no device
([HISTORY.md](HISTORY.md#m21--symmetries-on-patches)).

**Counting needs nothing new.** With the trapezoid's weights a seam
point is half on each of its faces and its orbit's halves make one
point, and a point on a kinked glue is half on each patch's side, so
`volume_weighted_norm` and `total_mass` take a reduced ball's share of
the full one with no mask; `primaries = true` takes each orbit and each
class once, the mask marking the primary of the rules above. The tests
check both against the full ball.

**Checkpoints.** `patch_keywords` gives the per-patch `mirror` and
`outflow`, each entry's `turn` and the forest's `rotating` or
`halfturn`, so a forest rebuilds as before. A checkpoint writes them
as datasets of their own under a format feature, `patch_symmetry`,
which an older reader refuses, and a file without it reads as before
([Checkpoint and restart](#checkpoint-and-restart)). The release was a
minor one, 0.3.1, the new keywords being additions.

**The brick's seams stay.** A brick's `rotating` and `halfturn` keep
their own neighbor arithmetic; the turned entry serves forests of
patches only (Erik's approval of #50's proposal, which settles the
question "A multi-patch forest" under
[Domain and boundaries](#domain-and-boundaries) left open, for M21).
Moving the brick's seams into the glue table would first need
`RotationPair` across a glue, for the asymmetric layouts a brick seam
fills from a partner and a glue refuses, and glue forms of what the
brick form has beside its seam, such as a periodic dimension. Closed
blocks made the move smaller: seam and glue copies already share
`piece_copies`, `real_classes`, `real_position` and the primary rule.
The test of the glue form is the brick's: a brick seam re-expressed as
one patch glued to itself fills, regrids and evolves bit for bit as the
seam does, so a later move is a change of representation with its test
in hand.

**The layout declares the symmetry; the forest records it.** A reduced
ball is chosen by its layout (`SevenPatchBall(…; symmetry = :octant)`
and the like, in TreeMultiPatch), which alone knows where the planes
cross each patch, and passes the forest what that means in chart
coordinates: the patches, their mirror faces and labels, the turned
entries and the turn's labels, through the keywords above. TreeAMR
checks the logic it can see — labels in range and given a parity, an
entry turned by `r` reversed by `−r mod 4`, the two orders of a crossing
at an axis agreeing, the field sets' maps against their parities. That a
reduced layout is the full one's quotient — a mirror face on its plane,
`chart_map` across a turned entry the turn of `chart_map` on this side —
is geometry, and TreeMultiPatch's to test.

**Not in M21.** Prolongation across a seam face; refinement at a kinked
glue (*No refinement boundary at a glue*); patch corners of a cubed
sphere for a set that copies; a set asymmetric in a turn's plane across
a turned entry; patch-local components; turns about any axis but the
balls' `z`.

### Folds over points

`block_mapreduce` hands its `f` one value at a time. It never sees
several variables at the same point, where the point is, or which block
it belongs to, except through the per-block `weight` of
`mesh_mapreduce`. So one reduction yields one number, and a region
smaller than a block has to be written into the data by a kernel of its
own before it can be reduced. TreeGeneralizedHarmonic's analysis row is
the case that showed the cost. It ran its constraint monitors again for
each spherical shell, only to select the shell's points, and then made
one reduction, and one collective, per number: about 30 s per row on an
H200 (the measurement is in [HISTORY.md](HISTORY.md#folds-over-points)).

A **fold** hands its callback a whole point and carries any accumulator:

```julia
mesh_fold(rf, op, init, fs[, u]; vars, tag) -> acc
block_fold(rf, op, init, fs[, u]; vars, tag) -> Vector   # per local block
```

- `rf(acc, p)` folds one owned point into the accumulator.
- `op` combines two accumulators, of two lanes, two blocks or two ranks.
- `init` is the empty accumulator. It is `isbits`, because a device holds
  one per lane and every rank's partial is allgathered.
- `tag(key)` is an optional host function; its value per block reaches
  `rf` as `p.tag`.
- The point `p` (`FoldPoint`) carries:
  - the selected variables (`p.u`);
  - the position (`p.x`), in the set's `floattype`, formed by `coordinates_kernel!`'s expression
    and therefore bit for bit what `coordinates` returns;
  - the spacing, the level and the tag;
  - the owned and block indices.

So one sweep and one collective yield every norm of every region: shells
by `p.x`, levels by `p.level`, and block bands by `p.tag`.

The accumulator wrappers `Sum`, `Max` and `Min` let an accumulator say
how each of its fields combines. Then `TreeAMR.combine`, which recurses
through tuples and `NamedTuple`s, is the `op`, and the caller writes only
`rf`.

- **Mismatched shapes are refused.** A `Sum` against a `Max`, or two
  accumulators of different shapes, is a `MethodError`, never a silently
  wrong number.
- **`addto` bins a point.** It combines into one slot of a tuple of bins,
  with every index a literal, so the bins stay in a device's registers
  where a run-time tuple index would spill them. A slot outside the
  range changes nothing, so 0 means "no bin".

The fold is a public, typed `op` rather than a hand-written one because
an `op` written per field is exactly where a sum gets combined with a
maximum.

**One kernel for both paths.** Lane `l` of block `b` folds the block's
points `l, l + W, …` in linear order into its own slot, as the two-launch
reduction does.

- **The CPU** runs it with `W = 1` through `launch_by_owner!`
  (`fold_lanes(::CPU, R)`). Each block is one sequential fold in index
  order on its owner's thread, so a block's accumulator is bit-identical
  at every thread count. A device's lanes on the CPU are far slower under
  PoCL: `bench/fold.jl`'s fused fold (842 blocks of `32³`, 22 variables,
  an accumulator of 1344 bytes) takes 1.32 s against 24.4 at one thread
  and 24 ms against 416 at 64, and the one-slot reduction over the
  primaries, which folds too, 2.7 ms against 3.9 at 64 (Symmetry,
  pinned, `jobs/pocl-forms.toml`).
- **A device** runs `W` lanes and folds them in lane order with
  `fold_lanes_kernel!`, which makes the result reproducible from run to
  run. `W` starts at `REDUCE_LANES` and halves while `W · sizeof(acc)`
  exceeds 64 KB a block. That keeps the partials buffer bounded: at 856
  blocks it is at most 56 MB, whatever the accumulator. `W` depends only
  on the accumulator's type.
- **Testing:** both paths run on `CPU()`, and the suite checks that they
  agree.
- **Combining:** the per-block values combine through `combine_blocks`,
  the one cross-rank step of every reduction (see "Reductions" under
  [Distributed meshes](#distributed-meshes)).
- **Exactness:** maxima, minima and integer counts are exact at any
  thread or rank count. Sums agree to roundoff across rank counts and
  backends.

**The laws** are those that let a block be split across lanes:

- `op` is associative, to roundoff at least;
- `op(init, init) == init`;
- `rf(a, p) == op(a, rf(init, p))`.

**Which points.** Exactly the own points `map_blocks!` visits, the
closed range of a vertex-like dimension, every copy of a shared point;
with `primaries = true` its primary only, so that every physical point is
counted once, a glued face's at the lowest patch's copy ("Closed blocks
across a kinked glue" under
[Finite differences across a glue](#finite-differences-across-a-glue)).
`vars` selects what `p.u` holds, not which points are visited.

**A weight is per point.** `rf` multiplies by `p.h^D` itself. The same
norm through `mesh_mapreduce`, whose weight scales a block's value after
the fact, differs in its last bits. The existing reductions keep their
numbers, because the fold is a separate function rather than a new form
of them.

**The checks look at types only.** A non-`isbits` `init`, a tag
function not inferred to one `isbits` type, and an `rf` inferred to
return something other than `init`'s type are refused before anything
is launched. Because the checks look only at types, every rank decides
alike. A refusal that fired on one rank, from a tag value seen only
there, would leave the others waiting in the allgather.

Three alternatives were rejected:

- **A batched `mesh_mapreduce`**, which fused a list of reductions into
  one sweep. It still has no positions, so the per-shell monitor runs
  would stay.
- **Device atomics into a bins array**, because the result would depend
  on scheduling.
- **A custom `MPI.Allreduce`**, for the reasons given under "Reductions".

**(open)** The 64 KB a block is a first guess, not a measurement. It
needs revisiting only if an accumulator runs a device out of memory.
Register spilling is accepted rather than tuned: next to a monitor pass
of seconds, whether a fold of 100-odd numbers spills barely matters.

**(open)** The allgather sends `P × sizeof(acc)` to every rank: nothing
at 32 ranks, but 10 MB per call for a 1 KB accumulator at 10⁴ ranks. A
fixed-order reduction tree would be the remedy if that ever shows.

### Checkpoint and restart

Long runs outlast a queue's day: TreeHydro's showcase on an H200 at
10–20 levels, and TreeGeneralizedHarmonic's production runs, estimated
at 38–149 h. An application calls one function at a chunk boundary to
save the forest, its evolved field sets and its own plain data; a fresh
process loads them exactly, on any thread count and any backend, and
continues **bit-identically** at any thread count (across backends,
see "Loading" below). A file this version cannot interpret is refused
with the reason, and with a way to recreate the environment that wrote
it.

**What is saved and what is rebuilt**. A checkpoint holds
what cannot be recomputed, and nothing else:

| Item | Handling | Why |
|---|---|---|
| Forest: `D`, the geometry type, `roots`, `periodic`, `reflecting`, `outflow`, `rotating` or `halfturn`, `extents` (bitwise, in the geometry type), `N`; for a forest of patches, each patch's roots and extents and the glue in place of `roots`, `periodic` and `extents`, and a symmetry of the patches' own (each patch's mirror labels and outflow faces, each glue column's turn, the turn's plane) | saved | the inputs the forest was built from |
| Forest: the leaf list | saved | the only record of the mesh's history |
| Forest: `generation` | not saved | a staleness counter, meaningless in another process |
| Field set: element type, `nvars`, `G`, `centering`, `P`, `glue`, `parity`, `rotation`, `halfturn`, and its components where it is declared by them | saved | its layout |
| Field set: the **own** points, in state-vector layout `(N + c_1, …, N + c_D, nvars, nblocks)`, each block's closed box (`c_d = 1` along a vertex-like dimension) | saved | the authoritative data |
| Ghosts | rebuilt by `scatter!` and `fill_ghosts!` with the application's hook | derived from the own points |
| `GhostSchedule`, `UnifySchedule`, `Operators`, the parity factors, the rotation tables, a `RotationPair` | rebuilt | derived, or the application's inputs |
| Regridding | nothing to save | it keeps no state between calls |
| Scratch field sets (fluxes, primitives) | the application's choice | it passes only the sets it evolves |

The flat state vector is the authoritative data and the working array
is scratch (see [Time integration](#time-integration)), so what is
stored is what an integrator holds, and restoring it is `scatter!`
followed by the ordinary ghost fill. Ghosts are a function of the owned
points, the operators and the boundary hook; all three are back after a
load, and a stored copy of the ghosts could only disagree with the one
the fill produces. The leaf list is the one thing that cannot be
recomputed, since a mesh is the product of every regrid since the
start. Regridding itself keeps nothing between calls — the buffer, the
marks and their completion are recomputed from the flags each time —
so there is no hidden mesh state to lose. (Parthenon, by contrast,
warns that an AMR run restarted without its per-block derefinement
counters may not be bitwise exact.)

**Copies in a stored state**. Every state an application stores is
unified, every copy of a shared point holding its primary's value
(TreeAMR 0.3.3, "Copies in a state" under
[Closed blocks](#closed-blocks)): each right-hand side ends with `unify!(du, …)`, and initial
data and a regridded state are unified by a fill before they are
gathered. A checkpoint stores the state vector it is given bit for bit
and unifies nothing — it holds no schedule, and a load that changed a
copy would make the restart differ from the run it continues — so a
state saved unified loads unified, at any rank count, and one that is
not loads as it was. Which of the two is saved is the application's
business; the tests of the format store arbitrary, pseudorandom data on
purpose, and the restarts store unified states and check them with
`isunified`.

**File layout, format version 1** (read by every later version — version 2, the files per I/O
process, follows the version-1 bullets). One HDF5 file. Everything
TreeAMR writes lives under one top-level group, `/TreeAMR.jl`, and the
application gets a top-level group of its own, named after it:

    /TreeAMR.jl/         attrs: format = "TreeAMR checkpoint",
                                format_version = 1,
                                features = ["brick"]  (must understand),
                                application = "<app name>"
      provenance/        scalar datasets: treeamr_version,
                         julia_version, created (UTC, ISO 8601),
                         hostname, nthreads, nranks (M7; 1 if absent),
                         project (Project.toml text, or ""),
                         manifest (Manifest.toml text, or "")
      forest/            attrs: D, N, connectivity = "brick",
                                roots (D), periodic (D),
                                reflecting (2, D), geometry_type
                                [, geometry_limbtype, geometry_nlimbs],
                                leaves_crc32c (M7; absent before)
        extents          (limbs?, 2, D), in the geometry type, bitwise
        root             Int32[nleaves]
        level            Int8[nleaves]
        coords           UInt32[D, nleaves]
      fieldsets/<name>/  attrs: eltype [, limbtype, nlimbs], nvars,
                                G (D), centering (D: "cell" | "vertex" |
                                "element"), P (element sets only),
                                parity ((D, nvars): "even" | "odd" |
                                "none"; absent when the set has none),
                                range = "owned"
        data             (limbs?, N, …, N, nvars, nblocks)
        data_crc32c      UInt32[nblocks] (M7; absent before)
    /<app name>/         attr: format_version (the application's own)
      data               the plain-data tree; beside it, whatever the
                         do-block writes
    /                    otherwise free, for sidecars (M9b)

- **One top-level group per package.** Neither TreeAMR nor the
  application writes at the root or into the other's group, so the two
  layouts, and their format versions, evolve independently. The
  `application` attribute names the application's group; a name that
  would collide with `TreeAMR.jl` is refused.
- **The root stays free for sidecars** (M9b). A visualization view can
  be added to the same file and point at these datasets without copying
  them: an HDF5 hard or soft link where the layout already matches, a
  virtual dataset where it has to be remapped (VTKHDF's per-level
  arrays, say). An external link from a separate file is the fallback.
- **Leaves are stored as columns, in global curve order** — the order
  of `forest.leaves` — so block `b` of every dataset is leaf `b`, and
  any contiguous range of blocks, such as an M7 rank's, is one
  hyperslab of every dataset.
- **No coordinates, and no partition.** Coordinates follow exactly from
  the key, the extents, `N` and the centering (see
  [Precision](#precision)), so a stored copy could only disagree. The
  partition belongs to the process that wrote the file; a reader on
  another thread or rank count chooses its own.
- **The view from C.** HDF5.jl reverses dimensions, so a C or Python
  reader sees a field set as `(nblocks, nvars, N_D, …, N_1)`, slowest
  index first, as Parthenon stores its variables, and the coordinates
  as `(nleaves, D)`.
- **Contiguous when unfiltered; with filters, one chunk per block and
  variable**, `(limbs?, N, …, N, 1, 1)`, so that reading a block
  decompresses that block and no other. The filters are the caller's
  HDF5.jl filter objects, none by default, and TreeAMR depends on no
  filter package. **None is also the recommendation, and `Shuffle()`
  followed by H5Zzstd's `ZstdFilter(1)` the one filter to name when
  size matters** (the numbers and the reasons are
  under "Throughput and filters" below).
- `range = "owned"` says the data are the owned points only, and leaves
  room for a file that stores more, which a version-1 reader would
  refuse by value.
- **Checksums** (why they were added is under "Parallel
  checkpoints" in [HISTORY.md](HISTORY.md#parallel-checkpoints)).
  `leaves_crc32c` is the CRC-32C (Castagnoli) of the bytes of `root`,
  then `level`, then `coords`, each column whole, as stored; entry `b`
  of `data_crc32c` is the CRC-32C of block `b`'s bytes in `data`, the
  slice `data[…, b]` with all its variables and limbs, in the file's
  order. Both are over the little-endian bytes the file holds, so a C or
  Python reader can check them. A load verifies both and refuses a
  mismatch, with the reason that the file was damaged while or after it
  was written; over several ranks each rank checks the blocks it reads,
  and the verdict is agreed. A file without them, from before, loads
  unchecked.
  - *No format change*. They are an additive change with an
    obvious default, "not checked", so `format_version` stays 1 and
    nothing joins `features`: a reader that ignores them reads the file
    exactly as before. A feature would have made every file M7 writes
    unreadable to 0.1.4 for nothing a reader must understand. The 0.1.4
    reader was checked to load files with them, filtered and not.
  - *CRC-32C*, because it is in Julia's standard library (`CRC32c`,
    which TreeAMR now depends on), runs in hardware on x86-64 and
    AArch64 (13.7 GB/s on one thread of the development laptop, against
    the 1–2 GB/s of a save), and is defined outside Julia.
  - *Per block*, not per rank or per file, because the file stores no
    partition and loads on any rank count: each rank checks exactly the
    blocks it reads, and the checksums are written beside the data by
    the same slab. The leaf list, which every rank reads whole, has one.
  - *Not covered*: the extents, the provenance and the plain data, which
    are small and written by rank 0 alone, and HDF5's own metadata.
  - *Not HDF5's own checksums*. HDF5's Fletcher-32 filter was considered and is not
    used, for four reasons. It accepts an all-zero chunk, trailer
    included: on libhdf5 2.2.0 a chunk overwritten with zeros through
    `H5Dwrite_chunk` read back without an error, while one nonzero byte
    with a zero trailer was refused — and whole zeroed slabs are exactly
    the loss seen on BeeGFS, whereas the CRC-32C of zeros is not zero. Its
    checksum lives inside the chunk, so an intact chunk in the wrong
    place, or one left from an earlier write, verifies; ours are stored
    apart from the data and indexed by block. It needs chunked storage,
    which would leave the contiguous, unfiltered datasets uncovered. And
    it is weaker: 16-bit words, with 0x0000 and 0xFFFF ambiguous. HDF5's
    checksums of its own metadata, which the newer format structures
    carry (through the library-version bounds), are not enabled either.
  - *Over the parts*. A part file stores each field set's
    `data_crc32c` for its blocks, and the index's part table stores a
    CRC-32C of each of those arrays, so the index vouches for the
    per-block checksums and they for the data: a part from another save,
    or one whose checksums were damaged, is refused before its data are
    read.
- **Spellings**. Shapes above are in
  Julia's order, which C sees reversed. Every `Bool` in the file —
  `periodic`, `reflecting`, a plain-data `Bool` — is a `UInt8`, 0 or 1,
  because HDF5.jl would write an HDF5 bitfield, which other readers
  handle poorly. A `(lo, hi)` pair per dimension is a `(2, D)` array,
  which C sees as `(D, 2)`. The other scalars and small arrays are
  `Int64`, the leaf columns excepted. A `Float16`, which HDF5.jl does
  not predefine, is the IEEE half type built as h5py builds it, and a
  `Complex` is the compound `(r, i)`, as HDF5.jl and h5py spell it.

**File layout, format version 2** (the design is "Checkpoints without
parallel I/O" under [Checkpoints over MPI](#checkpoints-over-mpi)). A checkpoint is an *index
file* `path` and one *part file* per I/O process, `path.<saveid>.<j>.h5`;
with one I/O process the single part lives inside the index, so a
serial checkpoint is one file. The index is the version-1 file with the
field data moved out:

    path:
    /TreeAMR.jl/         attrs: format = "TreeAMR checkpoint",
                                format_version = 2, features = ["brick"],
                                application, save_id (32 hex digits)
      provenance/        as in version 1, and nparts (1 if absent)
      forest/            as in version 1, leaves_crc32c included
      fieldsets/<name>/  the layout attributes of version 1; no datasets
      parttable/         file        String[k]  (relative; "" for the
                                                 part inside the index)
                         first_block Int64[k]   (global leaf index, from 1)
                         last_block  Int64[k]   (first_block − 1 if empty)
                         bytes       Int64[k]   (the part file's size; 0
                                                 for the inline part)
                         fieldsets   String[s]  (the field sets, in order)
                         data_crc32c UInt32[s, k] (CRC-32C of each part's
                                                 data_crc32c, per set)
      parts/<jjjj>       an external link to `<file>:/TreeAMR.jl` per part
                         file, for tools; with one part, the part group
                         itself, inline (`jjjj` zero-padded to 4 digits)
    /<app name>/         as in version 1

    path.<saveid>.<j>.h5:
    /TreeAMR.jl/         attrs: format = "TreeAMR checkpoint part",
                                format_version = 2, save_id, part = j,
                                first_block, last_block
      fieldsets/<name>/
        data             (limbs?, N, …, N, nvars, last − first + 1)
        data_crc32c      UInt32[last − first + 1]

The inline part, `/TreeAMR.jl/parts/0000` of the index, has the part
file's `/TreeAMR.jl` attributes and contents. The datasets keep version
1's spellings, chunking and filters; a part's block axis is its own
range, so block `b` of the forest is entry `b − first_block + 1` of the
part that holds it. The parts tile `1:nleaves` in order, as the ranks'
ranges do.

**Rotating forests** (no format bump). A forest
with a rotating seam writes a `rotating` attribute in `forest/`, the
pair `(d1, d2)`, beside `reflecting`, and each of its field sets a
`rotation` attribute in `fieldsets/<name>/`, the signed map as
`Int64[nvars]`, beside `parity`. Such a file also lists `rotating` in
`features`, so a reader from before M12 refuses it, with the reason,
instead of loading the seam as two outer faces; a forest without a seam
writes neither the attributes nor the feature, so every file it writes
is readable by every earlier reader of its version. A file without the
attributes loads as non-rotating, which is the only reading of their
absence, so the version-1 fixtures still load. The load builds the
forest through the checked `leaves` path, which refuses a leaf list that
is not conforming at the seam, and the field set through its
constructor, which refuses a map that is not a valid rotation. A
`RotationPair` is not saved: like the operators, it is the application's
input, rebuilt from the two loaded sets. The attribute and the feature go together, and a file with
one and not the other — which no TreeAMR writes — is refused as
damaged, rather than read with the seam or without it. The pair is
`Int64[2]`, checked by the forest's constructor as a caller's would be;
a map is checked for its length here and as a map by the field set's.
The map joins what the ranks agree on about a field set before a save,
beside the parity.

A forest with a half-turn seam (M14) is saved the same way
under its own names: a `halfturn` attribute in `forest/`, the pair
`(d1, d2)`, each field set's `halfturn` map in `fieldsets/<name>/`, and
the feature `halfturn`, so that a reader from before it refuses the file
rather than load the seam as an outer face. A file has at most one of
the two pairs; the forest refuses both, as it refuses a caller.

**Outflow faces** (no format bump). A forest with an outflow face
(the `outflow` keyword) writes an `outflow` attribute in
`forest/`, shaped like `reflecting` — `UInt8` of shape `(2, D)`, C's
`(D, 2)`, one per face — and lists `outflow` in `features`, so that a
reader from before them refuses the file instead of loading those faces
as outer ones and filling their ghosts from the hook. A forest without
one writes neither, so its files are readable by every earlier reader
of the version, and a file without the attribute loads with no outflow
face, which is the only reading of its absence. As for the seam, the
attribute and the feature go together, and a file with one and not the
other is refused as damaged. Which faces may be outflow is checked by
the forest's constructor, as a caller's would be. The reflecting and
outflow faces are read from the forest through
`reflecting_faces` and `outflow_faces`, since the forest stores the kind
of each face in one field.

**Closed blocks** (no format bump; the feature `closed_blocks` on every
file written from 0.3 that holds a vertex-like set is Erik's decision,
2026-11-26). From TreeAMR 0.3 (its M22, "Closed
blocks") a block owns both face planes of a vertex-like dimension, so a
set with one stores `N + 1` points along it, a point on a block face
once on every block holding it, which the fill makes one number. Such a
set's `data` is `(limbs?, N + c_1, …, N + c_D, nvars, nblocks)`, the
state vector's layout, and the file lists `closed_blocks` in
`features`, so that a reader from before 0.3 refuses it instead of
reading each block as `N` points a dimension. A file of cell-like and
element sets only lists nothing new and stores what it stored, so the
files of earlier versions of such sets load as before, and those this
version writes are readable by the earlier readers.

- **A file of the half-open layout with a vertex-like set is refused**:
  one that holds such a set and does not list `closed_blocks`, which is
  every such file written before 0.3, and one with a set's `walls`
  attribute (AMR-8 symmetric walls, which 0.3 removed: every
  wall plane is an own point now) — saying why, and that the
  environment it was written with loads it (`checkpoint_environment`). Its cell-like sets can still
  be loaded on their own (`fieldsets`). Erik's decision (2026-11-26):
  refuse, with no converter. The planes such a file lacks are not data
  it holds but what a ghost fill with the application's operators and
  hook computes, which a reader cannot do; the message says so.
- `symmetric_walls` stays a known feature, so that such a file is
  refused by its set, with the reason, rather than as from a newer
  version.

**Element sets** (no format bump). An element-centered field set
(M16, `centering = elementcentered(D)`, whose points are the
Gauss–Lobatto nodes of elements of order `P`) stores its centering as
`"element"` in every dimension and its order as a `P` attribute in
`fieldsets/<name>/`, an `Int64`, and the file lists `elements` in
`features`. Every position, quadrature weight and inter-level operator
of the set follows from `P`, and a set of another order builds without
complaint wherever `N` allows it, so `P` is saved rather than left to
the caller, and a reader from before M16 refuses the file by the
feature, saying why, rather than by the centering. A set without
elements, `P = 0`, writes no attribute, so a file without element sets
lists nothing new and is readable by every earlier reader of its
version. A set with the attribute in a file without the feature is
refused as damaged, as is an element centering without the attribute;
the value is checked by the field set's constructor, as a caller's is
(`P ≥ 1`, `N` a multiple of `2(P+1)`, `G ≤ 1`). The operators are not
saved, the element family `ElementLocal` included: like every family,
it is the application's input, and it has no orders to record. `P`
joins what the ranks agree on about a field set before a save.

**Forests of patches** (no format bump). A forest of several bricks of
roots glued at their faces by signed axis permutations (M17,
`Forest(patches; glue, …)`) is saved as the arguments of that
constructor, which `patch_keywords` gives back, and nothing
derived from them. Its `forest/` group has `connectivity = "patches"`
and, in place of the brick's `roots`, `periodic` and `extents`, five
datasets beside the leaf columns:

    forest/              attrs: D, N, connectivity = "patches",
                                reflecting (2, D) [, outflow (2, D)],
                                geometry_type […], leaves_crc32c
      patch_roots        Int64[D, npatches]
      patch_extents      (limbs?, 2, D, npatches), in the geometry type,
                         bitwise
      glue_from          Int64[3, nglue]  (patch, dim, side), side 1 low,
                                          2 high
      glue_to            Int64[3, nglue]
      glue_map           Int64[D, nglue]  the signed axis map: entry e is
                                          ±a where axis e of the patch
                                          `from` names runs along axis a
                                          of the patch `to` names,
                                          reversed where negative
      root, level, coords                 as for a brick

- **The glue as given, both ways, in canonical order.** A column is one
  glued face, every gluing listed from both of its faces, ordered by the
  face's patch, then its dimension, then its side, which is the order
  `patch_keywords` returns whatever order the forest was built from, so
  one forest writes one file. What the forest derives from the glue —
  the offsets between the patches, its dense table of faces, whether it
  has a patch corner — is not stored, since a stored copy could only
  disagree, and the patches' extents are stored bitwise, as a brick's
  are. `reflecting` and `outflow` keep their shape: they name the faces
  `(dim, side)` of every patch that are not glued.
- **The feature `patches` takes the place of `brick`.** The connectivity
  is the first thing a reader must understand, and `brick` was always
  listed for it; a reader from before M17 does not know `patches` and
  refuses the file by it, saying why (checked against 0.1.6), where
  without the feature it would find no `roots` and fail without a
  reason. The connectivity and the feature go together: a file with one
  and not the other was not written by any TreeAMR, and is refused as
  damaged, as is a missing dataset or one of the wrong shape or type.
- **Checked by the forest.** The load passes the patches and the glue to
  `Forest{R}(patches; N, glue, reflecting, outflow, leaves, comm)`, so a
  map that is not a signed permutation, a gluing not listed back by its
  inverse, a face that does not exist, a patch of another cell size and
  a leaf list that is not conforming across a glued face are refused
  with the forest's own reasons, as a caller's would be. So is a seam
  in the file of a forest of patches, which the patches form refuses.
- **No format bump**, for the reasons the seams had none: the file of a
  brick is what it was — its `forest/` group was checked identical, as
  `h5dump` prints it, to 0.1.6's for the same forest, and 0.1.6 reads
  it — so a bump would have made every file this version writes
  unreadable to the readers before it, for nothing they misread, while
  a version that only a file over patches carries would say what the
  feature already says. `connectivity` was a tagged record from the
  start for this ("Multi-block" below).

**A symmetry of the patches' own** (M21, from TreeAMR 0.3.1;
no format bump). A forest of patches may give its patches faces of their
own, a reflecting face with its mirror label or an outflow face, and
may glue faces by a turn, its glue entries' `turn` and the forest's
`rotating` or `halfturn` naming the turn's plane by mirror labels
([Symmetries on patches](#symmetries-on-patches)). `patch_keywords` gives them back
where the forest has them, and they are saved beside the patches, under
the feature `patch_symmetry`:

    forest/              attrs: … [, patch_rotating Int64[2] |
                                    patch_halfturn Int64[2]]
      patch_mirror       Int64[2, D, npatches]  the mirror label of each
                                                face (lo, hi), 0 for none
      patch_outflow      UInt8[2, D, npatches]  each face's outflow flag
      glue_turn          Int64[nglue]           each glue column's turn

- **Only what the forest has.** The faces come as a pair, where some
  patch gives faces of its own; the turns and the plane as a pair, where
  the forest has a turn. A forest without either, and every forest of
  TreeAMR 0.3.0, writes the file it wrote, without the feature.
- **The datasets and the feature go together**, and each pair goes
  together: a file with one and not the other is refused as damaged, as
  is a file listing the feature with neither. A reader from before 0.2.1
  does not know `patch_symmetry` and refuses the file by it, where it
  would otherwise build the forest without its symmetry: its mirror
  planes outer faces, its seams plain copies.
- **Checked by the forest.** The load passes the faces, the turns and
  the plane to `Forest{R}(patches; glue, rotating | halfturn, …)`, so a
  label out of range, a turn not reversed by its inverse or a plane with
  no turned entry is refused with the forest's own reason. The plane is
  its own attribute, not the brick's `rotating` or `halfturn`, since it
  names mirror labels, not dimensions, and the brick's feature would
  have an older reader build a seam from it.

**Sets interpolated across a glue** (no format bump). A field set built
with `glue = :interpolate` over a forest of patches (M20) fills
its ghosts across a glue by interpolation. Such a set writes a `glue`
attribute in `fieldsets/<name>/`, the string `"interpolate"`, and the
file lists `interpolated_glue` in `features`, so that a reader from
before M20 refuses it rather than rebuild the set as copying. Its data
are stored as any set's: under closed blocks every glued face point is
a block's own on each patch holding it, so the appendix that M20's
half-open ownership needed, and the checkpoints stored beside the data,
is gone ([HISTORY.md](HISTORY.md#m20-the-appendix)). A file of M20's
layout with such a vertex-like set is of the half-open layout and is
refused as above.

- **The attribute and the feature go together**: a set with the
  attribute in a file without the feature, or any value but
  `"interpolate"`, is refused as damaged.
- The `glue` joins what the ranks agree on about a field set before a
  save.

**Sets declared by components** (M24 and M25; no format bump).
A field set may name each variable as a component of a `TensorField`,
`components = [ρ[], S[1], S[2]]`, and a component's index may be taken
in a patch's chart basis, `TensorField(:A, 1; basis = :chart)`, as an
edge's circulation or a face's flux on a forest of patches is. Such a
set's components are saved as plain arrays in `fieldsets/<name>/`, each
distinct field once and then each variable's field and indices, so that
no Julia type is needed to read them:

    fieldsets/<name>/    attrs: … [, tensor_name String[nt],
                                    tensor_rank Int64[nt],
                                    tensor_basis String[Σ rank],
                                    tensor_group Int64[Σ rank],
                                    component_tensor Int64[nvars],
                                    component_index Int64[Σ rank of each
                                                          variable's field]]

`tensor_basis` is `"cartesian"` or `"chart"` for each index of each
field in turn, and `tensor_group` its index group: 0 for none, `k` for
the field's `k`th symmetric group, `-k` for its `k`th antisymmetric one.
The load rebuilds each field with `TensorField` and each component by
indexing it, and passes the components to the constructor in place of
the keyword declarations.

- **A Cartesian set keeps its keywords.** Its `parity`, `rotation` and
  `halfturn`, which TreeAMR derives from the components, are saved
  beside them as for any set, and the file lists nothing new, so that a
  reader from before components loads it as the same set, declared by
  keywords (checked with TreeAMR 0.3.6 and TreeIOHDF5 0.2.7, the
  companion package that held the checkpoints then). On a load
  the components are the declaration, and the keywords they derive must
  be the ones the file holds, or the file is refused as damaged.
- **A chart set lists `chart_basis`.** A set with a chart index has no
  keyword declaration, since a mirror reverses the chart axis its face is
  normal to and that differs from patch to patch; its `parity`,
  `rotation` and `halfturn` are `nothing`. A reader without components
  would build it with no symmetry at all, so the file lists the feature
  `chart_basis`, and such a reader refuses it by the feature (checked as
  above). A chart set in a file without the feature, or with a keyword
  declaration beside it, is refused as damaged.
- **The six attributes go together**, and are checked against each other
  and against `nvars`; a field or a component that `TensorField` refuses
  is refused with its reason. The components, with each field's name,
  rank, groups and bases, join what the ranks agree on about a field set
  before a save.
- **Only the declaration, never the tables.** The tables a set's fill
  reads, one column per map of the forest's catalogue, follow from the
  components and the forest, and their layout changes with the design
  (M25 changed it); a file holding them would tie itself to one
  release's layout (Erik's decision, 2026-12-07, in
  [HISTORY.md](HISTORY.md#m25--chart-components-across-sets-and-glues)). A `SetGroup` is not saved either: the application
  forms it again from the loaded members, as it forms a `RotationPair`.

**Element types**.

- **Native types** — `Float16`, `Float32`, `Float64`, the signed and
  unsigned integers, `Bool`, and `Complex` of those — are stored as
  themselves, bit for bit.
- **An `isbits` type made of one native type throughout**, with no
  padding, is stored as **limbs**: a leading dimension of that native
  type, with `eltype` naming the type, `limbtype` the native type and
  `nlimbs` the count. MultiFloats' `Float32x2`, which the test suite
  uses (see [Precision](#precision)), is two `Float32` limbs. The name
  is formed from the type's structure, its module, its wrapper's name
  and its parameters: `MultiFloats.MultiFloat{Float32, 2}`, with the
  module left out where a module importing nothing but Base sees the
  wrapper under its own name (`Complex{…}`), and the native types by a
  fixed table (`Float64`, `ComplexF32`). It is never what Julia prints.
  `string(T)` qualifies a name or not according to what the writer had
  imported into `Main`, and `show` in any context spells a type by an
  alias where Julia finds one, which changes between versions: Julia
  1.14 prints `MultiFloat{Float32, 2}` as `Float32x2`, where 1.13 does
  not. Either way one type would be recorded under several names, and
  a file written under one Julia would not load under another. The
  names are those Julia 1.13 printed in a module importing only Base,
  which earlier files hold, so a file is written as it was. The loader
  cannot name such a type without its package, so the caller passes it
  — `load_checkpoint(path; types = (Float32x2,))` — and the loader
  matches it by name and checks its size and its limbs against the
  file's. A load also accepts the spellings earlier
  versions wrote by printing the type: what the running Julia prints
  in a module importing only Base (1.13's `MultiFloats.Float16x{3}`),
  and an alias the type's own module binds to the type itself
  (`MultiFloats.Float32x2`, as written under 1.14 before the change).
  The name is a label to match against,
  not a recipe: without the type the data still read as plain `Float32`
  limbs, which is what a converter or a Python reader needs. The
  geometry type is treated the same way, for `extents`.
- **No conversion on load** in version 1. A field set comes back in the
  type it was saved in, since exactness is the point of a checkpoint;
  loading into a narrower type is an open question.

**Versioning**. This is also the answer to how files from
older versions are treated: what cannot be interpreted is rejected,
with the reason, and defaults are supplied where they are obvious.

- **Compatibility is decided by the file's `format_version` and its
  `features`, never by package versions.** Two releases may write the
  same format, and a release reads every format version it knows,
  whichever release wrote the file.
- **An additive change with an obvious default needs no bump**; the
  reader supplies the default. Had the format existed before M10, its
  files would have had no `reflecting`, and "no reflecting faces" is
  the only reading of that.
- **A change of meaning bumps `format_version`**, and a reader refuses
  a version newer than it knows.
- **A new capability that an old reader must not silently ignore** — a
  multi-block connectivity, say — adds a name to `features`, and a
  reader refuses a file that names a feature it does not know. This is
  Zarr v3's `must_understand` idea, with every listed feature
  must-understand: what may be ignored is simply not listed. Version 1
  lists one, `brick`. M12 adds `rotating`, listed only by a file whose
  forest has the seam (see "Rotating forests" above), M14
  `halfturn`, listed only by a file whose forest has a half-turn seam
  (the same section), and outflow faces
  add `outflow`, listed only by a file whose forest has one (see
  "Outflow faces" above), AMR-8's symmetric walls `symmetric_walls`,
  which no file this version writes lists (see "Closed blocks" above),
  M16 `elements`, listed only by a file holding
  an element-centered set (see "Element sets" above), and M17
  `patches`, listed by a file whose forest is made of patches in place
  of `brick` (see "Forests of patches" above), and M20
  `interpolated_glue`, listed only by a file holding a set interpolated
  across a glue (see "Sets interpolated across a glue" above), and
  M22 `closed_blocks`, listed only by a file holding a set
  with a vertex-like dimension (see "Closed blocks" above), and
  M25's `chart_basis`, listed only by a file holding a set with a
  component in a patch's chart basis (see "Sets declared by components"
  above).
- **Refusals are `ArgumentError`s that say why.** They name the TreeAMR
  version that wrote the file, from `provenance`, and point to
  `checkpoint_environment(path, dir)`. That writes the stored
  `Project.toml` and `Manifest.toml` into `dir`, so that `julia
  --project=dir` recreates the writer's environment, and "use the older
  version" is one command.
- **Why the layout is plain and documented.** Two versions of TreeAMR
  cannot be loaded into one Julia process, so a converter from an old
  format cannot call the old package: it reads the old *file*. That
  works only if the file is plain HDF5 described here, with no Julia
  type a reader has to resolve. It is also why the format is neither
  JLD2 nor `Serialization`, both of which tie a file to the definitions
  of the types that wrote it.
- **The application's group carries its own `format_version`.** TreeAMR
  stores it and returns it and does not interpret it; the application
  checks it. Plain data written as NamedTuples come back as
  NamedTuples, so keyword defaults on the application's side are the
  good-default path for a field it adds later.

**Writing**.

- **Atomically.** The file is written to `path * ".partial"` and moved
  over `path` when it is complete; on any error the partial file is
  removed and the error rethrown. A crash while writing then cannot
  destroy the previous checkpoint, which is the one a restart needs.
  With part files, the parts are written and flushed first,
  under a fresh save id that no index names, and the rename of the index
  is the commit point; the previous index's parts are deleted only after
  it. See "Checkpoints without parallel I/O".
- **Durably, by default** (`sync = true`). Closing a
  file only hands its data to the operating system's page cache, which
  survives the process but not a power loss or a kernel crash; and the
  rename is a separate update of the directory, which can reach the
  disk before the data it points to, leaving `path` naming a truncated
  file with the previous checkpoint already gone. So the partial file
  is flushed to stable storage before the rename, and its directory
  after it, so that the rename is durable too. On Linux the flush is
  `fsync`; on macOS it is `fcntl(F_FULLFSYNC)`, because `fsync` there
  hands the data to the drive without waiting for the drive's own
  cache (1 ms against 125 ms for 540 MB), falling back to `fsync` on a
  file system without it; a directory that refuses an `fsync`
  (`EINVAL`) is accepted. HDF5 cannot do this itself: its flush, too,
  ends in the page cache. `sync = false` is for files that need not
  outlive the machine, such as a test's. What the flush costs is under
  "Throughput and filters" below.
- **Two forms per field set.** `name => (fs, u)` writes the state
  vector `u`, and is the recommended form: after `solve` the working
  array holds whatever the last right-hand side scattered, which is a
  stage, not the solution. `name => fs` gathers the owned points from
  `fs.work` first, which is right for a set whose working array was
  just filled by `fill_ghosts!` — after `adapt_to_initial_data!`, or
  after a regrid, the rebuilt schedule and the fill — so that the state
  gathered is unified (see "Copies in a stored state" above). A working
  array straight from `fill_by_coordinates!` or `regrid!` is not, where
  the set has a vertex-like dimension.
- **Through the host.** Device data are copied to the host (`tohost`,
  in `src/device.jl`) before they are written.
- **One forest.** Every field set must be over the forest being saved
  (`===`), as for `regrid!`.
- **Filters are the caller's**, as above.

**Loading**.

1. The forest is built through the validated leaves path,
   `Forest{R}(roots; N, periodic, reflecting, extents, leaves)`, which
   refuses a list that does not tile the brick exactly or is not
   balanced, so that a damaged or hand-edited file cannot yield a mesh
   the schedule would silently get wrong; a forest of patches through
   `Forest{R}(patches; N, glue, reflecting, outflow, leaves)`, which
   checks the glue as well.
2. `FieldSet{T}(forest, nvars; G, centering, parity, backend)`.
3. `u = statevector(fs)`: allocated on the backend and first-touched by
   the block owners, so NUMA placement is right although the HDF5 read
   that fills it is serial — placement is decided at the first touch,
   not by the later write. (Whether automatic NUMA balancing then moves
   pages that one thread touches is the unproven candidate in the
   [Open questions](#open-questions) item on the integrator's own
   passes; a load touches them once.)
   The read goes into `u`, through a host buffer on a device.
4. `scatter!(fs, u)`.

Ghosts are left to the application's `fill_ghosts!(fs,
GhostSchedule(fs, ops); boundary)`, with its own operators and hook.
The file does not hold those because they are the application's
inputs, the hook often a closure. Nothing stored depends on the thread
count or the backend, so a checkpoint loads on any of them, and the
load itself is exact everywhere. What follows is bit-identical at any
thread count, by the invariant under [Parallelism](#parallelism);
across backends it is as close as a host run and a device run ever are
— bit for bit in the Burgers study on Metal, not promised in general.

**Throughput and filters** (measured 2026-09-29, `bench/checkpoint/checkpoint.jl`).
The machine is the development laptop — an Apple M3 Pro, 6 performance
and 6 efficiency cores, 36 GB, its internal SSD under APFS — with Julia
1.13.1 and HDF5.jl 0.17.4 over libhdf5 2.2.2. The mesh is 3D, 3296
blocks of `16³`, refined twice around the sphere `r = 1/2` (56, 1000
and 2240 blocks on levels 0, 1 and 2). It carries two `Float64` states,
each with its feature on the refined shell:

- `pulse`, a smooth outgoing spherical Gaussian `(u, ∂ₜu)`,
  vertex-centered, 216 MB — TreeWave's and TreeGeneralizedHarmonic's
  kind of data;
- `blast`, a blast wave in the five conserved variables,
  cell-centered, 540 MB: a smooth interior behind a discontinuity and a
  uniform atmosphere outside it, the same bits everywhere — TreeHydro's
  kind.

Throughput is in GB/s of state data (owned points, 1 GB = 10⁹ bytes),
the best of five calls after one that compiles. `save` is
`save_checkpoint(…; sync = false)`, which ends in the page cache;
`sync` is the default, `sync = true`, which adds the flushes of the
file and of its directory to stable storage (on macOS
`fcntl(F_FULLFSYNC)`: a plain `fsync` there returned in 1 ms for 540
MB, against 125 ms for the full flush, so it proves nothing). `load` is
all of `load_checkpoint`, at one thread and at six; the saves are the
one-thread run's. One chunk is one block and variable, 32 KB. The
ratio is the state's size over the file's.

| data | filter | ratio | save | sync | load, 1 thread | load, 6 threads |
|---|---|---|---|---|---|---|
| pulse | none | 1.00 | 5.3 | 4.0 | 1.11 | 3.65 |
| pulse | `Shuffle` + `Deflate(1)` | 1.34 | 0.10 | 0.10 | 0.25 | 0.30 |
| pulse | `Shuffle` + zstd 1 | 1.32 | 0.62 | 0.61 | 0.73 | 1.37 |
| pulse | `Shuffle` + zstd 3 | 1.34 | 0.45 | 0.44 | 0.72 | 1.34 |
| pulse | `Shuffle` + LZ4 | 1.30 | 0.82 | 0.80 | 0.74 | 1.55 |
| pulse | bitshuffle + LZ4 | 1.19 | 0.58 | 0.59 | 0.52 | 0.77 |
| blast | none | 1.00 | 6.4 | 3.9 | 1.20 | 3.98 |
| blast | `Shuffle` + `Deflate(1)` | 6.00 | 0.32 | 0.32 | 0.49 | 0.68 |
| blast | `Shuffle` + zstd 1 | 6.14 | 1.06 | 1.02 | 0.76 | 1.36 |
| blast | `Shuffle` + zstd 3 | 6.23 | 0.90 | 0.88 | 0.76 | 1.37 |
| blast | `Shuffle` + LZ4 | 5.68 | 1.20 | 1.18 | 0.86 | 1.75 |
| blast | bitshuffle + LZ4 | 4.85 | 0.64 | 0.63 | 0.52 | 0.76 |

zstd is H5Zzstd's `ZstdFilter(level)`, LZ4 H5Zlz4's `Lz4Filter()`, and
bitshuffle H5Zbitshuffle's `BitshuffleFilter(compressor = :lz4)`. Blosc
was not measured. **Bitshuffle with zstd cannot be measured with the
registered H5Zbitshuffle** (0.1.3): it calls `bshuf_compress_zstd`
without its last argument, `comp_lvl`, so zstd compresses at whatever
level the argument register happens to hold. The same data and the
same `comp_level = 1` came out 175.3 MB at 0.02 GB/s in one process and
181.6 MB at 0.35 GB/s in another — though bit for bit readable in both.
HDF5.jl's unreleased 0.18, where the filter moves into an extension,
passes the level. This table is the second of two measurements the
same day; across the six runs, the unfiltered save varied between 4.6
and 7.3 GB/s and its flush to stable storage between 2.9 and 5.4, while
a filtered save agreed within 15 %, with no trend in the thread count.
The laptop was in use, with a video call and an endpoint-security
agent that scans written files taking about a core, so these are its
numbers, not a quiet node's. The flush costs an unfiltered save of
540 MB about 50 ms here, and a filtered one nothing measurable, which
is why `sync = true` is the default.

- **No filter is the recommendation.** Unfiltered, a save reaches the
  page cache at 5–7 GB/s and stable storage at 3–5, and a load runs at
  2.8–4.0 GB/s on six threads. A smooth field compresses 1.3-fold at
  best, because the low mantissa bits of smooth data are noise to a
  lossless coder, and every filter buys that with 9 to 70 times the
  save time. A checkpoint is written to be read once, if at all.
- **When size matters, `Shuffle()` then `ZstdFilter(1)`.** Data that
  are mostly a uniform atmosphere are where a filter pays: 6.1-fold at
  1.0 GB/s saved, within 1.5 % of level 3's ratio and 1.2 times its
  speed. `Shuffle` with LZ4 is 12 % faster at 8 % less ratio, the
  choice if time matters more. The built-in `Deflate(1)`, the only
  filter every HDF5 has, gets less ratio at a third of the speed on
  such data, and on smooth data it is six times slower than zstd, at
  0.10 GB/s. Bitshuffle with LZ4 loses to byte shuffle with LZ4 on both
  counts at this chunk size.
- **A filtered file needs its filter to be read.** In Julia the
  filter's package is loaded before `load_checkpoint` (`using
  H5Zzstd`), and in C or Python the HDF5 plugin is installed (h5py's
  through hdf5plugin). Without it the read fails with HDF5's own error,
  a plugin it cannot find, and not with a refusal that says why (an
  open question).
- **Compression is serial.** HDF5 runs the filter pipeline chunk by
  chunk on the calling thread, so a filtered save gains nothing from
  threads, and a filtered load gains only the part of it that is not
  HDF5's. Over a distributed forest each I/O process compresses its
  group's chunks, so a filter parallelizes over the I/O processes —
  every rank under `io = :all`, one per node under the default.
- **Where an unfiltered load goes.** For the 540 MB state at one
  thread, 470 ms: the field set's allocation and zero fill 157, the
  state vector's first touch 84, the HDF5 read 87, `scatter!` 134, the
  validated forest 20. At six threads the threaded parts fall to 27,
  13, 30 and 6 ms, and the read, 82 ms, is half of the 156.
- **The loads read the page cache.** A load right after a save reads
  the file the save just wrote, so the load numbers are decompression
  and memory bandwidth, not the SSD's read rate. A cold-cache load
  needs the cache dropped first (`purge` on macOS, `drop_caches` on
  Linux, both root-only) and was not measured. The numbers that matter
  for a production run are the cluster file system's, which
  `TREEAMR_BENCH_DIR` points the benchmark at, and belong to M7's
  parallel-I/O measurement. (They are under M7's steps 6, for the shared
  file, and 6b, for the part files that replaced it, in
  [HISTORY.md](HISTORY.md#milestones).)

The facts about parallel HDF5 checked before M7, the shared-file design they led to, and why it was replaced by the part files are in [HISTORY.md](HISTORY.md#checkpoint-and-restart) and under "Checkpoints without parallel I/O" in [Checkpoints over MPI](#checkpoints-over-mpi).

**Multi-block**. Keys are relative to their root,
`connectivity` is a tagged record rather than an assumption, and no
coordinates are stored. So a conforming multi-block forest, the route to
spherical domains, came in as a new connectivity kind, `"patches"`, with
what describes its roots stored beside the leaves and a feature name
("Forests of patches" above), and nothing else changed. Parthenon's
layout would have obstructed it: it stores global tree locations in one
virtual tree over the root grid, which a multi-block forest cannot
express.

The survey of existing formats that this layout follows from (formats considered, and the one modelled) is in [HISTORY.md](HISTORY.md#checkpoint-and-restart).

**The API in brief**. `fieldsets` and `application` have no defaults,
and the refusals say why.

    # a forest from a validated leaf list
    Forest{T}(roots; N, periodic, reflecting, extents, leaves)
    Forest{T}(patches; N, glue, reflecting, outflow, leaves)  # M17

    # the checkpoints, after `using HDF5`
    save_checkpoint(path, forest;                    # returns path
                    fieldsets   = ("U" => (U, u), "aux" => aux),  # or ()
                    application = "TreeHydro" => 1,  # name => its version
                    data = (; t, chunk, recipe), filters = (),
                    sync = true,                     # flush to stable storage
                    io = :node)                      # I/O processes
    save_checkpoint(path, forest; …) do app::HDF5.Group
        # further datasets in the application's group, beside `data`
    end
    ck = load_checkpoint(path; backend = CPU(), types = (),
                         fieldsets = nothing,        # or names, a subset
                         comm = nothing)             # or an MPI.Comm (M7)
        # ck.forest, ck.fieldsets["U"].fieldset, ck.fieldsets["U"].state,
        # ck.application, ck.data, ck.provenance
    load_checkpoint(path; …) do app … end        # result in ck.result
    write_plain(parent, name, value); read_plain(parent, name)
    checkpoint_environment(path, dir; force = false)  # returns dir

- **The `leaves` keyword validates**, in the tone of the other
  refusals: every root index is below `prod(roots)`; the keys are
  strictly sorted, which also refuses duplicates; the leaves tile the
  brick exactly, checked by one walk along the curve (each leaf starts
  where the previous leaf's subtree ends, and every root is covered);
  and the list is balanced (`isbalanced`). An unbalanced list is
  refused rather than rebalanced, because it cannot have come from a
  forest, and `block_sources!` would silently build wrong prolongations
  from it. `MortonKey`'s own checks cover each key.
- **Plain data are a closed, documented set of types**: `Bool`, `Int8`
  to `Int64` and `UInt8` to `UInt64`, `Float16`, `Float32`, `Float64`,
  `Complex` of those, `Rational`s of the native integers, `String`,
  `Symbol`, `VersionNumber` and `Nothing`; tuples, NamedTuples, and
  `AbstractDict`s with `String` or `Symbol` keys; and arrays of native
  numbers or strings. Every item is a dataset or group with a `type`
  attribute from a closed vocabulary — `number`, `rational`, `string`,
  `symbol`, `version`, `nothing`, `array`, `tuple`, `namedtuple`,
  `dict` — with `eltype` naming a number's or an array's element type
  (`"String"` for strings) and `keytype` (`"String"` or `"Symbol"`) on
  a dict. A Rational is the dataset `[numerator, denominator]` in its
  integer type; a nonempty tuple of one native number type is one
  array, and any other tuple a group of the items `"1"`, `"2"`, …; and
  groups keep their order (`track_order`), so a NamedTuple keeps its
  field order. A NamedTuple comes back as a NamedTuple and a Dict as a
  `Dict{String,Any}` or `Dict{Symbol,Any}`, an array as an `Array`.
  Anything else is an `ArgumentError` that says to convert it to a
  NamedTuple: structs are the application's to convert (`to_plain`,
  `from_plain` on its side), so no type name reaches the file.
  Rationals store exactly, and TreeHydro already states its parameters
  as Rationals, so a case recipe round-trips exactly.

**Where a checkpoint belongs in a chunked driver**. The
downstream drivers integrate in chunks: `solve` over a fixed number of
steps, then flag, regrid, rebuild the schedules and restart the
integrator (see [Regridding](#regridding)). A checkpoint goes at a
chunk boundary, *after* the regrid. There the integrator holds nothing
but `(t, u)`, for the fixed-step explicit methods every downstream
application uses, so restoring `t` and `u` restores the integrator —
a step size computed from the forest or the state comes out the same —
and a restarted run begins the next chunk with exactly what the
uninterrupted one began it with. Mid-chunk, the integrator's own state
(its stages and cached derivatives) would have to be saved too; before
the regrid, a restart would have to replay the regrid and whatever the
application does after it, such as TreeHydro's atmosphere reset. The
application's run state — the time or chunk index, histories, trackers
— goes in its plain data.

## Application interface (sketch)

Indicative only — names and signatures will evolve:

    # mesh: cells are the tree's geometry, ghosts are not
    forest = Forest(roots; N, periodic, reflecting, extents)   # (lo, hi) walls
    refine!(forest, keys); coarsen!(forest, keys)  # with 2:1 completion

    # fields: block arrays over the forest; each carries its centering
    # and its per-dimension ghost width
    state  = FieldSet(forest, nvars; G = 2)                       # cell-centered
    # over a forest with reflecting faces every set also says how each
    # variable mirrors: parity = [EvenParity, (OddParity, EvenParity), …]
    fluxes = ntuple(d -> FieldSet(forest, nvars; G = 0,
                                  centering = facecentered(D, d)), D)
    ops    = Operators(family = Conservative, prolongation = 3, restriction = 2)
    sched  = GhostSchedule(state, ops)                # per layout, not per forest
    usched = ntuple(d -> UnifySchedule(fluxes[d]), D)

    # global time step (application's choice)
    dt = cfl * minimum_spacing(forest)

    # the conservative RHS: three steps, written out by the application
    function rhs!(du, u, p, t)
        scatter!(p.state, u)
        fill_ghosts!(p.state, p.sched)
        for d in 1:D
            map_blocks!(flux_kernel!, p.fluxes[d], ...)     # N+1 faces, the own range
            unify!(p.fluxes[d], p.usched[d])                # the fixup
        end
        map_blocks!(divergence_kernel!, p.state, statearray(du, p.state), ...)
    end

    # regridding: each set with its own schedule; `nothing` = resize only
    if regrid!(forest, (state => sched, fluxes[1] => nothing, …); flags, buffer)
        sched = GhostSchedule(state, ops); isched = …    # then reinit! the integrator
    end

There is still no `semidiscretize`-style wrapper. The flux kernel reads
two field sets with different `G`: face `i` (in `1 … N+1`) lies between
cells `i−1` and `i`, stored at `i − 1 + G_u` and `i + G_u`, while the
face itself is stored at `i + G_f` — the off-by-`G` sharp edge TreeWave's
notes already warn about, now with two `G`s; the Burgers kernels in the
tests are the worked example.

**Three launch ranges, not two.** `map_blocks!`
launches over the owned range `N` or, with `closed = true`, the closed
range `N + c_d`, and a third: `stored = true` launches over every
*stored* point of every block, ghosts included — `N + 2G_d + c_d` per
dimension, which is exactly `size(fs.work)`. The consumer is the
primitive recovery of a finite-volume hydrodynamics code: the exchange
carries *conserved* variables, its reconstruction reads *primitives* two
cells into the neighbours, so the pointwise conversion between them has
to have run in the ghost cells as well. Nothing about that is
hydrodynamics — it is a pass over the storage — and which points a block
stores is the mesh's business, so the mesh spells the range rather than
the application recomputing `N + 2G + c` for itself.

Under `stored = true` the kernel's global index **is** the stored index;
under the other two it is an offset into the owned range and the kernel
adds `G_d`. That is a real trap, because a kernel written for the wrong
form still writes in bounds — it writes the wrong cells — so the
docstring says it first and the test asserts the index each cell holds
and not merely how many were written. `stored = true` with
`closed = true` is refused: the closed range is a sub-range of the
stored one, so asking for both names two different loops rather than an
intersection.

**An all-variables form of the coordinate callbacks**. `fill_by_coordinates!(f, fs)` calls `f(x, v)` once per point
*and variable* — its kernel has a variable axis in the ndrange — and
`CellBoundary(g)` calls `g(x, v, δ)` the same way. Beside those, and
without changing them, there is a form called once per *point* that
returns every variable at once, selected by wrapping the callback in
`AllVariables`:

    fill_by_coordinates!(AllVariables(f), fs)       # f(x)    -> NTuple{nvars}
    CellBoundary(AllVariables(g))                   # g(x, δ) -> NTuple{nvars}
    adapt_to_initial_data!(fs, ops; initial = AllVariables(f), …)
    boundary_by_coordinates(AllVariables(f))
        # = CellBoundary(AllVariables((x, δ) -> f(x)))

The reason is that some states are only definable as a whole. A
hydrodynamics code states its initial and boundary data as *primitive*
variables and stores *conserved* ones, and the conversion needs all the
primitives of a point together. Per variable, the whole conversion would
run `nvars` times per point with all but one number thrown away — at
setup for the initial data, and at **every** right-hand side evaluation
for the boundary hook, which is the case that decided it.

A wrapper type rather than arity detection on the callback: a closure
does not advertise its arity reliably, and the package already spells a
hook's form as a type (`CellBoundary`). One field, so it is `isbits`
whenever the callback is and can be a kernel argument unchanged. The
all-variables kernels form the position with the same expression as the
per-variable ones, on the same origin and spacing in the same order, so
the two forms fill a field set with bit-for-bit the same numbers and
switching between them is not a numerical change — the same claim, for
the same reason, as the M6 cell-wise boundary hook's.

The tuple's length has to be `nvars`, and a kernel cannot say so
usefully, so it is checked **once on the host** before the launch, by
evaluating the callback at one owned point of block 1 (and, for the
boundary form, with the sample direction `δ = (−1, 0, …, 0)`); the
`ArgumentError` names both numbers. Calling the callback on the host is
legal, because everything it closes over is `isbits` by the device rule
— that is what lets it be a kernel argument at all. The boundary form
pays that one host call per ghost fill, against a launch over every
outward-facing ghost cell.

The one case the host call does not cover is a callback closing over a
*device array*, which a kernel argument may legally do (the backend
adapts it on the way in) and which the host call would scalar-index.
That is a narrow gap and it is documented rather than worked around:
such a callback uses the per-variable form, which has no host call.
Silently skipping the check instead would trade a named error for a
wrong number of variables written into the storage.

**The patch of a point** (M17). On a forest of patches a position does
not say which patch it is in — the patches' chart boxes may overlap
or coincide ("A multi-patch forest" under
[Domain and boundaries](#domain-and-boundaries)) — so a coordinate
callback that places a point through the application's map of each
patch needs the patch. `WithPatch(f)` wraps a callback, as
`AllVariables` does, and inserts the patch, an `Int`, right after the
position of whatever form it wraps:

    fill_by_coordinates!(WithPatch(f), fs)                # f(x, p, v)
    fill_by_coordinates!(WithPatch(AllVariables(f)), fs)  # f(x, p) -> NTuple{nvars}
    CellBoundary(WithPatch(g))                            # g(x, p, v, δ)
    CellBoundary(WithPatch(AllVariables(g)))              # g(x, p, δ) -> NTuple{nvars}
    boundary_by_coordinates(WithPatch(f))                 # f(x, p, v)
    boundary_by_coordinates(WithPatch(AllVariables(f)))   # f(x, p)
    adapt_to_initial_data!(fs, ops; initial = WithPatch(f), …)

`boundary_by_coordinates` takes the fill's signature with the patch, as
it does without, so that one callback serves the initial data and the
boundary values. `WithPatch` goes outside, since it adds an argument to
the form it wraps; nested the other way, `AllVariables(WithPatch(f))`,
it is called as a callback, and says so, on the host, before any launch.
It combines with `AllVariables` for the reason `AllVariables` exists: a
curvilinear map evaluated per point is one more conversion that should
not run `nvars` times. A wrapper and not a new signature, so that no
current caller's moves; one field, so `isbits` whenever the callback is.
Each form is a kernel of its own beside the plain one, which reads
`p = patches[b]` from `block_patches` as it reads the origin and the
spacing; the plain kernels and their launch sites are untouched, so no
current caller compiles anything new. The all-variables forms check
their tuple's length on the host as before, at the first owned point of
block 1 with that block's patch. On a brick `p` is 1 everywhere.
The relative hook does not take it: `CellBoundary(Relative(WithPatch(f)))`
is refused, saying that the relative hook calls `f` by position alone.
It stays refused until a downstream asks for it: building it is two
more kernels, compiled only for whoever uses them, and nothing in M17
asks for it; a cubed sphere's outer radial faces with a relative
condition stated in physical coordinates would. Zero-gradient outflow,
`f ≡ 0`, needs no patch and is `Relative(f)` as it is.

Two surfaces that carry a position do not get the patch. `block_fold`'s
`FoldPoint` needs none for a `√g`-weighted norm: `map_blocks!` passes
the caller's own arguments, so an application hands it `block_patches`,
writes the weight into a variable once, and folds a plain product. The
regrid criterion's `fires` is not exercised by a uniform forest.

The region form of the boundary hook is untouched: `AllVariables` is
about how many values a *cell-wise* callback returns, not about which
form the hook takes.

## Time integration

The whole hierarchy advances with one global `dt` (finest-level CFL). The
state is one flat vector; standard integrators (OrdinaryDiffEq.jl) drive
it unmodified.

**(proposed)** [Subcycling in time](SUBCYCLING.md) examines an optional
alternative, including the different coupling conditions for finite
differences, conservative fluxes and OLDG. [M27](PLAN.md#m27--time-subcycling-for-finite-differences-and-hydro)
sets out the first two-level tests for finite differences and hydro.
[OLDG subcycling at a single
interface](OLDG-SUBCYCLING.md) derives a space-time mortar and explicit
alternatives. [Eight-point OLDG](OLDG-EIGHTH-ORDER.md) examines
eighth-order time integration with degree-seven elements. The matrix
studies are independent of the package integrator.

**The state vector contains interiors only**. Each RHS
evaluation:

1. scatters `u` into the working array,
2. fills ghosts (copies, restrictions, prolongations),
3. runs the application's kernels,
4. writes `du` in state layout — the gather can be fused into the
   compute kernels, since they write interior cells only.

The integrator never sees ghosts and the RHS never mutates `u`; the cost
is one scatter per RHS evaluation, which we accept. (The rejected alternative is in
[HISTORY.md](HISTORY.md#time-integration).)

**Several field sets in one state vector**. Burgers has one
evolved set, but constrained-transport MHD evolves cell-centered hydro
variables *and* face-centered `B`, and the integrator must see both as
one vector. The state functions accept a tuple of field sets and lay them
out contiguously in tuple order — `statevector((hydro, Bx, By, Bz))`,
`scatter!(sets, u)`, `gather!(u, sets)`, `staterange(sets, i)` for the
`i`-th set's entries, `stateview(u, sets, i)` for its segment as a view
and `statearray(du, sets, i)` for that segment in its set's array shape.
Each set contributes its `statelength`, `∏_d (N + c_d) · nvars ·
nblocks` entries (see [Centerings](#centerings)), so the vector is a
plain concatenation. Each segment has exactly its set's
single-set layout, so every single-set function applied to
`stateview(u, sets, i)` and `sets[i]` — the reductions included —
behaves as on a separate vector, and the tuple methods are loops over
segments that call them. The sets may mix centerings, `nvars` and ghost
widths but share the forest, the backend and the element type, and each
must hold this rank's blocks of the current leaves (compared with
`length(blockrange(forest))`, never with `nleaves`, which would refuse
every rank but one of a distributed forest). `volume_weighted_norm(sets,
u)` is the whole vector's norm, every set's domain counted once per
variable, which is what an adaptive integrator's `internalnorm` wants.

Because external integrators own the stages, ghosts are filled at
*every* RHS evaluation; the classic wide-ghost/fewer-exchanges
optimization is unavailable by construction. This is an accepted cost,
alongside the wasted coarse-level work.

Coupling details: the application writes `f!(du, u, p, t)`
itself, calling `scatter!` → `fill_ghosts!` → `map_blocks!` explicitly —
no `semidiscretize`-style wrapper until the pattern has stabilized. The
flat vector `u` is the authoritative data; the working array is scratch,
refreshed at every RHS evaluation (output and analysis scatter and
ghost-fill first). 

Adaptive integrators need a volume-weighted `internalnorm` — the default
norm weights fine regions more, simply because they contribute more
entries per volume, and counts a shared point of a vertex-like set at
every copy; `volume_weighted_norm`'s trapezoid weights count it once.

A right-hand side on closed blocks (M22) computes `du` at every copy of a
shared point, or at the primaries only, skipping the others with
`isprimary`, and ends with `unify!(du, fs, schedule)`, which gives every
secondary its primary's value; at a prescribed wall it writes `du` there
first. Initial data, a perturbation, a limiter where it wrote and a
regrid unify after they write. The state is then unified at all times,
and the integrator's output, a norm, a checkpoint or a limiter read it as
it is ("Copies in a state" under [Closed blocks](#closed-blocks)).

### Two clocks

**(proposed)** [SUBCYCLING-FD.md](SUBCYCLING-FD.md) designs subcycling for
vertex-centered finite differences: the slow blocks take one Runge–Kutta
step of `H`, the fast ones two of `H/2`, as two complete calculations from
one synchronized state that overlap at the change of clock. What exists is
the plan of such a step (`src/clocks.jl`) and the operations that run a
stage of it on its part of the mesh (`src/points.jl`). The loop over the
stages is the application's, as every integrator's is; the one in
`test/subcycle.jl` runs any explicit tableau. It is faster than global
stepping where the slow levels hold much of the mesh ("Where it is faster",
below). The names are experimental.

**The clocks.** `BlockClocks(forest; fast)` asks a function of the key
which blocks are fast. A block may not be slower than a coarser block it
touches, across an edge, a corner or a periodic wrap too. Two things rest
on that rule. The finest holder of a shared point, which has its primary,
is then also one of its fastest. And whether a primary's point is held by
a fast block is one bit per piece of its block's closed box, as whether it
is a primary is: a finer block does not hold it, a coarser fast one makes
its own block fast, and a neighbor of its level covers the whole piece.
Only a slow block finer than some fast one can break the rule, so clocks
chosen by level ask the tree nothing.

**Which result a point keeps.** The fast one if *any* block holding it is
fast. Asking the primary's own block is wrong where a slow and a fast block
of one level meet: the primary is chosen by position and may lie on the
slow one. Stage 0's transfers say who holds a copy of what, so the mask
(`SubcyclePlan`'s `retained`) comes from the schedule without a search.

**Which points a stage needs.** `SubcyclePlan` goes backwards. A stage
evaluates the right-hand side where the step's result is needed, if its
weight in the tableau is not zero, and where the state of a later stage is
needed that uses its derivative. Its own state is needed at the primaries
those evaluations read, and `reads` finds them by running the fill in
reverse: widen the points by the stencil's reach inside each block's stored
array, then go from the finest prolongation down through phase 1 to stage
0, and wherever a transfer writes a marked point mark the window it reads.
So corners, walls, several levels and a change of clock away from the
change of spacing are nothing special, and no tree query is made. The plan
keeps the tableau, so an integrator cannot run it with the coefficients of
another one. Three choices in it matter:

- *The whole window counts*, zero weights included. A device sums them all,
  and `0 · NaN` is `NaN`.
- *The widening is a full box of the declared reach*, and every variable is
  read in all of it. A stencil that reaches one point less for its mixed
  derivatives would need fewer corners, up to 0.7% of a step's
  evaluations on the meshes below.
- *Hook regions count as the relative hook reads them*, at the stage they
  run after, and so do the walls a prescribing hook writes, since which
  hook will run is not known. A hook in the region form that reads deeper
  into its block is outside what a plan can see.

The first stage of the two calculations is one evaluation where the
tableau's first abscissa is zero, and covers the whole mesh. A stage that
does is given the full schedule itself.

**Sets are boxes.** A transfer maps a box to a box, so each block has a
short list of them. While marks are collected they may overlap;
`disjoint_boxes` then rewrites a set as boxes that depend on the set alone.
That is what makes a plan independent of the thread count and of the
dictionary order of a schedule's groups. A block with all its primaries in
a set shares the list of its primaries with it, so that the test is `===`
and a whole-mesh stage costs nothing. The boxes of a stage are batched by
shape, `PointBatch`, as a boundary's regions are. Over the exact dependence
set, found point by point, the plan evaluates at most 1.5% more
(`clocks_tests.jl`): a restriction by injection reads every other fine
point, and its box covers those between.

**A partial schedule is a `GhostSchedule`** of the same concrete type:
the full one's groups with shorter block lists, still sorted, sharing their
stencils, and the hook regions of stages W, 1 and 2 and stage P's
projections filtered alike. So whatever runs a schedule runs it, and
nothing new is compiled. Empty groups and levels are dropped; the stage
groups carry over, since fewer transfers cannot conflict where more did
not. A kept transfer fills its whole target box, and may read a value the
stage did not compute, but then only for ghosts nothing reads. `unify!` of
a state through a partial schedule still unifies all of it.

**What it costs, in counts.** `subcycle_work` counts the points evaluated,
the points filled and a device's launches. On the mesh of
`bench/nested.jl`, with RK4, reach 3 and order 6, relative to stepping
everything at `H/2`:

| `N` | fast levels | without overlap | evaluated | filled |
|---:|---|---:|---:|---:|
| 16 | finest | 0.639 | 0.698 | 0.754 |
| 16 | two finest | 0.759 | 0.818 | 0.880 |
| 16 | three finest | 0.880 | 0.938 | 1.006 |
| 32 | finest | 0.638 | 0.665 | 0.734 |

The launches hardly go down with the points, 4538 a step against 4688: the
fills make nearly all of them, one per transfer group whatever its length.
Building the plan of that mesh took 4.5 ms on the laptop at one thread,
against 15 ms for its schedule.

On the CPU the busiest thread counts, and the report has that too, for the
thread count Julia runs with or any other (`threads`): what the busiest
thread evaluates and fills, added up over the stages and the phases of their
fills, against the same for global stepping. Those ratios predict the time
below. Two things in it a total does not show. A launch over the whole mesh
computes every copy of a shared point, and one on a stage's points primaries
only, so at one thread the evaluations are 0.62 of global stepping's and not
0.70. And global stepping's own fill is uneven, since a prolongation writes
the blocks of one level, which few threads own.

**Where it is faster.** `bench/subcycle.jl` times a slow step against two
RK4 steps of `H/2` on the whole mesh, each right-hand side there ending with
its `unify!`. The Einstein stand-in has 20 variables, reach 3 and `G = 3`,
and costs what TreeGeneralizedHarmonic's kernel does, 0.52 µs a point on one
core and 1.1 to 1.4 ns on the device. The wave has two variables and reach 2
and is mostly ghost fill and copies. "Nested" is the mesh above with the finest
level fast, "box" a periodic `4³` brick with its central `2³` roots refined,
120 blocks of which 64 are fast. The speedup of a step (two EPYC 7532,
pinned, `Float64`; one H200), with the one the counts predict in
parentheses:

| mesh, kernel, `N` | 1 thread | 8 | 16 | 32 | 64 | H200 |
|---|---|---|---|---|---|---|
| nested, Einstein, 16 | 1.47 (1.46) | 1.55 (1.51) | 1.61 (1.57) | 1.47 (1.60) | 1.33 (1.52) | 1.32 (1.40) |
| nested, Einstein, 32 | 1.56 (1.52) | 1.56 (1.53) | 1.56 (1.55) | 1.47 (1.57) | 1.27 (1.50) | 1.41 (1.50) |
| nested, wave, 16 | 1.51 (1.45) | 1.43 (1.54) | 1.25 (1.60) | 1.31 (1.63) | 1.22 (1.50) | 1.19 (1.40) |
| nested, wave, 32 | 1.46 (1.46) | 1.54 (1.54) | 1.52 (1.56) | 1.42 (1.57) | 1.46 (1.49) | 1.23 (1.41) |
| box, Einstein, 16 | 0.92 (0.95) | 1.00 (1.00) | 1.02 (1.02) | 0.94 (0.99) | 0.95 (0.94) | 0.96 (0.92) |
| box, Einstein, 32 | 1.06 (1.09) | 1.11 (1.12) | 1.10 (1.14) | 0.95 (1.09) | 0.88 (1.04) | 1.02 (1.05) |
| box, wave, 16 | 0.87 (0.97) | 0.91 (1.07) | 0.95 (1.11) | 0.98 (1.06) | 1.02 (0.97) | 0.98 (0.95) |
| box, wave, 32 | 0.92 (1.00) | 1.11 (1.16) | 1.12 (1.17) | 0.90 (1.10) | 0.93 (0.99) | 0.99 (0.97) |

The nested mesh has its pages interleaved from 16 threads on, global
stepping's too; everything else is by first touch. The prediction takes
global stepping's time apart, its fill by the ratio of points filled and the
rest by that of points evaluated. So:

- *Run it on a hierarchy whose slow levels hold most of the work*, with an
  expensive kernel or a cheap one. On a small refined box it gains nothing
  at `N = 16`, and a tenth at best at `N = 32`. Ask `subcycle_work` first.
- *At a whole node the gain shrinks*: this mesh has 64 fast blocks, one a
  thread. Against global stepping on its better pages, first touch, the
  Einstein stand-in gains 1.17 (`N = 16`) and 1.14 (`N = 32`) at 64 threads,
  not the 1.33 and 1.27 of the table.
- *On a device the fill is the limit*, 0.84 of global stepping's time at
  `N = 16` and 0.80 at 32 for 0.75 and 0.73 of its points, because it makes
  nearly as many launches. At `N = 16` they are most of it: fitting the two
  block sizes, a fill costs 8.7 µs a launch and 0.6 ns a point, so 0.83 of
  global stepping's fill is launches. Merging transfer groups would help both
  **(open)**.
- *At equal error divide by the ratio of the errors* at fourth order in 3D,
  where work and error both go with the fourth power of the resolution. The
  subcycled step's maximum error over global stepping's, for the wave
  equation with one refined box, is 1.00 with the second-order Laplacian, and
  with the fourth-order one 1.04 to 1.09 in 1D and 1.33 to 1.37 in 2D, where
  the box has corners. It is not measured in 3D or on the nested mesh.
- *The overlap* is 7 % of a subcycled step at `N = 32` and 13 % at `N = 16`,
  for the Einstein stand-in on the nested mesh, on the CPU up to 8 threads
  and on the device alike, more than half of it in the fill.

A step allocates on the host about what global stepping's does, 2.2 MB at one
thread and 18 MB at 64.

**Running a stage.** An application's right-hand side takes one more
argument, `on`: a stage of the plan, or `nothing` for the whole mesh.
`scatter!`, `fill_ghosts!` and `unify!` have a method with it, and
`map_points!` launches a kernel on the points a stage evaluates, handing it
`at` as its first argument, which `own_index` turns into the point. On
`nothing` each is the ordinary function, so the global path runs and
compiles what it did. `combine_points!` is the integrator's part, `y = x +
Σ a k` on a set of points. Five rules:

- *A kernel in SIMD lanes counts its groups from `own_row`.* It works at the
  first point of each group of `W` along a row, and on a stage a row begins
  wherever a box does. Counted from the block's first point, groups whose
  first point is not in the box are left out, silently.
- *The box list decides which points are computed*, not the kernel, so a
  kernel never sees an input that its stage did not fill. Every other point
  of the working array is stale.
- *Only primaries are advanced.* `unify!` does nothing on a stage, and the
  step unifies its result once: the state is unified at synchronized times
  and no others.
- *`on` must come from the schedule the fill is given*, and its points from
  the forest's present leaves. Both are checked, the first by the state's
  stage 0, which a partial schedule shares with the whole one.
- *A stage on the whole mesh is one launch* over every own point,
  secondaries included, as an ordinary right-hand side.

**The launches.** On a device a stage's kernel is one launch over a list of
its points, 4 bytes each, and so is each copy, over the list and the
variables. A launch costs 3.3 µs to queue and 10 µs to wait for, and a launch
per box shape, up to 87 a stage, cost more than it computed: on an H200 at
`N = 16` the Einstein stand-in's kernel took 1.6 times as long as in global
stepping, where over the list it takes 0.57 times.

On the CPU a stage's boxes are cut into pieces along their last dimension,
and a launch covers one piece (`BoxPoints`). Its block and first point are
values in the kernel's argument: read from a list at every point, as a launch
over many boxes has to, they kept PoCL from vectorizing the package's
combinations, which then took four times as long. The workgroup is **one
row of the box** along the first dimension, or a divisor of it
(`launch_by_row!`): it tiles the box and is never two rows deep, as
`launch_by_owner!`'s, but takes one row where that takes as many as fit.
PoCL compiles a kernel again for every workgroup size, 0.16 s for a small
one and minutes for a heavy one, and the 190 box shapes of the plan above at
`N = 16` would take 54 sizes of slab, where they take 10 of row. Results do
not depend on the thread count, since the pieces are whole rows.

**Threads share a stage, and do not own it.** The blocks of one clock are
consecutive on the curve, so by owner a fast stage's points belong to few
threads: on that plan at four to 64 threads the busiest one has 1.2 to 1.3
times the evaluations it has in global stepping, and subcycling loses
whatever it saves in all. So the pieces of a stage, in the order of their
blocks, are split evenly over the threads (`balanced_chunks`), each thread
launches its share, and then takes over what is left of the others'
(`share_pieces!`). A piece is at most a third of a thread's share. The
phases of a stage's fill are split evenly too, by points written and in
whole blocks (`GhostSchedule`'s `splits`, which only a partial schedule
has). Everything over the whole mesh, global stepping with it, goes by owner
as before. What decided it, the time of a step of global stepping over that
of a subcycled one, for the Einstein stand-in below on the nested mesh (64
pinned threads of two EPYC 7543, each ratio against global stepping on the
same pages):

| | `N = 16`, first touch | interleaved | `N = 32`, first touch | interleaved |
|---|---:|---:|---:|---:|
| by owner | 0.92 | 0.91 | 0.83 | 0.92 |
| an even split, fixed | 0.93 | 1.15 | 0.77 | 1.11 |
| an even split, then taking over | 0.99 | 1.23 | 1.01 | 1.37 |

Taking over matters because threads are not equally fast: in a fixed split
of whole boxes the mean thread was busy for 0.43 to 0.58 of a fast stage. An
ownership within each clock, in which every thread owns a share of the slow
blocks and one of the fast ones and the pages are placed by it, would keep
first touch and balance the clocks. It was slower, 0.97 at `N = 16` and 1.24
at `N = 32` where the even split with taking over gave 1.00 and 1.34 on the
same pages, since the overlap's strips on slow blocks fall to few threads.

**Interleave the pages from 16 threads on** (`numactl --interleave=all`). By
first touch the fast blocks' pages lie on the NUMA domains of their owners,
here two or three of eight, and all threads read them there. On the machine
of the first table first touch gives the Einstein stand-in 1.44 and 1.32 at
16 threads (`N = 16`, 32), 1.26 and 1.08 at 32, and 1.03 and 0.81 at 64. A
cheap kernel at a node's full width is the exception to all of this: the
wave equation's launches are so short that they contend for PoCL's lock
("The CPU backend"), and by owner, with fewer threads busy, it ran faster
still (1.9 against 1.3 at `N = 16` and 1.5 against 1.0 at `N = 32`, by first
touch on the EPYC 7543s).

**A limiter** has to act on each calculation apart: on a stage's state at
`stage.value`, on the first fast step's result at `plan.half` before the
second starts, and on the step's result, at that state's own time. That is
sound if it changes a point by what the point holds and nothing else: each
calculation is then the limited step of an integrator on one clock, bit for
bit in TreeGeneralizedHarmonic's tests. One that reads a neighbor would have
to be counted in the plan's reach.

**Poisoning.** `poison!(du, fs)` before a stage fills the working array and
the derivative with `NaN`. The stage then writes what it needs, and
everything else stays `NaN`, the values a kept transfer reads for ghosts
nobody needs included. So a reach declared too small, or a set that lacks a
point, puts `NaN` into the result. It is a call the integrator makes or
leaves out, and costs nothing when left out.

**Storage.** RK4 takes six state vectors: `u`, the first derivative, which
both calculations read, the current one, the stage value, and the results of
the slow step and of the first fast one; the second fast step gathers its
result in `u`. Another tableau takes one more for every further derivative
it has to keep at once: SSPRK33 six, the 3/8 rule seven. With one clock RK4
takes four.

**The tested range.** `bench/subcycle_range.jl` compares the slow step with
global stepping at `H/2` on the same mesh, for the wave equation with the
second- and fourth-order Laplacian (prolongation orders 4 and 6) and RK4.
Not with a spectral radius of one: global stepping itself grows at refined
corners (below). `H` is given as a fraction of the uniform limit, which is
`H/h` = 1.41, 1.00 and 0.82 in 1D, 2D and 3D at second order and 1.22, 0.87
and 0.71 at fourth, with `h` the slow spacing, or twice the finest one where
two levels share the fast clock. With that, **subcycling makes no mesh
unstable up to the limit**, but for a growth too weak to matter that is
described below, and `BlockClocks` refuses nothing for stability:

| What | Where | Found |
|---|---|---|
| spectra of the whole step, twelve kinds of mesh, with and without dissipation, `H` from 0.05 to 1 | 2D, `N = 6` | no mode grows where global stepping has none; where both grow, by up to 2e-3 a step, subcycling is at most 2e-6 faster |
| the same, `H` from 0.02 to 1 | 1D, `N = 8` | no mode grows under either |
| random meshes of up to two levels of refinement, random clocks | 2D, 942 at `N = 4`, 151 at `N = 6` | with dissipation no mode grows; without, global stepping grows on 6 of 10, subcycling alone on 3, by 5e-6 a crossing or less (below) |
| clocks that change every step, 320 random cycles of 2 to 16 | 2D, `N = 4` | as in the first row; with the clocks that raise the energy most picked at each of 4096 steps (64 cycles), at most 4% more than global stepping |
| the step itself, from noise, for the time light takes to cross the box 20 times in 3D and 60 in 2D | 3D, `N = 6`; 2D, `N = 8, 16` | the same growth where global stepping grows; elsewhere the noise decays, and ends at most 1.3 times global's |

The meshes include one refined root, slow regions one block wide between fast
ones, refined roots that touch at corners, two levels on one clock, and a
change of clock one or two blocks away from the change of spacing. Three
qualifications:

- *At 0.9 of the limit and above, short waves are amplified for a while*
  where the clock changes on the coarse-fine face: 256 steps by up to 1.3
  in the energy norm at 0.9 and 1.7 at the limit, against 1.0 to 1.1. At 0.8
  the excess is 8%, at 0.65 2%. One block of slow spacing on the fast clock
  between the two removes it. It is bounded, and does not accumulate.
- *The time step's own error is that of `H` on the slow blocks*, as it
  would be for a uniform mesh stepped by `H`. A packet of ten points a
  wavelength, fourth-order Laplacian, through a refined stripe or box and out,
  has the global run's error within 1% at a quarter of the limit, 1.2 times at
  half and 1.4 to 2.7 times at 0.9, near the interface as in the whole. With
  the second-order one the spatial error hides it (3%). What the change of
  clock reflects falls as `H⁴`: 6e-6, 9e-5 and 9e-4 of the amplitude at 45° on
  a uniform mesh, 5e-4 and 5e-3 at 75° for the larger two, where the
  coarse-fine face reflects 6e-4 and 7e-3 under either stepping.
- *Without dissipation the longest wave of a box can gain* up to 5e-6 of its
  amplitude a crossing where global stepping at the same `H` loses 1e-6: on 3
  of the random meshes at `N = 4`, with the fourth-order Laplacian, at 0.5 to
  0.8 of the limit. On others both gain. The two of the three that were tried
  at `N = 6` lose there. At smaller steps the modes below grow 1e4 times
  faster on the same meshes, under either stepping.

Untested are nonlinear equations, variable coefficients, other tableaus than
RK4, boxes that are not periodic, several levels in 3D, and blocks of more
than 6 points in 3D and 16 in 2D.

**Refined corners grow without dissipation, whatever the clocks.** The
semidiscrete wave equation has modes that grow there, near the shortest wave
along a grid line (at second order `ω` is just above `2/h` of the fine mesh),
and none at flat interfaces. Small steps do not damp them: RK4 hides them from
a third to two thirds of the limit on. Their rate does not go away with
resolution. Per crossing of the box, for the middle half refined (`0`: none
grows):

| Laplacian | 2D, `N` = 4 | 6 | 8 | 12 | 16 | 24 | 32 | 3D, `N` = 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| second order | 0.072 | 0.081 | 0.100 | 0.112 | 0.124 | 0.138 | 0.145 | 0.123 |
| fourth order | 0.004 | 0 | 0 | | 0.019 | | | 0.043 |

Other shapes have more: 0.22 for an inner corner (fourth order, `N = 8`),
0.22 and 0.17 at `N = 16` for refined roots that touch at corners, 0.42 on a
random mesh. **Kreiss–Oliger dissipation removes them**, in both variables and of order
`q + 2` for a Laplacian of order `q`: `ε = 0.01`, the least tried on six
shapes at `N = 4` to 8, leaves no growing mode, and 0.002 stops the fastest
ones at `N = 16`. It damps short waves at a rate `ε/h`, which grows with
resolution where the growth hardly does. Applications use 0.1 to 0.5.

**Refused so far**, each with its reason: a set that is not vertex-centered
in every dimension, element sets, rotating seams, forests of patches, pairs
and groups of sets, and a distributed forest.

## Parallelism

- **Multi-threading:** parallelize over blocks. Blocks are uniform-sized
  work units; RHS kernels are a single parallel loop, and ghost filling
  is a short sequence of parallel loops with barriers between the phases
  described in [Ghost filling](#ghost-filling). There is no switch: the
  KernelAbstractions CPU backend spreads a launch over
  `Threads.nthreads()`, and the host-side passes over blocks (neighbor
  finding when the schedule is built, the mark arithmetic in
  regridding, the boundary hook, the diagnostic reductions) are
  threaded the same way.

  **Bit-identical results, not merely equal to roundoff** (narrowed by the next paragraph). No parallel loop shares an
  accumulator: each writes its own slot, and every reduction forms one
  partial per block and sums the partials in block order. The chunking
  is a function of the item count and the thread count alone. So a
  64-thread run reproduces a serial one exactly — worth the discipline,
  because it makes "the thread count" something a debugging session
  never has to consider. Collecting passes (the neighbor search, the
  balance scan, the buffer dilation) follow the same rule: each task
  fills a buffer of its own, and the buffers are concatenated in block
  order.

  **Floating-point sums are promised to roundoff only**. The paragraph above bundles two rules under one name, and only
  one of them is about reductions. That every work item owns its output
  slot, and every collecting pass fills one buffer per task and
  concatenates in block order, is race freedom: it costs nothing, it
  stays, and it is what makes the state vector, the leaf array, the
  schedule, and every max, min or integer reduction bit-identical across
  thread counts — and, once M7 exists, across rank counts. That the
  partials of a floating-point *sum* are combined in block order is the
  rule that is no longer a guarantee. It was free on the CPU, where one
  `mapreduce` per block and a serial pass over the partials is how the
  diagnostics would be written anyway — the M5 table was measured that
  way, and the CPU fold is unchanged — but it prices two things the
  design now wants: a hierarchical reduction on a device, where one work
  item per block is the weak row of the M6 table below, and a plain
  `Allreduce` under MPI, where identity across rank counts would mean
  every rank seeing the same association wherever the partition falls,
  i.e. a global gather of block partials on every reduction. What did
  *not* force the change is worth recording, because it is the usual
  argument: SIMD inside a block leaves thread-count identity intact,
  since a block's partial depends on its data and the compilation target
  and not on which thread ran it. What SIMD breaks is identity across
  *machines*, which was never claimed and which TreeHydro measured at
  1–4 ulp across CI runners. The claim is therefore: everything that is
  not a floating-point sum is bit-identical across thread counts (but for
  an atlas's map that calls a `cos` or the like, "The CPU backend"); a
  floating-point sum is reproducible to roundoff across thread counts,
  rank counts, backends and machines, and exactly from run to run at a
  fixed configuration wherever the reduction underneath uses a fixed
  fold order and no atomics. `block_mapreduce` keeps returning per-block
  values, each still bit-identical; how a caller combines them is the
  caller's. What the narrowing permits is specified and measured under
  "**Implemented**" below, after the M6 paragraphs it revises.

  **Application callbacks therefore run concurrently**: the `f(x, v)` of
  `fill_by_coordinates!` (or the `f(x)` of its `AllVariables` form), the
  `f(b, key)` of `flag_blocks`, and the boundary hook. They must be pure
  functions of their arguments (the hook may write the region it was
  handed, and nothing else). This is the same contract M6 imposes
  anyway, since two of the three become device kernels.

  **A phase is one parallel loop, not a sequence of launches.** Ghost
  transfers are batched by stencil, and the batches differ
  in size by orders of magnitude — a face slab is `G·N^(D-1)` cells, a
  corner `G^D`. Launching the batches one after another leaves the small
  ones with a single workgroup each, i.e. serial, which measured as a
  hard ceiling of ~2.5x on the ghost fill however many threads were
  available, while the single-launch parts of the same step scaled
  fine. So the phase is one parallel
  loop and every batch is split across all threads, by owner. Each thread takes the transfers whose target
  blocks it owns, because slices dealt to whichever task was free moved
  every block's ghosts to a new core in every fill; see "What one
  process loses". The
  regrid transfer uses the same machinery for the same reason. A device
  backend keeps the plain per-batch launches: there a launch *is* the
  parallel unit.

  **Page placement dominates everything else on a NUMA node** (measured
  in M5, 64-core AMD EPYC 7532, 8 NUMA domains; 960 blocks of `32^3`,
  31.5M cells, a 1.2 GB working set). The same kernels partition the
  *same* arrays differently from one launch to the next — the working
  array by stored cell, the state vector by interior cell, a ghost slab
  by target region — so no first-touch pattern can serve them all, and
  the default first-touch placement leaves most accesses off-domain.
  Speedups on 64 cores against one:

  | phase                 | first touch | pages interleaved |
  |---|---|---|
  | RHS evaluation        | 10.2 | **36.3** |
  | ghost fill            |  9.9 | **36.6** |
  | scatter               |  5.7 | **36.1** |
  | initial data          | 22.4 | **59.5** |
  | volume-weighted norm  | 21.8 | **37.8** |
  | schedule build        |  2.8 |   2.4 |

  Interleaving the pages (`numactl --interleave=all`) is thus worth
  2–6x at high thread counts, and is a process-level policy the library
  cannot set for itself — so it is documented as the way to run rather
  than implemented. (Since every per-block
  pass runs each block on its owner's thread, first touch lands a
  block on the domain that computes on it, and with pinned threads that
  beats interleaving; see "What one process loses".)

  (Pinning KernelAbstractions to its static schedule alone, the alternative measured and rejected before the ownership policy, is in [HISTORY.md](HISTORY.md#parallelism).)

  **Inconsistent:** CLAUDE.md said that running unpinned under
  `numactl --interleave=all`, "which is what the M5 numbers in CODE.md
  were taken with", "is worth 3–7x over unpinned first touch there",
  against the 2–6x stated above.

  The compute-bound pass (initial data, a sine per cell) scales past the
  memory-bound ones, as it should. Two pieces do not scale, both by
  construction and both negligible in absolute terms: building the
  schedule saturates below 3x because its tail — merging the per-task
  transfer lists into groups — is serial, and
  `complete_marks` gets *slower* with threads (80 microseconds to 460)
  because the pass is shorter than the cost of spawning the tasks. Both
  are regrid-frequency and orders of magnitude below the regrid's own
  data movement, so neither is worth a grain-size heuristic.

  **Where the 64-thread efficiency goes: the process, not the pages**
  (measured 2026-09-23 on Symmetry, `bench/symmetry_numa.sh`, jobs
  562390–562402; a 64-core AMD EPYC 7543 node — two sockets of four
  NUMA domains, distance 12 within a socket and 32 across, two DDR4
  channels per domain, so about 410 GB/s for the node — same 960 blocks
  of `32^3` as the M5 table, Julia 1.13). The question was how much of
  the gap to 64x a domain-local layout could recover — one MPI rank per
  NUMA domain, or the same block ownership imitated with pinned thread
  groups in one process. Eight independent 8-thread copies of the
  benchmark, each bound to one domain with its own memory and holding
  an eighth of the blocks, have no cross-domain traffic at all and so
  bound *any* such scheme from above. Nanoseconds per cell for the whole
  node, the slowest copy's time over all cells; five repeats of the
  first column spread 2.05–2.45 on the RHS:

  | phase                 | 1 × 64, interleaved | 1 × 64, first touch | 2 × 32, socket-local | 8 × 8, domain-local | 8 × 8, interleaved |
  |---|---|---|---|---|---|
  | RHS evaluation        | 2.41 | 2.42 | 1.21 | **0.73** | 0.89 |
  | ghost fill            | 0.92 | 1.00 | 0.36 | **0.29** | 0.36 |
  | scatter               | 0.68 | 0.73 | 0.29 | **0.16** | 0.17 |
  | initial data          | 0.46 | 0.46 | 0.45 | 0.39 | 0.41 |
  | volume-weighted norm  | 0.27 | 0.44 | 0.28 | 0.26 | — |
  | triad reference       | 0.71 | 0.92 | 0.34 | 0.28 | 0.18 |

  The copies of the last three columns were
  started together but not synchronized, and each reports its own best
  of twenty repetitions per phase, so a copy whose repetitions fell
  while the others were compiling or in another phase reports bandwidth
  the node never gave all of them at once. Re-measured in shared
  wall-clock windows ("What one process loses", below), the RHS gap to
  eight copies is 2.2x rather than 3x, and for a plain static loop the
  stream gap between one process and eight disappears. The conclusions
  below are amended where they depend on the difference.

  Three things follow, in decreasing order of surprise.

  - *The loss is not memory placement.* The last column is the control:
    eight 8-thread processes whose pages are interleaved over the whole
    node, the same non-local placement as the first column, run the
    per-evaluation path 2.7–4x faster than the one 64-thread process
    and within 20 % of the domain-local copies. Placement itself is
    worth about 1.2x: the same 8-thread process on domain 0 runs the
    RHS at 5.8 ns/cell with local pages, 5.9 interleaved over the node,
    5.6 on a same-socket domain and 8.2 on a cross-socket one. First
    touch is within 10 % of interleaving here, against 3.6x on the
    Rome node of the M5 table; the benchmark's first touch is parallel,
    and Milan's fabric is forgiving. The kernel's NUMA-balancing
    counters did not move during the runs, so page migration plays no
    part either.
  - *One process stops scaling at 32 threads.* At fixed placement and
    fixed problem the RHS costs 3.02, 2.34, 2.41 and 2.37 ns/cell at
    16, 32, 48 and 64 threads; the ghost fill 1.64, 1.11, 0.86, 0.97;
    scatter 0.74, 0.70, 0.63, 0.68 — while the compute-bound initial
    data goes 1.55, 0.77, 0.56, 0.47. Every memory-streaming phase
    saturates, and the compute-bound one does not. Not the garbage
    collector (0 ms per call, 1.7 MB allocated per RHS evaluation, all
    of it per-task bookkeeping), not the GC or interactive thread
    counts (`--gcthreads=1` and `-t 64,0` change nothing), not the
    footprint (an 8-thread process over all 960 blocks runs the RHS at
    4.7 ns/cell, no slower than over 120). Pinning (`JULIA_EXCLUSIVE=1`)
    helps scatter 1.5x and the ghost fill 1.15x and leaves the RHS
    where it was.
  - *The stream itself localizes it in the launch path.* `bench/stream.jl`
    moves the same three 717 MB arrays through four mechanisms. In one
    64-thread interleaved process: `Threads.@threads :static` over
    per-thread chunks 205 GB/s; one `Threads.@spawn` per chunk under
    `@sync`, which is what the KernelAbstractions CPU backend does,
    96 GB/s; the KernelAbstractions triad kernel 62 GB/s; the same kernel
    under the backend's static scheduling 69 GB/s. Pinned: 138, 123,
    115 and 131. In an 8-thread process over the same arrays all four
    are equal at 48 GB/s, bandwidth-bound; from eight 8-thread
    processes the KernelAbstractions kernel aggregates about 290 GB/s
    and the static loop about 385, the latter 94 % of the node
    *(unsynchronized; in shared windows 169 and 224, the static loop
    exactly what one process reaches)*. So the per-thread streaming
    rate of a KernelAbstractions CPU kernel falls from 4–6 GB/s in an
    8-thread process to 1 GB/s in a 64-thread one with the same node
    load and the same pages, and a plain loop falls by half *(the
    8-thread rates were taken on an otherwise idle node; at equal node
    load the plain loop does not fall at all)*. The mechanism was not
    identified here. The candidates were thread wake-up cascades on
    spawn, migration of unpinned threads across sockets between
    launches, and something in the backend's per-workgroup loop that
    contends only at high thread counts. It is none of the three; the
    next paragraph but one has it.

  What this means for the plan: NUMA-aware page placement
  inside one process is not worth building; it buys 1.2x and
  duplicates M7. One MPI rank per NUMA domain would recover the gap,
  but so does one process: the gap is 2.2x,
  not 3x, and it is not a per-process limit but the loss of
  data-to-core affinity between launches, which a block-ownership
  launch policy recovers entirely inside one process (next paragraph).
  M7 therefore gains no bandwidth argument from this, and loses none
  (on one Symmetry node one pinned 64-thread
  process runs the RHS 1.5–1.6 times as fast as 8 ranks of 8 threads
  over the same mesh, the ranks paying the packs and unpacks of their
  halos):
  its partition of blocks over ranks and the ownership partition over
  threads are the same contiguous Morton ranges, one level apart. The
  M5 finding that pages must be interleaved stands as advice for Rome
  and is harmless on Milan. And
  the host `triad reference` figures quoted in the tables below, taken
  before 2026-09-23, are inflated: the benchmarks left the two input
  arrays unwritten, and on Linux an untouched allocation reads from the
  kernel's shared zero page, so the "triad" was a write stream reporting
  three times its bandwidth. Both benchmarks now write their inputs
  first; the device figures, whose memory is real, are unaffected, and
  the time ratios stand.

  **What one process loses: data-to-core affinity** (measured
  2026-09-23 on Symmetry, jobs 562406–562425 on nodes cn099–cn103, all
  EPYC 7543; `bench/symmetry_affinity.sh` reproduces the comparisons
  with `bench/affinity.jl`, `bench/affinity_mesh.jl` and
  `bench/owner.jl`; the `perf` and IBS counters needed
  `kernel.perf_event_paranoid=-1`, set by hand on cn099). The first step
  was to repair the comparison: processes given one start time now run
  each mode in the same wall-clock window and report what they moved
  inside it. In shared windows eight domain-bound 8-thread processes
  stream the static triad at 221–224 GB/s together, and one 64-thread
  process at 174–218, pinned or not; the node's ceiling for the same
  count is 244, eight processes on their own domains' memory. For a
  plain static loop there is no per-process limit. What remains depends
  on the launch path, and it is large (GB/s, chunks of 1.4M elements,
  pages interleaved, ranges over the runs):

  | launch                                   | 1 × 64 unpinned | 1 × 64 pinned | 8 × 8, shared windows |
  |---|---|---|---|
  | `@threads :static`, chunk t on thread t  | 200–218 | 174–207 | 221–224 |
  | the same, chunk map rotated every launch |  90–99  |  80–86  | 160 |
  | one `Threads.@spawn` per chunk           |  76–95  |  98–149 | 164–169 |
  | KernelAbstractions, default schedule     |  46–60  |  84–126 | 166–172 |
  | KernelAbstractions, static schedule      |  90–125 | 136–166 | 207–211 |

  Everything the earlier paragraph suspected is ruled out:

  - *Not the launch.* Long-lived tasks that spin on a counter, never
    created or woken per launch, stream no faster than spawn (83–202
    GB/s). Staggering their starts by 2 µs per thread brings them to
    220–224, which `@threads :static` gets for free by waking its
    threads one after another, about 9 µs apart. Setting
    `JULIA_THREAD_SLEEP_THRESHOLD=0` changes nothing, and making idle
    threads spin forever halves the static loop.
  - *Not the thread being off its core.* Every chunk's thread CPU time
    equals its wall time (99–100 %), with under 0.2 involuntary context
    switches per chunk. `perf record` puts 97–99 % of all samples on
    the loop's own loads and stores in every mode, and the scheduler
    under 1 %.
  - *Not the code.* A scalar loop the compiler may not vectorize
    streams as fast as the SIMD one (196–210 against 207–218). Retired
    instructions and DRAM fills per launch agree between the modes to
    within 13 %, the KernelAbstractions kernel included.

  The slow modes move the same bytes with the same instructions, and
  every load simply waits longer. IBS puts the mean L1-miss latency at
  1816 cycles in the static loop and at 3218–4256 in the spawned,
  rotated and cross-socket ones, in proportion to the rate.

  What differs is whether a chunk meets the core that streamed it the
  launch before. With threads pinned (slot t on CPU t − 1; eight CPUs
  per CCD, each CCD its own NUMA domain, 32 per socket) and chunk t
  alternating between threads t and t + K on successive launches:

  | K    | 0 | 1 | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|---|
  | GB/s | 196 | 166 | 108 | 114 | 84 | 72 |

  K = 1 moves one chunk in eight to the next CCD, K = 4 half of them,
  K = 8 all of them within the socket, K = 32 all of them to the other
  socket. The farther data travels between two launches, the slower it
  streams. This is what "the process" stood for: an 8-thread process
  bound to one NUMA domain is one CCD on this node, so however its
  tasks are shuffled, its data never leaves that CCD.

  Two more observations say what kind of cost this is. On an idle node
  it does not exist: a core chasing pointers through, or streaming, a
  buffer last written or read by itself, by a core of its own CCD, of
  another CCD or of the other socket sees the same 74–79 ns and
  27–29 GB/s with the buffer in its own domain (`bench/owner.jl`). And with interleaved pages it outlives the
  scrambling: after one window of the rotated map the static loop runs
  at 110, 137, 153 and 150 GB/s in the next four three-second windows,
  against 195 before, while with first-touch pages it is back at 210
  at once. Both fit coherence traffic in the data fabric. A line last
  held by another CCX costs its home directory a probe to that CCX. A
  lone reader never notices, which suggests the DRAM read goes out in
  parallel with the probe. With 64 cores streaming, the probes and
  their answers compete with the data for the same links, and a
  directory entry left pointing at the wrong CCX stays until something
  evicts it. The fabric's own counters would show this directly, but
  the uncore PMU is not loaded on these nodes, so this step is
  inferred, not counted.

  *Where the package lost it.* Every per-evaluation phase broke
  affinity. `map_blocks!` and `scatter!` launched on KernelAbstractions'
  default CPU schedule, one `@spawn` per thread-chunk, so a chunk ran
  on whichever thread took it. `run_phase!` dealt ghost slices largest
  first to spawned tasks, so a thread's ghost targets lay in blocks
  that other threads scattered into and computed on. And the phases
  partitioned the blocks differently in any case. Three launch policies
  on the 960-block mesh, in shared windows, nanoseconds per cell
  averaged over the window (one-process columns on cn102, eight-process
  columns on cn103; the V0 unpinned RHS on cn103 was 2.56, so the nodes
  agree):

  | phase          | V0 unpinned | V0 pinned | V1 pinned | V3 pinned | V3 pinned, first touch | V3 unpinned | 8 × 8 interleaved | 8 × 8 domain-local |
  |---|---|---|---|---|---|---|---|---|
  | RHS evaluation | 2.49 | 2.45 | 2.26 | **1.01** | **0.94** | 1.23 | 1.16 | 0.99 |
  | ghost fill     | 1.01 | 0.92 | 0.95 | **0.39** | 0.42 | 0.51 | 0.44 | 0.40 |
  | scatter        | 0.75 | 0.44 | 0.30 | **0.27** | 0.27 | 0.28 | 0.30 | 0.28 |
  | RHS kernel     | 0.75 | 0.40 | 0.29 | **0.28** | 0.28 | 0.29 | 0.28 | 0.27 |

  V0 is the package before the change below. V1 puts every package launch on the
  backend's static schedule, so repeated launches of one kernel give
  thread t the same blocks. V3 adds the ghost fill by owner: each
  group's transfers sorted by target block, and the task on thread c
  filling the ghosts of exactly the blocks thread c owns under V1. Both
  were installed by overwriting methods in the benchmark script (which
  now compares the implemented policy against a `spawn` control
  instead). V1 alone recovers each kernel repeated on its own, since
  scatter and the RHS kernel reach the eight-process figures. It does
  not recover the RHS evaluation (2.45 to 2.26), because the ghost fill
  in the middle re-scrambles the working array every time; under V0 the
  evaluation (77 ms) even costs more than its three phases run
  separately (55). V3 recovers all of it: 1.01 ns/cell, as fast as
  eight domain-local processes, and 0.94 with first-touch pages, which
  the ownership makes domain-local without `numactl`. Unpinned, V3
  still gains 2x (1.23), and pinning adds the rest.

  *What changed (measured below).* One
  partition of blocks over threads, `threadchunks(nblocks)`, is used by
  every per-block pass for the lifetime of a forest generation:

  1. `map_blocks!`, `scatter!`/`gather!` (`run_over_interiors!`),
     `fill_by_coordinates!` and `zerofill!`, the first touch of every
     working array and state vector, go through `launch_by_owner!`. On
     the CPU that is one launch with one block per workgroup
     (`workgroupsize` the whole ndrange except a 1 on the block axis, or
     a slab of the block over the kernel's cap; no kernel in `src/` uses
     workgroup features), which PoCL splits exactly as `threadchunks`
     does (`divrem(nblocks, nthreads)`, the remainder to the first
     threads), chunk t on thread t ("The CPU backend"). A device backend
     is untouched.
     `map_blocks!(…; workgroupsize)` hands an application's workgroup
     size (a register-heavy kernel may want a small one) to a device
     launch only: on the CPU the workgroup *is* the block, so the
     keyword is ignored there rather than refused, and code written
     once for every backend may pass it unconditionally.
     Nothing upstream is required. KernelAbstractions' default is
     reasonable for a kernel run once and wrong for one run every step
     over the same data, which is worth an issue there, not a
     dependency.
  2. `run_phase!` in `ghosts.jl`, on the CPU, goes by owner instead of
     largest first, for the ghost fill, the interface fixup and the
     regrid transfer alike. Every builder already collects a group's
     transfers in block order, so `targetblocks` is non-decreasing (now
     documented and tested), and each thread finds its share of every
     group by bisection at fill time. `PhaseSlice` and `phase_plan` are
     gone. M5's point survives, since every group, face slab or corner,
     is still split across all threads, now by owner rather than by
     size.
  3. `threaded_chunks` in `threading.jl` puts chunk c on thread c on
     every call, so that the host loops over blocks (the reductions,
     the region boundary hook, the regrid bookkeeping) inherit the same
     map. It does so with sticky tasks placed the way `@threads :static`
     places its own, but without entering a threaded region, so unlike
     `@threads :static` it nests and may be called from two tasks at
     once.
  4. Documented: pin the threads (`JULIA_EXCLUSIVE=1` or
     ThreadPinning.jl) and then drop `numactl --interleave=all`, since
     first touch now lands each block on its owner's domain.

  None of this touches the M5 determinism rules: every work item still
  owns its output slot, and only which thread runs it changes. The
  thread-count digest test passes unchanged, on Julia 1.10 and 1.13.
  Three constraints come with it. First, a launch from inside a
  threaded region runs on the launching task alone, and the fill's
  `owner_foreach` is `@threads :static`, which refuses to nest, so it
  runs its chunks one after another there. A caller launching
  `map_blocks!` from inside their own `@threads` loop keeps working and
  only loses the parallelism of that launch (tested). Second, a kernel
  handed to `map_blocks!` sees one workgroup per block on the CPU, which
  matters only to a kernel that uses local memory or `@groupsize`; the
  docstring says so. Third, ownership by
  block count balances cells, not ghost work, and ghost work
  concentrates at level boundaries. At 15 blocks per thread the owner
  fill was 2.3x faster than today's. A small in-cache smoke run at 7.5
  blocks per thread (16 threads, 120 blocks of `16^3`) had it 1.7x
  slower. If that case matters, the fix is a contiguous partition
  weighted by per-block cost, which is the partition M7 needs across
  ranks anyway. Ownership is by block index, so a multi-block forest
  changes nothing here.

  *Measured after the change* (job 562462, cn102, the same windows; the
  "before" column is the previous `src/` on the same node). Nanoseconds
  per cell, averaged over the window:

  | phase          | before, pinned, interleaved | after, pinned, interleaved | after, pinned, first touch | before, unpinned, interleaved | after, unpinned, interleaved | after, unpinned, first touch | spawn control, pinned | 8 × 8 domain-local, after |
  |---|---|---|---|---|---|---|---|---|
  | RHS evaluation | 2.42 | 1.00 | **0.92** | 2.55 | 1.30 | 1.46 | 1.70 | 0.87 |
  | ghost fill     | 0.91 | 0.39 | **0.36** | 1.02 | 0.56 | 0.60 | 0.57 | 0.32 |
  | scatter        | 0.44 | 0.30 | **0.26** | 0.76 | 0.28 | 0.33 | 0.41 | 0.26 |
  | RHS kernel     | 0.40 | 0.29 | **0.27** | 0.76 | 0.29 | 0.32 | 0.40 | 0.26 |

  The implementation reproduces the V3 prototype: 2.4x on the RHS
  evaluation pinned, and one pinned process with first-touch pages is
  within 6 % of eight domain-local processes, which gained a little
  themselves because ownership also helps inside a CCD. The spawn
  control keeps the new partitions but lets every launch land anywhere,
  and it gives back most of the gain. Unpinned, the policy still halves
  the RHS, but first touch is then worse than interleaving (1.46
  against 1.30), since an unpinned thread need not stay on the domain
  where it first touched its pages. Hence the advice now reads: pin,
  and then drop the interleaving; if you cannot pin, keep it.
  `bench/threads.jl` (best of 20, pinned, first touch) puts the 64-thread
  speedup over one thread bound to one domain at 38.6x on the RHS path,
  36.8x on the ghost fill, 52x on scatter and 51x on the norm, and the
  RHS at 0.81 ns/cell against 2.41 in the first table of "Where the
  64-thread efficiency goes". The per-evaluation path allocates 2.3 MB
  per RHS at 64 threads, against 1.7 MB before, for the sticky tasks and
  closures, and the collector still spends no measurable time on it.

- **GPU:** all kernels (ghost fill, prolongation, restriction,
  application RHS) are written with **KernelAbstractions.jl** from the
  start, so the CPU implementation is already the GPU implementation.
  The leaf data array lives resident on the device. Regridding splits
  cleanly: only the flagging kernel runs on the device; the driver logic
  (mark completion, 2:1 balance, key rebuild) runs on the host; block
  data transfer (copy/prolongate/restrict into the new array) runs on
  the device.

  **The backend is chosen once, at allocation**. It is
  a keyword on `FieldSet` and on `GhostSchedule`, and nothing else takes
  one: every kernel in the package already read its backend off the
  storage it was handed (`get_backend(fs.work)`), so the storage
  decision *is* the backend decision. `statevector` allocates where its
  field set lives and `regrid!` reallocates there, which is what keeps
  an application's RHS — `scatter!` → `fill_ghosts!` → `map_blocks!` —
  literally the same code on a device. No device package is a dependency
  of TreeAMR; `KernelAbstractions.allocate` is the whole interface.

  **The schedule has to move with the data**. "All kernels are KA kernels" is
  necessary but not sufficient: a kernel also dereferences things that
  are not field data. The transfer kernel reads the 1D stencils'
  `srcstart` and `weights` and the group's block-index vectors, and
  those were host arrays. So `Stencil1D` and `TransferGroup` became
  parametric in their array type, and a `GhostSchedule` uploads them
  once at construction. This costs nothing per ghost fill and is the
  natural residency point, since a schedule is already rebuilt whenever
  the tree changes — the same argument that put the exchange in a cached
  schedule, one level down. The weights are still built on the host in
  exact `Rational{BigInt}` arithmetic, which is a strength here: bignum
  interpolation is exactly the work a device should not be asked to do.

  **Two application callbacks needed a second form**. M5
  already required every callback to be a pure function of its
  arguments, and expected that to be enough for M6 — "the same contract
  M6 imposes anyway, since two of the three become device kernels". It
  was not. Purity is about *concurrency*; what a device additionally
  requires is that the callback never touch host memory, and two of the
  three callbacks were handed structures that only exist on the host:

  - The **boundary hook** received `(fs, b, key, δ, region)` and wrote
    the region cell by cell — the one scalar-index path left in the
    package. It gains a cell-wise form, `CellBoundary(g)` with
    `g(x, v, δ)`, which the package launches as a kernel over the
    outward-facing ghost cells, batched by region shape exactly as
    transfers are batched by stencil (a region's extent is `G` along
    each nonzero component of `δ` and `N` along each zero one, so there
    are only a handful of shapes). `boundary_by_coordinates` is now one
    of these, and it reproduces the old host loop *bit for bit*: the
    kernel forms the position from the same per-block origin and spacing
    `cell_center` uses, so M5's thread-independence digests did not
    move. The region form is kept and is still what an arbitrary
    condition reading the block's interior needs, and is CPU-only,
    which it says if handed a device field set. Reflection is not among
    those conditions: it is a property of the domain and a transfer in
    the schedule, so it runs on every backend; see
    [Ghost filling](#ghost-filling). Neither is zero-gradient outflow,
    an outflow face since AMR-6, nor a condition relative to the nearest
    evolved point, `Relative` since AMR-7, a kernel on every backend.
    What remains CPU-only is anything else that reads the interior.
  - The **flagging function** received `(b, key)` and no data, so an
    application closed over its field set and read it on the host.
    `firing_boxes(fires, fs)` is the device form: `fires(work, idx, b, x)`
    is a per-cell predicate (given the *stored* index, so a stencil may
    cross a block face into the ghosts), evaluated over every block in
    one launch, returning each block's firing-cell count and the
    bounding box of its firing cells. The *verdict* — which flag,
    against which maximum level — stays with the application, because
    that is physics. This is exactly the split step 1 of
    [Regridding](#regridding) describes, and the box is exactly what
    step 2 dilates. It is the two-launch reduction under
    "**Implemented**" below, 256 lanes per block, and exact: integer
    min/max is order-independent.

  **The coordinate callbacks got a third form, over the variable axis**. The two forms above are about *where* a
  callback runs; this one is about *how much it returns*. `AllVariables(f)`
  makes `fill_by_coordinates!` and `CellBoundary` call their callback
  once per point instead of once per point and variable, with the whole
  `NTuple{nvars}` coming back at once — because a conserved state built
  from a primitive one cannot be produced a variable at a time, and
  producing it `nvars` times per point and keeping one number is what the
  per-variable form would cost, at every RHS evaluation in the hook's
  case. The all-variables kernels have no variable axis in their ndrange
  and unroll the write over the variables with a `Val`; they form the
  position with the same expression as the per-variable ones, so the two
  agree bit for bit and the M5 digests do not move. The concurrency
  contract is unchanged — one work item per point, each owning every
  variable slot of that point — and so is the `isbits` rule, which the
  single-field wrapper preserves. See
  [Application interface](#application-interface-sketch) for the
  argument and for the host-side length check.

  **Reductions got a device method, not a rewrite.** The diagnostics
  (`volume_weighted_norm`, `total_mass`) form one partial per block and
  sum the partials in block order. On a device the per-block host
  reduction would be one launch and one synchronization *per block*,
  issued from several host tasks at once; so the partials are formed in
  a single launch there instead. The CPU path is untouched — the M5
  numbers were measured with it — and the ordered combination is
  shared. (That combination was what the bit-identity of the sums
  rested on; since the narrowing above it is how the code happens to be
  written, not a promise.)

  **The reduction became public, as `block_mapreduce`.** It
  was an internal helper, on the reasoning that the package ships the
  diagnostics an application needs. That reasoning was wrong, and the
  downstream application found it from the outside: the diagnostics it
  needs are *its* diagnostics — the per-variable scale a refinement
  criterion divides by, a coverage count, a pulse tracker — and there
  was no supported way to build one that is threaded, backend-agnostic
  and thread-count deterministic. What the mesh owns here is not the
  reduction but the *determinism discipline*, and a second copy of that
  argument downstream is a second thing to get wrong. It is the same
  split `firing_boxes` already makes, and the read-side counterpart of
  `map_blocks!`, which was exported from M3.

  Exporting it meant fixing it first, and the fix is the point:

  - **One specification of the reduction, not two.** The internal form
    took a host block-reducer `f` *and* a kernel-form fold `(op, init)`,
    which had to agree and which nothing checked. They do not agree in
    general: `sum` over a block view is a sequential `mapfoldl` when the
    view is `IndexCartesian` but a *pairwise* one when it is
    `IndexLinear`, and `D = 1` with a scalar variable selection is the
    latter — measured, at 3.0e-15 relative over 4096 cells. Every shape
    the package itself passed happened to be `IndexCartesian`, so the
    two paths agreed by accident of `SubArray`'s `viewindexing` and
    nothing more. The public form is `mapreduce`-shaped — `f` a
    per-cell transform, `(op, init)` the fold — so the host can still
    reassociate while both backends compute the same thing. A second
    latent copy of this went with it: the host path raised `abs(x)^p`
    where the kernel raised `abs(x)^q`, the `Float64`-exponent leak the
    comment two lines above it warns against.
  - **No ghost offset in the signature.** The internal form took a bare
    array plus the `g` that matched it; omitting `g` silently reduced
    the wrong cells. The public form takes the field set (working array,
    ghosts skipped) or the field set and a state vector (no ghosts), and
    works `g` out itself. This is the same off-by-`G` that `cell_center`
    taking stored indices invites, and one the caller should not be
    asked to get right twice.
  - **A variable selection a kernel cannot take is refused.** The host
    used `vars` as a view index and the device used
    `first(vars):last(vars)`, so a non-contiguous selection silently
    meant different things on the two backends. It is now an
    `ArgumentError` saying why.

  The guarantee is stated as what it is (narrowed, see
  above): each block's value is bit-identical across thread counts,
  because every block owns its output slot; the combination is the
  caller's, and a floating-point one is promised to roundoff. Identical
  across *backends* was never claimed and, for a floating-point `op`, is
  not true — the association differs. The CPU numbers did not move:
  `volume_weighted_norm` at `p = 1, 2, 3, ∞` and `total_mass` reproduce
  their pre-M6 values bit for bit in `D = 1, 2, 3` and in both `Float64`
  and `Float32`. Both paths are reachable on `CPU()`, so the suite checks
  that they compute the same fold on every run and not only where there
  is a device.

  **Measured on an H200** (960 blocks of `32^3`, 31.5M cells, `Float64`;
  the host column is the same node's 16 allocated cores under
  `numactl --interleave=all`, not the 64-core EPYC of the M5 table, so
  the ratios are a device-versus-a-socket comparison and not a
  device-versus-a-node one):

  | phase                 | H200 (s) | 16 cores (s) | ratio |
  |---|---|---|---|
  | RHS evaluation        | 0.0070 | 0.249 | **35.5** |
  | ghost fill            | 0.0053 | 0.170 | **32.2** |
  | scatter               | 0.0010 | 0.034 | 35.0 |
  | initial data          | 0.0013 | 0.083 | 63.4 |
  | regrid transfer       | 0.0013 | 0.115 | 91.7 |
  | volume-weighted norm  | 0.0232 | 0.058 | 2.5 |
  | `firing_boxes`        | 0.0160 | 0.088 | 5.5 |
  | schedule build        | 0.1114 | 0.105 | 0.9 |
  | triad reference       | 3842 GB/s | 205 GB/s (inflated, see below) | 18.7 |

  The host triad figure is the write-stream artefact described under
  "Where the 64-thread efficiency goes" above and overstates the host by
  up to 3x, which would make the last ratio larger, not smaller.

  The per-evaluation path — the only part that runs at every RHS
  evaluation — tracks the bandwidth ratio, which is what a mesh library
  should deliver and is the whole claim. Three rows deserve their
  explanation rather than a footnote:

  - **The two per-block reductions were the weak rows.** One work item
    per block was chosen for determinism (the argument is in
    [HISTORY.md](HISTORY.md#parallelism)); the trade is no longer cheap
    and the property is no longer promised. TreeHydro takes a signal-speed maximum at
    every step for its CFL condition, through `block_mapreduce`; at the
    table's sizes that is 3.3 RHS evaluations per step on the device,
    which under a three-stage integrator doubles the step. And the
    argument was only half right on its own terms: `firing_boxes`
    reduces an integer count and integer min/max, which are
    order-independent, so a hierarchical form of it is bit-identical
    anyway — it was one item per block by simplicity, not by necessity.
    Both were rewritten as specified under "**Implemented**" below, and
    re-measured on the H200 there: 0.459 ms and 0.970 ms against this
    table's 23.2 and 16.0.
  - **Building the schedule does not speed up, and should not.** It is
    the host-side neighbor search, which M5 already measured as
    saturating below 3x; the device upload added to it is small enough
    to disappear into the noise (0.111 s against the host's 0.105 s).
  - **The regrid transfer's 91.7 is not a device win over a host
    one**, it is the transfer alone against a host path that is
    bandwidth-bound in a worse access pattern; the honest reading is
    that the transfer costs about one RHS evaluation on either.

  **Metal, on an Apple M3 Pro, is the portability evidence rather than a
  speed result.** The full suite passes there in `Float32` on a backend
  that reports no hardware fp64 at all — which is the strongest
  available check that no fp64 path is load-bearing, the same role
  `Float32x2` plays for the type genericity. It is not a speedup: at
  3.9M cells the RHS takes 0.0187 s against the same chip's 8 CPU
  threads at 0.0217 s, and the two triad references agree (107 against
  113 GB/s, both taken with the unwritten inputs noted above; whether
  macOS shares a zero page the same way was not checked), because on
  that part it is one memory system either way.

  **Implemented: the two-launch device reduction and the global scalar
  form.** Two pieces, both made admissible by the
  narrowing of the bit-identity claim above and both wanted before M7.

  - **`block_mapreduce` stays as it is**: per-block, local to the
    process, a host `Vector`. Refinement criteria are per-block by
    nature — TreeWave's per-variable peaks and hot-cell counts,
    TreeHydro's floor counts — and under MPI they need no communication,
    which is why the per-block form must survive as the local one. Only
    its contract changed, as stated above; its *device path* is what
    gets rewritten.
  - **The device path becomes 256 lanes per block, in two launches and
    with no barrier**. The first launch has an `ndrange`
    of lanes times blocks, and reads block and lane off the global index.
    Lane `l` of block `b` strides over the block's `N^D · nvars` entries —
    cells fastest, then variables — in linear order, `l, l + 256, …`,
    converting each linear index to a Cartesian one so that adjacent lanes
    read adjacent cells, folds them from `init` into a private accumulator,
    and writes its partial to a scratch array of shape lanes by blocks. The
    second launch is one work item per block, folding that block's 256
    partials in lane order into its slot — a few hundred thousand operations
    at the table's size, so it costs nothing, and it keeps the copy back at
    `nblocks` values. Each partial is a function of the block's cells and
    the stride alone, and the lane fold has a fixed order, so the result is
    reproducible from run to run and exact for `max`, `min` and integer
    sums. The lanes were first a static workgroup of 256 and
    the stride restarted for each variable. Metal.jl launches a static
    workgroup without checking the pipeline's own thread limit, so a
    register-heavy `f` could have failed to launch; with no barrier the
    lanes of a block need not share a workgroup, and now do not. And
    restarting per variable left only `N^D` lanes at work below 256 cells,
    whatever `nvars`; the stride now runs over cells and variables together,
    as this bullet had said all along. The first launch is the
    bandwidth-bound shape the RHS already has, and the acceptance is that
    the norm row tracks the RHS row's ratio in the M6 table instead of
    sitting at 2.5 — the norm reads the state vector once, a fraction of a
    millisecond at the H200's triad rate, against 23.2 ms measured. The
    kernels are KernelAbstractions, not an array library's `mapreduce`: the
    package depends on KernelAbstractions alone. The CPU keeps the threaded
    per-block `mapreduce` it has — that is what M5 measured, and a workgroup
    on the CPU backend is one task looping — and both paths stay reachable
    on `CPU()`, so the suite keeps checking that they compute the same fold
    to roundoff. `firing_boxes` gets the same two launches, its three
    order-independent accumulators (count, low corner, high corner) folded
    the same way, and stays bit-identical while doing so.

    *Why not a tree in local memory.* The barrier was the problem, on
    the one backend where a tree gains nothing: KernelAbstractions 0.9's
    CPU backend implemented `@synchronize` by splitting the kernel into
    separate loops over the workgroup at each barrier, so a local
    written before a barrier and read after it did not survive unless
    declared `@private`, invisible on CUDA and Metal, and the CPU backend
    is exactly where the suite cross-checks the device fold. PoCL (0.10)
    has real barriers; whether a tree now pays is **(open)** ("The CPU
    backend"). Two launches have no barrier and nothing to get
    wrong; the second could be folded into local memory later if it ever
    showed in a profile, which at `nblocks` items of 256 values it will
    not.
  - **`init` must satisfy `op(init, init) == init`.** The first launch
    starts every lane from `init`, so it enters the result once per
    lane rather than once (the second launch starts from the first
    lane's partial, so not once more). A neutral element satisfies
    this, which is what Base's `reduce` asks of its `init`; so does any
    `init` under an idempotent `op`, which matters because
    `block_mapreduce(identity, max, zero(R), …)` over signed data —
    which the downstream packages write — is not a neutral `init` and
    was never wrong. The docstring of `block_mapreduce` said the
    accumulator "starts at `init`", which a one-item-per-block kernel
    made true and a hierarchical one does not; it states the condition
    now.
  - **A global scalar form, `mesh_mapreduce`.** `mesh_mapreduce(f, op,
    init, fs[, u]; vars, weight = nothing)` returns one number: the
    per-block values of `block_mapreduce`, each scaled by `weight(key)`
    when a weight is given, combined over the local blocks and across
    ranks. The weight is a host
    function of the block's key, applied on the host to the per-block
    values before they are combined, because that is where the geometry
    is and because the cross-block stage is `nblocks` numbers and not
    worth a launch; it is meant for sums (a cell volume,
    `spacing(key)^D`) and is documented as such. `volume_weighted_norm`
    and `total_mass` become calls to it, which is how they are global
    without changing signature; the cross-rank step lives in
    `mesh_mapreduce`'s combination step and nowhere else — the norm's
    domain volume goes through the same step — since the mesh owns the
    communicator and an application must not be asked to. The name sits beside `block_mapreduce`: one returns a value per
    block, the other one value for the mesh. What it does across ranks is an `allgather` of one
    partial per rank, folded in rank order, with no MPI operation at
    all — custom operations fail on ARM, and a builtin one exists only
    for MPI's native types. See "Reductions" under
    [Distributed meshes](#distributed-meshes).

    *The combination is `mapreduce(identity, op, values)` with no
    `init`, and `init` is returned only for an empty vector.* This is
    what keeps every recorded norm and mass where it is. `sum(v)` and
    `mapreduce(identity, +, v)` agree bit for bit — both are Base's
    pairwise `@simd` reduction — but `reduce(+, v; init = 0.0)` does
    not, because an explicit `init` turns the combination into a
    sequential left fold (measured on 960 values, 2026-09-22). The
    weight is applied as `values[b] *= weight(key)`, the multiplication
    order `total_mass` uses today, so that stays exact too.
  - **What this changed around it.** The guidance that `block_mapreduce`
    belongs at diagnostic or regrid frequency relaxed, with the device
    path bandwidth-bound, to "not inside a right-hand side": a per-step
    reduction is a fraction of an RHS evaluation on either backend. The
    open question of wiring `volume_weighted_norm` in as an adaptive
    integrator's `internalnorm` lost its cost objection at the same
    time. The thread-independence digests did not move — the CPU fold
    is untouched — and that was the acceptance for the rewiring: the 56
    lines `test/thread_workload.jl` prints, the `l2` and `mass` sums
    included, were recorded before the change and are byte for byte
    the same after it. The device tests compare the reductions to
    roundoff as before and gained three checks: two device calls return
    identical bits, a block smaller than a workgroup and one whose cell
    count is not a multiple of the lane count agree with the host, and
    `firing_boxes` matches the host sweep exactly at those sizes too.

  *Measured on the Apple M3 Pro under Metal, in `Float32`* (120 blocks
  of `32^3`, 3.9M cells, two variables; `bench/gpu.jl`, best of 20 —
  best of 5 for `firing_boxes`, as the benchmark times it — before and
  after the change on the same day, the "after" column being the form
  after review):

  | phase                 | one item per block | two launches | speedup |
  |---|---|---|---|
  | RHS evaluation        | 13.0 ms | 11.5 ms | — |
  | volume-weighted norm  | 16.3 ms | **0.85 ms** | **19x** |
  | `firing_boxes`        |  9.2 ms | **1.76 ms** | **5.2x** |
  | triad reference       |  1.24 ms | 1.14 ms | — |

  The norm went from 1.3 RHS evaluations to 7 % of one. Its cost is half
  fixed: the same call on blocks of `4^3`, with almost nothing to read,
  takes 0.38 ms — two launches, two allocations, the synchronization and the
  copy back — and the other 0.4 ms reads the 31 MB state vector at about two
  thirds of the triad rate, the bandwidth-bound shape the design asked for.
  (As a static workgroup, before the review, the norm measured 0.67 ms; the
  consecutive-lane form with the flattened stride is slower by that much and
  is kept for the reason given above.) `firing_boxes` is 5x faster and still
  well above its bandwidth floor, and the same small-block measurement says
  why: 0.79 ms at `4^3` against 1.76 ms at `32^3`, so nearly half of it is
  per-call overhead — two uploads of the block origins and spacings, six
  allocations, two launches, three copies back. That is what to trim if it
  ever matters; it does not at regrid frequency, so it is left as is. The
  review also found that on the *CPU backend* the one-item form had been
  serial all along: an ndrange of up to 1024 items is a single workgroup
  there, i.e. one task. Measured at 120 blocks of `32^3` in `Float64`,
  `firing_boxes` took 67 ms at one thread and 68 ms at eight before; it
  takes 78 ms and 14.9 ms now. So the `firing_boxes` row of the H200 table
  above compares a device against one core, not sixteen, and its 5.5x was
  against a serial sweep. Two things the implementation turned up are
  recorded here rather than lost.
  The lane fold in `firing_boxes` first failed to compile on Metal — a
  closure inside `ntuple` capturing the running corner, which the loop
  reassigns, is boxed and becomes a dynamic call — which is the trap
  `widen_lo`/`widen_hi` already exist for, so the fold goes through them
  too. And `fill_by_coordinates!` evaluating `sin` on the device gives a
  value one ulp from the host's at many points in `Float32` — 8.7 % of the
  entries, in the review's count over 11M — which the one-item form had
  never exposed because no test compared per-block maxima at those
  positions; the device tests now reduce a copy of the device's data on the
  host instead of recomputing it, since the reduction is what is under
  test, not the transcendental.

  *Measured on the H200* (the job `jobs/gpu.toml` now runs, job 562304 on
  Symmetry, 2026-09-23, at release 0.1.2; the same 960 blocks of `32^3`,
  31.5M cells, `Float64`, and the same node's 16 cores under
  `numactl --interleave=all` as the M6 table). The suite passed on CUDA
  first — 90202 tests in `Float64` and `Float32`, 7m58 on 8 threads — so
  the two-launch kernels have now compiled and passed on every backend
  the package runs on. The two rows the change was for, with the M6
  one-item-per-block numbers beside them:

  | phase                 | M6, one item | two launches | 16 cores | ratio |
  |---|---|---|---|---|
  | volume-weighted norm  | 23.2 ms | **0.459 ms** | 53.1 ms | **116** |
  | `firing_boxes`        | 16.0 ms | **0.970 ms** | 21.3 ms | **22.0** |
  | RHS evaluation        |  7.0 ms | 4.57 ms | 104 ms | 22.8 |
  | triad reference       |  0.56 ms | 0.56 ms | 8.7 ms (inflated, as in the M6 table) | 15.6 |

  The norm is 51x faster than the one-item form and costs 10 % of an
  RHS evaluation (0.38 ms and 8.6 % in `Float32`); `firing_boxes` is 16x
  faster. The norm's ratio now exceeds the bandwidth ratio, which says
  more about the host than the device: the host norm reads 503 MB in
  53 ms, 26x above its own bandwidth floor, because a threaded
  `mapreduce` over per-block `IndexCartesian` views is a sequential fold
  per block — the other half of the M6 observation that the CPU numbers
  were "what M5 measured". It is not on the per-evaluation path and is
  left as is. Two rows moved for reasons that have nothing to do with
  reductions and are recorded because this is their first H200
  measurement: the RHS evaluation and the ghost fill went from 7.0 and
  5.3 ms to 4.6 and 2.8 ms, which is the ghost-fill work under
  [What the ghost fill costs](#what-the-ghost-fill-costs) arriving on
  the device, and the host `firing_boxes` went from 88 to 21 ms, which
  is the serial-workgroup finding above. The M6 table stays as the M6
  measurement.
- **MPI:** the sorted Morton curve is split into contiguous per-rank
  ranges. Ghost exchange communicates face/edge/corner cell data between
  ranks; a transfer is evaluated on the owner of its **source** — the sender
  computes — so a restriction runs on the fine side and a prolongation
  on the coarse side (see [Distributed meshes](#distributed-meshes)).
  Regridding rebuilds and repartitions the curve. With a global `dt` and
  uniform blocks every block costs the same, so partitioning by equal
  block counts along the curve is already load-balanced. The exchange is
  layout-generic before MPI exists, so ghost
  fill, interface restriction and regrid transfer for every centering
  are distributed by one design. CUDA-aware MPI
  for GPU+MPI.

### The CPU backend

TreeAMR requires KernelAbstractions 0.10, whose CPU backend is PoCL:
`KernelAbstractions.CPU` is `POCLBackend`, a kernel is compiled by
GPUCompiler to SPIR-V and run by PoCL's host-kernel path on Julia's
default thread pool, and a launch's workgroups are split over the
threads by ThreadTeams. KernelAbstractions 0.9's CPU backend, which ran a
kernel as plain Julia and had a static schedule, is gone; why the port
went this way, and what it measured, is M18 in `PLAN.md` and
[HISTORY.md](HISTORY.md#m18--kernelabstractions-010).

- **Every function a kernel calls is device code, on the CPU too.** A
  coordinate function, a boundary hook, a fold's reducing function, a
  firing criterion and a `map_blocks!` kernel must compile under
  GPUCompiler: no reduction over a range (`sum(f, 1:D)` recurses; reduce
  over `ntuple(f, Val(length(x)))`), no capture of a non-bits value (a
  `Forest`, an `Array`, a `Symbol`, a boxed variable), no allocation, no
  task state such as `threadid`. An array a function needs is passed in
  a callable struct with `Adapt.@adapt_structure`; a closure's captured
  array is not adapted. The [migration note](docs/src/migration04.md)
  lists this for applications; the suite's `fill_on_host!`
  (`test/helpers/state.jl`) fills from host state for the tests that
  need it. And a kernel's `sin` or `exp` is the device's library, PoCL's
  on the CPU, which may round differently from Julia's: a value formed in
  a kernel agrees with the host's to rounding, arithmetic alone bit for
  bit.
- **A launch that calls an application's function has whole workgroups,
  whose size follows from one block's shape.** On Linux PoCL (measured
  on x86-64; its build does the same on aarch64, and not on macOS)
  replaces the `cos`, `sin`, `exp`, … of a vectorized kernel by a vector
  library's (SLEEF's, `_ZGVdN4v_cos`), whose last bit is not the scalar
  one's, so a value depends on whether the kernel that computed it was
  vectorized. That is decided per compilation, and there are several per
  kernel: one per workgroup size, and per size a bounds-checked one for
  partial workgroups beside the unchecked one, where the first launch that
  has a partial workgroup runs checked throughout (`KA.split_launch`).
  PoCL's default workgroup follows the thread count and the number of
  work-items. So a hook's first fill in a process differed from every later
  one by an ulp, and its fills at four threads from those at one, two and
  eight (Zen 5; [HISTORY.md](HISTORY.md#m18--kernelabstractions-010) has
  the experiment). The boundary hooks, `fill_by_coordinates!`,
  `map_blocks!`, `block_fold` and `firing_boxes` therefore launch through
  `launch_by_owner!`, whose workgroup is a slab that *divides* the block or
  the hook's region (`owner_workgroup`): the same size in every launch of
  that shape, never a partial one, and never one that ends in two rows
  (below). The kernels that only copy, add and multiply give the same bits in every variant, PoCL contracting nothing,
  and keep the larger slab (`whole = false`) or PoCL's own workgroup.
  *The cost* (Zen 5, 512 blocks, pinned, 1 to 96 threads): none for a
  ghost fill with a hook (within 1 %), `fill_by_coordinates!` or blocks of
  `16³` points; on `17³`, whose slab is 17 work-items rather than 51, a
  seven-point stencil takes 2 to 22 % longer, under 1 % of the ghost fill
  beside it. A block whose first extent is a prime over the cap of 64 would
  run in single work-items.
  *What it does not cover:* the same function called by two different
  kernels, or by one kernel over regions of different shapes, may differ in
  the last bit; and so may an atlas's map, whose launches run over a list
  of points that follows the rank and the caller, not a block's shape.
  Both would need PoCL's scalar and vector functions to agree
  **(open)**.
- **No such workgroup's last extent over 1 is 2.** In that shape PoCL
  does not finish compiling a heavy kernel: TreeGRRMHD's initial state
  from a tabulated equation of state (`cell_average_kernel!` with DD2)
  was still compiling at the end of a two-hour job on `20³` blocks in
  slabs of `20×2`, nearly all of the time in one function of LLVM's SLP
  vectorizer (`BoUpSLP::isGatherShuffledSingleRegisterEntry`), and takes
  2 to 3 minutes in every other shape tried. It is the shape and not the
  size: on Zen 2, `2×1`, `1×2`, `2×2`, `10×2`, `16×2`, `20×2`, `32×2`,
  `20×1×2`, `10×2×2` and `2×10×2` do not finish; `1`, `20×1`, `32×1`,
  `12×3`, `16×4`, `10×5`, `20×4` do, and so does an extent of 2 before a
  longer one (`2×20`, `4×2×4`, `2×2×10`). With the SLP vectorizer off
  `20×2` compiles, in 6 minutes; PoCL's unrolling limit and a vector
  width of 1 change nothing. So `owner_workgroup` takes one row where
  two are the most that fit and divide: `20×1` for `20³`, `32×1` for
  `32³`. The reason inside PoCL is presumably that a loop of two
  iterations leaves two copies of the kernel's body side by side
  **(open)**. The package's own light kernels (`whole = false`) are not
  held to it. *The cost*, one row over two in a seven-point stencil of
  two variables on 512 blocks (Zen 2, pinned): on `20³` points 16, 0 and
  21 % at 1, 8 and 64 threads, on `24³` 13, 0 and 20 %, on `32³` 8, 0
  and 1 %.
- **Launch by owner: a block per workgroup.** `launch_by_owner!` on the
  CPU is one launch whose workgroup is the block, or its leading slab
  where the block is over the kernel's cap (`launch_by_slab!`,
  `owner_workgroup`). PoCL splits a launch's workgroups as
  `threadchunks` splits blocks (`divrem`, the remainder to the first
  threads, workgroup `k`'s chunk starting on the pool's `k`-th thread),
  so a block runs on its owner; a long launch lets idle threads steal
  from the others, which nothing turns off. PoCL's cap is the kernel's
  own (4096 work-items for most, 3874 for the lattice kernel
  bounds-checked), which KernelAbstractions gives only through internal
  functions, so a launch it refuses is made again with half the
  work-items and the cap that worked is kept by kernel type, read without
  a lock. Below PoCL's cap, TreeAMR's own caps every such workgroup at 64
  work-items (`CPU_WORKGROUP_CAP`, `TREEAMR_CPU_WORKGROUP` at load time):
  TreeGRRMHD's stage solve (`ohm_kernel!`) crashed PoCL rather than being
  refused, in slabs of 128 under the 166 PoCL reports for it, which 64
  work-items stop; a cap from PoCL's figures would not. **(open)** Why is
  not known: PoCL runs a workgroup's work-items on the thread's stack,
  and its estimate of their private memory, which KernelAbstractions sizes
  by, may miss what such a kernel spills. The cap costs
  nothing measurable: on Symmetry at 64 threads, pinned, caps of 4096,
  1024, 256 and 64 agree to noise in `bench/threads.jl` (512 blocks of
  `16³`, the right-hand side 11.2–11.9 ms), `bench/rhs.jl` (variant `a`
  12.0–12.3 ms), `bench/copies.jl` and `bench/fold.jl` (the fused fold
  32–39 ms, no trend). The alternative M18 measured, a `@threads :static` loop
  launching each owner's range, is rejected: it ran slower at 64 threads
  on the right-hand sides and folds (`bench/rhs.jl` 14.2 ms against 12.4
  for variant `a`, the fused fold 283 ms against 28), and a ranged
  ndrange counts `@index(Global, Linear)` from its own start.
- **The fill by owner.** `run_phase!` runs each owner's share of every
  group from `owner_foreach`, a `@threads :static` loop over
  `threadchunks`, inside whose threaded region a launch runs on the
  launching task alone, with PoCL's own workgroup. At
  TreeGeneralizedHarmonic's sizes (20 variables, 512 blocks of `16³`, 64
  threads) that fill takes 24.7 ms against 0.9's 26.7, and `unify!` 0.6
  against 5.8. **(open)** With light kernels at full occupancy it does
  not hold: PoCL keeps one host kernel per kernel, for the last workgroup
  size, and any other size takes the kernel's lock (`host_kernel_slow` in
  KernelAbstractions' `src/pocl/compiler/execution.jl`), and PoCL's
  default workgroup follows each launch's item count, which differs by
  thread. In `bench/threads.jl` (one or two variables, 960 blocks of
  `16³`) the fill takes 0.10's 4.0–5.3 ms against 0.9's 4.0 at 48 threads
  but 10–15 ms against 3.7–4.7 from 56 threads on (perf: half the cycles
  waiting on that lock, 200k context switches against 40k; 4.6 ms with
  the collector off). A workgroup that depends on the transfer's shape
  only removed that (5.8 ms at 64 threads) but cost a third at every
  thread count and at the realistic sizes (36 ms), and packing several
  transfers into one made it worse (17 ms; a thread's share of a group
  is mostly a partial workgroup, which runs bounds-checked); so the fill
  keeps PoCL's workgroup. The fix is upstream, a lock-free lookup of
  every cached size
  ([JuliaGPU/KernelAbstractions.jl#1020](https://github.com/JuliaGPU/KernelAbstractions.jl/issues/1020)).
- **Point kernels take PoCL's own workgroup** (`pointkernel`): it splits
  a launch into about one workgroup per thread and runs a short launch on
  the calling task, which is what 0.9's sizing by hand did (M11).
- **Measured** (Symmetry, 2× EPYC 7532, pinned, `bench/threads.jl` at
  512 blocks of `16³`, seconds per call, 0.9 against 0.10 before the
  per-transfer workgroup): the right-hand side 0.208/0.151 at one
  thread, 0.0083/0.0070 at 32, 0.0060/0.0061 at 48; at TreeGeneralizedHarmonic's
  sizes (20 variables, `G = 3`) and 64 threads, `bench/rhs.jl`'s
  variants 24–37 ms against 11–12 and `unify!` 14.5 ms against 1.5. The
  compile time of `bench/firstcall.jl` is 4 % more in all (14.86 s
  against 14.31), TreeAMR's own the same, the fill's first call faster
  (2.34 s against 3.31). The shaped copy launch on the CPU and the
  fold's one lane a block, chosen on 0.9's CPU backend, hold under PoCL
  against the device's forms by wide margins ("The copy kernels on a
  device", "Folds over points").
- **Without PoCL: a demonstration.** `bench/julia_kernels.jl` runs every
  kernel as a plain Julia loop on Julia's threads, a block on its owner's,
  by overriding KernelAbstractions' CPU launch; TreeAMR's code is the
  same. PoCL stays a dependency, since KernelAbstractions 0.10 has it as
  one, and is not called. Against PoCL (Symmetry, 2× EPYC 7532, pinned,
  `bench/threads.jl` at 960 blocks of `16³`, two variables, milliseconds,
  the better of two runs, `jobs/julia-kernels.toml`):

  | | 1 thread | 8 | 32 | 64 |
  |---|---|---|---|---|
  | right-hand side, PoCL | 112.6 | 24.5 | 6.1 | 11.2 |
  | right-hand side, Julia | 165.9 | 29.0 | 7.3 | 4.5 |
  | its ghost fill, PoCL | 88.3 | 15.4 | 4.9 | 14.5 |
  | its ghost fill, Julia | 125.5 | 19.8 | 6.0 | 3.4 |

  So the loops cost 18 to 47 % on the right-hand side up to 32 threads,
  and at 64 are 2.5 times as fast, where PoCL's fill of light kernels
  waits for a lock (above); that is not measured at a real application's
  20 variables **(open)**. Nothing of it is in the package: as a backend
  type of its own it is
  [#86](https://github.com/eschnett/TreeAMR.jl/issues/86) **(open)**.

### Distributed meshes

M7 runs one forest over several
processes. It came after M8 and M10 on purpose: every centering, the
interface restriction and the mirrored transfers at reflecting faces
are now entries of one schedule, so distributing the schedule
distributes all of them at once. The claim extends the one
[Parallelism](#parallelism) makes for threads. The leaf array, the
schedule, the state vector gathered in curve order, and every max, min
and integer reduction are bit-identical to a serial run at any rank
count. A floating-point sum is reproducible to roundoff across rank
counts, and at one rank it is exactly the serial value.

**What is replicated and what is distributed**. Every rank holds the whole forest, `forest.leaves` included, and
only field data are distributed.

- *Why it is affordable.* A leaf is a key of about 20 bytes in 3D (see
  "Key encoding" under [Tree structure](#tree-structure)), so 10⁵
  leaves are 2 MB per rank. Everything that reads the whole leaf
  array — the neighbor search, the buffered flags, mark completion,
  balance — runs at regrid frequency, `O(nleaves)` per rank. AMReX
  replicates its `BoxArray` and `DistributionMapping` the same way, and
  Parthenon, after Athena++, its block tree.
- *What the alternative costs.* p4est distributes the forest, and then
  balance and neighbor search are themselves parallel algorithms with
  a ghost layer of the tree. That is the hard part of p4est, and it
  buys memory a mesh of up to some 10⁶ leaves does not need.
- *What it buys.* Every tree query stays a local call: the schedule
  build, `locate_point` and the regrid's classification of new leaves
  send no messages. The same arithmetic on the same leaves gives every
  rank the same answer, and the message layouts below rely on that.

What replication costs at thousands of ranks, measured in one process
at up to 180224 leaves: the schedule build stays flat at a fixed
number of blocks per rank; each rank searches the buffer from its own
sources and classifies only the new leaves it needs, and a rank's
regrid stayed at its 1408-leaf cost up to 180224 leaves. On Symmetry,
at up to 32 ranks on four nodes the schedule build and the refining
regrid are flat from 2 ranks on, and `bench/replicated.jl` on a rank's
domain reproduces the flat regrid to 180224 leaves; the replicated
completion after the buffer, 20 ms there when every block is a source,
is what still grows.

**The communicator layer** (MPI a weak dependency). A file, `src/communicator.jl`, sits after `device.jl`
in the layer order.

- It defines an abstract `Communicator` and the default
  `SerialCommunicator`, rank 0 of 1, which sends nothing.
- The package talks to it through a few verbs: `commrank`,
  `commsize`, `allgather` of one `isbits` value, `allgatherv` of a
  vector of them, `alltoallv`, and nonblocking `isend` / `irecv` with
  `waitall` over flat buffers. Two more,
  `commnodes`, the number of shared-memory nodes, and `bcast` of one
  rank's vector, serve the checkpoints
  ([Checkpoints over MPI](#checkpoints-over-mpi)).
- The first four are `public`, with `Communicator` and
  `SerialCommunicator`, and `communicator(forest)` and
  `communicator(fs)` return the forest's communicator (TreeGRRMHD's
  AMR-13). An application combines host values of its own over the
  ranks with them — a diagnostic's sum, a decision from the clock or the
  file system that gates a collective call — where TreeHydro and
  TreeGeneralizedHarmonic each called the internals qualified, around
  helpers of their own. They are not exported, since `allgather` and
  `commsize` are generic names to put into every `using TreeAMR`
  namespace. The rest stay internal for a reason: they travel on the
  package's own duplicate of the communicator, where collectives are
  matched in call order, which every rank keeps, but a point-to-point
  message an application sent could match one of the package's.
  `allgatherv` refuses a vector whose elements are not `isbits` on every
  communicator, the serial one included, so that what would fail over
  MPI fails serially too. A rank-order fold over the ranks
  (TreeHydro's `rank_reduce`) and an agreed refusal (its
  `agree_refusal`) were proposed beside them and are left to the
  applications **(open)**: the first would be `combine_blocks`'s fold
  made public, the second a public form of the agreement the forest
  digest serves.
- Every verb has a serial method, so `src/` never branches on whether
  MPI is there. A serial run takes the distributed code path with every
  message empty, and the existing suite is its test.
- The MPI methods live in a package extension, `TreeAMRMPIExt`,
  triggered by MPI.jl: an application that
  never runs distributed does not load MPI. It adds `MPICommunicator`,
  which holds a duplicate of the application's communicator (below),
  so that TreeAMR's messages can never match the application's.
- An application writes `Forest(…; comm = MPI.COMM_WORLD)`, and
  `communicator(::MPI.Comm)` converts it.

Three details follow from this:

- *One duplicate per application communicator.* `Comm_dup` is
  collective, and so is `Comm_free`, which therefore cannot run from a
  finalizer, since a finalizer runs at a different moment on each rank.
  `communicator` caches the duplicate per communicator it is given, so
  a test that builds a thousand forests over `COMM_WORLD` holds one
  duplicate and not a thousand. MPICH_jll 5.0.2 gives a process 2046
  duplicates and then fails (measured 2026-10-01, on Julia 1.11 and
  1.13). MPI.jl's own `Comm_dup` attaches a finalizer that
  frees the duplicate, so the extension calls `MPI_Comm_dup` through
  `MPI.API` and attaches none. The cache is keyed by the handle; since
  MPI may reuse a handle once the application frees its communicator, a
  hit is used only while `MPI_Comm_compare` still finds the duplicate
  `CONGRUENT` with the communicator passed — a local call whose answer
  is the same on every rank of the group.
- *MPI is called from the calling task only*, never inside a threaded
  loop or a kernel. A Julia task may still migrate between OS threads
  between two calls, so the extension requires
  `MPI_THREAD_SERIALIZED` or better — `MPI.Init()`'s default — and
  refuses a communicator initialized with less, saying why.
- *Why the field is abstract.* `Forest` has `comm::Communicator`,
  abstract-typed, so `Forest{D,T}` keeps its two parameters and every
  `FieldSet{…}` and `GhostSchedule{…}` signature downstream is
  unchanged. The price is a dynamic dispatch per verb: a few per ghost
  fill, and none in a kernel.

**Every forest mutation is collective.** `refine!`, `coarsen!`,
`balance!`, `regrid!` and the constructors are called on every rank
with the same arguments. Every host pass in `src/` is a deterministic
function of its inputs — the thread-count invariant under
[Parallelism](#parallelism) — so the calls produce the same forest
everywhere without a message. Checking that at every call would cost a
collective each, so the operations that would go wrong silently on a
diverged forest check it instead: `GhostSchedule`, `UnifySchedule`
and `regrid!` `allgather` a digest of the forest — its generation,
`nleaves` and a fold of the leaves' hashes (below). A forest whose digest differs between ranks is
refused, naming the ranks and saying that every forest mutation is
collective. At regrid frequency that is one `O(nleaves)` pass and one
collective.

- *Not `hash(forest.leaves)`.* Base's hash of a long vector samples its
  elements rather than reading them all: on Julia 1.11 and 1.13 alike,
  zeroing element 50001 of `collect(1:100_000)` leaves the hash
  unchanged (checked). So the digest folds `hash(key, h)` over every
  leaf.
- *It carries the brick and the layout too.* The brick (roots, `N`,
  the kinds of the faces, the extents) is hashed through its
  printed form. Beside it goes a hash of the layout the schedule is
  built for — the ghost widths, the centering, the operator family and
  orders, the element type and the backend's name — since a rank that
  built its stencils for other operators would deliver wrong ghosts as
  silently as a diverged forest. Every hash is of integers and strings,
  never of a `Symbol` or an object identity, which differ between
  processes. A layout that differs is refused with a reason of its own.
- *A refusal on some ranks is a refusal on all.* A schedule's argument
  checks run before the gather; a rank whose checks refuse sets a flag
  in its digest instead of throwing at once, and after the gather it
  throws its own error while every other rank throws one naming the
  ranks that refused. Without that, one rank's `ArgumentError` would
  leave the others waiting in the gather, or in their first exchange.
  Only `ArgumentError`s are agreed this way; anything else is a bug and
  is rethrown at once. `regrid!`'s checks run
  through the same gather, and the `DimensionMismatch` it raises
  serially for a flag vector of the wrong length is agreed too, so that
  error keeps its type on the rank that raised it.
- *Serially nothing is gathered*: a forest over one rank skips the
  digest and its `O(nleaves)` pass, so a serial build is unchanged.
- *The verdict is the same on every rank* because it is computed from
  the same gathered digests: the message names rank 0's forest and the
  ranks that differ from it, whichever rank prints it.

**The partition**. Rank `r` owns the contiguous leaf range
`blockrange(forest)`, an equal-count split of `1:nleaves(forest)` over
`commsize`. The arithmetic is `threadchunks`'s — `divrem`, the
remainder to the first ranks — and both are written over one shared
helper. The rank split and the thread split under it are then the same
contiguous Morton ranges one level apart, as "Where the 64-thread
efficiency goes" anticipated. Equal counts balance the load because
every block costs the same under a global `dt` (the MPI bullet above).
The one imbalance is ghost work concentrating at level boundaries,
noted under "What one process loses", and across ranks the prolongation
work of a nested mesh, whose balance is open (see "Balancing
prolongation over ranks" under "Performance work left for later",
below). Another split would change more than the helper: `blockrange`
and `leafowner` go through it, but the regrid's old and new owners
(`regrid.jl`) and the routing of point interpolation (`interpolate.jl`)
call `equalsplit` and `equalsplit_part` themselves, and so do the
checkpoints for the owners of a checkpoint's blocks; and a split that is
not one range per rank changes every site that turns a local block into
a leaf by an offset.

- **Block index `b` becomes local, everywhere.** `nblocks(fs)` is the
  rank's count, the last axis of `fs.work`, and `blockkey(fs, b)` is
  `forest.leaves[first(blockrange(forest)) + b - 1]`. The state
  vector, `statelength`, `block_spacings`, `block_origins`, the flags
  of `flag_blocks` and the values of `block_mapreduce` and
  `firing_boxes` are all per local block.
- **Tree queries stay global.** `nleaves(forest)` is the global count,
  and `find_leaf`, `locate_point` and `neighbor_keys` answer in global
  leaf indices, since they are about the forest and not about a field
  set.
- **No API break.** Serially local and global coincide, so nothing
  downstream changes and no 0.2 is needed. What becomes wrong only
  under MPI is code that sizes a per-block array by `nleaves`, or
  indexes `forest.leaves` by a block index. The docstrings say "local
  block".
- **Ranks without blocks are allowed.** Such a rank takes part in every
  collective, enters no exchange stage, and contributes nothing to a
  reduction (below). Every launch guards an empty `ndrange`. Empty
  ranks occur whenever ranks outnumber leaves, which a coarse initial
  mesh on many ranks does for a while, and the workload tests one.


The workload has a case, `E2`, with the same reach
  at three ranks: two leaves against a wall and outer faces, through
  both all-variables forms, the wave equation, the interface
  restriction, interpolation, regrids that give the empty rank blocks
  and take them away, and the initial-data cycle (its checkpoint is
  `checkpoint_mpi_workload.jl`'s).

- **What an application must make global itself.** `block_mapreduce`
  stays local by design, so a value an application combines from it —
  TreeHydro's CFL signal speed, TreeWave's per-variable refinement
  scale — becomes a per-rank value under MPI. A `dt` that differs
  between ranks desynchronizes the run, and a rank-dependent scale
  makes the mesh depend on the rank count. Such a value goes through
  `mesh_mapreduce`. So does an adaptive integrator's error norm: it has
  to be a global one (`volume_weighted_norm`, the open `internalnorm`
  question), or each rank chooses its own step.

**The exchange: the sender computes**. A
transfer whose source and target blocks live on different ranks is
evaluated on the source's rank, into a packed buffer, which is sent.
The target's rank only copies it into place. Three reasons:

- *The source rank has everything the transfer reads*, including the
  source's own ghost layers, which a prolongation reads (in phase 2,
  and in the regrid from a parent). Evaluated on the receiver, the
  transfer would need those ghosts shipped too, as a second and wider
  exchange.
- *The message is the transfer's target box.* A restriction's source
  footprint is `2^D` times its target and more, so sending the result
  is much smaller. For a prolongation the footprint is the smaller of
  the two, but not by much: in 3D at `N = 16`, `G = 2` and order 4, a
  fine face slab is 512 points and the coarse footprint it is computed
  from about 480, and on the downstream's nested mesh (`G = 3`, order 6)
  a message's stencils read 0.55–0.70 coarse points per fine point it
  carries (see "Receiver-side prolongation" under "Performance work
  left for later").
- *The receiver needs nothing but a layout*: no stencils, no second
  schedule, no knowledge of the source's ghosts. Unpacking is a copy.

**Building the distributed schedule.** Each rank runs the existing
`block_sources!` for its own targets, as today, and also for the
*candidate remote targets*: the remote leaves that touch one of its
own, i.e. the union of `neighbor_keys` over all directions `δ` around
its leaves.

- *The candidates are complete.* Adjacency is mutually discoverable
  (`neighbor_keys`' docstring): a target that takes data from a local
  block is found from that block across some direction, if not
  necessarily the opposite one.
- *Mirrored transfers need nothing extra.* A mirrored transfer's source
  is found across `δ′` from the target, so it is a neighbor or the
  target itself. A self-transfer — a block's reflection into its own
  ghosts, stage P's projection of its wall plane — is always local.
- *Three classes.* A *local* transfer has target and source on this
  rank; it is today's group, run as today. A *recv* transfer has a
  local target and a remote source, and becomes an unpack. A *send*
  transfer has a remote target and a local source, and becomes a pack.
- *What is checked.* The union over ranks of the local, recv and send
  transfers is the serial schedule's transfer set exactly; that is
  what the tests check.
- *Cost.* The build is `O(local + halo)` per rank, the halo being the
  remote neighbors. The digest check above is the one `O(nleaves)`
  pass.

**Stages.** The serial fill is ordered by its phases because a later
phase reads what an earlier one wrote: copies and restrictions, then
the hook, then prolongations by target level, coarsest first. Each such
ordering point becomes a *stage*, and a stage completes on a rank
before the next one starts there:

- stage 0 (M22), for a layout with a vertex-like dimension, is one
  stage, tag 0, before phase 1, with stage W, which has no messages,
  before it; `unify!` on a state runs the same transfers as a stage of
  its own (`stateunify`), with the same tag, never at once with a fill;
- phase 1 is one stage. The boundary hook then runs locally, on each
  rank's own blocks, after that stage's unpacks — exactly where it runs
  today;
- phase 2 is one stage per target level, ascending, and consecutive
  levels that do not depend on each other run as one *group* of stages
  (see "Levels that do not depend on each other run together" under
  [Ghost filling](#ghost-filling));
- `unify!` with a `UnifySchedule` is stage 0 alone, one stage, tag 0:
  every secondary is written once, from a primary no transfer of the
  stage writes (M22 step 3; the interface restriction it replaced ran
  one stage per face dimension);
- the regrid transfer is one stage.

A stage runs in five steps:

1. post an `irecv` per peer into the stage's receive buffer;
2. pack every send transfer, then synchronize the backend;
3. `isend` per peer;
4. run the local groups, which overlap the messages in flight;
5. `waitall` on the receives, then unpack.

The sends are waited on at the end of the call, before any buffer is
reused. `run_stages!` in `ghosts.jl` runs these five steps through the
communicator verbs, for one stage or a group of them. A stage without
messages is the serial phase, the same launch and the same barrier.
Within a stage, nothing a pack or a local group reads is written by an
unpack:

- phase 1 reads interiors and writes ghosts;
- a level-`ℓ` stage reads level-`ℓ − 1` sources and their ghosts, and
  writes level-`ℓ` ghosts;
- an interface stage reads fine-side planes and writes coarse-side
  ones. A block that is both, at different faces, plays the two roles
  on different planes.

So the order inside a stage is free, as the order inside a serial
phase is, and only the stage boundaries carry the serial ordering.

A group of stages (`run_stages!`) takes each of the five steps for all
of its stages before the next: every stage's receives, every stage's
packs and one synchronization, every stage's sends, the local groups of
all of them as one phase, and the unpacks once every receive is in;
then the relative hook's regions of each stage, in level order. Each
stage keeps its tag, its buffers and its host mirrors, so its messages
are the ones it sends alone. The same argument covers the group: its
levels write ghosts of blocks at different levels, so the one phase
writes each point once, and the dependency check is exactly that no
pack or local group of the group reads a point another of its stages
writes, an unpack's or a hook region's included. So the order inside a
group is free too.

One driver runs a group and a single stage alike, `run_stages!(…,
stages, range, locals, …)`, every fill's stage included: phase 1, the
interface stages, a rotation pair's and the regrid's are each the group
of one. The group's local groups come in as the `Vector` a stage holds,
its own for a stage alone and for a group the concatenation of its
stages', made once with the schedule (`GhostSchedule`'s `grouplocals`).
The fill's call tree is compiled per field-set type, and a second
driver, or an iterator over the stages' locals handed to `run_phase!`,
is a second copy of it; the message steps are functions of their own
(`send_stages!`, `receive_stages!`), each specialized on what it reads,
and the call's `sends`, `nothing` or a `Vector{Any}`, is not specialized
on at all (`@nospecializeinfer`). "What the stage groups and the
one-tap nest cost to compile" under [The copy kernels on a
device](#the-copy-kernels-on-a-device) has what the copies cost.

**Deadlock freedom and message matching.** Messages are nonblocking
and matched by peer and tag, and the tag names the stage: phase 1, the
target level, the face dimension, the regrid, or the ghosts interpolated
across a glue (M20), whose round runs between phase 1 and phase 2 and
waits for its own sends. A rank enters only the
stages in which it has a message or a local group. A skipped stage
cannot be confused with another, since its tag is its own.

- *Progress, by induction on the stage.* Suppose every rank has
  completed the stages before `k`. A pack reads only what those stages
  completed locally, so every rank can pack and post its stage-`k`
  sends without waiting for anyone. Then every stage-`k` receive has
  its send posted, and the `waitall` returns.
- *Groups of stages, by induction on the level.* A group posts all
  its stages' sends before it waits for any of their receives, so a
  rank posts its level-`ℓ` sends having waited only for phase 1 and the
  levels below `ℓ`, grouped or not. Suppose every receive of those
  completes, on every rank. Then every rank posts its level-`ℓ` sends,
  and every level-`ℓ` receive completes; a group's one wait returns
  once each of its levels' receives has, level by level. Phase 1
  starts the induction, as above. Ranks may group differently, since a
  message's tag and layout are its stage's and not its group's, and a
  receive is matched alike whether it was posted early, with its group,
  or late, alone.
- *Across calls*, MPI's non-overtaking rule — two messages from one
  sender with one tag arrive in the order they were sent — matches each
  fill's message to the same fill's receive, provided every rank makes
  the collective calls in the same order. That is the contract, and it
  implies one more rule: two exchanges over one forest must not run
  concurrently from two tasks.

**Buffer layout.** Each stage has one send buffer and one receive
buffer, each divided into one contiguous segment per peer.

- Within a segment the transfers are ordered by `GroupKey` (under a
  total order over its fields), then by global target leaf, then by
  global source leaf. Each transfer occupies its target box times
  `nvars`, in the kernel's index order.
- Both ends derive this order from the replicated forest, the sender
  from its send list and the receiver from its recv list, which hold
  the same transfers. So no layout descriptor is ever exchanged; only
  the stage's data move.
- Phase 1's groups come out of a `Dict` today, in an order that does
  not matter there. The remote groups are sorted explicitly, since for
  them it does.
- The tests check that rank `r`'s send layout to `s` is `s`'s receive
  layout from `r`.

**Pack and unpack are transfers.** Both go through `transfer_kernel!`,
which keeps "one kernel for every transfer" true.

- *The packed buffer is a kernel argument.* It is passed in place of
  the working array as a small `NamedTuple` — the flat buffer and each
  transfer's offset into it — which KernelAbstractions adapts to a
  device without a new dependency. The kernel's
  tuple has a third field, `dims`, the target box times `nvars`, since
  a slot's linear index needs the box's shape. The offsets are stored
  in points, not elements, and multiplied by `nvars` when the buffer is
  addressed, because a schedule belongs to a layout and serves field
  sets of any variable count. A driver passes `(buf, offsets)`, and
  `run_group!` adds the group's `dims`. The "block" index the kernel
  hands the accessor is the slot.
- *Three accessor methods, not two.* The kernel reaches `dest` and
  `src` through a load, a store and the element type that
  `stencil_sum` starts its accumulator from, `zero(eltype(src))` today.
  `eltype` of a `NamedTuple` is not the buffer's, so it needs a method
  of its own. Each accessor has a method for an array, today's indexing
  unchanged, and one for a packed buffer.
- *Groups.* A pack group is a send group whose target is a buffer
  slot. An unpack group is a width-1, weight-1 transfer from a buffer
  slot into the recv target.
- *Ownership.* Pack groups are sorted by source block and run by the
  owner of the source block. Unpack groups run by the owner of the
  target, as every group does today. On the CPU, `run_phase!`'s
  bisection is then over whichever block list says who owns the
  transfer.
- **The factor path writes `+0`.** A transfer with a factor (a parity
  sign, a turn's sign, stage P's projection) writes `acc · f + 0`
  (`scaled`): a factor of `−1` or `0` applied to `+0`, or to a value of
  the other sign, would give `−0`, whose sign depends on the data's
  history, and a second fill would differ from the first in the sign of
  zeros. `x + 0` is `+0` for `x = ±0` and `x` otherwise, NaN included,
  and IEEE forbids folding it away, so it costs one add on that path
  only, and no fill writes `−0` through a factor.
- **The parity factor is applied when unpacking**. An unpack goes
  through the kernel's sum, `0 + 1·x`, the identity on every value a
  stencil sum produces, since the sum starts at `+0`. A pack computes
  the unscaled sum, and the unpack group carries the mirrored group's
  column, `mapcol`, whose factor it applies, so the value written is
  `scaled(0 + 1·acc) ==
  scaled(acc)`, bit for bit what the serial kernel writes. The round
  trip test checks this bitwise, `Float32x2` included, for which it also
  needs `0 + 1·x` to be the identity on normalized limbs: it maps `(−0,
  −0)` to `(+0, +0)`, but it held on every value a pack produced in the
  round trip, which is a check over the tested cases and not a proof.
  (Before the factor path wrote `+0`, this placement was also what kept
  a mirrored zero's `−0`; HISTORY.md, M22 step 6, has why that went.)
- **Why the ghosts are bit-identical.** Every ghost is written once, by
  the same kernel, from the same source values and the same stencil,
  summed in the same order as in the serial fill — a pack keeps the
  serial stencil's one-tap rows (`single`), so it skips the same zero
  weights; the unpack adds an identity. So the ghosts are bit-identical
  to serial for any partition, and so is everything computed from
  them. It is the argument the thread invariant rests on, with a rank
  boundary in place of a thread boundary. It needs the transfer
  arithmetic not to depend on the destination type: no `@fastmath` or
  `@simd` reassociation in `transfer_kernel!`. That holds today, since "What the ghost fill
  costs" fixed its summation order.

**MPI+GPU.** The pack and receive buffers live on the field set's
backend and are allocated once per schedule and variable count, on
first use, for the reason the offsets are in points. They go to MPI
directly when the communicator is device-aware (below). Otherwise they
are staged through host buffers of the same layout, which is the path
Metal always takes and the one the suite tests. The synchronization
after the pack is what makes a device buffer safe to send. A new device
buffer is synchronized once, when it is made (`new_stagebuffer`,
`glue_buffers!`, `mean_buffers!`), and that is what makes it safe to
receive into: its allocation and zeroing are queued on the backend's
stream, the receives are posted before the pack's synchronization, and
MPI writes a message that has already arrived outside the stream, so a
zeroing still queued would land on it. Through host mirrors the device
buffer is written by a copy ordered after the zeroing, which is why only
the direct path can meet it ([HISTORY.md](HISTORY.md#distributed-meshes),
*The receive into a new device buffer*).
`MPI.has_cuda()` asks only Open MPI (and answers `true` for IBM
Spectrum MPI); for any MPICH it is `false` unless the environment
variable `JULIA_MPI_HAS_CUDA` says otherwise (MPI.jl 0.20.27's
`environment.jl`). The MPI on Symmetry's H200 nodes is CUDA-aware:
HPC-X 2.20's Open MPI 4.1.7, for which `MPI.has_cuda()` is `true`; both
paths pass there, and the direct one saves the two copies, 0.16–0.2 ms
of a 2.5 ms fill on four H200s. On Frontier's MI250X GCDs the MPI is
Cray MPICH, which reads ROCm device memory with
`MPICH_GPU_SUPPORT_ENABLED=1`; `jobs/mpi-gpu-frontier.toml` runs both
paths there at 2, 4 and 8 ranks, and both pass, the direct one since
a new buffer is synchronized (OLCF job 6160847).

- *Who decides*. The
  caller does, when it converts its communicator:
  `communicator(comm; deviceaware = true)` hands MPI the device buffers,
  and the default, `false`, stages every device message through host
  mirrors. Four reasons. A wrong "yes" is a crash, or silent garbage,
  inside the MPI library, and a wrong "no" costs two copies a message, so
  the safe answer is the default. `MPI.has_cuda()` is not a safe answer:
  it is `false` for every MPICH, CUDA-aware or not, unless an environment
  variable says otherwise, and it is about CUDA only, while the package
  cannot tell, without naming a device package, whether a buffer is a
  `CuArray`, a `ROCArray` or an `MtlArray` — so a `true` from an Open MPI
  built with CUDA would also send a ROCm buffer's device pointer to a
  library that cannot read it. The application knows its backend and its
  MPI, and `deviceaware = MPI.has_cuda()` is one line for it to write on
  CUDA (the docstring shows it). And the setting belongs with the
  communicator, since it is a property of the MPI library: not a keyword
  of `Forest`, which would put it beside the mesh's parameters, and not a
  TreeAMR environment variable or preference, which would be state the
  call does not show and, for a preference, a new dependency.
- *The ranks need not agree.* Staged or not, the bytes on the wire are
  the stage buffer's, so one rank may stage while its peer sends from
  the device. Nothing is gathered for it, and it is not part of the
  layout hash.
- *A verb, not a type test in the driver.* `hoststaging(comm, buffer)`
  is a verb of the communicator layer, and the only one whose
  fallback on the abstract type answers rather than refuses: `true` for anything but a host `Array`.
  The MPI extension answers `false` for a device buffer only when the
  communicator was made device-aware. The CPU's buffers are `Array`s, so
  its path is the direct one whatever the setting, and the serial path
  never asks, since a stage without messages has no buffers. The setting
  is a field of `MPICommunicator` beside the duplicate, and not part of
  it: a device-aware forest and an ordinary one over the same
  communicator share the one cached duplicate.
- *The mirrors* are `Vector`s of the element type with the stage
  buffers' layout, one send and one receive mirror per stage and
  variable count, allocated on first use and kept in the `RemoteStage`
  beside the buffers (a new field, `mirrors`, and a fifth type parameter,
  `HB`), so a staged fill allocates no buffer after its first. They are
  page-locked for the backend through `KernelAbstractions.pagelock!`
  (since KernelAbstractions 0.9.40): CUDA pins them, which lets the copies run at the bus's rate
  rather than through the driver's bounce buffer; the CPU and Metal do
  nothing, Metal's memory being unified. No weak dependency on a device package was needed.
  A regrid stage's buffers and mirrors, and those
  of the schedules rebuilt after a regrid, come from the forest's
  buffer pool, the next bullet, so they are allocated and page-locked
  once rather than at every regrid.
- *The buffer pool* (for the staged
  regrid, which Symmetry measured at 48 ms against 8.7 ms direct).
  Every regrid built its transfer stage afresh, and the schedules an
  application rebuilds after it start without buffers, so every
  distributed regrid allocated and zero-filled the device buffers of
  its own stage and of the next schedule's first fill, and, staged,
  allocated and page-locked their host mirrors. The pool keeps them.
  - *Where it lives.* In the forest, whose leaves every schedule and
    regrid is over and which `run_stages!` already has: a mutable
    `ForestState` holds the generation, which was a `Ref` of its own
    before, and the pool, made on first use. One object for both keeps
    `Forest` the size it was. A ninth field made the schedule build
    allocate 80 and 4816 bytes more in `bench/ghosts.jl` (presumably
    closures that capture a `Forest` by value growing by a word; not
    traced), and with the fold its 392832 and 4656880 are unchanged. A
    serial forest never makes a pool. The cost is the struct's size, as the guess about closures implies,
    not its field count. A ninth field of 16 bytes, `NTuple{2,Int}`,
    added 160 and 4896 bytes, twice the 80 the 8-byte one had added to
    the uniform build; one of 2 bytes, `NTuple{2,Int8}`, fits in the
    padding before `extents` for `D ≤ 4` and adds nothing. So the ninth
    field stays, as two `Int8`s. The same measurement found the other
    half of the guess: a closure that captures a `Forest` copies it,
    and a seam check that read the forest inside `GhostSchedule`'s
    argument closure added 240 bytes, twice `sizeof(Forest{3,Float64})`,
    until it read the pair taken outside it.
    The tenth field, the connectivity `conn` (M17, "A multi-patch
    forest" under [Domain and boundaries](#domain-and-boundaries)), fits
    in no padding: abstract-typed, it is a pointer, and
    `sizeof(Forest{D,Float64})` grows from 88 to 96 bytes at `D = 2` and
    from 120 to 128 at `D = 3`. It is a field all the same, and not part
    of `ForestState`, because it is immutable and the digest must cover
    it, while `ForestState` is the mutable box. Measured with
    `bench/ghosts.jl` at one thread, where the schedule build's
    allocation is deterministic (Apple M3, against the commit before
    it), it adds 128 and 4864 bytes to the uniform and two-level builds
    at `D = 3`, and 112 and 560 at `D = 2` — about what the 8-byte ninth
    field had cost — and it was accepted. `Profile.Allocs` puts the
    difference in the `Forest` copies that closures in the build box
    (`collect_touching_leaves!`'s), an existing boxing, not a new one.
  - *What it hands out.* A *lease* of at least the length asked for, as
    an object of exactly that length over pooled memory, keyed by role
    (buffer or mirror), array type and backend type. A host vector — a
    CPU stage buffer or any mirror — is an `Array` made by `Base.wrap`
    over the pooled `Memory`, so `hoststaging`'s test for an `Array` and
    the MPI extension's contiguous-host-vector check see what they saw
    before; a device buffer is a contiguous `view`, which CUDA and Metal
    (and every GPUArrays backend) return as an array of the parent's own
    type, so the kernels and the device-aware path see a `CuArray` or an
    `MtlArray` as before. A backend whose view is of another type gets
    an ordinary allocation. A pooled mirror is page-locked once, when it
    is allocated.
  - *When a lease comes back.* The regrid stage gives its leases back
    after its sends have been waited on, at the end of the field set's
    transfer. A schedule's leases are reclaimed at the next lease after
    the forest's generation has moved past the one they were taken at,
    or after their holder has been collected: a stale schedule can never
    run again, since every entry point refuses one, and every message of
    the call it last ran in was waited on in that call. Reclaiming also
    deletes the lease from the stale stage's dictionary, so that a stale
    stage asked for its buffers through the internals takes new ones
    rather than memory another stage holds. So no buffer is held by two
    leases, and none is reused while a message is in flight; the
    in-process test checks that the live schedule's buffers and mirrors
    never overlap.
  - *Sizes.* Best fit: the smallest free buffer that is long enough. If
    none is, the smallest free one is dropped and a new one allocated
    with a quarter's headroom, so the number of buffers per key is
    bounded by the most leased at once and their sizes follow the
    largest requests. Nothing shrinks otherwise: what a forest keeps is
    about the buffers of one live schedule plus one regrid stage, free
    between regrids. That is the memory a staged regrid on CUDA would
    otherwise allocate and pin again each time.
  - *Zeros.* A fresh buffer is zero-filled, as before; a reused one holds
    an earlier stage's bytes, which nothing reads, since every element
    of a send buffer is packed and every element of a receive buffer
    received before it is unpacked. The suite's bitwise comparisons
    run through reused buffers.
- *The order of a staged stage*: post the receives into the receive
  mirror; pack and synchronize; copy the send buffer down (`copyto!`
  into an `Array`, which returns once the host holds the data — CUDA.jl
  synchronizes before a download); send from the send mirror; run the
  local groups; wait for the receives; copy the receive mirror up; unpack;
  synchronize. The upload is asynchronous on CUDA from pinned memory, but
  it is queued before the unpack on the backend's queue, and the final
  synchronization completes it before the next call can receive into the
  mirror again. The send mirror is rewritten only by the next call's
  download, after this call's sends have been waited on.
- *The direct path* is the CPU's code with the device buffers' views in
  place of the mirrors'. The extension's buffer check, which accepted any
  contiguous view before — a view of a device array included — now
  accepts host memory only, `Array` or a contiguous view of one, and a
  dense device vector or a contiguous view of one only over a
  device-aware communicator; the refusal names the setting. MPI.jl hands
  a `CuArray` to the library by its device pointer through its own CUDA
  extension.
- *Interpolation* stays as step 5 left it: it goes through the host, at
  analysis cadence, as the checkpoints do.

**Reductions: an allgather of per-rank partials**.
`combine_blocks` in `state.jl` is already the single site where M7's
communication was to go. It folds the local blocks as today,
`mapreduce(identity, op, values)`, then `allgather`s one partial per
rank, which every rank folds in rank order. It is not an
`Allreduce`, for four
reasons:

- *The association is the package's, not the library's.* MPI leaves
  the order in which an `Allreduce` combines floating-point values to
  the implementation and only recommends that it be reproducible, so
  whether every rank receives the same bits, and whether a rerun does,
  is a property of the MPI library. A rank-order fold of gathered
  partials is defined here and is the same on every rank by
  construction, which a `dt` or a norm-driven decision needs.
- *Any `op` and any `isbits` partial work*, with no custom MPI
  operation. Custom operations do not work on this development
  machine: MPI.jl 0.20.27 refuses every user-defined reduction operator
  on non-Intel architectures, a closure and a named function alike,
  unless it is registered statically with `@RegisterOp` (measured
  2026-10-01, Apple M3 Pro). A builtin operation exists only for MPI's
  native types, which `Float32x2` and a tuple partial are not, while
  `MPI.Allgather` of a tuple and of a struct with padding both worked.
- *At one rank the result is exactly the serial one.*
- *It costs what an `Allreduce` of one value costs*: `log P` latency
  steps, plus `P` small values per rank, about 160 KB at 10⁴ ranks for
  a `Float64` with its flag (below).

Three consequences:

- **An empty rank contributes no partial, not `init`.** `init` need
  only satisfy `op(init, init) == init` (the `init` bullet under
  "**Implemented**" above). `init` starts every
  block's fold, so with an associative `op` and `op(init, init) ==
  init`, one more `init` cannot change the result: `max` from 0 over
  negative data is 0 on every rank count. What an empty rank's `init`
  would change is a weighted reduction, since the weight scales a
  block's value and not `init`: `max` from 1 over values below 1,
  weight ½, is ½, and 1 with an empty rank's `init` in the fold. The
  workload checks exactly that, at a rank count with an empty rank.
  Each rank therefore gathers `(hasvalue, value)`, and the fold
  skips the empty ones; `init` is returned only if every rank is empty.
- **What is exact.** Max, min and integer reductions are bit-identical
  across rank counts. A floating-point sum is reproducible to roundoff,
  since each rank's partial is associated differently when the
  partition moves, which the narrowing above permits. Gathering every
  block's partial instead would make sums independent of the rank
  count too, at `nleaves` values per reduction on every rank — the
  price the narrowing declined.
- **What stays as it is.** `volume_weighted_norm` reduces twice (the
  sum and the domain volume), so it costs two collectives; folding both
  into one tuple partial is the obvious change if that ever shows.
  `block_mapreduce` and `firing_boxes` stay local.

**Regridding.** Flagging is local and the decision is replicated.

1. `flag_blocks` and `firing_boxes` iterate the local blocks, and
   `regrid!` takes the local flags. `kept_blocks` answers by local block
   too, from the replicated mask after the glue stencils' reads are
   gathered.
2. Each rank reduces its flags to the canonical mark, `markbox`'s flag
   and box, which is an `isbits` value, and `allgatherv` assembles the
   global vector in curve order. A caller's flag vector may be
   heterogeneous, so it is not gathered as it is.
3. `buffered_flags`, `complete_marks` and `balance!` run replicated,
   `O(nleaves)` per rank, as AMReX and Parthenon do. Every rank arrives
   at the same new leaves, so `regrid!` returns the same `Bool`
   everywhere. `buffered_flags` and `complete_marks` remain public over
   the *global* flag vector, which serially is the only one. The buffer's neighbour search is not replicated. Each
   rank searches from its own sources, and the recruits are gathered in
   a second `allgatherv` and applied on every rank, which gives the
   marks the replicated search gives; the rest of the completion is
   replicated as described.
4. The ghost fill before the transfer is the distributed fill, so a
   parent's ghosts are current on its owner.
5. The transfer is one stage over the new partition. A rank
   classifies only the new leaves it will own and those whose sources
   it owns, from the replicated old and new leaf arrays. The old owner of each source evaluates the transfer —
   a copy, a prolongation from the parent, or one child's share of a
   restriction — into a buffer shaped like that transfer's target box,
   and the new owner unpacks it. Sender computes is what makes this
   simple: the prolongation reads the parent's ghost layers, which only
   the parent's old owner holds.
6. That stage is also the repartitioning: a kept block whose owner
   changes is a copy between ranks. When `k` blocks are added near the
   start of the curve, an equal-count split shifts every later rank's
   boundary, by `k(1 − r/P)` blocks for rank `r`: up to `k` blocks
   moved per rank, `k/2` on average, the same order as the change
   itself.
7. `fs => nothing` reallocates to the new local count and moves
   nothing.

`adapt_to_initial_data!` and `total_mass` follow unchanged: the first
is a loop of collective calls, the second a `mesh_mapreduce`.

- *The canonical mark* is `RegridMark{D}`: the flag, whether the caller
  reported a box (`explicit`, which decides whether a `Keep` is a
  dilation source), and the box as two `NTuple{D,Int32}` corners,
  validated by `markbox` when the mark is made. `buffered_flags` reads
  it through methods of `markflag`, `markbox` and `issource`, so the
  public functions keep taking either caller form, and a gathered
  vector is concretely typed. `regrid!` makes the marks serially too:
  one code path, and a serial regrid measures the same (below).
- *The checks ride the digest gather.* `regrid!`'s argument checks —
  the pairs, each field set's forest and block count, each schedule's
  forest, staleness, ghost width, centering, element type and backend,
  `buffer`'s limits, the flag count and every flag's box — run inside
  `collective_checks`, with a layout hash of what the ranks must also
  agree on: each pair's variable count, ghost width, centering, element
  type, backend and operators, in order, `buffer`, `transfer`, and
  whether there is a hook. A rank that passed other field sets, or the
  same ones in another order, would match its regrid messages — all
  under tag 50 — to the wrong field set's. So one `allgather` of the
  digest carries every refusal, and the flags follow in an
  `allgatherv` only once all ranks have passed. Serially nothing is
  gathered and every refusal keeps its serial type and message.
- *The stage is `remote_stage`'s*.
  `regrid_sources` classifies the new leaves this rank needs once per
  regrid, not once per field set, into a `TransferPairs` under `GroupKey`s
  with direction zero and level 0 — targets new leaves, sources old,
  both global — and `regrid_stage` splits it by the new partition for
  the targets and the old for the sources, builds the local groups and
  calls `remote_stage` with the two owners and ranges. A coarsened
  block's `2^D` restrictions are `2^D` transfers with one target and
  their own sources, so children with different owners are simply
  received from different peers; nothing about them is special. Over
  one rank both ranges are every leaf, nothing is split, and the stage
  is the serial groups with no messages. `run_stages!` has a form
  over a separate `dest` and `src` — the new mesh's array and the old
  one's — which the exchange's form calls with `fs.work` twice.
  `transfer_groups` keeps its signature, as the serial stage's groups,
  for `thread_tests.jl` and `bench/gpu.jl`.
- *The ghost fill's checks stay rank-local*.
  `fill_ghosts!` refuses a stale schedule, a field set over another
  forest, a block count that does not match, another layout or
  backend, each on the rank that sees it, and does not agree. Two
  reasons. Each check is a function of objects the collective contract
  keeps identical on every rank — the forest's generation and leaves,
  a schedule whose build was digest-checked, a field set's layout — so
  under the contract they agree without a message, and a check that
  fires on one rank only means the contract was already broken, which
  the digest catches at the next schedule build or regrid. And agreeing
  would cost a collective per fill, which is per right-hand-side
  evaluation: a global synchronization of every rank on the path "Two
  time scales" keeps free of everything but the neighbour messages.
  What a one-rank refusal does is make that rank throw before it posts
  a message, so the others wait in their first stage: a hang, never
  wrong data. An MPI application turns it into a job failure the usual
  way — `MPI.Abort` from a handler, as `test/mpi_workload.jl` does.

**Point interpolation.** `interpolate` becomes collective. Each rank
passes its own points, possibly none.

1. Each rank locates its points on the host against the replicated
   leaves, which gives each point's global leaf index. The owner
   follows from the split arithmetic in `O(1)`.
2. An `alltoallv` routes the points to their owners.
3. The existing kernel runs over the received points, with the block
   offset subtracted to reach the local block.
4. A second `alltoallv` returns the values and the `exclude` flags, in
   the caller's order.

Each value comes from the same kernel, block and stencil as serially,
so it is bit-identical. Outside points are agreed by an `allgather` of
each rank's first one, so every rank throws an `ArgumentError`
together, instead of one rank throwing while the others wait in the
next collective. Ghosts must be current, as now.

- *The contract.* Every rank passes the same field set, basis, `derivs`,
  `vars` and `exclude`, and its own points, any number or none; it gets
  the answers for its own points, in its own order, on the field set's
  backend. An owner evaluates the points it receives with its *own*
  arguments, so those that shape the evaluation must agree, and are
  hashed for the check below; the points are the only per-rank input.
- *One `allgather` before anything is sent*. The location runs
  on the host, before the routing, so a rank knows its outside points
  before it sends anything, and the same gather that agrees on them can
  carry everything else a refusal on one rank would leave hanging. It is
  a `ForestDigest` — this rank's refusal flag, the generation, `nleaves`
  and a hash of the arguments above, with the leaf fold and the brick
  zeroed — beside the rank's first outside point, if any, and that point
  as `NTuple{D,T}`. `digest_verdict` gives the verdict on the first part,
  whose layout message now names interpolation's arguments too. So a
  refused batch, for any reason, routes nothing and writes nothing;
  serially the in-domain values are written before the throw, which the
  docstring never promised either way.
- *Not the full forest digest.* Its fold over every leaf costs about
  14 ns a leaf — 10 µs at 288 leaves, 38 µs at 2304, 260 µs at 18432
  (measured, `D = 3`) — against 0.11 ms for the 496-point horizon batch
  at four threads. Per call at analysis cadence it would cost as much as
  the interpolation, while the generation and the leaf count catch every
  mutation made on one rank only, and the schedule builds and regrids
  check the leaves themselves.
- *Not the same message on every rank*. A rank that passed an outside
  point raises the serial message for its own first one, with a sentence
  naming the ranks that passed any; every other rank names the first such
  rank, its point index and the point. A rank's own point is what its
  caller can act on, and the others still all throw, together.
- *The messages.* Points travel as `NTuple{D,T}` — converted on the host
  by the same `T(x[d])` the serial kernel applies first, so the owner's
  fold, location and stencil start from the same bits. MPI.jl sends an
  `isbits` element type through a derived datatype it builds and caches
  (`Datatype(T)` in its `datatypes.jl`), which covers `Float32x2` points
  and values as it does in the regrid stage. Then the values come back as
  a flat vector of `T`: the received points are concatenated in rank
  order, so each asking rank's answers are one contiguous segment of the
  owner's `(nvars, K, n)` output. The `exclude` flags take a third
  `alltoallv`, of `Bool` (`MPI_C_BOOL`), only when there is a region;
  every rank knows whether there is one, since it is agreed. Each
  `alltoallv` is an `Alltoall` of the counts and the `Alltoallv`, so a
  batch costs one `allgather` and four or six all-to-all calls; the
  return could reuse the known counts, which was not worth a verb.
- *The order.* A stable counting sort by owner gives each owner a rank's
  points in that rank's order, and the inverse permutation puts the
  answers back. Bit for bit, the value of a point is the serial one: the
  same kernel, the same point, the same block's array (ghosts included,
  which the distributed fill made bit-identical) and the same stencil.
- *One kernel, one more argument.* `interpolate_kernel!` takes the block
  offset, `first(blockrange) − 1`, which is 0 serially. The owner
  re-folds and re-locates each point it receives — the kernel's own
  search, against the replicated leaves — rather than receive the leaf:
  that keeps the serial kernel unchanged, and it makes the kernel's
  per-point leaf a check. Every received point must locate in the
  owner's own blocks, and otherwise the owner raises an error saying the
  forests differ. That error is raised on one rank only, but it can
  only follow a broken collective contract that the generation check
  missed.
- *A device backend goes through the host.* The points are copied to the
  host for the location and the routing, the received ones uploaded for
  the kernel, its results downloaded for the return, and the answers
  uploaded into the caller's arrays. At analysis cadence, hundreds of
  points of `nvars × K` values, those copies are small, and the device
  location stays the serial path's. The device buffers of MPI+GPU are for the
  exchange; nothing here needs them. Checked once on Metal in process
  (`Float32`, three simulated ranks, one with no points, value, gradient
  and an excluded ball): bitwise equal to the serial Metal call. That
  check is a scratch script, not part of the suite, which has no device
  in its environment.
- *The host location* is one search per point at tens of nanoseconds, so
  it runs serially below 4096 points and through `threaded_foreach`
  above, every point writing only its own slot.

The first measurement of what an MPI test costs, from before M7 was built, is in [HISTORY.md](HISTORY.md#distributed-meshes); the checkpoints over MPI are [Checkpoints over MPI](#checkpoints-over-mpi).

**Performance work left for later** **(open)** (each item is to be measured
before it is built):

- *The staged regrid with the pool* costs about 4 ms more than the
  direct one at 4 ranks. `jobs/mpi-gpu.toml` on four H100s (Trillium,
  2026-11-18) gives the two-level refinement 9.3 / 13.2 ms staged and
  6.8 / 8.8 direct at 2 / 4 ranks, against M7 step 8's 25.4 / 48.0
  staged on H200s before the pool. So the pool removed most of it,
  which fits the page-locking guess but does not trace it. Whether
  the remaining 4 ms are worth removing, and an H200 run of the same
  spec, are open
  ([HISTORY.md](HISTORY.md#development-environment-and-ci), *Cluster
  jobs*, the fourth run).
- *The pool's own rules.* It never shrinks: a forest keeps about one
  live schedule's and one regrid stage's buffers, free between regrids.
  A rule that drops buffers unused for some regrids, or a pool shared
  between forests over one communicator, waits for a run where the
  memory matters.
- *Fewer copies and launches.* Packing straight into page-locked host
  memory (or, on Metal, into the shared buffer the mirror copies to)
  would drop the staging copies; one launch per stage for all its packs,
  and one for its unpacks, would drop most of the 0.95 ms of launches in
  a 2.5 ms H200 fill (step 8); a copy between same-shaped boxes could be
  an MPI subarray datatype with no pack at all, on the host path.
- *One-sided and persistent communication.* A fill repeats the same
  messages until the next regrid, so persistent requests
  (`MPI_Send_init` / `MPI_Recv_init`) built with the schedule would
  save the matching, and RMA (`MPI_Put` into a window over the peer's
  receive buffer, exposed once per schedule) or GPU-initiated transfers
  (NVSHMEM, NCCL) would let the sender write into the peer's memory
  without a receive.
- *`interpolate!` at 32 ranks* is not TreeAMR's: it takes 0.8 ms on
  four of Symmetry's nodes and its collectives 0.15 ms, with or without
  HCOLL and UCC, but on cn091–cn095 an `alltoallv` with a payload waits
  10 ms to 2.1 s (InfiniBand's ACK timeout) while payload-free
  collectives do not, which made M7's 8–10 ms and `jobs5`'s 25 ms
  (`bench/collectives.jl`, `jobs/collectives.toml`;
  [HISTORY.md](HISTORY.md#development-environment-and-ci), *Cluster
  jobs*, the fifth run). Multi-node benchmarks avoid those nodes until
  the faulty node or link is found.
- *What only many more ranks will show.* Measured to 32 ranks on four
  nodes and 4 GPUs on one: the replicated forest's memory and its
  `O(nleaves)` completion (20 ms at 32 ranks when every block is a
  source, step 7), the flags' `allgatherv`, the forest digest gathered
  by every checked call, the number of peers and messages per rank on
  a deeper hierarchy, and GPUs across nodes, which no run has used.
- *Balancing prolongation over ranks.* The sender computes, so a
  level's prolongations are packed on the owners of its coarse sources,
  and on a nested mesh those are one stretch of the curve, which the
  contiguous split gives to one or two ranks. On the downstream's mesh
  (`bench/nested.jl`: the reflecting octant `[0,32]³` of `4³` roots
  with cubes nested to level 3, 232 blocks, 20 variables, `G = 3`,
  order 6, vertex-centered, `Float64`; one EPYC 7543 thread a rank,
  `N = 16`, Symmetry, 2026-10-20) at four ranks, rank 2 packs 66.6 ms of
  level 2 and rank 1 62.5 ms of level 3, while ranks 0 and 3 pack
  nothing; the stage groups run the two at once, and the fill takes
  236 ms, its phase 2 143 ms. A partition that splits every class of
  leaves over all the ranks — a class is a level and the kind of
  prolongation source a leaf is: none, across an edge or corner only,
  or across a face — was built as an option and measured, and is not
  shipped (the branch `eschnett-claude/partition-levels`; the record is
  in [HISTORY.md](HISTORY.md#m13--nested-mesh-ghost-fill)). It balances
  the packing, every rank packing 10–20 ms of each level, as the counts
  of `bench/partition_cost.jl` predict (the most-loaded rank's
  prolongation at 1.05 of an even split with the stages in sequence and
  1.01 grouped, at four ranks, against 3.42 and 1.87). But it scatters
  every level over every rank, which multiplies the phase-1 halo: at
  four ranks each rank sends 165k–186k points in phase 1 against
  26k–56k, about four times, and 7–15 times at two. That costs more
  than the balance gains, at every rank count measured: the fill takes
  300 ms against 236 at four ranks of one thread, 93.1 against 58.3 at
  eight ranks of eight threads, 19.2 against 7.39 ms on two H200s
  under HPC-X staged and 14.6 against 9.07 on four under HPC-X direct,
  and a whole time step of TreeGeneralizedHarmonic on four H200s (HPC-X
  staged) 127.2 against 87.2 ms. What is left to try keeps a rank's
  blocks in few runs: a contiguous split weighted by the prolongation
  cost, moving only the prolongation sources, or overlapping the packs
  with work that needs no ghosts.
- *Receiver-side prolongation*, request 3 of the downstream report
  (eschnett/TreeGeneralizedHarmonic.jl#11): send the coarse points a
  prolongation message's stencils read, and prolong on the receiver.
  Counted from the schedule (`bench/nested.jl`'s footprint lines), a
  message's stencils read 0.55–0.70 distinct coarse points, on the
  source block and in its ghosts, per fine target point the message
  carries, at `N = 32` over eight ranks, and 0.62–0.65 at `N = 16`; so
  those messages would shrink by about a third to a half. The receiver
  would need the stencils, and the coarse block's own ghosts complete
  before they are sent — filled by phase 1, the boundary hook and the
  levels below — which is the second, wider exchange that "The
  exchange: the sender computes" avoids.

**The multi-block check** (the standing instruction). The conforming
multi-block forest is built, on uniform meshes (M17, "A multi-patch
forest" under [Domain and boundaries](#domain-and-boundaries)), and what
let it in without a change here still holds; the check now watches for
what M17 leaves out — refinement across a glued face, and patch corners
for cell and vertex sets:

- Ownership is by curve index, whatever the roots' connectivity: a
  forest of patches numbers its roots flat across the patches, so the
  partition, `blockrange` and the curve walks did not change.
- Candidate peers come from `neighbor_keys`, in `forest.jl`, which is
  where the connectivity lives (`glued_anchor`).
- A remote transfer is still a stencil built in `schedule.jl`, in the
  virtual frame, and evaluated by the one kernel: the pack reads the
  source through the axis map, and the unpack is a copy into a target
  box whatever the orientation, carrying a sign as it carries a parity.
  The glue's index in `GroupKey` is canonical on every rank, so the
  layouts agree without a message.
- Face-resident quantities cross ranks through the interface
  restriction's path, which conformity keeps away from a glued face.
- The checkpoint stores no partition.

M12's rotating seam was the step toward it: it removed the assumption
that a source's axes line up with its target's. An oriented neighbor
search, which returns the real leaves with how they are carried to
where the asking block sees them, and an axis-permuting source map in
the kernel's load are the p4est orientation mechanism, which M12 built
in miniature for the one gluing of two root faces a quadrant needs, and
M17 for any table of glued faces. An oriented face does not change the
stencils, which are built in the virtual frame as for an aligned
neighbor, but the source index map, a permutation and a flip per
dimension. The one ownership rule a seam added, both seam planes of a
vertex-like set owned, assumes nothing about aligned axes, and M17 uses
it for a low face glued to a low face. Conformity, the seam's own rule,
is M17's too, which is what keeps the interface restriction from having
to cross a glued face with an orientation; refinement across a glued
face would have to give it up, and build that oriented restriction, the
oriented prolongation and 2:1 balance through the table.

### Checkpoints over MPI

**Parallel checkpoints.** The shared-file checkpoint that preceded
"Checkpoints without parallel I/O" — one file written through parallel
HDF5 and MPI-IO — its four-node account on Symmetry and the ROMIO
findings that led to its replacement are in
[HISTORY.md](HISTORY.md#parallel-checkpoints). What carries over from it:

- *The agreement.* Before the file is created every rank runs the
  serial checks — the field sets, `application`, the geometry type —
  and walks `data` the way `write_plain` will write it, refusing what it
  would refuse, with the same messages, and folding a hash of every
  item's name, type and bits. One `allgather` carries a `ForestDigest`
  (the full one: a forest that differs would write a corrupt leaf
  list), the hash of the path and every keyword but `data` as its
  layout, and the data hash, and `digest_verdict` gives the verdict, the
  data a message of its own. A load agrees on its arguments the same
  way, with rank 0 alone checking that the file exists and is HDF5;
  what the file holds is the same for every rank, so a refusal of its
  contents comes on every rank at the same point without a message.
  Serially the walk runs too, so a value outside the plain-data types is
  now refused before the file is created rather than while it is
  written, with the same message.
- *How much of the plain data is checked*: all of it, by
  that hash, once per `save_checkpoint` and once per `write_plain` in
  the do-block. Two reasons. Under the collective contract a value that
  differs between ranks need not fail: an attribute written with
  different values is undefined in parallel HDF5, which does not check
  it, and a dataset that rank 0 writes alone would silently record rank
  0's value, so a restart would read one rank's run state as
  everyone's. And the
  cost is a walk over values that are small next to the field data, plus
  one collective per call. What the do-block writes through HDF5 itself
  is not checked; the docstring says it must be the same on every rank.

- *Checksums*. The leaf list and every
  block of every field set carry a CRC-32C, verified on load, with the
  verdict agreed across ranks; the format and the reasons are under
  "Checksums" in [Checkpoint and restart](#checkpoint-and-restart).
  They are not the remedy — damage refused is still a lost checkpoint
  — but they are the defence for file systems and MPI-IO
  implementations this was not measured on: the next such loss is
  refused with its reason instead of restored into a wrong state. A
  damaged field set would have been restored: only the leaf list's own
  validation caught this one, and only because zeros broke the curve
  order.

**Checkpoints without parallel I/O** (it
replaces the shared file of "Parallel checkpoints" above, whose
four-node account is the reason). Writing one file
from several nodes was not reliable on Symmetry, and the remedy found
there — two ROMIO hints — is specific to one MPI-IO implementation on
one file system, while the same measurement showed NFS losing whole
pages to plain `pwrite`s from several nodes. Smaller clusters may fail
in ways of their own, and a checkpoint that can be lost is not one. So
no file of a checkpoint is ever shared between processes:

- **One writer and one opener per file**. Every file a
  checkpoint consists of is created and written by exactly one process,
  and on reading opened by exactly one process. HDF5 is used serially
  only, so nothing depends on MPI-IO, its hints, or a file system's
  coherence between clients. `TreeAMRHDF5MPIExt`, `open_parallel_file`,
  `librarycomm` and the hints are removed, and HDF5_jll need
  no longer be a parallel build or match the MPI: the stock one still
  is, which is harmless, and any other serves.
- **I/O groups.** The ranks are split into `k` contiguous groups in rank
  order, by the equal-count split that partitions the blocks
  (`equalsplit`); the first rank of each group is its *I/O process*, and
  the others its members. The ranks own contiguous runs of the curve in
  rank order, so a group's blocks are one contiguous run of the curve,
  and its part of every field set is one range of blocks. The keyword
  `io` of `save_checkpoint` chooses `k`:
  - `io = :node`, the default: one per shared-memory node.
    `k` is the number of nodes, which a verb, `commnodes`, counts
    from `MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`; its serial method
    answers 1. A node's client is the unit a cluster file system caches
    and is fed by, and one file per node keeps the number of files, and
    the metadata server's load, at the number of nodes.
  - `io = :all`: every rank writes its own part, and nothing is sent.
  - An integer `k ≥ 1`, used as it is up to the rank count and clamped
    to it beyond (an I/O process with no member is a rank
    writing its own part, so a larger `k` can mean nothing else).
  - *Nodes whose ranks are not contiguous*. The groups
    are always contiguous, equal-count rank ranges; `:node` sets `k`
    only. Under the usual block placement of ranks (SLURM's `block`
    distribution, `mpiexec`'s by-slot default) the groups are then
    exactly the nodes and every message stays on its node. Under a
    round-robin placement, or with unequal counts per node, a group
    spans nodes and its messages cross the network, which costs time
    and nothing else. Contiguity is worth more than locality: it is what
    makes a part one range of blocks, which one reader can send back
    out as contiguous ranges at any other rank count.
- **Files**. Beside the *index file* `path`, which rank 0
  writes, each I/O process writes one *part file*,
  `path.<saveid>.<j>.h5` for its group `j in 0:k-1`, in the index's
  directory. The save id is 128 random bits drawn by rank 0
  (`RandomDevice`) and written as 32 lowercase hex digits; it is
  recorded in the index and in every part, with the part's number and
  block range, so that a part from another save — the previous one, or
  one that crashed — is refused rather than read. With one I/O process
  (a serial run, `io = 1`, or one node under `:node`) the single part
  lives inside the index file, so a serial checkpoint is still one
  file. The layout is format version 2, under "File layout, format
  version 2" in [Checkpoint and restart](#checkpoint-and-restart).
- **Writing.**
  1. Every refusal is decided before anything is created and agreed
     across the ranks.
  2. Rank 0 draws the save id and broadcasts it (the verb `bcast`,
     with a serial method).
  3. Each member sends its owned data — the state vector, on the host;
     a device field set through `tohost` as before — to its I/O
     process: the members in curve order, a member's per-block
     CRC-32Cs first and then its blocks, in messages of whole blocks of
     at most 1 GiB each (one block if a block is larger; 64 MiB as
     implemented, see below). The I/O
     process writes each message as it arrives, by hyperslab, with the
     next receive already posted, so it holds at most two messages and
     never its group's data whole. It checks every block it receives
     against the member's CRC before writing it, so a block damaged in
     transit is refused rather than written.
  4. The I/O process writes its part's `data_crc32c`, closes the part
     and, under `sync = true`, flushes it and then its directory to
     stable storage (`flush_to_storage`). It reports success, the
     part's size in bytes, and a checksum of each field set's
     `data_crc32c` to every rank, in one `allgatherv`, which is also the
     verdict: if any I/O process failed, every rank throws and each I/O
     process removes its new part. Nothing is committed.
  5. Rank 0 writes `path * ".partial"`: the format attributes, the
     provenance, the forest, the field sets' layouts, the part table,
     the external links, and the application's group, the do-block's
     writes included. Under `sync = true` it flushes the file, renames
     it over `path` (`Base.Filesystem.rename`), which is the commit
     point, and flushes the directory; the verdict on that is agreed.
  6. Only then does rank 0 delete the parts the previous index named,
     read from it before the commit, and every *orphan*: a file in the
     index's directory whose name is exactly `basename(path)`, a dot,
     32 lowercase hex digits, a dot, decimal digits and `.h5`, with a
     save id other than this one. A failure to delete is a warning, not
     an error, since the checkpoint is in place.

  A crash at any point before the rename leaves the previous index and
  every part it names intact, plus at worst new parts that no index
  names, which the next save removes; a crash after it leaves the new
  checkpoint complete and at worst old parts, removed the same way. An
  I/O process whose writing fails goes on receiving everything its
  members send, without writing it, so that no member waits forever in
  a send, and the failure arrives in the verdict. An error of the MPI
  library itself remains fatal to the job. The cost of the cleanup rule
  is that a copy of the index under another name in the same directory
  does not keep its parts: an earlier checkpoint is kept by saving to
  another path, or by moving the index and its parts to another
  directory together, which keeps their relative names valid.
- **Reading.**
  1. The arguments are agreed, and only rank 0 opens the index. With
     one rank it reads it directly. Otherwise it copies everything but
     the part data — the `/TreeAMR.jl` group's attributes, the
     provenance, the forest, the field sets' layouts, the part table
     and the application's group — into an in-memory HDF5 file (the
     core driver, without a backing store) and broadcasts its bytes,
     and every rank opens that image (HDF5.jl's `h5open(bytes)`, which
     sets the file image). HDF5 itself serializes the forest and the
     plain data, so no serializer is needed. A refusal of the file
     itself — it is missing, or is not a checkpoint — is rank 0's, and
     is broadcast in place of the image, so it is raised on every rank;
     what the image holds is the same everywhere, so a refusal of its
     contents comes on every rank at the same point without a message.
  2. Each part is read by exactly one rank: the owner, under the new
     partition, of the part's first block, moved on to the next rank
     while that one already reads `cld(k, P)` parts, so that no rank
     reads more than its share when that is possible. The assignment is
     a function of the replicated part table, the same on every rank.
  3. Each reading rank opens its parts and checks each against the
     index: that it is a part, its save id, its number and block range,
     its size in bytes, and the checksum of each field set's
     `data_crc32c`. The verdict is agreed before any data move, so a
     missing part, a part from another save, or a truncated one is
     refused on every rank.
  4. Each owner posts its receives, straight into its state vector. The
     reader reads, for each field set, the part's blocks in the range
     each owner needs — contiguous, so a part goes to a contiguous run
     of ranks — by hyperslab, in pieces of at most 1 GiB (64 MiB as
     implemented), checks each
     block's CRC-32C, and sends it, with at most two pieces in flight; a
     piece for itself it reads in place. A reader whose read fails goes
     on sending, so no owner waits forever, and the damage and failure
     verdict is agreed afterwards: a block that fails its checksum is
     refused on every rank.

  A version-1 file is read as one inline part covering every block, by
  rank 0, which already has it open; so a version-1 file, written
  serially or by the shared-file writer, loads on any rank count.
  Loading on a different rank count, and serially, works for every
  combination, as it did.
- **The do-block runs on every rank**, as it did. Rank 0's application
  group is the index's; every other rank gets the same group in an
  in-memory scratch file, discarded afterwards, so that a block that
  calls collective operations still runs on every rank. `write_plain`
  in it still agrees its value across the ranks, so what rank 0 writes
  is what every rank passed; a dataset the block writes through HDF5
  itself is kept from rank 0 alone and must be the same on every rank.
  On loading, each rank's block gets the application group of its
  image.
- **External links for tools**. For
  each part file the index holds an HDF5 external link,
  `/TreeAMR.jl/parts/0003` → `ckpt.h5.<saveid>.3.h5:/TreeAMR.jl`, so
  that `h5dump`, h5py and HDFView navigate from the index into every
  part. TreeAMR's loader never traverses them: traversing an external
  link opens its target, which would have rank 0 open every part, and
  the other ranks hold the index only as an image. It takes the part
  names from the part table and resolves them against the index's
  directory itself. *The shadowing caveat*, for external tools: HDF5
  resolves a relative external link by trying a prefix
  (`HDF5_EXT_PREFIX`, or the link access property), the current
  working directory and the directory of the file holding the link, and
  HDF5's documentation lists the working directory before the parent's
  directory — so a tool started in another directory may open a
  same-named file there instead of the part. (Checked 2026-10-02:
  libhdf5 2.2.0, HDF5_jll's, and h5dump 2.1.1 resolved the parent's
  directory first, and fell back to the working directory only when the
  part was missing there; older libraries may not.) TreeAMR's own
  reader cannot be misled either way.
- **Format version 2; the reader reads 1 and 2.** The parts change what
  a file is, so the version is bumped, as "If the shared file does not
  hold up, M7 bumps `format_version`" accepted. 0.1.4 refuses a
  version-2 file with its format-version refusal, saying it was written
  by a newer TreeAMR and naming `checkpoint_environment` (accepted, by
  the versioning rules).
- **What carries over from the shared file**: the CRC-32C checksums per block and
  of the leaf list, now with a checksum per part and field set in the
  index above them; the refusals agreed before anything is created; the
  plain-data agreement; the self-checking benchmark, which loads every
  save it times; and the BeeGFS reproducers, whose `save_checkpoint`
  modes now exercise this writer and whose MPI-IO and POSIX modes
  remain as regression jobs for the file system. The shared-file
  layout, the collective transfers, the fixed-length string arrays
  (parallel HDF5 wrote no variable-length data) and the hints do not.

- *The save id* is drawn from `Base.Libc.getrandom!`, which is what
  `RandomDevice` reads, and not from `rand`: an application that seeds
  the global generator the same way in every run would draw, in a
  restarted run, the id of the checkpoint it restarted from, and its
  parts would overwrite that checkpoint's before the commit. An I/O
  process also refuses to create a part file that exists already.
- *The gathering's messages.* Per field set and member, first a vector
  of `UInt32`: a status word, then the member's per-block CRC-32Cs; then
  its blocks in pieces of whole blocks. A member that cannot prepare
  its data (gather it, copy it to the host) sends the status 1 and no
  blocks, and its own error comes in the verdict, so its I/O process
  never waits for blocks that are not coming. The I/O process holds two
  receive buffers of at most one piece each and writes its own blocks
  straight from its state vector. The I/O process receives every member's
  checksums first, queues all the members' pieces in curve order, and
  keeps the next piece in flight while it writes the current one — the
  first while it writes its own blocks — and a piece is at most 64 MiB,
  so a member's blocks are several. It is kept for the memory it
  bounds (the measurements are under M7 step 6b in
  [HISTORY.md](HISTORY.md#m7--mpi)).
- *An empty part is stored contiguously*, without filters: HDF5 refuses
  a chunk larger than a fixed dataset whose extent is 0, which a group
  whose ranks hold no blocks would otherwise need.
- *Version 2 requires its checksums*: a part without `data_crc32c`, or
  an index without `leaves_crc32c`, is refused as damaged; in a version-1
  file they stay optional.
- *The agreements.* Every step that runs on some ranks only — the parts,
  the index and the do-block, the commit, opening the parts, reading
  them — ends in one `allgather` of whether each rank failed and an
  `allgatherv` of the messages (`agree_errors`). A rank that failed
  throws its own error; every other rank throws one that quotes the
  first failing rank's message, an `ArgumentError` when that was a
  refusal, so the reason is on every rank's screen. The commit's verdict
  also carries whether the rename happened: if only the directory flush
  after it failed, the new checkpoint is the one at `path`, and its
  parts are kept.
- *The cleanup runs on rank 0 after the others have returned.* It
  touches only files of earlier saves, and the next collective call
  orders it before anything else the ranks do with the directory (the
  MPI test waits at a barrier before it lists the directory). Of the
  names the previous index lists, only those of the part form — a
  `.`, 32 hex digits, a `.`, digits and `.h5`, no `/` — are removed, so
  a damaged index cannot make a save remove any other file.
- *Flushing.* Each I/O process flushes its part and then the directory,
  so the part's directory entry is durable before an index names it;
  rank 0 flushes the index, renames it, and flushes the directory.
- *The index image.* The `/TreeAMR.jl` group's attributes and the field
  sets' layout attributes are copied attribute by attribute, as HDF5.jl
  reads and writes them, and the provenance, the forest, the part table
  and the application's group by `H5Ocopy` (HDF5.jl's `copy_object`),
  which keeps a group's creation order, so a NamedTuple's fields come
  back in order (checked). The image is created with the core driver
  and no backing store, so nothing touches the disk.
- *Reading.* A reader reads a piece for itself straight into its state
  vector, and for another rank into one of two send buffers, waiting on
  that buffer's previous send first; the pieces are cut as the
  gathering's are, so both ends agree on them without a message.
- *Plain data.* Without parallel HDF5 an array of strings is
  variable-length again, as in M9a. A string or `Symbol` holding a NUL is
  now refused by the plain-data walk, serially too, before anything is
  written: HDF5 stores a C string, and HDF5.jl refused it in the middle
  of the write.

The feasibility check of parallel HDF5, from before M7 was
built, is in [HISTORY.md](HISTORY.md#checkpoints-over-mpi).

## Code structure

Twenty-four source files, included in dependency order from `src/TreeAMR.jl`, plus
two package extensions in `ext/`; each layer uses only the ones before it:

| layer | files | what |
|---|---|---|
| threading | `threading.jl` | `threadchunks` (the block-ownership partition), the three host-side parallel-loop helpers everything else is built on, and `launch_by_owner!` |
| residency | `device.jl` | `todevice` (host-built metadata uploaded once, where it is already being rebuilt) and `check_floattype` |
| communicator | `communicator.jl`; `ext/TreeAMRMPIExt.jl` | M7: abstract `Communicator`, `SerialCommunicator` (rank 0 of 1), `communicator`, and the verbs (`commrank`, `commsize`, `allgather`, `allgatherv` public; `alltoallv`, `bcast`, `commnodes`, `isend`/`irecv`/`waitall`, `hoststaging`), each with a serial method; the MPI extension (weak dependency MPI.jl) adds `MPICommunicator` — a cached `MPI_Comm_dup` with its rank, size and `deviceaware` setting — and one MPI.jl call per verb |
| tree | `morton.jl`, `forest.jl` | `MortonKey{D}` (root, level, coords; curve order computed on the fly), `Forest{D}` = sorted leaf vector + `generation` counter + connectivity (one brick, or patches and their glue table, M17); neighbor finding (oriented across a rotating seam or a glued face), `refine!`/`coarsen!`, `balance!` (conformity at a seam and a glued face) |
| geometry | `geometry.jl` | key + stored cell index → physical coordinates (chart coordinates, patch by patch, on a forest of patches); `block_origins`, `block_lows`, `block_bases`, `block_spacings` and `block_patches`; `nodeposition`, which forms every position, is in `storage.jl` |
| storage | `storage.jl` | `FieldSet`: one `(N+2G₁+c₁, …, N+2G_D+c_D, nvars, nblocks)` array over all leaves, ghosts included; the per-dimension `G` and the centering live here, not on the forest, and so do `parity`, `rotation` and their tables; `RotationPair` and `SetGroup` |
| operators | `operators.jl` | `Operators` (family + orders), `check_operators`, Lagrange weights |
| exchange | `schedule.jl`, `ghosts.jl` | `GhostSchedule` (built when the tree changes) and `fill_ghosts!` (replays it) |
| conservation | `unify.jl` | `UnifySchedule`: stage 0 alone, `unify!` on a flux set as the flux fixup at coarse-fine faces, over the same `TransferGroup`/`run_phase!` machinery; `isunified` and `unified_deviation`, the read-only check that a state is unified (save the face planes, unify in place, compare, restore) |
| ODE | `state.jl` | flat interior-only state vector, `scatter!`/`gather!`, `map_blocks!`, the reductions `block_mapreduce` (per block) and `mesh_mapreduce` (one number; its cross-rank step is the rank-order fold of gathered partials in `combine_blocks`), `volume_weighted_norm`; the folds over points `block_fold` and `mesh_fold` with `FoldPoint`, `Sum`/`Max`/`Min`, `combine` and `addto` |
| clocks | `clocks.jl` | M27, experimental: `BlockClocks`, which blocks step fast and which slow; `SubcyclePlan`, the points and the partial `GhostSchedule` of every stage of a step with two clocks, found backwards through a schedule's transfers; `subcycle_work`, what that costs. Runs nothing ([Two clocks](#two-clocks)) |
| points | `points.jl` | M27, experimental: a stage of such a step on its part of the mesh: `scatter!`, `fill_ghosts!`, `unify!` and `map_points!` with a stage or `nothing`, `own_index` for their kernels, `combine_points!` for the integrator, `poison!`; how the threads share a stage ([Two clocks](#two-clocks)) |
| regrid | `regrid.jl` | flags → `buffered_flags` → `complete_marks` → rebuild → transfer; `adapt_to_initial_data!` |
| interpolation | `interpolate.jl` | `locate_point` (one binary search) and `interpolate`: a batch of arbitrary points, tensor-product `Lagrange(n)` over one block's stored array, first and second derivatives, periodic wrap and reflecting fold, `exclude` region flags |
| checkpoints | `checkpoint.jl`; `ext/TreeAMRHDF5Ext.jl` | M9a, back in M26: the five checkpoint functions declared with their docstrings and a fallback that says to load HDF5; the HDF5 extension (weak dependency HDF5.jl) implements them — the file format of [Checkpoint and restart](#checkpoint-and-restart), and over a distributed forest the I/O groups, part files and index of [Checkpoints over MPI](#checkpoints-over-mpi), every message through the communicator's verbs |
| precompilation | `precompile.jl` | a PrecompileTools workload, included last: a cell and a vertex set in 2D and 3D, a schedule, a fill, `unify!`, a gather and a norm, compiled into the package image. On the laptop the first fill of a fresh process comes 9.3 → 2.5 s after the start (`bench/firstcall.jl`), and precompiling the package takes 2.3 → 16–21 s, once per environment; every downstream precompiles it once. PrecompileTools is a hard dependency (Erik's decision, [HISTORY.md](HISTORY.md#m22--closed-blocks)) |

### Rules that span several files

The ideas that span several files and are easy to violate:

- **Linear octree, leaf-only data.** `forest.leaves` *is* the tree: no node
  objects, no pointers, no coarse data under refined regions. Block `b` of
  any `FieldSet` is `blockkey(fs, b)`, leaf `first(blockrange(forest)) + b
  - 1`: since M7 step 1 every block index is **local to the rank**, while
  tree queries (`nleaves`, `find_leaf`, `locate_point`, `neighbor_keys`)
  stay global. Serially the two coincide, so a site that indexes
  `forest.leaves` by a block index, or sizes a per-block array by
  `nleaves`, passes every serial test and is wrong under MPI; walk
  `blockrange` and size by `nblocks`. Block indices are **not** stable
  across a regrid (slots are compacted), and `FieldSet` is a `mutable struct`
  precisely so that `regrid!` can swap `fs.work` wholesale while callers keep
  their reference.
- **Staleness is by generation, not size.** `rebuild_leaves!` bumps
  `Forest.generation` on every leaf change; a `GhostSchedule` records the
  generation it was built for, and `fill_ghosts!`/`regrid!` refuse a stale
  one. A refine-then-coarsen returns to the same leaf count with different
  leaves, which is why a count check is not enough.
- **Two time scales.** Neighbor finding (`neighbor_keys`, `find_leaf`) is a
  regrid-frequency operation; ghost filling runs at every RHS evaluation.
  Tree queries must never appear in the per-evaluation path — that is the
  whole point of the schedule.
- **One kernel for every transfer.** Same-level copy, restriction,
  prolongation, and the regrid transfer (the `δ = 0` case) are all tensor
  products of `D` one-dimensional `Stencil1D`s, so `transfer_kernel!` in
  `ghosts.jl` serves all of them; a copy is a width-1 stencil with weight 1.
  Transfers sharing `(kind, direction, child offset)` share stencils and are
  batched into one `TransferGroup` = one kernel launch. Stencil construction
  lives in `schedule.jl`; `regrid.jl` reuses `prolongation_stencil` and
  `restriction_stencil` so the two cannot drift apart. A group whose
  stencils are all `unit` (one point, weight exactly one — decided from
  the weights, not the kind) passes the kernel `unit = true` and does no
  stencil arithmetic, computing `0 + x` so that `−0` still becomes `+0`
  as the weighted sum makes it. A flag, not `weights = nothing`: **a
  run-time choice of an argument's type is compiled at every launch site
  for every member of the union**, which made the compilation-bound MPI
  workload a fifth slower and timed out CI's macOS cells (see "The
  copy kernels on a device"). Keep the CPU launch path type-stable, and
  hide unavoidable unions behind `Base.inferencebarrier` on the device
  path only (a barrier or a closure on the CPU path raises the fill's
  allocation). The exception is element-only code, which sits behind a
  barrier on every path so that cell and vertex sets compile none of it,
  and for the same reason a schedule's type must not depend on `P`
  ("Element-only code goes behind a barrier"). Compare
  `--trace-compile-timing` of `test/mpi_workload.jl` against `main` for
  any change to a launch path. The one kernel of a fill that is not
  `transfer_kernel!` is the mean over a point's members
  (`mean_gather_kernel!` and its write-back), which a rotating seam's
  axis (stage P) and a kinked glue's copies (stage A) share, a flag
  selecting the axis's paired sum or stage A's (M22, *Seams* and
  *Glues* under [Closed blocks](#closed-blocks)): it writes a variable
  from several values, which an in-place transfer would race on, so it
  gathers into a buffer and writes back, behind a barrier. A table it
  leaves unread is still passed with the element type it would have
  (stage A's variable tables, unread where no map turns, are its points'
  own `Int32` member columns): a float stand-in compiles the `Int` of a
  variable as a float conversion, whose `InexactError` boxes the value,
  a device allocation that AMDGPU reports as a malloc hostcall
  ([HISTORY.md](HISTORY.md#m6--gpu), *AMD, on Frontier*).
- **The copy kernels launch flat on a device, shaped on the CPU**
  (see "The copy kernels on a device"). `transfer_kernel!`,
  `scatter_kernel!` and `gather_kernel!` take a `shape` first and read
  their position through `kernel_position(shape, @index(Global,
  NTuple))`: `nothing` and the block-shaped ndrange on the CPU, a
  `LinearShape` (precomputed `Int32` inverses) and a one-axis ndrange on
  a device, where KernelAbstractions' own `NTuple` index costs two 64-bit
  divisions per axis per item. A flat CPU launch was 2.3x slower, which
  is why the CPU keeps the shaped one. `launch_positional!` and
  `run_group!` take `flat` so that the suite runs the device form on the
  CPU and compares bit for bit; a new copy-like kernel goes the same way.
- **Kernel code is device code on every backend** (KernelAbstractions
  0.10's CPU is PoCL): every function a kernel calls compiles under
  GPUCompiler, and a CPU launch with an explicit workgroup goes through
  `launch_by_slab!`, which retries under a kernel's own cap ("The CPU
  backend").
- **A kernel that calls an application's function is launched through
  `launch_by_owner!`**, never by a bare `kernel(backend)(…)`, and without
  `whole = false`: PoCL's `cos` depends in its last bit on the workgroup,
  and the bare launch's follows the thread count ("The CPU backend"). The
  boxes of a subcycled stage go through `launch_by_row!` instead, whose
  workgroup tiles a box as well (*The launches* in [Two
  clocks](#two-clocks)).
- **What a method passes on, it is specialized on.** Julia does not
  specialize a method on a plain `args...`, or on a function argument
  it does not call, and the call it makes with them is then dispatched,
  or asks inference for a type, at run time. Natively that costs time; in a
  program compiled ahead of time, which holds no compiler, it ends the
  run. So a launch takes `args::Vararg{Any,N}` (`launch_by_owner!`,
  `launch_transfer!`), and a check that asks `Base.promote_op` about a
  callback is a method of its own, specialized on it and `@noinline`
  (`check_fold`, `fold_tags`); inlined into a caller that is not, it
  loses the specialization again. Base's own fold of a tuple is such a
  varargs method, hence the loop in `highest_derivative`. The WebAssembly job runs TreeAMR so
  ("Tests", *CI and coverage*).
- **Phased ghost fill.** For a layout with a vertex-like dimension,
  stage W (a hook that prescribes the wall) and stage 0 (every secondary
  copy of a shared point from its primary, `UNIFY_TAG`, keyed by
  `GroupKey.span`) run first, alone. Phase 1: copies and restrictions
  (they read own points only, so they are race free). Then the
  physical-boundary hook.
  Phase 2: prolongations, coarsest target level first, because a
  prolongation may read its coarse source's *own ghosts*, which an earlier
  sweep filled. The hook runs *between* the phases, not last: prolongation
  stencils at a domain edge reach tangentially into the source's outer
  ghosts. The relative hook's regions that read prolongated ghosts run
  after the stage that fills them, not with the others ("Ghost
  filling"). Levels that conflict in no point run as one group of
  stages, decided per rank by `stage_groups` from the boxes each level
  writes and reads; anything new that a phase-2 stage writes or reads
  there — a transfer kind, a hook that runs after a stage — has to be
  among those boxes, or levels that depend on it will run together. An
  element set's prolongations are phase 1's, so its fill is one stage;
  `transfer_stage` is the one place that decides.
- **Reflecting and outflow faces are transfers, not hooks** (M10). The
  kind of each face is a property of the `Forest` (`faces`, read
  through `reflecting_faces`, `outflow_faces` and `facekind`), `parity` a
  per-variable, per-dimension property of the `FieldSet` (required when
  the forest has a reflecting face; `NoParity` refused in a reflected
  dimension; never needed for an outflow face). The tree does not see
  the walls — `neighbor_keys` finds nothing across them — but
  `block_sources!` asks `wall_direction` (in `forest.jl`, since it is
  brick knowledge) for `δ′`, the direction with the wall components
  zeroed, and takes the source that `δ′` finds. Along a wall dimension
  the stencil is the *tangential* one with its target rows remapped
  across the wall (`mirror_rows`) or clamped onto the nearest owned row
  (`clamp_rows`), and the kernel multiplies a mirrored transfer by a
  parity factor from the set's tables (`fs.tables`, column
  `TransferGroup.mapcol`; 1, the identity, for an ordinary or
  clamped-only transfer, left unscaled). So these
  transfers sit in the ordinary phases and run on devices. The unowned
  upper wall plane of a vertex-like dimension is derived by
  `wall_stencil` at a reflecting face (odd → 0, even → the folded
  order-`p` interpolant) and clamped at an outflow face. The boundary
  hook sees only *outer* faces.
- **Rotating seams are oriented transfers** (M12, see "Rotating
  seams" under "Ghost filling"). `rotating = (d1, d2)` is a property of
  the `Forest` (a ninth field, `NTuple{2,Int8}` because an `Int` pair
  made the schedule build allocate more; `(0, 0)` for none), `rotation`
  a signed permutation per variable on the `FieldSet` (required on a
  rotating forest; variable `v` beyond the seam is `sign(rotation[v])`
  times variable `abs(rotation[v])` at the preimage). The low faces of
  `d1` and `d2` are glued: `neighbor_anchor` is the one place the seam's
  arithmetic lives, and `oriented_neighbors` returns the real leaves
  with the orientation `r ∈ 0:3` (quarter turns), of which
  `neighbor_keys` returns the keys, so everything built on it sees the
  seam. `balance!` and the checked `leaves` path keep the seam
  **conforming** (equal levels across a seam face), so no coarse-fine
  face crosses it and the interface restriction never does. A turned
  transfer's stencils are built in the *virtual frame*, as if the
  source sat at its turned position (`virtual_offset`, `seam_offset`),
  so the stencil builders are unchanged; `GroupKey` carries the
  orientation (in `keyorder`) and `TransferGroup` the orientation and
  the axis map by value (`perm`, `flip`, `turned`), and the kernel reads
  the source through the accessor `RotatedSource` (`(src, perm, flip,
  len, vars, col)`: the axis map from virtual to real stored index, a
  run-time `perm` read through `tuplepick`, and the variable from
  set's tables at the group's column), built by `run_group!` only for a
  `turned` group so an ordinary launch is unchanged. The sign goes
  through the same column's factor: a 90°
  turn of any Cartesian component is a signed permutation, so it is
  the permutation on the load and the sign on the target, and nothing
  is fixed up afterwards. A set whose layout is not symmetric under
  `d1 ↔ d2` (and has ghosts in the plane) turns into a partner and is
  filled as a `RotationPair`, the group of the two (M25), whose odd turns
  read the partner's array (the member the column names) and whose two
  schedules' stages run merged (`exchange_group!`); a plain fill refuses
  it. Under MPI the pack
  permutes and the unpack, a plain width-1 copy, applies the sign, as the
  serial kernel does. `interpolate` folds a point beyond the seam
  back and turns its value and gradient. A vertex-like set
  owns both seam planes (the same points under the turn) and evolves
  them at one level.
- **Glued faces are oriented transfers too** (M17, "A multi-patch
  forest" under "Domain and boundaries" and "Glued faces" under "Ghost
  filling"). The connectivity is the `Forest`'s tenth field, `conn`,
  `OneBrick()` or a `Patches` with a dense glue table, immutable and in
  the digest. On a forest of patches `forest.roots` and
  `forest.extents` are patch 1's: anything that needs a patch reads it
  through `patch_roots`, `patch_extents` and `patch_firstroot`, and a
  block's patch through `patch` or, in a kernel, `block_patches`.
  `neighbor_anchor` dispatches to `glued_anchor` on the connectivity and
  leaves `stepped_node`, the seam's arithmetic, alone; a step through two
  glued faces at once finds nothing. `Crossing` carries the seam's turns
  or the glue's slot, never both, and `GroupKey.glue` the slot, so
  `keyorder` keeps the layouts agreed; the `TransferGroup` carries the
  glue's axis map by value, and `turned`, not the orientation, decides
  the kernel's form. A glue's column carries a Cartesian set's variables
  onto themselves. `GhostSchedule` refuses a patch corner a set would read and
  a layout the glue's map does not keep (`check_patch_corners`,
  `check_glue_layout`), and conformity holds at every glued face.
- **Neighbor finding is asymmetric across levels** (see "Neighbor
  asymmetry"). Ghost filling is formulated as each block asking for its own
  sources, never as reversing a neighbor lookup.
- **Two operator families.** `PointValue`: even orders, both operators are
  Lagrange interpolation at the target center, and restriction *shifts* its
  window inward near an interface. `Conservative`: odd prolongation orders
  built through the primitive function, restriction fixed at the exact
  2-cell average, nothing ever shifts. `Operators` has **no default order** —
  the right one follows from the application's differencing order (the
  interface-order rule: `p` must exceed it by two, for *both* operators). Do
  not add one. `check_operators` ties the orders to `N` and `G`; the
  constraints are listed under [Blocks](#blocks). A third family,
  `ElementLocal`, belongs to element sets only and takes no orders
  ([Operators](#operators)).
- **Element sets are filled on faces only, and know their order** (M16,
  *The element centering* under [Centerings](#centerings)). An element
  set's edge and corner ghosts are never written, so nothing may read
  them, and a test helper that checks every ghost after a fill must
  skip them. An element set stores as a cell-centered one, `c = 0`, so
  nothing but `P` tells the two apart: pass `P` explicitly to whatever
  builds a stencil or a position, and form every position through
  `nodeposition`, never from the index directly.
- **Closed blocks** (M22, [Closed blocks](#closed-blocks)). A
  vertex-like dimension owns its closed range, and the state holds every
  copy of a shared point. The primary is decided locally, the copy with
  the greatest class tuple (`piece_copies`, `piece_primary`,
  `primary_bits`), never by an index, so that every rank and both ends
  of a message agree, and a block's secondaries share few directions. A
  reflecting wall plane is projected onto each variable's parity by stage
  P, after stage W and before stage 0. A sum or a
  count over such a set passes `primaries`. What later steps rebuild is
  refused in `check_closed_blocks` (collective, in `GhostSchedule`,
  `UnifySchedule` and `primary_mask`), in `regrid!` and `firing_boxes`,
  and the half-open
  code behind those refusals errors if reached: a new path that reaches
  it is a bug, not a case to handle.
- **Own-points-only state vector.** An RHS is `scatter!` → `fill_ghosts!` →
  `map_blocks!`, with kernels writing `du` in state layout via `statearray`.
  `u` is never mutated; the working array is scratch. There is deliberately
  no `semidiscretize`-style wrapper.
- **One global `dt`** from `minimum_spacing`, except in a step on [two
  clocks](#two-clocks), which every function enters through a method of its
  own: nothing on the global path asks about clocks.
- **A regrid moves a block by at most one level**, which is what makes
  parent/child-only transfer sufficient; the transfer asserts it. After
  `regrid!` the schedule is stale and the state vector has a new length, so
  callers rebuild both and `reinit!` (or restart) the integrator.
  `adapt_to_initial_data!` *re-evaluates* the initial data on each new mesh
  rather than interpolating it.
- **KernelAbstractions from the start.** All per-cell work in `src/` is a
  `@kernel` launched through `get_backend(fs.work)`, with `D` and `G` as
  `Val` parameters. The CPU implementation is meant to already be the GPU
  implementation (M6). Don't write plain nested loops for cell work in
  `src/`; host-side driver logic (mark completion, balance, key rebuild)
  stays ordinary Julia — but *threaded* ordinary Julia, via
  `threading.jl`.
- **Bit-identical across thread counts, except floating-point sums.**
  Every work item owns its output slot, no parallel loop shares an
  accumulator, and collecting passes fill one buffer per task and
  concatenate in block order. That is race freedom and a hard invariant:
  the state vector, the leaf array, the schedule and every max or
  integer reduction are bit-identical whatever the thread count.
  Floating-point sums are promised to roundoff only (narrowed after M8,
  so that a device can reduce hierarchically — it does, in two launches
  with 256 lanes per block and no barrier — and ranks can fold their own
  blocks, which M7 does);
  the CPU fold is still one `mapreduce` per block summed in block
  order, and so still exact, which is why `test/thread_tests.jl`'s
  acceptance test — `test/thread_workload.jl` in subprocesses at two
  thread counts, digests compared byte for byte — passes unchanged. A
  new parallel loop that races on a slot breaks it; a reassociated sum
  would move only its `l2` and `mass` lines, which are the ones to give
  a tolerance if that day comes.
- **A ghost phase is one parallel loop, by owner.** `run_phase!` in
  `ghosts.jl` gives each thread the part of *every* transfer batch
  whose target blocks it owns; a batch is *not* the unit of
  parallelism, because batch sizes differ by orders of magnitude (face
  slab vs corner) and per-batch launches capped the ghost fill at
  ~2.5x. That needs each group's `targetblocks` non-decreasing, which
  every builder guarantees by collecting in block order and
  `test/thread_tests.jl` asserts. Only the CPU backend does this —
  `run_phase!` has a generic method that keeps per-batch launches for
  devices.
- **Every per-block pass runs a block on its owner's thread.** Block
  `b` belongs to the thread whose chunk of `threadchunks(nblocks)`
  contains it. `threaded_chunks` puts chunk `c` on thread `c` with
  sticky tasks, and `launch_by_owner!` runs block-shaped kernels with
  one block per workgroup, which PoCL splits identically ("The CPU
  backend"). A new block-shaped CPU launch
  in `src/` goes through `launch_by_owner!`, and a new host loop over
  blocks through `threaded_chunks`. A bare `kernel(backend)(…)` or
  `Threads.@spawn` puts blocks on arbitrary cores and costs up to 2.4x
  on a many-core node (see "What one process loses").
  The exception is a stage on part of the mesh, whose blocks belong to
  few threads and are shared instead (["Two clocks"](#two-clocks)).

- **Point interpolation reads one block** (M11, see "Point
  interpolation"). A query's *stencil* is `n^D` consecutive stored
  points of the block `locate_point` finds, ghosts included, so ghosts
  must be current. The kernel sees a basis only through `stencilwidth`,
  `stencilstart` and `basisweights` — the extension point for smooth
  bases — and `derivs` are multi-indices with only `|m| ≤ 2` accepted
  until higher orders are tested. A derivative's rate is
  `min(n − max mₐ, p − |m|)`: the ghosts carry the exchange's `O(hᵖ)`
  error, so `∂ₓ∂ᵧ` through `Lagrange(4)` with `p = 4` converges at 2,
  not 3. Outside points are reported by the
  host after the launch (no throwing in kernels), and `exclude` flags
  rather than throws. `locate_point` and `isless` share `curve_less`
  in `morton.jl`, so the search and the leaf order cannot disagree.

- **The forest is replicated, the blocks are distributed** (M7, see "Distributed meshes"). Every rank holds `forest.leaves` whole; rank
  `r` stores the contiguous curve range `blockrange(forest)`
  (`equalsplit`, the arithmetic `threadchunks` uses one level down), and
  every block index of a field set is local (the first bullet). Every
  forest mutation is **collective**: the same call with the same
  arguments on every rank, which is what keeps the copies equal without
  a message, since every host pass is deterministic. `GhostSchedule`,
  `UnifySchedule` and `regrid!` check it through
  `collective_checks` in `forest.jl` (`interpolate`, and the checkpoint
  functions, through the same `ForestDigest` and `digest_verdict`): one
  `allgather` of a
  `ForestDigest` (generation, `nleaves`, a fold of `hash(key, h)` over
  every leaf — not `hash(leaves)`, which samples a long vector — the
  brick, or the patches and their glue table, a layout hash and a
  refusal flag), so a diverged forest, a
  layout that differs, or an `ArgumentError` on some ranks is refused on
  all of them together. `fill_ghosts!`'s checks stay rank-local on
  purpose (a collective per fill would sit on the per-evaluation path);
  a one-rank refusal there is a hang, never wrong data. Serially nothing
  is gathered. Any new check that can fire on some ranks only goes
  through `collective_checks`.
- **The sender computes; messages are stages of packed buffers.** A
  transfer whose source and target live on different ranks is evaluated
  on the source's rank by the one kernel into a packed buffer (a
  `NamedTuple` `(buf, offsets, dims)` that `transfer_kernel!` reaches
  through three accessor methods), sent, and unpacked on the target's
  rank by a width-1, weight-1 transfer that carries the mirrored
  group's **parity factor**. Every ordering point of the
  serial fill is a stage with its own tag — phase 1 (1), each phase-2
  target level (`2 + ℓ`), each interface dimension (`40 + d`), the
  regrid (50) — run by `run_stages!` in five steps (post receives, pack
  and synchronize, send, run the local groups, wait and unpack). Both
  ends derive a message's layout from the replicated forest, sorted by
  `keyorder`, so no descriptor is ever sent and `Dict` order must never
  reach a layout. Device buffers are staged through page-locked host
  mirrors unless `communicator(comm; deviceaware = true)` (`hoststaging`).
  Stage buffers and mirrors are **leased from the forest's buffer pool**
  (`bufferpool(forest)`, in `forest.state` beside the generation): the
  regrid stage releases its leases after its sends are waited on, and a
  schedule's are reclaimed once the generation has moved on, so a
  regrid reuses what earlier stages held instead of allocating and
  page-locking it again. A lease is an `Array` (`Base.wrap` over pooled
  `Memory`) or a contiguous device `view`, never a `SubArray` of host
  memory. Do not add a field to `Forest`: put mutable state in
  `ForestState` (a ninth field made the schedule build allocate more;
  M12's `rotating` is one only because two `Int8`s fit in padding, and
  `bench/ghosts.jl` measured it at zero bytes; M17's `conn` is a tenth,
  immutable and covered by the digest, which `ForestState` is not, and
  its measured cost is under "The buffer pool").
  MPI is called from the calling task only, never in a threaded loop or
  kernel, and needs `THREAD_SERIALIZED`.
- **Reductions are an allgather of per-rank partials**, folded in rank
  order on every rank (`combine_blocks` in `state.jl`, the only site),
  not an `Allreduce`: the association is the package's, so every rank
  gets the same bits, any `op` and `isbits` partial works (MPI.jl
  refuses custom operators off Intel), and one rank is exactly serial. An
  empty rank contributes nothing, not `init`. `block_mapreduce` and
  `firing_boxes` stay per local block; a number combined from them is
  rank-local, which is the downstream hazard the step-9 audit found
  everywhere (HISTORY.md, M7 step 9).
- **MPI is a weak dependency** (`[weakdeps]`, `[compat]` 0.20):
  `src/` never names MPI and never branches on it — a serial run
  takes the distributed code path with every message empty, and the
  serial suite is its test. Do not make MPI a hard dependency, do not
  call MPI from `src/`, and do not use `MPI.Comm_dup` (MPI.jl's attaches
  a finalizer that frees collectively at different moments on each
  rank; the extension calls `MPI.API.MPI_Comm_dup` and caches one
  duplicate per communicator, checked with `MPI_Comm_compare`).
- **HDF5 is a weak dependency too** (`[weakdeps]`, `[compat]` 0.17;
  M26): the checkpoints are the extension `ext/TreeAMRHDF5Ext.jl`,
  declared with their docstrings in `src/checkpoint.jl`, each with a
  fallback method that says to load HDF5 (`needs_hdf5`), in place of an
  error hint, which would need `__init__`. `src/` never names HDF5. The
  extension sends a checkpoint's messages through the `Communicator`
  verbs, never MPI, and uses HDF5 serially only (the next rule), so it
  has HDF5 for its only trigger and needs no extension on HDF5 and MPI
  together. `CRC32c`, a standard library, is a dependency because an
  extension may load only its parent's dependencies and its triggers.
- **A checkpoint stores what cannot be recomputed** (M9a, see
  [Checkpoint and restart](#checkpoint-and-restart)): the forest's parameters and its leaves, in
  curve order, and each field set's layout and **owned points only**,
  in state-vector layout. Ghosts, shared planes and schedules are the
  application's to rebuild with its own operators and hook. A load
  builds the forest through the validated `leaves` path
  (`Forest(roots; …, leaves)`, which refuses a list that does not tile
  the brick or is not balanced, or `Forest(patches; glue, …, leaves)`
  for a forest of patches, which checks the glue too) and the field set through its
  constructor, so nothing read is trusted before they check it.
  Compatibility is the file's `format_version` plus a must-understand
  `features` list, never package versions; each refusal says why and
  points to `checkpoint_environment`. TreeAMR writes only under
  `/TreeAMR.jl` and the application only under its own top-level group,
  leaving the root free for M9b's sidecars. The write goes to
  `path * ".partial"` and is renamed over `path` with
  `Base.Filesystem.rename` — not `mv(…; force = true)`, which may
  remove the target first — and, under the default `sync = true`, the
  partial file is flushed to stable storage before the rename and its
  directory after (`F_FULLFSYNC` on macOS, `fsync` elsewhere), since
  closing a file ends in the page cache and a rename can reach the disk
  before the data it names. Element types are HDF5 natives or *limbs*
  (`Float32x2` as two `Float32`), named as a Base-only module prints
  them and matched against the loader's `types`. No Julia type
  definition reaches the file, so a converter can read an old file
  without the old package; do not add JLD2 or `Serialization`. Every
  file carries CRC-32C checksums — the leaf list's (`leaves_crc32c`)
  and one per block of each field set (`data_crc32c`), and the index
  one per part and field set over those — verified on load; HDF5's own
  Fletcher-32 is deliberately not used (it accepts an all-zero chunk).
- **No file of a checkpoint has two writers or two openers** (M7 step
  6b, see "Checkpoints without parallel I/O" under
  [Checkpoints over MPI](#checkpoints-over-mpi)). A shared file
  written from several nodes through MPI-IO lost data on Symmetry's
  BeeGFS (step 6), so HDF5 is used serially only and the data travel
  as messages: the ranks form `k` contiguous I/O groups (`io = :node`,
  the default, by `commnodes`; `:all`; or a number), each group's first
  rank writes a part file `path.<saveid>.<j>.h5` from its members'
  streamed blocks, and rank 0 writes the index (format version 2) last;
  its rename is the commit point, after which rank 0 removes the
  previous parts and orphans. Loading, only rank 0 opens the index and
  broadcasts an in-memory image of it without the data (`bcast`), each
  part is read by one rank, which sends the blocks to their owners, and
  every step that runs on some ranks only ends in `agree_errors`, so a
  failure anywhere throws everywhere and nobody waits on a message. The
  index's external links to the parts are for tools; the loader must
  never follow them (that opens the target). One part lives inside the
  index, so a serial checkpoint is one file; version-1 files (the
  fixtures in `test/fixtures/`) still load. Do not reintroduce parallel
  HDF5 or MPI-IO.

### Index conventions

Index conventions: per dimension `d`, stored indices run `1:N+2G_d+c_d`
(`c_d = 1` in a vertex-like dimension, `0` in a cell-centered one); the
**own** range is `G_d+1:G_d+N+c_d`, the closed range (M22).
`coordinates(fs, b, idx)` — which replaced `cell_center` in M8, and takes the
field set rather than the forest — takes **stored** indices, so own point
`i` is `idx = i + G_d`. Kernels launched by `map_blocks!` get the global index
`(i1, …, iD, b)` with each `i` in `1:N+c_d`, the index of `statearray` and of
`isprimary` too, and add `G_d` to reach the working array — **except** under
`stored = true`, the third range, where the loop runs over `1:N+2G_d+c_d`
and the global index already *is* the stored index, so the kernel adds
nothing. A kernel written for one form is wrong under the other and still
in bounds. Directions are
`δ ∈ {-1, 0, 1}^D` from `alldirections(Val(D))`; `+1` names the high
ghost slab.

The API reference is split by layer, `docs/src/api/{tree,storage,exchange,ode,regrid,interpolate,distributed,internals}.md`;
`docs/src/index.md` is the guide (prose and doctests, plus the status) and
holds no `@docs` blocks. The split is there because Documenter's HTML writer
fails the build on any page over 200 KiB (`size_threshold`), and the single
page had reached 178 KiB; the largest page is now about 40 KiB.

MPI is a weak dependency (`[weakdeps]`): the MPI methods are the package
extension `TreeAMRMPIExt`, which Julia loads only once MPI is loaded
beside TreeAMR.

## Tests

`test/runtests.jl` runs the test files, which are, in its order,
`tree_tests.jl` (M1), `ghost_tests.jl`, `centering_tests.jl`,
`element_tests.jl` (M16), `position_tests.jl` (M22 step 1),
`closed_tests.jl` (M22 steps 2 to 4: the closed layout, stage 0 and its
group count, the primary mask, the reductions, `unify!` and the hook at
an outer face, on uniform meshes and on meshes of two and three levels,
with the bound `N = 2G`; the mirror symmetry of a closed box under every
face kind, stage P, and a bitant's mass and norm),
`reflect_tests.jl` (M10), `outflow_tests.jl`, `rotate_tests.jl` (M12), `halfturn_tests.jl` (M14), `patch_tests.jl` (M17),
`symmetry_tests.jl` (M21: a brick's faces given patch by patch, against
the brick; a brick's seams written as turned glue entries, against the
seams; the kinked strip reduced by a mirror or a half turn, against the
full strip, for interpolated ghosts and `interpolate!`; `Lagrange` on a
set that copies across turned glues only, against the seam),
`interpolate_tests.jl` (M11), `element_interpolate_tests.jl` and
`atlas_tests.jl` (M19), `glue_tests.jl`, `glue_ball_tests.jl` and
`glue_exchange_tests.jl` (M20), `glue_lagrange_tests.jl` (M23),
`interface_tests.jl`, the four in-process
M7 files `partition_tests.jl`, `exchange_tests.jl`,
`regrid_exchange_tests.jl` and `interpolate_exchange_tests.jl`,
`allvariables_tests.jl`, `state_tests.jl`, `fold_tests.jl` (M15),
`regrid_tests.jl`, `bounded_tests.jl` (the bounded prolongation),
`staggered_conservative_tests.jl`,
`relative_tests.jl` (the relative boundary hook), `wave_tests.jl`,
`wave_cell_tests.jl`, `subcycle_tests.jl` (two clocks on one mesh),
`clocks_tests.jl` (M27: the clocks, and the plan of
a step with two of them against a forward replay of the fill on sets of
points; every partial schedule filled from the planned values alone, with
every other one `NaN`; the design's work table),
`unified_tests.jl` (every stored state unified:
`unify!` idempotent on every kind of shared point, `isunified` against
`isequal(v, unify!(copy(v)))`, a state unified bit for bit after every
RK4 step on refined bricks, walls, glues, a mirror at a glue, a seam's
turn and a pair, and the initial-data cycle and the regrid recipe
leaving it so), `burgers_tests.jl`, `imex_tests.jl`,
`type_tests.jl`, `payload_tests.jl` (M28, below), `runner_tests.jl` (the shared runner's last lines),
`thread_tests.jl`, `mpi_tests.jl` (M7) and
`gpu_tests.jl` (M2–M8). The closed blocks of M22 are tested in
`closed_tests.jl` (the layout, stage 0, the mask, walls, levels,
regridding, and the memo of the schedule build), `seam_tests.jl` (the
copies, the axis and the regrid across a seam), `seam_stencil_tests.jl`
(a reduced domain against the full one) and `glue_closed_tests.jl`.

**Pending tests** (M22). While M22 was built on its branch, a test that
needed what a later step rebuilt was pending, marked with that step
(`@pending step "name" …`, `pending(step, name)`; `test/helpers/pending.jl`),
and the workloads printed `# pending until M22 step N: CASE`; none is
left, and `mpi_tests.jl` asserts that none is.

The M7 tests come in two kinds. **In process**, simulated ranks over
test-only communicators, each answering only the verbs its test needs:
`PartitionCommunicator(rank, size)` (`partition_tests.jl`: rank and size,
and the digest gather by replication) for the partition and each rank's
local schedule; `exchange_tests.jl`'s lockstep, which builds every
simulated rank's stages and wires their buffers directly, for the
classification, the layouts, write-once and the bitwise pack/unpack
round trip (the parity factor included), and its
`MailboxCommunicator`, one task per rank with a channel per message,
for the staged driver itself; `regrid_exchange_tests.jl`'s
`GatherCommunicator` (collectives as rendezvous between the tasks, the
mailbox for messages) for `regrid!`, `adapt_to_initial_data!`, the
per-rank buffer search and the refusals, and its `StagingCommunicator`
for the host-mirror path; `interpolate_exchange_tests.jl` over the same
for routed interpolation. **Over MPI**, `mpi_tests.jl` runs the
standalone `mpi_workload.jl` serially in a process of its own (the
reference) and under `MPI.mpiexec()` at `-n 3` and `-n 2`, one thread a
rank, and requires every line byte for byte except the `sum` lines
(`rtol = 1e-12`); `#` lines depend on the rank count and carry the
refusals, the migrations and the negative control,
each asserted on its own. The reference does not run in the test
process: a comparison across processes needs processes that loaded the
same packages, since a package image can carry its own compiled copy of
a Base function, built for the image's CPU target, which then runs in
place of the system image's. FastPower's `hypot`, from a cache built for
a generic CPU, made the reference differ from the ranks in the last bit
on Symmetry's H200 nodes once the test process had loaded it through
OrdinaryDiffEq ([HISTORY.md](HISTORY.md#distributed-meshes)). The
workload's last compared line, `packages`, is a digest of the names of
the packages it loaded, and fails if they differ. The launches are
compilation-bound (about 55 s each), so how many run at once follows
from the run's core budget (*Processes and the core budget* below), not
from the machine. On a budget of twelve cores or more `test/mpi_jobs.jl`
starts all three at the start of the process that runs `mpi_tests.jl`
(`early_launches`); on six or more `mpi_tests.jl` starts them together
(`concurrent_launches`); on less it runs the reference, the three-rank
job and the two-rank job one after the other (the three ranks beside
the reference outgrew the 7 GB macOS runners CI had and timed out).
`TREEAMR_TEST_MPI_CONCURRENT=0/1` decides it by hand. On a budget below
four cores (`three_ranks`, or `TREEAMR_TEST_MPI_THREE=0/1`) the
three-rank job is skipped: on CI's former 3-vCPU macOS runners three ranks got
less than one core between them and missed the 900 s deadline even
alone, while two ranks there and three on Ubuntu's 4 vCPUs take about
4 min ([HISTORY.md](HISTORY.md#development-environment-and-ci)), so a
run on the default budget of three cores compares the two-rank job
only. The quick tier (*Tiers* below) runs the workload's quick cases
(`quick_main`: one wave with the negative control, Burgers with the
fixup, one regrid cycle of the tracked pulse), serially and at two
ranks, and asserts the comparison and the control. Each rank runs with
`--heap-size-hint=1G`, which holds it to about 2.0 GB at no cost in
time, against 3.0 GB without. A job that runs out of time reports its
processes, each rank's backtrace and the machine's load, and a job that
finishes logs its time. Keep
`mpi_workload.jl` self-contained like `thread_workload.jl`, its
non-`#` output independent of the rank count, and a new case's lines
deterministic. `mpi_device_workload.jl` and `mpi_device_tests.jl` are
its device counterpart, run by hand (see Commands), never by
`Pkg.test`.

**Complex and vector-valued sets** (M28). `payload_tests.jl` holds a set of
`ComplexF64`, of `SVector{3,Float64}` and of `ComplexF32` over a `Float64`
forest beside one real set per component (`payload_sets` in
`helpers/payload.jl`), random in every stored value, and asserts that they
stay equal bit for bit, signs of zeros included: through a fill, `unify!`,
a regrid and the fill after it (`payload_cycle`) in every kind of
centering and with the conservative and the element operators; the first
two also over a wall, a rotating seam, alone and as a `RotationPair`, a half-turn seam, an
aligned glue and a kinked one with its stage A; and through `interpolate`
with first and second derivatives, folds, a region and an atlas. The
masses and norms, the refusals and the checkpoint round trip follow.
`gpu_tests.jl` compares both kinds of payload with the host on each
backend, and `mpi_workload.jl`'s `PV` case takes a vector-valued set, which
crosses MPI through a derived datatype, through every message. StaticArrays is a dependency of the test environment only.

**Checkpoints** (M9a; the companion package TreeIOHDF5's from 0.2.0 to
0.4.1, back in M26). The checkpoint files load HDF5 through
`helpers/checkpoint.jl`, which every test process includes (0.2–0.4 s a
process on the laptop) and which names the extension `CKPT`, through
which the tests reach its test hooks (`FAIL_PART`, `OPEN_LOG`,
`MAX_MESSAGE`) and internals:

| File | What it checks | Tier |
|---|---|---|
| `checkpoint_tests.jl` | the bitwise round trip over every centering, `Float64`/`Float32`/`Float32x2` and every face kind, through a fill; the refusals with their reasons; the checksums (a damaged block, a recomputed one, missing ones); the atomic write and a failing I/O process; plain data; `checkpoint_environment` and the provenance; the version-1 files of `test/fixtures/`, written by M7 step 6's writer; and the file TreeIOHDF5 0.2.14 wrote, which must load and, saved again, be the same file object for object but for the provenance and the save id | quick, but for the round trips beyond a line in a `Float64` geometry and the TreeIOHDF5 file |
| `checkpoint_restart_tests.jl` | restarts that continue byte for byte through regrids: the wave, Burgers, the rotating quadrant, the half plane; a unified state loads unified, a perturbed one as it was | gate |
| `checkpoint_geometry_tests.jl` | rotating seams and their pairs, half turns, element sets beside cell sets, forests of patches with their glue, a symmetry of their own, a set interpolated across a glue and the seven-patch ball, each with the refusals of a file that hides what it needs; a brick's file as before patches | gate |
| `checkpoint_components_tests.jl` | sets declared by components: Cartesian ones with their keywords, chart groups on the half ball, the refusals | gate |
| `checkpoint_device_tests.jl` | the round trip through a device named by `TREEAMR_TEST_BACKEND`, with `gpu_tests.jl`'s `TREEAMR_TEST_DEVICE_ONLY` and `TREEAMR_TEST_T`; the CPU backend in the gate | quick on a device |
| `checkpoint_partition_tests.jl` | a save over a communicator that lacks a verb is refused by its name | quick |
| `wasm/runtests.jl` | not a file of the suite but a CI job of its own, in its own environment: TreeAMR compiled ahead of time to a WebAssembly module, compared with native Julia on meshes its warm-up has and has not seen ("CI and coverage" below) | the schedule's |
| `checkpoint_mpi_tests.jl` | `checkpoint_mpi_workload.jl` serially and at three and two ranks, with cross loads | gate |

On the laptop at one thread (2026-12-19) the six files without
subprocesses take 184 s in one process, and their quick share 54 s
before the TreeIOHDF5 file and the CPU device test moved to the gate.
In the local run with them (2026-12-19, 412 s of tests, passing)
`checkpoint_tests.jl` took 39 s in a group that ended at 174 s, while
the longest group, without a checkpoint file, ended at 327 s, so the
quick share does not lengthen the run as the groups fall. On Metal,
device only, the round trip through the device takes 9 s beside
`gpu_tests.jl`. Files written by TreeIOHDF5 0.1.11 (with TreeAMR
0.2.12) and 0.2.14 (with 0.4.1), serially and at two ranks, load
serially and at two ranks, their cell sets bit for bit against a
rebuild and 0.1.11's half-open vertex set refused with its reason (a
scratch check, not a test: the suite holds the 0.2.14 fixture). In
the gate on Symmetry (bounds-checked, 2026-12-19) the files took
`checkpoint_tests.jl` 210 s, `checkpoint_geometry_tests.jl` 191 s,
`checkpoint_mpi_tests.jl` 174 s, `checkpoint_restart_tests.jl` 83 s,
`checkpoint_components_tests.jl` 42 s and the other two under 5 s each;
the weights in `test/test_groups.jl` are these.
The checkpoint workload is `mpi_workload.jl` reduced to the cases that
end in a checkpoint — a rank without blocks (E2), a rotating quadrant
and its pair (Q2), a single leaf at the axis (QE2), an element set
beside a cell set (EC), both over the annulus of patches (PC), a set
interpolated across a glue (GC) — and the chunked restarts (C, C1) and
the refusals: saves with `io = :all`, `2` and `:node`, a part from
another save, a missing part, orphans, a failed I/O process, and the
`OPEN_LOG` hook showing that no file is opened by two processes. It
stays a workload of its own, since it loads HDF5 and its runs wait for
one another's files: each run writes to one directory
(`TREEAMR_CHECKPOINT_DIR`), and a run that loads another rank count's
files waits for that run's marker (`TREEAMR_CHECKPOINT_FROM`), so the
serial reference, three ranks and two ranks may run at once.
`checkpoint_mpi_tests.jl` runs the reference serially in the test
process, in a module of its own, as TreeIOHDF5 did — where
`mpi_tests.jl` runs its reference in a process of its own, for the
package images above — **(open)** whether it should too, since it steps
the restarted runs as well; it has not shown the difference so far —
and the ranks one thread each through
`launch_checkpoint_workload` in `mpi_jobs.jl`, both jobs beside the
reference where the budget has six cores (`concurrent_launches`), one
after the other where it has not: 190 s on the laptop, the three ranks
74 s and the two 67 s. The quadrant's and the chunked restart's files
load unified (`isunified`) at every rank count, their own and the
others'.
The wave
study comes in two halves: `wave_tests.jl` is the **vertex-centered**
one (M8a), and `wave_cell_tests.jl` is the M3 cell-centered study kept
verbatim so its numbers stay under test. `imex_tests.jl` runs the wave
and Burgers studies a second time through IMEXRungeKutta's explicit
`RK4` and `SSPRK33`, by owner, with a `state_partition` helper built
from `threadchunks`; it also asserts that a stage limiter's correction
never reaches the state (the drift of a conserved total is the step
limiter's injection) and that OrdinaryDiffEq's Shu–Osher SSPRK33 is
different there. Its names clash with OrdinaryDiffEq's (`RK4`,
`SSPRK33`), so it uses `import IMEXRungeKutta as IRK`.

`subcycle_tests.jl` holds the reference step of time subcycling
([SUBCYCLING-FD.md](SUBCYCLING-FD.md)), which `subcycle.jl` below
defines, and the step on parts of the mesh that has to reproduce it. Of the
reference: the points
that keep the fast calculation, against masks written out in 1D and
counts in closed form in 1D to 3D, where the primary of a shared point
lies on the slow block included, and against `SubcyclePlan`'s mask; the step bit for bit the fast or the
slow calculation at every copy; the time each stage's right-hand side
gets; one clock equal to global stepping, bit for bit with the same stage
arithmetic and to `1e-13` with OrdinaryDiffEq's `RK4` for a source that
depends on time; fourth order in time on a fixed mesh against an accurate
solution of the same semidiscrete equations (and the 3/8 rule's and
SSPRK33's orders), apart for `u` and `v` and for the points of either
clock; orders 2 and 4 under joint refinement with the two Laplacians, in
1D and 2D, for waves crossing the change of clock both ways, with the
error at the finest resolution within 1.01 and 1.5 times global
stepping's; each on a refined mesh and on a uniform one; and `isunified`
after every slow step. The control holds the slow points still during
the fast steps, which leaves first order in time and no convergence
under joint refinement.
Of the step on parts of the mesh (`partial_step`), poisoned throughout: two
steps of a forced wave against the reference's, to `450 eps` of each
variable's maximum at every copy (on the laptop they are the same bits), in
1D, 2D and 3D, on periodic, reflecting and outflow faces and on outer ones
with a hook that depends on time, one that prescribes the walls and the
relative one, on one refined region, three levels, a change of clock a
block away from the change of spacing and a uniform mesh, with both
Laplacians; RK4, the 3/8 rule, SSPRK33, the midpoint rule and Euler's
method, with the state vectors each takes; a reach one too small, which gives `NaN` with poisoning and a wrong
finite number without; a right-hand side given the wrong time, which is
seen; one clock bit for bit global stepping; the rates over many steps;
each operation writing its points and no others, each box launched once, by
its owner, in whole rows; and the refusals. `gpu_tests.jl` makes the
comparison on every backend, and `thread_workload.jl` prints a few steps'
digest. Of the step's stability, by its matrix made column by column from
`partial_step!`, against global stepping's: no faster growth, and no larger
product of 256 steps, at a refined root's corners with both Laplacians and
with dissipation, in 1D for nine ways two clocks can lie, and over a cycle of
four clocks; and in 3D the growth rate a long run finds
([the tested range](#two-clocks) is a study's, not the suite's).
The quick tier runs the 2D cases with the fourth-order Laplacian,
one dimension each claim being enough and 2D the cheapest, since the
package image holds part of its code; the others run in the gate tier.

`position_tests.jl` holds the positions from integer coordinates (M22
step 1, *Positions* under [Centerings](#centerings)): every stored point
of every centering grouped by its exact place, each group at one
position bit for bit, on a refined mesh of non-dyadic extents in `D = 1,
2, 3`, `Float64` and `Float32`, and on a 1D mesh refined to level 21
where `Float32` cannot hold the integer coordinate; the kernels, the
folds, the flagging sweep and the hooks against `coordinates`; the
ghosts of a uniform brick after a fill of the positions; the extents
tiling bit for bit, on a forest of patches too; and every own point
located where `coordinates` puts it, the high outer face included.

`element_tests.jl` holds the element centering's own tests (M16): the
tables against closed forms for `P ≤ 4`, each table's exactness and
`M_c R = Iᵀ M_f` in `BigFloat` and after rounding; the centering, its
refusals and the element family's; a schedule whose type is the same
for every layout, under `@inferred`; every position at its node bit for
bit, and every equally spaced position from its integer coordinate;
the GLL norm and
mass; and the fill against an oracle of its own (`element_oracle`),
which finds the blocks across each face by `neighbor_keys` and
evaluates the Lagrange polynomials and the GLL quadrature at the
positions `coordinates` gives, without the package's stencils. From a
`NaN` prefill every face ghost is its rule's value and every edge and
corner ghost is still `NaN`; fine ghosts are exact for `Q_P` data and
coarse ones for `Q_{P−1}` and not `Q_P`; the adjoint identity holds
across every coarse-fine face; the regrid is exact for `Q_P` both ways
and coarsening undoes refining for any data.
`element_interpolate_tests.jl` holds point interpolation on element
sets (M19): exactness on `Q_P` with every derivative the element has,
for `D = 1, 2, 3`, `P ≤ 4` and `G = 0, 1`; a node's value at its node,
for every node not on a block's upper face; the measured rates; `NaN`
ghosts changing nothing, and the state vector giving the working
array's bits; the mirror across a reflecting wall bit for bit; the
`exclude` test at the Gauss–Lobatto positions; the refusals; and both
bases' weights inferred in `Float64` and `Float32` for every order a
kernel asks for, since a weight the compiler cannot type runs on the CPU
and not in a device kernel, which CI has no device to try.
`gpu_tests.jl` evaluates `ElementPolynomial` in its kernel on the
backend, from the working array and from a state vector at located
points, against the host.
`interpolate_tests.jl` also holds the grids (M19): their values those of
`collect(grid)` bit for bit, a line and a plane in 3D included, and
their points those their constructors describe; `element_interpolate_tests.jl`
the element lattice; `patch_tests.jl` the `PatchGrid`. It also holds,
since CI has no device to try them, the location kernel's body on a
forest of patches with and without face folds (the full thirteen-patch
ball and a reduced seven-patch one, `PatchPoint`s and an atlas) and the
chain rule's at orders 0–2, read as LLVM code on the CPU for a dynamic
field access, an allocation, a `MethodError` or a dynamic call, any of
which a device refuses to compile ("Symmetries on patches").
`atlas_tests.jl` holds the atlas (M19): physical derivatives to second
order against inverse maps differentiated by hand (`inverse_derivs` in
`helpers/interpolate.jl`), for affine, `sinh` and shear maps;
`multi_indices`' order; the identity atlas bit for bit with none,
across a reflecting wall; the annulus's polar atlas choosing each
point's patch and marking its hole; a physical `exclude` region against
the mapped nodes; and the refusals of a missing method and a broken
contract. `interpolate_exchange_tests.jl` holds the located batches over
simulated ranks (M19): element sets across a wall with `:mark`,
`Lagrange` through `locate`, `PatchPoint`s and two atlases bit for bit
the serial values at uneven splits, a batch evaluated twice, the
distributed element lattice, and the refusals of `locate` and of the
evaluation on every rank; `mpi_workload.jl`'s `L2` case is the same
through MPI. The element cases in the other files: `exchange_tests.jl` (every transfer in the one phase-1
stage on every rank, the lockstep fill bit for bit, the mailbox driver
under the phase-1 tag), `regrid_exchange_tests.jl` (the regrid stage
over 1–7 ranks, and `regrid!` beside a cell set with a hook),
`type_tests.jl` (`Float64`, `Float32` and `Float32x2`),
`payload_tests.jl` (a complex and a vector-valued set), `gpu_tests.jl`
(the fill and the regrid on every backend, and every element group
flat and shaped bit for bit, the one-tap path and the mirrored copies
included), `thread_workload.jl` (three element cycles) and
`mpi_workload.jl` (three element sets, with a `#` line counting the
prolongations received across ranks and the refusal of an element
order that differs on one rank only; `mpi_tests.jl` asserts the one
stage, the conserved mass, the received prolongations and the refusal,
and counts 24 changing regrids).

`glue_tests.jl` holds the sets interpolated across a glue (M20) on 2D
forests: the kinked torus of `bench/coupling/torus.jl`
(`helpers/glue.jl`), whose ghosts reproduce a patch's polynomial of
degree `glue - 1` to rounding and converge at the glue order; the
annulus, declared aligned, bit for bit the copy; two patches glued low
to low and high to high; the refusals at schedule build; the closed
state and its round trip; the folds over the primaries and the norms
counting each point once; `regrid!`'s guard; and `glue_positive`, on the
torus, the disk and the ball: one point exactly where the plain stencil
has a negative weight and its bits elsewhere, and a fill that is monotone
and enlarges no difference, which the plain stencil fails on the same
spike. `glue_ball_tests.jl` holds the same on the seven- and
thirteen-patch balls of TreeMultiPatch, written out again in
`helpers/ball.jl`, since the test environment cannot depend on a
package that depends on TreeAMR, which builds the five-patch disk the
same way in two dimensions (M25): a patch's polynomial at every ghost,
faces, cube edges and patch corners included, with the outer sphere's
plane from the hook; the state's length, its round trip, every copy of
a point one number after a fill, and a fold over the primaries counting
the ball's distinct nodes, each once (`(M + 1)³ + mN (6M² + 2)`, `M =
nN`, the outer sphere included); the fill of data with the cube's symmetries keeping
them to `1.6e-14` against an interpolation error of `5.5e-4` at two
roots per side, which an off-center window breaks and a polynomial does
not see; `chart_aligned`'s widths on the thirteen-patch ball, one along
the radius between outer shells and along both angles between the
layers; and the refusals of a wrong declaration and of a cube too
coarse for its corner ghosts. `glue_exchange_tests.jl` holds them over
simulated ranks, as tasks over `helpers/regrid_exchange.jl`'s rendezvous
communicator: the kinked torus and the seven-patch ball, two variables,
over 2, 3 and 5 ranks, bit for bit the serial fill, with no collective
call in the fill, every ghost sent received and stage A's means the
serial ones; a fold over the primaries counting each point once; a
refusal of the glue plan raised on every rank; a `glue_positive` fill,
and its refusal where the ranks disagree on it; and a regrid whose kept
blocks move between ranks as the serial regrid moves them.
`mpi_workload.jl`'s `G2` is the kinked torus through MPI: a fill, the
reductions, a regrid and the fill again, with a `#` line counting the
ghosts received; `mpi_device_workload.jl`'s `G2` the same on a device,
whose `#` line `mpi_device_tests.jl` reads for the ghosts received and
the messages staged through host mirrors. `gpu_tests.jl` runs the kinked
torus and the seven-patch ball on every backend against the CPU: the
state's round trip, the fill, the folds over the working array and over
the state vector, a right-hand side through the whole state, and in 2D
a regrid.
`glue_lagrange_tests.jl` holds `Lagrange` on sets interpolated across a
glue (M23), through atlases with physical first derivatives: its rates
near both glues and the wrap of the kinked torus at `n = 4` and 6, and
near the faces, edges and patch corners of the seven- and thirteen-patch
balls at `n = 6` (`chart_jacobian` for both layouts is in their
helpers); one value from either side of a glue, through an atlas that
places the glue's points in the other patch, and on the ball at the
cube's face, edge and corner points named in each patch holding them;
the kinked strip reduced by a mirror or a half turn against the full
strip, values and first and second derivatives past the planes; and the
refusal of a set that copies across a kinked glue.
`interpolate_exchange_tests.jl` has the same over simulated ranks: on
the kinked torus, the strip's own mirror and half turn and the
seven-patch ball, each rank fills its ghosts and interpolates, bit for
bit the serial values.
`mpi_workload.jl`'s `T2` writes a brick's quarter and half turn as glue
entries (M21) and prints whether the fill and a regrid at the seam are
the brick seam's, which they are bit for bit at every rank count;
`gpu_tests.jl` fills and regrids the same on every backend.

`patch_tests.jl` holds the multi-patch forest's own tests (M17), each
claim stated against a forest with no glue, as M12's are against the
full plane. Every refusal of the patches form by its reason. A
one-patch forest against the brick in `D = 1, 2, 3` — leaves after a
refinement and balance, neighbors, walls, geometry, patches, roots — and
a brick's digest against the formula from before M17. Neighbor finding
across a glue against an independent continuous oracle (the
`…_across` maps, which fold a point over a glued face, a cube edge
included): a 1D loop with reversed glues, the 2D ring, a 2D pair with
swapped and reversed axes, and a 3D cubed sphere whose glue is derived
from the cube faces' frames, at one and two levels, keys, crossing slot
and the virtual offsets of finer neighbors. A patch glued to its own
opposite face is a periodic brick; conformity at the glue, by
`balance!`, `isbalanced`, the checked `leaves` path and the interface
schedule's bug check. The fill: a brick cut into patches glued as it
was, every centering, uniform and refined beside the glue, equal to the
brick over every stored point (`compare_matching_blocks`); cut at a
patch corner, an element set and a cell set with `G = 0` along one of
the two dimensions equal to the brick, every other layout refused;
seven layouts laid out with swapped, reversed and cycled axes, every
centering refused or filled with no undefined ghost and equal to the
brick through the layout map (to 1e-14 where refined beside the glue,
whose sums run in another order); the annulus, every 2D centering and
the element one, each ghost what the patch across owns; the cubed
sphere, every cell and vertex set refused and an element set exact.
`WithPatch`: two patches on one chart box filled through it, so that
they hold different data at the same position, in `D = 1, 2, 3`, equal
to the brick through the layout; every boundary form handed each outer
ghost its block's patch on the ring; on a brick the forms with and
without it bit for bit; its refusals; and point location (M19):
`PatchPoint`s on the annulus giving the brick of four times the roots
bit for bit, a point on a glued face kept in the patch it names, and
the refusals of plain positions (on a forest of one patch too),
`Lagrange` and unknown patches. The M17 oracles are at the end
of `ghost_oracles.jl` (below). Elsewhere: `exchange_tests.jl` fills the
cubed sphere's element set, a swapped and reversed 2D pair refined at
the glue, and a 3D cyclic layout over 2, 3 and 5 simulated ranks, bit
for bit with the serial fill and with turned packs present; `rotate_tests.jl`
and the seam oracles read the `Crossing`; `gpu_tests.jl` runs the four
`WithPatch` kernels on every backend; `thread_workload.jl` and
`mpi_workload.jl` have the annulus, the laid-out pair and the sphere
(below).

These files are not tests:

- `oracles.jl`, `ghost_oracles.jl` — deliberately naive, independent
  reference implementations (bit-plane Morton comparison, exact `Rational`
  box geometry, analytic polynomials, Gauss–Legendre cell averages). Property
  tests compare the package against *these*, never against the package's own
  neighbor search or geometry. Keep that independence when adding oracles.
  The M10 oracles live at the end of `ghost_oracles.jl`: `faces_forest`
  (three levels against the walls), `parity_data` (polynomials of
  definite parity), `undefined_ghosts` (the `NaN`-prefill check that
  catches a ghost read before it is written) and `reflecting_vs_doubled`
  (a half domain against the doubled domain it folds). The M12 oracles
  follow them: `unfolded_forest` (the full plane built from the
  quadrant's leaves turned in exact `Rational` boxes),
  `seam_neighbor_mismatches` and `seam_conforming` against it;
  `rotating_data` (a scalar and a vector covariant under the turn and
  under no mirror, smooth or polynomial, its constants in the argument's
  real type so a `Float32` device evaluates it), `rotating_forest`,
  `undefined_rotated_ghosts`, `rotating_vs_quadrupled` and
  `rotating_pair_vs_quadrupled` (the quadrant against the full plane
  `quadrant_and_full` builds, every stored point), `hook_regions_leave`,
  and the regrid oracle `rotating_regrid_vs_quadrupled`. Beyond those,
  `rotate_tests.jl` holds the rigid-rotation advection (conservation
  through the seam), interpolation beyond it, and the wave on a quadrant
  against the full plane (`rotating_wave`, scalar and vector, which the
  vertex-centered seam planes keep equal bit for bit).
  `nested_octant` is the downstream's nested mesh, whose prolongation
  levels run as one group of stages, and `fill_stagewise!` runs a fill
  through the package's stages in groups of the caller's choosing, in
  reverse level order if asked: the oracle for the stage groups'
  dependency check.
  For M14 the same oracles for a half plane: `unfolded_halfturn_forest`,
  `halfturn_neighbor_mismatches`, `halfturn_conforming`, `halfturn_data`
  (invariant under the half turn and under neither a quarter turn nor a
  mirror), `halfturn_forest` (and, with `full = true`, the full plane),
  `undefined_halfturn_ghosts` (with `poison_low_walls!` under symmetric
  walls), `halfturn_vs_doubled`, `halfturn_hook_regions_leave` and
  `halfturn_regrid_vs_doubled`, exact against the full plane where `d2`
  is cell-like and to the measured interpolation bound where it is
  vertex-like (see *Half turns*).
  For M17, at the end: `fill_patch_arbitrary!` and
  `patch_arbitrary_hook` (data and boundary values from `place(p, x)`, a
  meaning given to a patch's exact positions apart from the glue table:
  the brick's own position for a brick cut or laid out, by the exact
  affine map), `compare_through_layout` (every written point against the
  brick, through that map), `patch_ghost_mismatches` (each ghost against
  what the donor owns where an independent `across` folds it) and
  `undefined_patch_ghosts` (the `NaN`-prefill check).
- `wave.jl` — the scalar wave equation as an application of the mesh
  (`WaveProblem`, `wave_rhs!`, `wave_errors`, `track_pulse`,
  `uniform_pulse`). It lives in the tests because the package has no
  physics.
  Every entry point takes `centering`, defaulting to `vertexcentered(D)`;
  `wave_forest` does not, because a centering does not change how space is
  cut into blocks.
- `subcycle.jl` — time subcycling on two clocks as an application of the
  mesh, on the wave problems of `wave.jl`: `reference_step` computes one
  step of `H` and two of `H/2` on the whole mesh, for any
  `ExplicitTableau`, and keeps the second at every point that a fast
  block holds (`retained_fast`, found from the points' exact integer
  places without the package's search, so that it can serve as an oracle).
  `two_clock_step` takes the two calculations as functions and `evolve`
  the step. `partial_step!` is the step an application would run: the loop
  over a `SubcyclePlan`'s stages, for any explicit tableau. The right-hand
  side, `clocked_wave!`, serves both, with the second-order Laplacian and
  with the fourth-order one (`G = 2`, prolongation order 6).
- `helpers/range.jl` — what the step's stability is measured with, for
  `subcycle_tests.jl` and `bench/subcycle_range.jl`: the wave equation with
  Kreiss–Oliger dissipation (`damped_clocks`), the meshes (`range_case`), RK4's
  limit on a uniform mesh, the wave's energy, a step's matrix on the
  primaries (`step_matrix`) and the fastest-growing mode without one
  (`growth`).
- `burgers.jl` — Burgers' equation as a **conservative** application
  (`BurgersProblem`, `burgers_rhs!`, `burgers_errors`, `track_shock`,
  `uniform_shock`), the M8b counterpart of `wave.jl`: the three-step
  right-hand side, a cell-centered state with `G = 2` and `D`
  face-centered flux sets with `G = 0`, and `fixup = false` as the
  negative control for conservation. It reuses `to_backend` and
  `convergence_rate` from `wave.jl` and `cell_average` from
  `ghost_oracles.jl`, so `runtests.jl` includes it after both.
- `thread_workload.jl` — a standalone script, not `include`d. The thread
  count is a command-line argument to Julia, so the M5 acceptance test runs
  this in subprocesses at two thread counts and compares their output byte
  for byte. It is deliberately self-contained (its own RK4 and SSPRK3, no
  ODE package) so a subprocess starts in a couple of seconds; keep it that
  way, and keep everything it prints deterministic. Its cycles cover
  periodic and outer boxes, both centerings, reflecting walls (`…r`),
  rotating quadrants with a `RotationPair` fill (`…q`, M12), the
  conservative Burgers cycle (`B…`), element sets (`E…`, M16) and
  forests of patches (`P…`, M17): the annulus refined once in every 2D
  centering, the wave evolved on the cell and vertex sets; a brick cut
  in two with its second half's axes swapped and both reversed, refined
  beside the glue so that both phases hold turned transfers; and the
  cubed sphere's element set. Their data come through `WithPatch` from
  one callable type, so the cases share their kernels, and
  `thread_tests.jl` asserts their turned-transfer counts, so that a case
  cannot silently stop crossing the glue.
- `mpi_workload.jl` — the M7 counterpart, standalone too: the argument
  `mpi` makes its forests distributed over `MPI.COMM_WORLD`, and rank 0
  prints the digests gathered in block order. Its forests of patches
  (M17, `patch_case`) are the annulus with 16 roots, so that blocks on
  either side of a glued face have different owners, in every centering,
  and the cubed sphere's element set, each filled and hooked through
  `WithPatch`; a `#` line counts the transfers each rank receives across
  a glue, and the refusals include a forest glued otherwise on one rank
  only, which only the digest's glue term tells apart. Without `mpi` it
  is the serial reference, which `mpi_tests.jl` runs in a process of its
  own, like the ranks; its last line names the packages it loaded.
- `mpi_jobs.jl` — the launcher of those jobs, the serial reference among
  them (`launch_workload`, `finish_workload`, `concurrent_launches`,
  `early_launches`, `three_ranks`), which `runtests.jl` includes before
  the first test so that the jobs can start early, in the process that
  runs `mpi_tests.jl`.
- `helpers/` — the definitions of several test files (`ghost`, `centering`,
  `reflect`, `rotate`, `interpolate`, `partition`, `exchange`,
  `regrid_exchange`, `state`, `walls`, `patch`, `seam`, `payload`) and the
  meshes of two clocks (`clocks`), split off from their tests so
  that every test file runs on its own: the simulated communicators,
  the lockstep fills, the rotating-wave problem, the interpolation
  polynomials and the rest. A file keeps its tests and says where its
  definitions went. A definition that a second test file calls goes
  here, with the definitions of the file it came from.
- `test_groups.jl` — the helper files, the list of test files with
  their weights and tiers, and the cores the files with subprocesses
  use (see *Tiers* and *Processes and the core budget* below).
- `shared/TreeTests.jl` — what every Tree* suite shares
  ([TESTING.md](TESTING.md#shared-test-code)): the tier, `@tier` and
  `@tier_each`, the core budget, the machine-wide lock, the layout of a
  suite over processes (`suite_plan`, `run_suite`) and what a run
  prints. The other
  repositories include it from the TreeAMR they test against, so its
  exported names change as the public API does.

**The suite is compilation-bound, not kernel-bound.** Measured: annotating the test
applications' kernels `@inbounds` made `wave_rhs_kernel!` 6.8x faster
and left the suite at 3m11 against 3m14, inside the 7 % run-to-run
noise; the same treatment of `test/thread_workload.jl` moved its 18.8 s
by 2 %. CI gains nothing from such a change in any case, since
`check_bounds: yes` overrides `@inbounds` package-wide.

**Tiers.** The suite runs in three nested tiers, chosen by
`TREEAMR_TEST_TIER`: `quick` unless set, `gate`, `full`
([TESTING.md](TESTING.md) has the rules, the five runs and their
budgets, which hold for every Tree* repository). `test/test_groups.jl`
gives each test file the first tier that runs it, and
`@tier :gate @testset …` does the same for a testset, and `@tier_each`
for each iteration of a `for` testset. A testset left
out is still a testset there, holding one skipped test, which the
summary counts as broken, and the run ends with the names of what it
left out: a green tick claims no more than it ran. A file named on the
command line runs whatever its tier.

- **Quick** is sized for a GitHub job of ten minutes and the laptop's
  five, and holds each layer's main path: the tree; the ghost fill in
  every centering, with outflow faces and the relative hook; the
  interface restriction; the partition over simulated ranks; the state
  vector, the folds and `AllVariables`; regridding; point interpolation;
  the wave in both centerings, Burgers and the staggered conservative
  family; and every stored state unified (`unified_tests.jl`), which is
  the closed blocks' share of the tier; and of the checkpoints, the round
  trip along a line in a `Float64` geometry, the refusals, plain data,
  the version-1 files, a communicator without a verb and a named device.
  Of the files that start subprocesses it holds the shared runner's
  (`runner_tests.jl`) and the comparisons themselves, on quick cases of
  the workloads (the argument `quick`):
  two cycles of `thread_workload.jl` at one thread and at three, and
  three cases of `mpi_workload.jl` serially and at two ranks.
- **Gate** is everything else, which is the whole suite: elements,
  positions, the closed blocks' own file, reflecting walls, the seams,
  patches and their symmetries, the atlas, the glues, the exchange, the
  regrid and the interpolation over simulated ranks, the bounded
  prolongation, IMEX, the element types, the device tests (on the CPU
  backend unless `TREEAMR_TEST_BACKEND` names a device), the
  checkpoints' other round trips, restarts, forests beyond a brick,
  components and the file TreeIOHDF5 wrote, and the full workloads at two
  and three ranks, the checkpoint workload's among them.
- **Full** holds nothing of its own. TreeAMR's full run is the gate's
  two jobs, the device tests on four GPUs (`jobs/mpi-gpu.toml`) and the
  downstream suites.

A new test starts in the quick tier and moves when the quick run is
measured over its budget; `TREE_TEST_VERBOSE=1` prints every testset's
time, which says what to move. Moving a testset costs the gate nothing,
since the gate tier runs the quick one's tests already. A claim made in
`D = 1, 2, 3` whose third instance is the slow one keeps the first two in
the quick tier (`@tier_each (D == 3 ? :gate : :quick)`), and the
interpolation's exactness its orders up to 4.

Whole areas are cut by file, though.
That falls short of TESTING.md's rule that the quick tier keeps every
claim and drops instantiations: reflecting walls, the seams, patches,
glues, elements, the bounded prolongation and the exchange over
simulated ranks have no test in the quick tier at all, and are first
tested by the gate. That is Erik's decision (2026-12-09), on a
measurement: the cheapest instance of every claim in the 24 gate-only
files takes about 735 s of bounds-checked process time, each file
alone at one thread on a Trillium node (job 3065398; all of each file,
2217 s), while the quick run had 25 s of the laptop's 300 to spare
(275 s) and one to three and a half of a GitHub plain job's ten
minutes. A
narrower cut, one or two claims an area at about 150 s, was weighed
too. The gate covers these areas before every merge.

**Processes and the core budget.** Compilation within one process is
serial, so a run splits the suite over processes; how many follows from
its **core budget** (`core_budget`: `TREE_TEST_CORES`, three unless
set), never from the machine it finds itself on. Until 2026-12-02 the
suite looked at the machine instead, and a plain `Pkg.test()` on a
laptop of twelve threads started eleven Julia processes
([HISTORY.md](HISTORY.md#development-environment-and-ci)).
`test/runtests.jl` with no file names asks the shared module's
`suite_plan` for the layout: `split_budget` gives a run started with one
thread as many processes as its budget has cores, and a run started with
more threads keeps them, up to the budget, in the processes that fit.
`pack_groups` splits the plain files by their weights, heaviest first
into the lightest group; a file in the quick tier has a weight for each
tier, since what it leaves to the gate changes its share; a group
lighter than a minute of weight gets no process, since each pays the
shared compilation again;
`TREEAMR_TEST_GROUPS` sets the number by hand. The files that start
subprocesses of their own (`runner_tests.jl`, `thread_tests.jl`,
`mpi_tests.jl`) run in a process of their own after the groups, so that
their subprocesses do not come on top of them; on a budget of 24 cores
or more, twelve are set aside for that process (`SPAWNING_CORES`, which
the suite states, since only it knows what its subprocesses are) and it
runs beside the groups. Every working process counts against the budget,
the ranks of an MPI job among them (see the M7 tests above for what the
MPI test does on which budget), and the thread-independence test's
second thread count is the budget's, up to four. The process that starts
the others has loaded neither the package nor the helpers and only
waits, so it does not count. Each child gets the parent's project and,
through `Base.julia_cmd()`, its `--check-bounds` and `--code-coverage`;
the parent prints each one's output when it ends and fails a process
that fails. Until then the log has one line as each test file starts and
one as it ends (`report_progress`, which the parent copies from a file
the children append to), so that a run killed at its time limit says
which files it was in. `--plain` and `--subprocesses` narrow a run to
the groups or to the files with subprocesses, which are the two jobs
CI's quick run has, and `--shard=k/n` keeps the `k`th of `n` shares of
the plain files by weight, for a CI run split over jobs.

A run holds the **machine-wide test lock**
(`with_test_lock`, a directory `~/.julia/tree-tests.lock` with its
owner's process id): one test run at a time on a machine, across
sessions and repositories, since a budget per run does not bound the
machine when several start at once. A second run waits and says which
process holds the lock; a lock whose process is gone is removed. A CI
runner and a Slurm job take none, since their runs are meant to share a
node (`TREE_TEST_LOCK=0` anywhere else). Every run prints each file's
wall time, the total, and as its last line whether it passed and in how
many seconds, which `ci/gate.sh` reads. The processes of a suite print
theirs under their group's label (`Group 3 of 5: passed in 98 s`, from
`TREE_TEST_GROUP`), so that the run's own line is the only one that
starts with the package: the parent copies each group's output into the
log as the group ends, and a run killed before its own line then has
none, which `ci/gate.sh` reports as unfinished rather than as a group's
"passed" ([HISTORY.md](HISTORY.md#development-environment-and-ci)).

What makes any split correct is that **every test file runs on its
own**, after the helper files. A definition that another test file
calls therefore lives in `test/helpers/`, never in a test file;
`runtests.jl <file>` running each file alone checks it.

Grouping is the cheap form of parallelism here, and the only one that
pays: a group shares its compilation among its files. One process per
file pays the shared compilation once per file, 1889 s summed against
686 s in one process, and was barely faster (630 s at four at once);
[HISTORY.md](HISTORY.md#development-environment-and-ci) has the
measurements, and the laptop's with three to five groups.

Measured on Symmetry, on an EPYC 7543 node and on one H200 with
Julia 1.13.4 (jobs 625500, 623695 and 623682), each run sized by its
budget alone:

| run | layout | wall |
|---|---|---|
| gate, `--check-bounds=yes`, one thread | 16 groups, the files with subprocesses beside them (budget 28) | 401 s |
| gate, four threads | 12 groups, the same beside them (budget 60) | 368 s |
| gate, `mpi_tests.jl` under HPC-X through the wrapper | the three launches at once (budget 8) | 446 s |
| quick, `--check-bounds=yes`, `--plain` | 3 groups (budget 3) | 305 s |
| gate, `gpu_tests.jl` on an H200, `Float64` / `Float32` | a process each, device only | 540 / 579 s |
| gate, `mpi_device_tests.jl` on the same H200, two ranks | beside them | 257 s |
| quick, `--check-bounds=yes`, `--subprocesses` | one process and its subprocesses (budget 3) | 133 s |

**The AMD partitions mix two node types**, and a job cannot choose: an
EPYC 7532 node takes about a third longer than the 7543 node of the
table (638, 610 and 554 s for the three CPU runs of job 625382, when
`seam_tests.jl` was still one file of 442–470 s on a 7543 and 636 s on a
7532), so a CPU run fits the gate's ten minutes on either only if it
takes 440 s or less on a 7543. A run is no faster than its heaviest
file, which is why the seam tests are two files; the heaviest is now
`gpu_tests.jl`'s CPU side, 389 s under bounds checks, and the MPI run,
446 s, is the one closest to the limit. The threaded run's budget is
more than its share of the node because a process compiles on one core
most of the time; in four processes of four threads it took 941 s. The
MPI workload's launches take 240–270 s each under MPICH_jll and 427 s
under Open MPI, which sees one slot in a job of one task and must be
allowed to oversubscribe (`OMPI_MCA_rmaps_base_oversubscribe`). The GPU
job's three runs share the device and its eight host cores and end
within 580 s, which leaves the device tests twenty seconds of their ten
minutes: the next testset added to `gpu_tests.jl` has to be weighed
against that. A test process peaked at 1.0 to 1.9 GB resident on the
CPU node, and 2.5 GB with CUDA loaded. The two quick runs are CI's
two jobs. On GitHub they took 8m17 and 5m22 from start to end on the
pull request that brought the tiers (run 46939314028): 105 and 130 s
of precompilation, all 125 packages of the test environment, then 355
and 157 s of tests, against Symmetry's 305 and 133 s. Under the old
workflow that pull request would have waited 55 to 71 minutes for each
of two cells. On the laptop the quick run, both halves, took 307 s
at a load of 7 to 10 on its twelve cores, other sessions' work (three
groups of 159–211 s, then 93 s); on an idle laptop it is not measured
**(open)**.


**The gate.** `jobs/gate.toml` runs the gate tier on one CPU node three
ways side by side, each on its share of the node's cores as its budget:
under `--check-bounds=yes` at one thread, at four threads, and the MPI
test alone under the site's MPI through mpi_abi_wrapper, where the
other two use MPICH_jll. `jobs/gate-gpu.toml` runs, side by side on one
GPU, `gpu_tests.jl` on CUDA in one process an element type, on the
device only (`TREEAMR_TEST_T`, `TREEAMR_TEST_DEVICE_ONLY=1`; the CPU
backend's half of the file is the CPU node's), which is where `Float64`
on a device is tested, and `mpi_device_tests.jl` at two ranks. In one
process, both types and the CPU backend took 17 minutes on an H200,
nearly all of it compilation. `ci/gate.sh submit` snapshots a
commit, not the working tree, as the study `treeamr-gate-<sha>`,
prepares it and submits both; `ci/gate.sh collect` reads each run's
last line and, with `--post`, sets the commit status `gate`
([TESTING.md](TESTING.md#gate-on-a-cluster) says who may post it and
where).

The gate runs on Fir as well as on Symmetry (`--site fir`), which is
where it goes when Symmetry's AMD queues are full. On one of Fir's
192-core EPYC 9655 nodes the CPU job took 288 s bounds-checked, 282 s
on threads and 226 s under MPI, with the spec as it is. The GPU job
took 568 s and 577 s for the two element types and 358 s for the device
MPI test, on an H100 with 12 cores of an EPYC 9454: the device tests
have no more room there than on an H200. Fir's MPI recipe starts ranks
with `srun`, which SimLaunch refuses for a GPU job, so `ci/gate.sh
submit --site fir` submits the CPU job and stops at the GPU spec; the
GPU job needs a site profile whose recipe starts them with `mpiexec`
([HISTORY.md](HISTORY.md#development-environment-and-ci) has the
profile and the run). On Rorqual both specs run as they are: there a
GPU job's runs take their GPUs from `srun` steps of their own, whose
tasks are the ranks of the site's default recipe, so the GPU half asks
for three H100s, one a run. On a 192-core EPYC 9654 node the CPU job
took 344 s bounds-checked, 344 s on threads and 228 s under MPI; the GPU
job, an H100 with 16 cores of a Xeon 6448Y a run, took 460 s and 492 s
for the two element types and 196 s for the device MPI test. It has
since run on Trillium too, its CPU half
there and its GPU half on Symmetry, which is what `ci/gate.sh submit
--site trillium --gpu-site symmetry` does; on Nibi it has not run
**(open)**.

**CI and coverage.** CI.yml holds the two GitHub runs of
[TESTING.md](TESTING.md). A pull request and a push to `main` run the
**quick** tier on Linux with `check_bounds: yes`, uninstrumented, in two
jobs of at most ten minutes (a timeout of fifteen): the plain files in
three processes, and the files with subprocesses. What GitHub adds
to the local run and the gate is a clean environment resolved from the
registry, and x86-64 Linux under forced bounds checks. The **scheduled**
run is the gate tier: daily when `main` changed since the last one and
every Monday regardless, on Linux at one thread and at four with bounds
checks, and once more for coverage. GitHub runs nothing on macOS, which
is the local run's
([HISTORY.md](HISTORY.md#development-environment-and-ci) has why the
macOS jobs went). Changes to Markdown and `docs/` run no CI at all,
and tags are not tested, since TagBot tags a commit that has passed on
`main`. Every job builds its precompiled code for one fixed CPU,
`x86-64-v3`, and keys its cache by it,
because GitHub's runners of one label have different CPUs and a cache
built for one was rebuilt on another, 89 to 131 s of the quick job's
ten minutes; the tests themselves still compile for the runner's own
CPU, except for the CPU kernels, which PoCL compiles for `avx2` on
x86-64. The four Linux cells that force bounds checks, two quick and two
scheduled, precompile with the same options and share one Julia cache;
the coverage cell has its own. Each job has its own cache
of PoCL's kernels, saved under the run's number. TESTING.md, "Quick, on
GitHub", has the rules and their reasons, and the measurements are in
[HISTORY.md](HISTORY.md#development-environment-and-ci).

`julia-actions/julia-runtest` defaults `coverage` to `true`; CI.yml
instruments exactly one cell, the scheduled run's Linux cell that does
not force bounds checks: `--code-coverage` with `--check-bounds=yes`
miscompiles on GitHub's AVX-512 Zen 4/5 runners under Julia 1.13
(TreeGeneralizedHarmonic's CI.yml has the probes).
Instrumentation cost **2.61x** locally (measured: 3m23.6s → 8m51.8s,
88819 tests, 4 threads both times).
`Base.julia_cmd()` forwards `--code-coverage` to every process the
suite starts and to the subprocesses the thread-independence test
spawns, so those are instrumented too, and `julia-processcoverage`
merges their `.cov` files per source file, which is why a
single-threaded cell still sees the threaded code paths. The MPI test's
ranks launch through `Base.julia_cmd()` too, so the MPI extension's
coverage comes from them (not measured in step 9).

**The WebAssembly job** is the scheduled run's too, and `workflow_dispatch`
runs it alone (`wasm`). `test/wasm/runtests.jl` compiles
`test/wasm/program.jl` with
[Whisk](https://github.com/SimonDanisch/Whisk.jl): a fill, a regrid,
`unify!`, a few steps of the wave equation, a fold with a tag, a
reduction and an interpolation, cell-centered in 2D and
vertex-centered in 3D. It runs the module under the node that comes with
Whisk and compares with the same program in native Julia, the mesh and
the counts exactly and the sums to `1e-12`. A module has no PoCL, so
`test/wasm/hostkernels.jl` runs the kernels as plain loops, by
overriding methods of KernelAbstractions but none of TreeAMR. A backend
type that does this is not in the package
([#86](https://github.com/eschnett/TreeAMR.jl/issues/86)) **(open)**. The
module holds the methods its warm-up run reached, and a missing one ends
it, so the program is run on two meshes the warm-up does not have. Whisk
is not registered and has a runtime for a few Julia releases only, so
the job fixes its commit and Julia 1.13.5, on x86-64 Linux, which is why
it is not a file of the suite. What TreeAMR must keep for it is tested
natively, in the quick tier: `ghost_tests.jl`'s "A transfer's launch is
compiled for the arguments it gets" and `fold_tests.jl`'s "A fold's
checks are decided when they are compiled".

## Ecosystem integration

- **Time integration:** OrdinaryDiffEq.jl via the flat state vector (see
  above).
- **Elliptic solvers:** no solver-specific machinery in the package; the
  ghost/operator infrastructure suffices to build composite-grid
  operators. (Multigrid on the tree hierarchy would require overlapping
  coarse data, which leaf-only storage does not provide — out of scope.)
- **I/O:** checkpoint and restart through HDF5.jl, in TreeAMR's HDF5
  extension (see [Checkpoint and restart](#checkpoint-and-restart)).
  Visualization export is M9b.

- **Visualization:** export is M9b, with its candidates
  listed in [PLAN.md](PLAN.md#m9b--visualization-export). The original plan here, VTK's
  non-overlapping AMR format, does not exist in VTKHDF (see "Formats
  considered" in
  [HISTORY.md](HISTORY.md#checkpoint-and-restart)).

### Downstream applications

Three applications use TreeAMR; mesh machinery belongs here and physics
there. A physics package uses the exported and the `public` names only,
and TreeAMR's semantic versioning covers exactly that: such a package
bounds TreeAMR by `[compat]` over a minor series (`TreeAMR = "0.4"`).
Internals stay unexported and are not declared `public`, and change
whenever the design does. (From 0.2.0 to 0.4.1 a *companion* package,
TreeIOHDF5, used internals too and pinned exact TreeAMR versions;
[HISTORY.md](HISTORY.md#code-structure) has why that ended.) What each
calls is what a rename or a re-signature here breaks.
How each was checked against this package's milestones, and the audit of
what each would get wrong once it distributes (M7 step 9), are in
[HISTORY.md](HISTORY.md#downstream-checks).

**TreeWave** (`~/src/jl/TreeWave`, github.com/eschnett/TreeWave.jl) is the sample
application: the scalar wave equation with a Löhner refinement criterion,
ported from `test/wave.jl`. It exists so that there is a real downstream user
of the *public API only*. Facts that matter here:

- It takes TreeAMR from the **General registry**, not from `main` and not
  from this checkout: `Project.toml` bounds it with `TreeAMR = "0.4"`
  under `[compat]`, and `bin/Project.toml` inherits that bound through
  its `TreeWave = {path = ".."}` source. So neither a push to `main` nor an uncommitted change
  here reaches it; a change arrives with the next release.
- It takes `FieldSet(forest,
  nvars; G, centering, backend)`, the `fs => schedule` form of `regrid!`,
  `GhostSchedule(fs, ops)`, and `coordinates(fs, b, idx)` in `bin/`.
  `bin/` is outside `src/` and `test/`, so `Pkg.test` never runs it; its
  CI's `viewer` job renders every figure on each push, which is what
  catches breakage there.
- Its `src/` calls: `Forest`, `refine!`, `balance!`, `nleaves`, `level`,
  `maxlevel`, `spacing`, `minimum_spacing`, `block_spacings`,
  `block_extent`, `MortonKey`, `FieldSet`, `nblocks`, `blockkey`,
  `fill_by_coordinates!`, `Operators`, `GhostSchedule`, `fill_ghosts!`,
  `statelength`, `statevector`, `statearray`, `scatter!`, `gather!`,
  `map_blocks!`, `block_mapreduce`, `volume_weighted_norm`, `flag_blocks`,
  `firing_boxes`, `regrid!`, `adapt_to_initial_data!`, `cellcentered`,
  `vertexcentered`, the `RegridFlag` values, and the `(flag, box)` flag
  form; `bin/` adds `blockview`, `interiorview` and `coordinates`, and
  its tests add `buffered_flags`, `complete_marks` and `block_origin`.
  `hostcopy` is its own, in its `device.jl`, and it does not use
  `todevice`. Renaming or re-signaturing any of these breaks it.
- It calls none of the checkpoint functions yet.
- It does not pass `comm` to any `Forest` yet, so under `mpiexec` each
  rank would run a whole serial copy. Once it does, the fix for what
  the audit found is `mesh_mapreduce`. It indexes nothing by a global
  `b` and sizes nothing by `nleaves`.
- Its `CLAUDE.md` and `CODE.md` record API sharp edges found from the
  outside — a keyword named `maxlevel` shadows the exported
  `maxlevel(forest)` inside a function body; `coordinates` taking stored
  indices is an easy off-by-`G`. Read them when changing anything
  user-facing.

**TreeHydro** (`~/src/jl/TreeHydro`, github.com/eschnett/TreeHydro.jl) is the second
worked application: Newtonian ideal hydrodynamics with a
high-resolution shock-capturing finite-volume scheme — the
*conservative* counterpart of TreeWave, and the heaviest downstream user
of M8.

It pins **neither `main` nor this checkout**: its `Project.toml` and `bin/Project.toml` have no
`[sources]` entry for TreeAMR, only `TreeAMR = "0.1.3"` under `[compat]`.
A change here reaches its tests only once it is tagged and registered,
a higher bar than a push; to try one sooner, `Pkg.develop` this checkout
into a scratch copy of TreeHydro, never the real one.

It is the only caller of several things, which makes it the only test
of them outside this repo: the interface restriction (`InterfaceSchedule`
/ `restrict_interfaces!`, `UnifySchedule` / `unify!` since 0.3.0),
the physical-boundary hook at all (`boundary_by_coordinates` over an
`AllVariables` callback; TreeWave is periodic throughout),
`map_blocks!(…; stored = true)`, `facecentered` field sets with `G = 0`,
`total_mass`, and `regrid!` over several `fs => schedule` pairs including
`fs => nothing`. Beyond those its `src/` calls `Forest`, `refine!`,
`balance!`, `nleaves`, `level`, `spacing`, `minimum_spacing`,
`block_spacings`, `block_extent`, `FieldSet`, `nblocks`, `blockkey`,
`coordinates`, `fill_by_coordinates!`, `Operators`, `GhostSchedule`,
`fill_ghosts!`, `statelength`, `statevector`, `statearray`, `scatter!`,
`gather!`, `map_blocks!`, `block_mapreduce`, `volume_weighted_norm`,
`firing_boxes` with the `(flag, box)` form of `Refine`/`Keep`/`Coarsen`,
and `adapt_to_initial_data!`. Its tests add `Conservative` (every
`Operators` they build), `maxlevel`, `block_origin`, `cellcentered`,
`staggers`, `RegridFlag` and `buffered_flags`; `bin/` adds
`interiorview`. It uses neither `todevice` nor a TreeAMR `hostcopy`:
`to_backend` and `hostcopy` are its own, in its `device.jl`.

Which of its tests reach TreeAMR: `prerequisite_tests.jl` tests the mesh
directly — `AllVariables` runs once per point, a `stored = true` launch
reaches every ghost, and a name list asserts the resolved release still
exports the M8 surface. The rest go through the scheme:
`interface_tests.jl` (the fixup is what conserves at a coarse-fine face;
the interface-order rule for a system), `sod_tests.jl` and
`sedov_tests.jl` (the Dirichlet hook on a face, and at a corner and an
edge — the M2 ordering case), `refinement_tests.jl` (`firing_boxes`, the
four marks, `buffered_flags`), `driver_tests.jl` and
`kelvinhelmholtz_tests.jl` (`regrid!`, `adapt_to_initial_data!`,
conservation through the regrids), `evolution_tests.jl` and
`reset_tests.jl` (`fill_ghosts!` and `map_blocks!` over `statearray`,
through the right-hand side and the reset). `eos_`, `riemann_`,
`exact_riemann_` and `precision_tests.jl` are pointwise physics and touch
nothing here. Its `bin/`, like TreeWave's, is run by its CI's `viewer`
job rather than by `Pkg.test`.

It does not pass `comm` to a `Forest` yet. Once it does, it is the most
exposed of the three: its CFL speed, its floor counts and its refinement
scales combine `block_mapreduce` on the host, and its wall-clock
checkpoint triggers decide per rank whether to enter the collective
`save_checkpoint`. The fixes are `mesh_mapreduce`, and an agreed trigger.
It needs TreeAMR 0.1.6 or later over MPI, for the fix to the
`AllVariables` boundary hook on a rank without blocks (see "Ranks without
blocks are allowed" in [Distributed meshes](#distributed-meshes)).

**TreeGeneralizedHarmonic** (`~/src/jl/TreeGeneralizedHarmonic`,
github.com/eschnett/TreeGeneralizedHarmonic.jl) is the third application:
the vacuum Einstein equations in the generalized harmonic formulation, a
black hole on the octree. It takes TreeAMR from **General**,
`TreeAMR = "0.1.4"` under `[compat]`, so a change here reaches it only
with a release. Every kernel it has goes through `map_blocks!`. Its
`test/prerequisite_tests.jl` names the four unexported TreeAMR names it
relies on — `threadchunks` (its integrator's partition) and M11's
`Region` extension points `inside`, `stencil_hits` and
`stencil_position` — so renaming one breaks that suite at the top. Its
restart stores, beyond `(t, u)`, its horizon tracking and interior fits,
through its `src/checkpoint.jl`. Of the three it is the closest to ready
for MPI: its reductions are already `mesh_mapreduce` and its integrator
is fixed-step. It does not pass `comm` yet (`gh_forest`,
`src/initialdata.jl`; `load_run`, `src/checkpoint.jl`). Its horizon
finder passing every point on every rank is correct under the
collective `interpolate`, only redundant.

## Open questions

All design questions through M3 are resolved in the sections above.
Remaining, none blocking before their milestone:

- **What the checkpoints leave open** (M9a, see
  [Checkpoint and restart](#checkpoint-and-restart)). None of it is
  needed to restart a run.
  - Conversion on load, such as `Float64` into `Float32` for a device
    without fp64. A load gives the saved type only, since exactness is
    the point of a checkpoint.
  - Partial loads: a subset of a field set's variables, or a range of
    blocks.
  - Appendable time series: several states in one file.
  - Another backend, such as ADIOS2, whose data model maps one-to-one
    onto the datasets and attributes. M9a's design made it conditional
    on parallel HDF5 not scaling at M7; M7 replaced the parallel-HDF5
    checkpoint by part files written serially
    ([Checkpoints over MPI](#checkpoints-over-mpi)), so nothing asks for
    it now.
  - A refusal for a missing filter. A file saved with H5Zzstd's filter
    and loaded without `using H5Zzstd` fails with HDF5's `H5Error`, a
    plugin it cannot find in a build directory, rather than with a
    reason. The loader could read the data set's filter pipeline first
    and name the filter and the package that provides it.
- *Compression where the data are*. With `io = :node` one process per
  node runs HDF5's filter pipeline for the node's blocks, serially, so a
  filtered save is bounded by one core's compression per node (blast
  with zstd(1) on four nodes: 1.45 GB/s, against 4.50 with `io = :all`;
  M7 step 6b's record). The members could compress their own chunks and
  send them compressed, for the I/O process to write with
  `H5Dwrite_chunk`, and a load could send compressed chunks to their
  owners (`H5Dread_chunk`); either needs the filter pipeline outside
  HDF5's own write, which HDF5.jl does not wrap. Until then `io = :all`,
  or a larger integer, is the setting for a filtered save; whether that
  should be the default is Erik's to decide.
- **(open)** *Positions in twice precision* (a possible refinement,
  M22 step 10e, parked unmerged on `eschnett-claude/m22-step-10e-range`).
  Forming a position as Julia's `range` does — the spacing held as a
  pair `(h, δ)` in twice the precision, the reference at zero or the low
  corner, a TwoSum at the end — would make every edge its extent and
  every position the correctly rounded value but for rare ulps
  (measured in HISTORY.md). It would take an opaque `isbits` entry in
  `block_lows` in place of a plain number, a change in TreeGRRMHD's
  typed `point_x`, about four operations a coordinate on zero and a
  dozen off it, and a formula written so that no product feeds an
  addition, since a back end that contracts into `fma` (CUDA's does)
  would otherwise move the bits; tested on each device.

- Wiring `volume_weighted_norm` (of one set, or of the state vector of
  several) into adaptive
  integrators as `internalnorm`. Its cost objection on a
  device — the norm at one work item per block cost three RHS
  evaluations — went with the two-launch reduction: the norm is 7 % of
  an RHS evaluation on Metal and 10 % on the H200, measured under
  [Parallelism](#parallelism).
- **(open)** *Carrying the glue plan over a regrid.* A schedule built
  after a regrid locates every interpolated ghost again, though
  `regrid!` keeps every block within reach of a kinked glue at its level
  ("No refinement boundary at a glue" under
  [Finite differences across a glue](#finite-differences-across-a-glue)),
  so where the refined region stays away from the glue the located
  ghosts, their stencils and stage A's members change only by the
  renumbering of the blocks. On the thirteen-patch ball the build is
  1.6 s at `N = 16` on eight threads (*What the build costs*, same
  section). Carrying the plan over would key it by leaf rather than by
  block index, and would have to be invalidated by a changed atlas,
  layout, centering, ghost width or order, and by a change of owner
  under MPI. Whether the remaining cost is worth that waits for the
  downstream that measured it to measure again: TreeConformalGravity
  regrids every 0.05 time units, and before the build was made cheaper
  a move cost about 71 of its RK4 steps at `N = 16` (HISTORY.md, *What
  the ghost fill costs*).
- **Higher-order outflow.** An outflow face repeats the nearest owned
  row, which is first order at the face (see
  [Domain and boundaries](#domain-and-boundaries)). Linear or quadratic
  extrapolation would be a stencil of its own along the wall dimension,
  in place of `clamp_rows`'s copy, reading owned rows only; it needs an
  application that asks for it.
- **What M12 and M14 leave open** (see "Rotating seams" under
  [Ghost filling](#ghost-filling)).
  - *Reflecting or outflow high faces together with the rotation*, a
    symmetric box, or a quadrant whose outer boundary is outflow, rather
    than a quadrant open at its high faces. `R` carries the high
    face of `d1` onto that of `d2`, so both would have to reflect, the
    parities along `d1` and `d2` would have to agree with the map (`vx`
    odd in `x` exactly when `vy` is odd in `y`), and a mirrored transfer
    across one high wall can then also cross the seam. An outflow high
    face needs no parity, but its clamped transfers would cross the seam
    the same way, in the virtual frame. Both are refused for now.
    Under a half turn the same holds for the faces of `d2`, which `P`
    exchanges, so both would have to be of one kind; the high face of
    `d1` is not carried anywhere by `P` and could be of any kind, but no
    transfer across it has been checked against the seam's. A periodic
    `d2` would be consistent with the flip, a symmetry of the torus, and
    needs the real node wrapped after it is turned. All refused, as for
    the quarter turn.
  - *Seam copies of a set cell-like in the plane* are one number to
    rounding only (*Seams* under [Closed blocks](#closed-blocks)).
  - *Interpolation of a paired set beyond the seam.* The value there is
    the partner's, so the kernel would need both working arrays, or the
    host would route the folded point to the partner and swap the
    variables. Refused, with the reason, until an application asks.
- **The working array's layout** (from
  [The copy kernels on a device](#the-copy-kernels-on-a-device); to be
  revisited with Erik as future work). Once their index was cheap, the
  copy kernels were left at what the layout `(i₁ … i_D, var, block)`
  allows. The scatter writes rows of `N` at an offset of `G` into rows of
  `N + 2G + c` — 1.8× a plain copy on an H200, and no way of forming the
  index changes that — and a ghost slab normal to the first dimension
  is runs of `G` values, a stride of a whole row apart.
  Candidates, none measured: padding the stored first extent so that
  owned rows start on a 128-byte boundary (the downstream predicted
  about 10 % on its stencil kernels from the same padding); a
  block-of-blocks or variable-innermost layout for the ghost slabs; a
  separate, packed store for the ghost layers. Any of them changes
  `blockview`, `statearray`, the checkpoint's in-memory side and every
  application kernel's indexing, so it is a design decision, not a
  tuning.
- **A state that lives in the working array** (the third step
  of TreeGeneralizedHarmonic's item 5). An integrator whose stage vectors
  are field sets needs no scatter at all, and a native stepper could write
  the next stage's input straight into a second working array from the
  right-hand side's epilogue. It costs `(N + 2G + c)^D / N^D` of memory
  per stage vector (1.81 at `32³`, `G = 3`) unless the stage arithmetic
  skips the ghosts, and it changes "Interiors-only state vector" under
  [Time integration](#time-integration). The downstream estimated it at
  10–15 % of a step once the kernel and the copies are fast.
- **The integrator's own passes are not owner-based** (raised by
  TreeGeneralizedHarmonic after it adopted the ownership
  policy of [Parallelism](#parallelism); not to be optimised further,
  below). An external
  integrator forms its stage vectors itself, and OrdinaryDiffEq's `RK4()`
  does so with FastBroadcast's `@..` on one thread (`thread = Serial()`),
  over the whole state, between every two `map_blocks!` launches — so on
  a many-core node it is both a serial pass and the migration the
  ownership policy removed from `src/`. It also allocates its buffers
  (seven `similar` for RK4's cache, six `recursivecopy`s) on the calling
  thread at every `solve`, so they are first-touched there and not by
  owner. *Measured* (Symmetry job 563749, cn079, one exclusive 64-thread
  process; TreeGeneralizedHarmonic's gauge wave at `q = 4`, 512 blocks of
  `16³`, 20 variables, a 320 MB state vector; each configuration twice,
  the second pass in reverse order, agreeing to a few percent; milliseconds,
  minimum per call):

  | | unpinned, first touch | unpinned, interleaved | pinned, first touch | pinned, interleaved |
  |---|---|---|---|---|
  | one RHS evaluation | 431–435 | 438–439 | **377–383** | 414–416 |
  | `u + a k`, OrdinaryDiffEq's serial `@..` | 48 | 58 | 53 | 58 |
  | the same, `launch_by_owner!` kernel | 30 | **6.1** | 19–22 | **6.2** |
  | the same, `@.. thread = True()` (Polyester) | 26–30 | 6.0 | 17–26 | 6.0 |
  | one RK4 step through `solve` (4 steps a call) | 3273–3378 | 3317–3350 | **2986–2996** | 3171–3249 |
  | 4 RHS + the serial stage updates | 1957–1973 | 2032–2035 | 1753–1781 | 1930–1942 |

  The serial updates are 12–14 % of a step at 64 threads (1 % at four on
  the development machine), and an owner-mapped kernel does them 8–9×
  faster on interleaved pages. `solve` itself adds about 1.2 s a step over
  its parts at four steps a call — the allocation and serial first touch
  of about fifteen state-sized vectors and the one extra RHS of the FSAL
  initialisation — which an application that calls `solve` for a few
  steps at a time (TreeGeneralizedHarmonic's moving hole does) pays in
  full. Pinning with first touch is still the fastest configuration, as
  "What one process loses" says, but *under first touch the owner-mapped
  update is 3–5× slower than under interleaving*: the pattern of vectors
  that live on one domain. The candidate cause, not proven, is Linux's
  automatic NUMA balancing, which is on for cn079 (`numa_balancing = 1`):
  in each process the serial passes ran before the owner-mapped ones, and
  the kernel migrates default-policy pages toward the core that keeps
  touching them — core 0 — and leaves interleaved pages where they are.
  A rerun with the serial passes last, and `numastat -p` beside it, would
  settle it; if it holds, the first-touch advice needs "and nothing serial
  touches the state" attached.

  *Polyester: not pursued further*, for what the
  same job measured. Its stage
  update is no faster than the owner-mapped kernel (6.0 ms against 6.2),
  and it does not compose with this package's launches: after every
  `@batch`, ThreadingUtilities' workers spin for `2²⁰` `pause`s before
  yielding (`threadtasks.jl`), and the sticky tasks of `threaded_chunks`
  and the static KernelAbstractions schedule wait behind them. An
  owner-mapped launch right after a Polyester loop took 33 ms against
  12.5 ms after another owner-mapped one on cn079, and 9.8 ms against
  0.06 ms on the development machine (Apple silicon); an RHS evaluation
  right after one ranged from 275 to 598 ms against a steady 414.
  `RK4(; thread = True())` gains 0–6 % a step on Symmetry and loses 50 %
  on the development machine. It is also CPU-only, does not nest, and
  matches the block ownership only by coincidence (when every block has
  the same size).

  *Not pursued further.* The integrator's passes
  stay as measured above: no Polyester (`thread = True()`), no
  owner-aware state vector type to route OrdinaryDiffEq's broadcasts
  through `launch_by_owner!` (the suggestion this item first made,
  dropped), and no further work on OrdinaryDiffEq's performance. What the
  time integration has to get right is
  correctness, and above all that limiters are applied where the
  method's stability argument puts them. That is the part still open.
  OrdinaryDiffEq's `SSPRK33`, which TreeHydro and `test/burgers.jl` use,
  is written in Shu–Osher form: it limits every stage value and carries
  the limited value into the next stage, so each stage is a convex
  combination of forward Euler steps from limited states. IMEXRungeKutta
  limits a stage value only where `f_exp!` reads it, and builds the next
  stage from `uⁿ` and the tendencies, so for an explicit SSP method the
  convexity is lost. The script and its log are in
  `/mnt/beegfs/eschnetter/claude/TreeGeneralizedHarmonic/threading-bench`
  on Symmetry (`threadbench.jl`, `threadbench.sbatch`,
  `out/threadbench-563749.log`).

  *IMEXRungeKutta as the second integrator* (measured 2026-09-25, in
  `test/imex_tests.jl`; its 1.1 has explicit tableaus, `Euler`, `RK4` and
  `SSPRK33`, with `solve_imp! = nothing`). With both limiters passed —
  the stage limiter for what `f_exp!` reads, the step limiter for what
  persists — and the initial data and every regrid's output limited by
  the application, every right-hand side sees a limited state and every
  stored state is limited. What the Butcher form gives up is the
  Shu–Osher carry-forward, which only a positivity proof built on
  limited stage values needs; neither TreeHydro's atmosphere nor
  TreeGRRMHD's has one. What it gains is exact bookkeeping: a stage
  correction never enters the state, so with a conservative right-hand
  side the drift of a conserved total *is* the step limiter's injection.
  On Burgers with a cap below the initial maximum and an unlimited
  reconstruction, that holds to 6e-16 in `D = 1` and 4e-15 in `D = 2`;
  through OrdinaryDiffEq's `SSPRK33` with the same two limiters the step
  limiter injects nothing (its last stage-limiter call already capped
  the result) and the drift is the weighted stage injections instead —
  TreeHydro's "a bound, not an equality" under `:stage`. The rest of the
  file: `RK4` by owner, with a partition from `threadchunks`, is bitwise
  its broadcast and within 7e-14 of OrdinaryDiffEq's `RK4` on the wave;
  the vertex-centered wave keeps its rates (1.99 in `D = 1, 2`); Burgers
  conserves mass to 0.0 through `SSPRK33` across coarse-fine faces, against
  a leak of 1e-3 without the fixup; and each block's state entries are
  handled by the thread `map_blocks!` runs the block on. The partition
  function itself stays open (IMEXRungeKutta's `CODE.md` asks TreeAMR
  for it); `state_partition` in the test file is the candidate.
  `bench/stepping.jl` times a step by integrator. On the development
  machine at 6 threads (960 blocks of `16³`, a 63 MB state) the RHS is
  most of a step and the two integrators are within 6 %; it is the
  Symmetry run that will say what the serial passes cost there.
- **What the element centering leaves open** (M16). The design is
  *The element centering* under [Centerings](#centerings), the
  element-local family under [Operators](#operators), "Element sets are
  filled in one stage" under [Ghost filling](#ghost-filling) and the
  element sets under [Regridding](#regridding); how it came about is in
  [HISTORY.md](HISTORY.md#m16--element-centering).
  - *A degree-preserving compatible coarse ghost.* `R` is exact to degree
    `P − 1` tangentially ([Operators](#operators)), and in `D ≥ 2` that
    costs an element scheme accuracy. TreeWaveOLDG measures about half an
    order of its L∞ rate in 2D, and over a full period of a standing
    mode at `P = 3` an L2 error 45 times the uniform coarse run's
    (its `CODE.md`, "Refined forests"). `R` stays, for the exact energy
    invariant (Erik, 2026-10-31); if the question is revisited, the two
    alternatives on record are:
    - the exact `L²` projection as the coarse ghost, which TreeWaveOLDG
      tried in a scratch copy: order `P` back, but the energy is no
      longer invariant and *grows* (up to `3e-5` in a quarter period),
      a stability risk for long runs;
    - an order-preserving, norm-compatible pair through a finer
      intermediate (glue) grid, the mortar. Almquist, Wang and Werpers,
      "Order-preserving interpolation for summation-by-parts operators
      at nonconforming grid interfaces" (SIAM J. Sci. Comput., 2019),
      build such operators for SBP finite differences; whether the
      construction carries over to Gauss–Lobatto elements is unchecked.
      It would be a second operator choice beside `R`, so additive.
  - *A conservative element scheme* would need the mortar form of the
    interface restriction
    ([Conservation at coarse-fine faces](#conservation-at-coarse-fine-faces));
    `UnifySchedule` refuses element sets until one asks. BSSN-like
    systems do not need it.
  - `P` adaptivity is out of scope: `P` is the field set's, and `N` the
    forest's.
- **What the multi-patch forest leaves open** (M17). The design is "A
  multi-patch forest" under [Domain and boundaries](#domain-and-boundaries),
  "Across a glued face" under [Tree structure](#tree-structure) and
  [Centerings](#centerings), "Glued faces" under
  [Ghost filling](#ghost-filling), "The patch of a point" under
  [Application interface](#application-interface-sketch) and the
  refusal under [Point interpolation](#point-interpolation); how it came
  about is in [HISTORY.md](HISTORY.md#m17--multi-patch-forests-uniform).
  Whether the seams collapse into the glue table, which M17 left to
  Erik, M21 leaves for later ("The brick's seams stay" under
  [Symmetries on patches](#symmetries-on-patches)). Point location on a
  forest of patches, by `PatchPoint` or through an atlas, is M19's
  ([Interpolation on element sets and patches](#interpolation-on-element-sets-and-patches)).

  Not in M17, until an application asks: refinement across a glued face
  (the oriented prolongation, restriction and interface restriction, and
  2:1 balance through the table), which conformity keeps out; patch
  corners for cell- and vertex-centered sets that copy, but where two
  glued faces compose, as at a turn's axis (M21), and with them a
  reversed vertex-like axis across a glue (Centerings), refused with
  their reasons; a per-interface variable
  map, for patch-local components; `CellBoundary(Relative(WithPatch(f)))`
  (Application interface); and the patch in `block_fold`'s
  `FoldPoint` and in the regrid criterion.
  Nonconforming or overlapping patches, whose interfaces are donor
  interpolation rather than a copy, are out of scope. The glue table's
  127 faces are a limit of the `Int8` that carries a face's index, not
  of the design. The patch layouts, their maps and their atlases are a
  package of their own, TreeMultiPatch (M20); a finite-difference set is
  filled across a glue by interpolation, and holds every glued face
  point on each patch holding it, the copies averaged by stage A
  ([Finite differences across a glue](#finite-differences-across-a-glue)).
  An interpolated set needs neither the patch corners nor the reversed
  vertex-like axis above.
