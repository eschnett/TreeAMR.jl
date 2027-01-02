# TreeAMR.jl — History

How the package got where it is: who decided what and when, the
alternatives that were tried or rejected and why, measurements of code
that no longer exists or that later measurements replaced, the
milestone records, the downstream checks and the release history. The
current design, with the reasons for it, is in [CODE.md](CODE.md), and
the plan in [PLAN.md](PLAN.md). The sections follow CODE.md's.

**Step numbers.** The milestones M0–M26 and M28 are those of
[PLAN.md](PLAN.md), numbered in the order they were planned and done in
the order M0–M6, M8, M10, M11, M9a, M7, M12, M13, M14, M15, M16, M17,
M22 (released, two items open) and M21, then M23–M25, M18, M26 and M28; M19 and
M20 have TreeAMR's steps done and a downstream's left. Several were built in
numbered steps — M8a steps 1–3 and M8b steps 4–5, M7 steps 0–9 with a
step 6b, M12 steps 0–10, M13 steps 1–4, M14 steps 0–8, M16 steps 1–8,
M17 steps 1–8, M19 steps 1–9, M20 steps 1–6 with a step 3b, M21 steps
1–7, M22 steps 1–11 with steps 9a and 10b–10f, M26 steps 1–9, M28 steps
1–5 — and a reference
such as "M7 step 6b", or "step 8" inside a milestone's record, names one
of them. Each milestone's steps are listed in its record under
[Milestones](#milestones).

**Contents**

- [Core concepts](#core-concepts)
  - [Blocks](#blocks)
  - [Centerings](#centerings)
  - [Tree structure](#tree-structure)
  - [Domain and boundaries](#domain-and-boundaries)
  - [Precision](#precision)
- [Operations](#operations)
  - [Ghost filling](#ghost-filling)
  - [What the ghost fill costs](#what-the-ghost-fill-costs)
  - [The copy kernels on a device](#the-copy-kernels-on-a-device)
  - [Operators](#operators)
  - [Conservation at coarse-fine faces](#conservation-at-coarse-fine-faces)
  - [Regridding](#regridding)
  - [Point interpolation](#point-interpolation)
  - [Folds over points](#folds-over-points)
  - [Checkpoint and restart](#checkpoint-and-restart)
- [Application interface](#application-interface)
- [Time integration](#time-integration)
- [Parallelism](#parallelism)
  - [Distributed meshes](#distributed-meshes)
  - [Checkpoints over MPI](#checkpoints-over-mpi)
- [Code structure](#code-structure)
- [Open questions](#open-questions)
- [Milestones](#milestones)
  - [M0 — Scaffolding](#m0--scaffolding)
  - [M1 — Tree core](#m1--tree-core)
  - [M2 — Ghost exchange and default operators](#m2--ghost-exchange-and-default-operators)
  - [M3 — Wave equation and OrdinaryDiffEq](#m3--wave-equation-and-ordinarydiffeq)
  - [M4 — Regridding](#m4--regridding)
  - [M5 — Multi-threading](#m5--multi-threading)
  - [M6 — GPU](#m6--gpu)
  - [M8 — Every centering, per-field-set ghost width, conservation, Burgers](#m8--every-centering-per-field-set-ghost-width-conservation-burgers)
  - [M10 — Reflecting boundaries](#m10--reflecting-boundaries)
  - [M11 — Point interpolation](#m11--point-interpolation)
  - [M9a — Checkpoint and restart](#m9a--checkpoint-and-restart)
  - [M7 — MPI](#m7--mpi)
  - [M12 — Rotating symmetry](#m12--rotating-symmetry)
  - [M13 — Nested-mesh ghost fill](#m13--nested-mesh-ghost-fill)
  - [M14 — Half-turn symmetry](#m14--half-turn-symmetry)
  - [M15 — Folds over points](#m15--folds-over-points)
  - [M16 — Element centering](#m16--element-centering)
  - [M17 — Multi-patch forests (uniform)](#m17--multi-patch-forests-uniform)
  - [M18 — KernelAbstractions 0.10](#m18--kernelabstractions-010)
  - [M19 — Interpolation on element sets and patches](#m19--interpolation-on-element-sets-and-patches)
  - [M20 — TreeMultiPatch, and finite differences on patches](#m20--treemultipatch-and-finite-differences-on-patches)
  - [M21 — Symmetries on patches](#m21--symmetries-on-patches)
  - [M22 — Closed blocks](#m22--closed-blocks)
  - [M23 — Lagrange on sets interpolated across a glue](#m23--lagrange-on-sets-interpolated-across-a-glue)
  - [M24 — Variables as tensor components](#m24--variables-as-tensor-components)
  - [M25 — Chart components across sets and glues](#m25--chart-components-across-sets-and-glues)
  - [M26 — Checkpoints back in TreeAMR](#m26--checkpoints-back-in-treeamr)
  - [M27 — Time subcycling](#m27--time-subcycling)
  - [M28 — Complex and vector-valued fields](#m28--complex-and-vector-valued-fields)
- [Downstream checks](#downstream-checks)
- [Development environment and CI](#development-environment-and-ci)
  - [TreeIOHDF5's CI](#treeiohdf5s-ci)
  - [TreeIOHDF5's cluster jobs](#treeiohdf5s-cluster-jobs)
- [Releases](#releases)

## Core concepts

### Blocks

`G` moved from the forest to the field set, per dimension, in the M8 design; through M6 it was a forest parameter.

Ghosts on all sides of every block were decided early; the earlier ideas of x-only or unstored ghosts were dropped.

The `N ≥ p` invariant (the restriction window fits inside a fine block's interior) was found in M2. The conservative family's invariants were measured in its implementation (M8b), the vertex-like ones in M8a step 2.

### Centerings

Through M6 the package was cell-centered only, deliberately: the original plan scheduled face-centered variables for M8 and left vertex and edge centering unscheduled, accepting that the retrofit would touch the core (array shapes, ghost rules). The M8 design (decided) does all `2^D` centerings at once.

*(Designed in M8, before implementation, and implemented in M8a steps
1, 2 and 3. "Decided" below records the design discussion; the three
"Implemented in M8a" notes at the end of this section record what the
implementation settled or had to correct.)*

Rejected: closed ownership, both copies of a shared point in the state
vector. At a coarse-fine face the two copies see different ghosts — one
side's injected, the other's prolongated — so their right-hand sides
differ and the copies drift; keeping them consistent needs an exchange of
`du`, or of `u` inside the RHS, which the RHS contract forbids (AMReX's
`OverrideSync` exists to repair exactly this). The volume-weighted norm
would also count every shared point twice.

`coordinates(fs, b, idx)` replaced `cell_center` in M8; `cell_center` took the forest's `G` and assumed cell centering.

Rejected: one shape for every centering, `(N+2G)^D`, with the shared
plane doubling as the first high ghost. Every index convention would
have stayed literally as it is, but a ghost-free face field becomes
impossible — there is no slot for the high face when `G = 0` — and
ghost-free fluxes are the reason `G` moved to the field set at all. The
extra plane costs `(N+2G+1)/(N+2G)` per vertex-like dimension and buys
`G = 0`.

M8a step 1 made `G` a required `FieldSet` keyword and settled four things the design had left open. `check_operators` then kept M2's blanket `G_d ≥ 1` in every dimension, so that a ghost-free field set could not have a ghost schedule at all; step 2 relaxed that along a stagger, and a review after step 2 removed it altogether. In step 2 `centering` joined the forest form of `GhostSchedule`'s keywords and `fill_ghosts!`'s layout check.

M8a step 2 implemented the centering itself. The cell-centered stencils stayed the same rational weights, so no measured number moved: the whole suite passes
unchanged, the M3 wave tables included, and the thread-independence
digests still agree byte for byte. One thing the plan expected was not needed:

- **The oracle generalization the plan expected was not needed.** The
  plan anticipated teaching `cell_average` to average along cell-like
  dimensions only, so that a staggered field set could be checked as the
  mixed average-and-point-value object it is. Nothing needs it: that
  reading belongs to the conservative family, which is refused along a
  stagger, so every staggered set under test is point-value throughout
  and is compared at `coordinates`. The oracle was left alone.

M8a step 3 made the test wave equation vertex-centered and kept the M3 study verbatim in `test/wave_cell_tests.jl`; no cell-centered number moved.

The element centering is M16, specified on 2026-10-30 and built on
2026-10-30 and 31. It answers the open question "Element-local DG
stencils (proposed)", recorded on 2026-10-15 (its content is in the
[M16 record](#m16--element-centering)). On 2026-10-30 Erik decided to
make it a centering, with `P` a property of the field set, as the
proposal had it, rather than an operator family on cell-centered sets.
Three choices of the build:

- **`pointoffsets` was deleted, not extended.** Every position kernel
  formed its position from it, and an element set stores as a
  cell-centered one, so a site that kept the old expression would have
  computed cell centres for Gauss–Lobatto nodes without a word. Its
  replacement, `nodeposition`, takes the node offsets or `nothing`
  explicitly, so a site that missed the change fails instead.
- **The boundary hooks are supported, not refused.** Refusing them was
  considered in the specification; it would have kept an element set out of every
  `regrid!` and `adapt_to_initial_data!` call that passes a hook for its
  other sets, so the hooks run at the face positions instead.
- **Edges and corners are not filled** (see [Ghost filling](#ghost-filling)).

### Tree structure

All-or-nothing refinement was amended from the original sketch's "up to 2^D children": leaf-only storage requires it.

The key encoding was decided early. Hilbert was considered for the curve and rejected (better MPI partition
locality, but the rotation arithmetic is not worth it at realistic rank
counts).

The neighbor asymmetry was recorded from M1.

Neighbor finding across a glued face (M17 step 2, 2026-11-02). The plan
had `stepped_node`, the seam's arithmetic, generalised to step across a
glue; the step left it exactly as it was and added `glued_anchor` beside
it, which `neighbor_anchor` dispatches to on the connectivity, so that
the brick path costs one type test and the seam's tables stay the
special case they are. The plan's `Crossing`, two `Int8`s with no `{D}`
parameter and no axis map, replaced `oriented_neighbors`' bare `r`, as
planned: of its nine call sites three need the map, and look it up.

### Domain and boundaries

Reflecting faces came with M10, which decided that `NoParity` is refused in a dimension with a reflecting face. Until M10 the boundary hook was also the only way to express a reflection, which it could not do correctly at every edge and corner (see [Ghost filling](CODE.md#ghost-filling)).

The rotating seam is M12, designed on 2026-10-03 before implementation. The rotation map as physics with no default was decided as `parity` was. Conformity at the seam was decided on 2026-10-03 with Erik.

The M12 design said: "The forest gains a field for it, `rotating`, with `(0, 0)` for none. A ninth field once made the schedule build allocate more (see "The buffer pool" under [Distributed meshes](CODE.md#distributed-meshes)), so `bench/ghosts.jl`'s allocation is measured before and after, and if the field costs again `reflecting` and `rotating` are folded into one immutable field instead. M12's step 1 records which." Step 1 (2026-10-03) found neither: what costs is the struct's size, not its field count. The numbers are under step 1 in the M12 entry below.

Outflow faces came on 2026-10-13, in place of a request. TreeGRRMHD's `PLAN.md` asked for six TreeAMR items, AMR-1 to AMR-6; AMR-6 was "a device-capable boundary hook that reads the interior", for outflow conditions, which only the CPU-only region hook could express. Two routes were weighed: a third hook form whose callback gets an accessor to its block's owned cells, launched like the cell-wise hook, or an outflow face kind filled by transfers, following M10's "reflecting faces are transfers, not hooks". Erik chose the second. It reuses the mirrored-transfer machinery with clamped instead of mirrored target rows, so it runs on every backend and across ranks with no new kernel; it covers only conditions that are a copy, and a nonlinear one stays with the application. Outflow in the plane of a rotating seam is refused, as reflecting is there, and recorded as open.

Erik also decided how the forest stores it: one field of face kinds, `faces`, an `Int8` enum per face, replacing `reflecting`, with accessor functions (`reflecting_faces`, `outflow_faces`, `facekind`) replacing every read of the old field inside the package. Rejected: a separate `outflow` field, which CODE.md's "do not add a field to `Forest`" forbids (and which would have grown the struct by 8 bytes in `D = 2, 3`). `sizeof(Forest{D,T})` is unchanged (88 and 120 bytes for `D = 2, 3` in `Float64`). The first version had no `getproperty` shim; the downstream check then found that TreeHydro, TreeWaveGR and TreeGeneralizedHarmonic read `forest.reflecting` in their sources (TreeHydro's suite failed on nothing else), which made the field API in practice and its removal a break that would have needed 0.3. Erik chose the shim instead: `forest.reflecting` and `forest.outflow` are properties derived from `faces`, and the accessors read the field with `getfield`, since through `getproperty` the recursion widened what `forest.reflecting` inferred to (`Tuple`). The field TreeIOHDF5 read changed, so TreeIOHDF5 changed with it, its checkpoints gaining an `outflow` attribute.

The relative boundary hook is TreeGRRMHD's AMR-7, first asked for in its step 6 and revised on 2026-10-15. The first draft had the callback return the difference `Δ` between a ghost and its nearest owned point, `(xg, xr, v, δ) -> Δ`; TreeGRRMHD replaced it with the reference field itself, `f(x)`, from which TreeAMR forms the difference, so that the caller supplies a function of position only and nothing in the interface refers to the mesh. Erik asked whether a fresh hook per fill, the time captured in `f`, is efficient on a device; it is, since the closure keeps its type, and a test checks that the second fill compiles nothing. The formula is evaluated as `f(x_g) + (u(r) − f(x_r))`, which returns `f(x_g)` bit for bit when the data equal `f`, where the other association does not. The per-variable form, with no variable index, is accepted on a one-variable set only — TreeGRRMHD's potentials are one each — which TreeAMR decided and reported back. The request's corner rule — take `x_r` across a block face — came from TreeGRRMHD's step 8, which measured what clamping cost; it suggested running those rows after all the prolongations, which the exploration found would starve a finer block that prolongates from the coarse block's corner, so each region instead waits for the stage that fills what it reads. A negative control, every region after phase 1, leaves 12 and 2718 ghosts undefined in the 2D and 3D fixed-point tests.

Symmetric walls are TreeGRRMHD's AMR-8 (2026-10-15; Erik chose its "option 1", a per-set opt-in, the same day). TreeGRRMHD measured the half-open asymmetry in its closed boxes — 1.3e−4 in a 16³ blast after three steps (its step 7), 1.0e−1 of a variable's scale at `t = 1/4` (its step 8) — and worked around it with a kernel of its own prescribing the potentials' low walls inside its limiters. The design kept ownership, and with it the uniform state layout, and changed what the fill writes. The first sketch only widened the low region to `1 : G+1`; the exploration before any code found that the tangential regions of the other directions cover `G+1` too, so two regions would write it in one phase and a phase-1 copy would read it while it was being written. Trimming the block's own range to `G+2 : G+N`, the mirror of the high side, removed both, at the price of a key field (`low`), since the trimmed stencils differ from an interior block's with the same direction and offset. A domain face is decided by an empty neighbour search rather than by the face kind, so that a rotating seam, whose faces have neighbours, is excluded without a case of its own. While writing the tests, a refined vertex-centered box was found to be mirror-asymmetric by 4.7e−5 under either kind of wall: half-open ownership at coarse-fine faces, not at the domain's, recorded as open in [CODE.md](CODE.md#centerings).

The multi-patch forest was raised on 2026-11-02, when Erik asked what TreeAMR would have to gain for a scalar wave on a multi-patch domain with uniform meshes in TreeWaveOLDG. Its four shape decisions were his the same day:
- several root bricks glued at their faces, because inside a patch the neighbor arithmetic then stays what it is. The alternatives were a flat list of roots with a per-face table, p4est's connectivity exactly, which makes every root-level query a lookup and empties `root_position` and `root_index` of meaning; and the outer faces of one brick glued to each other, the smallest change, which forces every patch to one size and an awkward packing;
- the coordinates left as chart coordinates, with the curvilinear map, its Jacobian and its norms the application's. A forest that carried the maps would make `coordinates`, `fill_by_coordinates!`, the norms and `interpolate` physical, which is convenient downstream, but puts geometry that is physics in the mesh layer, has to be device-transportable, and turns `interpolate` into a root-finding problem;
- uniform meshes only in the first milestone, which leaves out the oriented prolongation, restriction and balance that refinement across a glued face would need;
- the quarter- and half-turn seams left exactly as they are, a second mechanism beside the connectivity, with whether they collapse into it judged from the finished code.

It was specified as an open question of CODE.md and planned as M17 the same day (71827cc), and built the same day from an implementation plan, step by step, by Claude agents; the record is the M17 entry under [Milestones](#milestones).

One decision of the specification was reversed by the implementation plan, before any code: patch extents were to have been pairwise disjoint, so that a chart position still named one point. That was dropped because nothing consumes the uniqueness once `locate_point` refuses a forest of patches — every kernel that carries a position gets its geometry from per-block arrays, and `coordinates` takes a block index — because it would have forced a cubed sphere's six natural `[−1, 1]²` boxes apart, and because it would have encoded the patch into floats for a device kernel to range-test back out. `block_patches` carries the patch as an integer instead, and `WithPatch` hands it to the callbacks.

The construction (M17 step 1) departed from the plan in three places. The plan refused `periodic` together with glue; the forest refuses any `true` in `periodic` on the patches form, glue or not, since a wrap is a patch glued to its own opposite face and the two ways of saying it would otherwise both be accepted for one forest. It refuses a map that does not carry a face's normal onto the normal of the face across with the sign that makes a step out of the one a step into the other, which the plan did not list and which a map must satisfy for the affine map to be a gluing at all. And the glue table is dense, one entry per patch face at an index computed from `(patch, dim, side)`, rather than one entry per listed gluing: a step then finds its face's entry by arithmetic, and the index is canonical whatever order the caller listed the glue in, where the plan had taken the caller's order, the same on every rank because the call is collective. So two forests glued alike are one forest, digest and checkpoint included, however their glue was listed. Its cost is a limit of 127 faces, 21 patches in 3D, since the index travels as an `Int8` in `Crossing` and `GroupKey`; a cubed sphere has 36. `root_index(forest, pos)` refuses a forest of several patches and gains `root_index(forest, p, pos)`, as planned; both behave as before on one patch.

Declaring variables as tensor components (M24) came out of a review of TreeGRRMHD's AMR-16 on 2026-12-03, a family of edge or face sets that a glue's axis map permutes. The review said that such a family's sign rule, `sign(σ[e])`, is right for a vector but needs the orientation `det σ` for a flux formed by Stokes' theorem, and that a family must declare a parity per variable, since whether a magnetic field is even or odd at the equator was taken to be the physics of the configuration (a dipole against a quadrupole). Erik rejected the second point the same day: at a mirror `B^i` changes one way, as an axial vector or a two-form, and a configuration the mirror does not carry onto itself cannot use the mirror; nor does "quadrupole" name anything a field set stores, each field being a tensor some of whose components are stored. He proposed instead that every field have a tensor type, with a rank and index symmetries; that only some components be stored, the rest zero or given by a symmetry; that, with the components declared in Cartesian coordinates, a variable's behaviour across mirrors, quarter and half turns and glues follow; and that an axial vector be written as the antisymmetric tensor it is dual to, so that it transforms properly; as `B_{jk} = ε_{jki} B^i`, so that `B^x` is stored as `B_yz` itself, without the factor of 2 that `B^i = ε^i_{jk} B^{jk}` would put between them. That also answered the first point: `B_jk = (dA)_jk` needs no orientation, and only `ε`, which is never stored, carries one. The discussion added that the staggered quantities AMR-16 is for are taken in a patch's chart axes, not the Cartesian ones, so a field also has a basis; that a component's centering follows from its field; that the tensor's indices run past `D` and include time; and that, since every map TreeAMR applies exactly is a signed permutation, up and down indices and density weights play no part.

Erik decided on 2026-12-04: TreeAMR owns the tensor types, which can be moved to a package of their own later; they become the internal representation, compatibly, with no break; the work is a milestone of its own (M24) before AMR-16; and `interpolate!`'s derivative fold, which turns a derivative's multi-index by hand, is part of it. Reviewing the write-up, he made the milestone one step, a single pull request and release, rather than six, or two releases with the fold second; kept `CODE.md`'s section to the design, the refusals, the compatibility and the fold's details going to the plan; and renamed a patch's "logical" coordinates, axes, positions and boxes to **chart** ones throughout the documents, docstrings, messages, tests and internal identifiers (`logical_derivs` became `needed_chart_derivs`), the atlas's interface (`chart_map`, `chart_locate`, `chart_jacobian`, `chart_aligned`) already speaking of charts. "Local", which he suggested, already means rank-local here, and "topological" names the gluing rather than the coordinate directions a basis is made of. M20's prototype under `bench/coupling/` keeps its own `logical` function. The identifiers `TensorField` and `components` were checked against `Base` and every downstream's sources on 2026-12-04, and collide with nothing. The same day he decided the three questions the write-up had left open: a field's basis defaults to the Cartesian one rather than being a required keyword; a set's action enters the hash the ranks compare at a schedule's build, which the per-variable keywords never did, so that a set declared differently on two ranks is refused rather than filled with different signs; and declaring a component zero, which his first outline listed, is rejected, since a map relates two components exactly and so cannot carry a stored component onto one that is zero everywhere unless the stored one is zero too. What the internal form is was settled in the design rather than by converting the keyword declarations into components: the action of a map on a set's variables, computed from the components when a set has them and from the keywords otherwise, because a consistent keyword declaration need not be any tensor's components and converting it would gain nothing. A map composed with an internal symmetry — ideal MHD's `B → −B`, which would let a field configuration that a mirror reverses use the mirror — was named as the one kind of exception, and left out until a case needs it. The design is "Variables and their symmetries" in [CODE.md](CODE.md#variables-and-their-symmetries).

Chart components across sets and glues (M25) is TreeGRRMHD's AMR-16 as it restated it on 2026-12-07 (eschnett/TreeGRRMHD.jl#31, a03e9bc), on M24's terms: the staggered sets' numbers are components in each patch's chart basis, a group of sets holds a field's components, and a glue's signed permutation acts on them through `variable_action`; the `AxisFamily` of its first form, with a hand-written sign rule and `glue = :shared`, was set aside. A review the same day kept the shape and named what it left open: a group defined by one field, where TreeGRRMHD's own face sets hold `Fρ_a` and `FS_{ia}` together, so that closure is the definition; which `glue` keyword a chart set takes at a kinked entry; an index symmetry across two bases, which must be refused; that accepting `basis = :chart` early would make TreeGRRMHD's prerequisite probe report AMR-16 before it lands; and that the fill's tables, one per set and built from the generators, cannot hold a chart component beside a symmetry on patches, whose mirror reverses a different chart axis on each patch it cuts. The request let those symmetries land later; Erik wants them soon, so they were taken into the milestone, and with them a question M24 had not met: a chart set has no keyword declaration, while downstreams rebuild sets from `parity`, `rotation` and `halfturn` and TreeIOHDF5 checkpoints them. The review of AMR-17, the interpolation of a chart group's ghosts beyond a kinked glue with both charts' Jacobians, found that TreeGRRMHD's `A_d` is an average along the edge, which a value at the edge's midpoint gives to second order only; that a Jacobian that is not a signed permutation brings back index variance and density weights, which M24 dropped, so AMR-17 is to cover covariant chart indices only; and that the Jacobian is to be evaluated past the patch's box, where it equals the glue's permutation only tangentially. AMR-17 stays later, until TreeGRRMHD's rung P4 shows whether its ghosts, read only by the gauge, matter.

Erik decided on 2026-12-07, taking every proposal of the draft: one step, one pull request and one release, as M24; the name `SetGroup`, checked that day against `Base` and every Tree* package's sources, with `RotationPair` kept; a group is a collection of sets closed under every map of the forest, checked against the components; a chart set takes `glue = :interpolate` at a kinked entry, its elements on the glued face averaged and its ghosts beyond left unwritten until AMR-17, rather than a keyword value of its own; the symmetries on patches are in the milestone, rather than refused and lifted by a later one, and the fill's tables are built per map pair, which the `GroupKey` already determines; a chart set's `parity`, `rotation` and `halfturn` hold `nothing` and it is declared by `components` only, and TreeIOHDF5 saves the components of every set declared by them, listing a feature only for a file with a chart set, rather than refusing chart sets or saving the derived tables, which would tie the file to a layout M25 itself changes; and `basis = :chart` is accepted only in the release that delivers the rest. The design is *Chart components and groups* under "Variables and their symmetries" in [CODE.md](CODE.md#variables-and-their-symmetries), the plan M25 in [PLAN.md](PLAN.md#m25--chart-components-across-sets-and-glues).

### Precision

The original specification said only that the working array's element
type is generic. That is too weak. Geometry was computed from `Float64`
extents and *converted* at the end, so a `Float32` field set still needed
hardware fp64 to find a cell center — and fp64 is exactly what a device
may not have.

The precision rule was amended in M5, when the implementation showed the original one-line rule was not enough; M5 also amended "Data layout" to point to "Precision" for what carries `T`.

Through M15 every weight was built in exact `Rational` arithmetic. The
Gauss–Lobatto nodes of M16's element centering are irrational from
`P = 3` on, so its tables are built in 512-bit `BigFloat` and rounded
once, as the proposal of 2026-10-15 already said; the `Rational`
builders were left alone. The algorithm and the precision are
TreeWaveOLDG's, so that the two packages agree on every node bit for
bit, which step 1 checked for `P = 1 … 8` in `Float64` and `Float32`.

Until M28 a field set's element type was also the type of its weights and
positions. Complex sets were filled and regridded that way, by accident and
untested, and the rest failed; what was found and decided is under
[M28](#m28--complex-and-vector-valued-fields).

## Operations

### Ghost filling

The boundary hook first ran last; M2 moved it between phase 1 and the prolongation sweep, after finding that prolongation stencils at a domain edge reach tangentially into the coarse source's own outer ghosts.

Rotating seams (M12) were designed on 2026-10-03, before implementation. Erik asked whether the seam ghosts should be filled as ordinary copies and then mixed by a second pass; the design showed that is not needed. Step 1 made the direction and child-offset formulas exact. Conformity at the seam, pairs for asymmetric layouts (brought into scope then), and 90° only were decided on 2026-10-03 with Erik; the second owned seam plane was decided in the design.

The design said a set with `G = 0` in both plane dimensions "fills alone, as today"; step 3 (2026-10-03) found that vacuous, since no ghost schedule serves such a set.

The M12 design said the two members "can share a stage's tag ...; an offset per member on the tag is the alternative if it turns out cleaner". Step 7 (2026-10-03) confirmed the shared tag and made it precise (what a stage completes before the next is its receives); no ordering hazard was found, and the members keep the shared tag. Step 3 (2026-10-03) found the schedule need record nothing for the plain fill's refusal, which decides from the layout. The design had "`regrid!` and `adapt_to_initial_data!` take `pair => (sa, sb)` and fill the pair before the transfers"; step 4 (2026-10-03) amended that: `regrid!` takes the element, and `adapt_to_initial_data!` has a pair form instead.

Stage groups were added in M13 step 2 (2026-10-19) for a downstream report, eschnett/TreeGeneralizedHarmonic.jl#11: the phase-2 stages ran one after another, and on a nested mesh each on the rank that owns its level's shell, so the distributed fill's critical path was the sum over the levels. The sweep had encoded the dependency between levels by stage order alone, without checking whether a level reads what the level below writes; the check is now made per rank at schedule build. Neither the tests' meshes nor some 230 random ones have such a level, which left the open question in [CODE.md](CODE.md#ghost-filling). The measurements are in the M13 entry under [Milestones](#milestones).

Stage groups first ran through a driver of their own, `run_stages!` beside `run_stage!`, which handed `run_phase!` an iterator over its stages' locals (`GroupedLocals`), and the schedule build compiled `stage_groups` per element type and dimension. Measured on Symmetry on 2026-10-20 with the serial `test/mpi_workload.jl` of 0.2.3 under `--trace-compile-timing` (one EPYC 7543, three alternating runs), in a build that also held the per-class partition of M13 step 4, that branch compiled in 88.6–89.5 s with 1034 roots against 82.3–82.6 s and 969 for 0.2.3 (job 579285). The same day the drivers became one, with a group's locals concatenated at schedule build (`grouplocals`), the message steps split out of it and `sends` left unspecialized; `stage_groups` became one method per dimension; the partition's policy stopped being specialized on and its owner function inferred through; and `stencil_sum`'s generator lost a filtered comprehension. That compiled in 86.4–86.8 s with 995 roots. Along the way: without the split and with `sends` specialized, 87.1–87.3 s (job 579274); and a wrapper that did not specialize on `sends` made the fill's call into the driver dynamic, which moved its compilation into roots of its own without changing the total (86.3–86.7 s in job 579274, 86.4–86.8 in 579285). When the partition was parked the branch was rebuilt without it, and the driver commit kept everything but the partition's part. The rebuilt branch compiles the same workload in 115.4–115.8 s with 991 roots against 110.9–111.7 s and 969 for 0.2.3 (job 579510, 2026-10-20, on an EPYC 7532, cn086, three alternating runs, output identical): 4 % more, where the build with the partition was 5 % more. The one-tap nest's share, about 1 s, is in [CODE.md](CODE.md#the-copy-kernels-on-a-device).

Batching by target level was amended in M5. The original keying did span levels; it was found while threading the schedule build, and no configuration could be constructed in which it actually produced wrong ghosts — but the ordering the sweep exists to guarantee was not in fact enforced, which is enough reason to fix it. The mirror state joined the group key in M10 and the orientation in M12; the M12 design had a group carry its axis map, and step 3 (2026-10-03) amended that to the orientation and plane, with `factorcol` becoming an `Int32`.

Element sets are filled on faces only (M16, decided in its specification
on 2026-10-30). Filling their edges and corners as well was rejected:
along a dimension in which the region's direction is nonzero, an edge or
corner ghost of a block beside a coarser one can land on an element face
inside that block, where two values are stored, so the ghost has no one
right value, and the element-local schemes the centering serves never
read one. Faces only is also what lets every element transfer read owned
points and write ghosts, and so the fill be one stage. The proposal of
2026-10-15 had expected a structural change to the schedule builder:
which side of the discontinuity a ghost takes its value from would have
to become part of how a ghost names its source. Faces only, with
injection normal to the face, made it unnecessary, since the copy's
stencil normal to the face already reads the neighbour's face node.

The fill across a glued face is M17 step 3 (2026-11-02). The axis map went back into the group: M12's design had a group carry its axis map, its step 3 had made that the orientation and the seam's plane, from which `run_group!` derived the map at the launch, and M17 replaced the plane by the map itself, `perm`, `flip` and a `turned` flag, computed when the group is built, since a glue's map is not one of four quarter turns in a plane. That broke the struct-size claim of the docstring — the small fields had shared the eight bytes `factorcol` had alone — which the docstring now says, and why it does not matter. Three things the plan did not have:
- *The patch-corner refusal is exact.* The plan refused on the pair (centering, `corners`) alone, on the argument that a non-element set's corner region is nonempty whenever its ghost widths are. The built check refuses only where the region beyond both glued faces is nonempty along both dimensions, so a cell set with `G = 0` along one of them is accepted, and is tested against the brick bit for bit. A vertex-like dimension with `G = 0` still has its shared high plane, and is refused on its high side.
- *The layout check is new* (`check_glue_layout`). A turned read takes the target's own stored size and offsets, so a dimension and the one it is glued onto must hold their points alike, as a seam's `symmetric_layout` asks; without the check the turned read would have used the wrong ghost widths. Its second half refuses a reversed vertex-like axis except the normal of a low face glued to a low face, because half-open ownership does not survive the reversal; the `NaN`-prefill test shows the read it prevents, of a ghost of the block across, unfilled, through a reversed tangent. Lifting it for tangents would be M14's `seam_shift` generalised to a glue; neither mesh of the milestone needs it (the annulus is glued by the identity, the sphere's sets are element sets), so it was left for Erik to decide. He decided (2026-11-03) to keep refusing it, and to lift it with the patch-corner refusal for cell- and vertex-centered sets, the first milestone whose meshes need it ([CODE.md](CODE.md#centerings)).
- *Every glued prolongation keeps its level alone* in `stage_groups`, turned or not, which the plan had asked for turned groups only: conservative, and only edges and corners can be coarse-fine across a glue.

The layout check was skipped for a set interpolated across its glues
(M20), on the argument that its ghosts across a kinked glue are
interpolated in its own layout, and `UnifySchedule` never made it. So an
edge or a face set across a glue that exchanges two axes built, under
`:interpolate` and as a unify schedule for a flux with `G = 0`, and
`glue_copies` silently dropped its glued face's copies, whose images are
no points of the set: stage A averaged nothing there, and the component
along one logical axis was never related to the one along the other.
TreeGRRMHD found it designing its AMR-16 (a family of sets the axis map
permutes) on 2026-12-03, and 0.3.5 refuses it: an interpolated set is
checked at a kinked entry for the centering alone, the ghost widths
being free there, and in full at a turned entry, which it copies; a
unify schedule is checked as the ghost fill is. `UnifySchedule` had also
skipped `check_patch_corners`, so a set that copies across a cubed
sphere's glues and is vertex-like along both glued dimensions built one,
and stage 0 left its corner lines' copies on three patches unjoined;
0.3.5 refuses that too, for the corner line alone, since a unify
schedule has no ghost region.

A test helper raced, not the package: a closure the concurrent boundary hooks called assigned a name that was also a local of its enclosing function, so the hooks shared one boxed variable. A closure that a hook calls must not assign a name of its enclosing scope.

The boundary plan gained a field, `patches`, `block_patches` uploaded at schedule build (M17 step 5), so that a hook handed the patch queries no tree per fill. Its type is a parameter of the plan, so it is in every `GhostSchedule`'s type, which is why the compile-timing comparison of the final head is among M17's remaining checks.

### What the ghost fill costs

Profiling a downstream solve (TreeGeneralizedHarmonic, a uniform mesh of
120 blocks of `8^3`) found that **the ghost machinery owned most of the
non-compilation run time and essentially all of the remaining heap
allocation**: the floating-point work of the physics was about 22 % of
run self time and the transfer kernel's addressing about 19 %. That is
the right order of magnitude to care about — and it understates the
refined case, where the same application measures the fill at 79 % of an
evaluation at a coarse-fine face against 22 % uniform. Four costs were
named; all four are real, one was diagnosed wrongly, and a fifth turned
out to be the largest. Measured here with `bench/ghosts.jl`, one thread,
`D = 3`, `N = 8`, 4 roots per edge, 10 variables, `p = 4`, flat *self*
time:

| | before | after |
|---|---|---|
| uniform mesh, 64 blocks, one fill | 5.12 ms, 17552 B | **2.90 ms, 10896 B** |
| two-level mesh, 120 blocks, one fill | 28.4 ms, 157408 B | **15.4 ms, 97504 B** |
| two-level mesh, schedule build | 19.6 ms, 39.1 MiB | **3.15 ms, 4.28 MiB** |
| `p = 6` schedule build | 89.5 ms, 104.4 MiB | **4.2 ms, 6.28 MiB** |

The same fills at four threads, where a phase runs as slices rather than
as one launch per group, gain slightly more: 1.01 ms → **0.53 ms**
uniform and 6.57 ms → **2.85 ms** two-level. So this is a change to what
the kernel does per point, not an accident of the serial schedule.

The two boundary kernels had the same flattening as the transfer kernel and got the same treatment. Since this is the one change that alters launch geometry, it was checked on real hardware and not only argued: the whole suite passes on Metal (Apple M3 Pro, `Float32`). The first version of this section said that on a GPU the division moves into KernelAbstractions' own `expand`, "where it belongs"; that was amended on 2026-10-05 (see "The copy kernels on a device").

Ghost fills are bit-identical to the
previous implementation across `D = 1, 2, 3`, both centerings and both
operator families — checked by digest against the previous commit, not
inferred.

That the per-launch allocation is KernelAbstractions' corrected the downstream brief, which put it on `run_group!` reassembling the group's geometry. Four costs were named by the downstream profile; all four were real, one was diagnosed wrongly, and a fifth (bounds checking, not on the list) turned out to be the largest.

The one-tap skip for a column with one nonzero weight was added in M13 step 1 (2026-10-19), for the same downstream report: every prolonged point summed the full `6³` tensor product, where a vertex-centered fine face slab has about 53 taps with a nonzero weight, so the plan expected about 4× on vertex-centered prolongation. It first ran on every backend. Measured on Symmetry on 2026-10-19 on the downstream's nested mesh, it made each prolongation stage 3.7× faster on one EPYC thread but 2.27× slower on an H200, so the same day the flat launch, a device's, was made to take the full sum, and the CPU's shaped launch kept the skip; the numbers and the likely causes, which were not profiled, are in [CODE.md](CODE.md#what-the-ghost-fill-costs) ("A column with one nonzero weight takes one tap"). Both forms compute the same bits for finite data, so no result changed.

**The glue plan's build after a regrid** (2026-12-10). A downstream report from TreeConformalGravity measured a regrid on the thirteen-patch ball: 5³ roots a patch, one root of the central cube refined (1632 leaves), ten vertex-centered fields, `G = 2`, `p = 4`, glue order 6, the refined root moving between two interior positions every 0.05 time units with a collar of coarse roots between it and the patch faces. Run on Fir, one H100 and eight threads of an EPYC 9454 (jobs 9589913, 9590399 and 9590477; TreeAMR 0.3.7 at `5e598346`, TreeMultiPatch `eb9a3380`, TreeConformalGravity `03506a5`, Julia 1.13.4, CUDA.jl 6.4.2; the tables under `fir:/scratch/eschnett/claude/studies/treecg-repeat-regrid/`), rebuilding the `GhostSchedule` was almost all of a move, and a move cost 71–91 RK4 steps:

| `N` | move | `GhostSchedule`, median [min, max] | share | `regrid!` |
|---|---|---|---|---|
| 8 | 5.07 s | 4.86 [4.74, 5.09] s | 96.0 % | 11.5 ms |
| 12 | 9.51 s | 8.98 [8.96, 10.12] s | 94.3 % | 15.0 ms |
| 16 | 17.41 s | 16.24 [16.00, 16.42] s | 93.2 % | 20.4 ms |

The report suspected the location of the interpolated ghosts or stage A's search and proposed carrying the located ghosts over a regrid, which the M20 review had proposed too (M20 step 4 below). It was reproduced on the laptop's CPU with the same forest and set, and the profile named neither. Two things made a build of that mesh 8.66 s at `N = 16` on eight threads and 32.95 s on one. `locate_glue_ghosts` called `locate_point(forest, ::PatchPoint)` once per ghost, and each call formed the forest's `PointGeometry`, a scan of every leaf for `maxlevel`, and its patch table, an entry per patch. And every patch accessor (`patch`, `patch_roots`, `patch_firstroot`, `facekind`, …) tested `forest.conn isa Patches` and asserted `::Patches{D}`, `UnionAll`s, which cost 94 ns a call against 0.6 ns for the concrete `Patches{D,T}`. Stage A's search, serial then, was 0.76 s of the 32.95. The fix: the geometry and the table formed once per chunk, the connectivity read through `patch_conn` and `ispatched`, which assert the concrete type, a closure in `fold_patch_point` that boxed the reassigned point given a binding of its own, and stage A's search threaded by blocks. Measured the same way (Apple M3 Pro, while other work ran):

| `N` | threads | before | after |
|---|---|---|---|
| 8 | 8 | 2.94 s | 0.64 s |
| 12 | 8 | 5.38 s | 0.99 s |
| 16 | 8 | 8.66 s | 1.62 s |
| 16 | 1 | 32.95 s | 2.97 s |

Every field of the schedule but the forest and its generation hashed the same before and after, at one and at eight threads, at `N = 8` and `12`. The Fir measurement has not been repeated with the fix, and whether to carry the plan over a regrid stayed open ([CODE.md](CODE.md#open-questions)).

### The copy kernels on a device

Measured and changed 2026-10-05; released as 0.1.8, 2026-10-06.

Found 2026-10-06, when the change failed CI. The first version passed
`weights = nothing` for a copy and chose the shape — `nothing`, or a
`LinearShape` of `Int32` or of `Int` — by a run-time `flat`. Every launch
site compiled up to six launches of which it ran one, and the
compilation-bound `mpi_workload.jl` took 75–85 s serially against 62–65
for 0.1.7, at 0.3–0.6 GB more peak memory (`--trace-compile-timing`:
62.4 → 73.8 s of compilation, all of it in host code; the kernels run
were the same 108). On CI's macOS runners, 3 cores and 7 GB with Julia
1.13, the three-rank job runs beside its serial reference and was
already near its 900 s deadline — it had missed it once on `main`, on
2026-10-04 — and now missed it in both macOS cells. With the fix below
it still missed it in one cell, so on a small machine the three-rank job
now runs after the reference instead (M7 step 9, amended). 

Found 2026-10-22, when the suite failed on Symmetry's H200 node cn113
(SLURM job 580862, `TREEAMR_TEST_BACKEND=cuda --threads=8`, `main` at
98f1a82): "The flat launch and the copy path fill bit for bit: D=3"
failed once a schedule group, 262 times by the time the log was read,
on CPU kernels alone. Rerun on cn113 (an Intel Xeon Platinum 8452Y,
Sapphire Rapids; job 580879), 275 of the 1059 `D = 3` groups differed,
in 4866 words, and every one was a `NaN` in both forms: `0xfff8…` (x86's
default `NaN`, from `0 · ∞`) in one and `0x7ff8…` (the data's) in the
other, 2709 points one way round and 2157 the other. No finite result
differed, `±0` included, and `D = 1, 2` did not differ at all. With the
data's `NaN` set to `0xfff8…` no word differed; with a payload `NaN`
the payload came out where `0x7ff8…` had. On the laptop (Apple M3)
nothing differed with any of the three `NaN`s, nor on CI's x86 runners.
So the two compilations order a `NaN + NaN` differently on that CPU —
x86 returns the first operand, and LLVM commutes `fadd` at will — and
the finite-data claim stands. The test's claim was too strict, not the
fill: it now compares every `NaN` as one pattern.

Found in M16 step 7's comparison of `--trace-compile-timing`
on `test/mpi_workload.jl` against `main` (Apple M3 Pro, Julia 1.13):
steps 1–6 made the existing cell and vertex paths compile about 5 %
more. `main`'s workload, run serially against the branch's package and
against `main`'s, printed the same bytes; its run-time compilation
summed to 48.9 and 49.0 s against 46.3 and 46.7 s on `main`, and its
wall time was 48.0 s against 45.2–45.9 s. The branch's own workload,
with its element section, compiled in 52.1–52.3 s. Two causes:

- the `BoundaryPlan` kept the node offsets as `nothing` or a vector, so
  `GhostSchedule(fs, ops)` inferred as a `Union` of two schedule types,
  and every caller of a cell set's schedule (`fill_ghosts!`, `regrid!`,
  `adapt_to_initial_data!`, the workload's own functions) was compiled
  for both or dispatched at run time;
- every launch that took the offsets as a `Union{Nothing,Vector}`
  (`fill_by_coordinates!`, `firing_boxes`, the folds, the hooks), and
  every run-time branch on `P` (`total_mass` and the norm's GLL
  quadrature, `kind_stencil`'s `element_stencil`, `coordinates`),
  compiled the element variant for every cell and vertex set too.

The fix (commit 60ccd8e) departs from the rule that kept
`Base.inferencebarrier` to the device path: element-only code now sits
behind a barrier on the CPU path too, and the schedule's type no longer
depends on `P` ("Element-only code goes behind a barrier" in
[CODE.md](CODE.md#the-copy-kernels-on-a-device) has the rule and the
numbers after the fix, about 2 % over `main`). The barrier on every
launch that 0.1.8 rejected doubled the CPU fill's allocation; this one
costs an element set one dynamic dispatch per launch and a cell or
vertex set nothing.

### Operators

The original specification had a default order of 2; M3 showed it silently producing first-order convergence, and the default was removed. Putting physics-specific operators in application packages resolved the original sketch's open question about where hydro-specific operators belong. Per-variable operator selection through field sets was decided in the M8 design. The interface-order rule was measured in M3, and its form along a stagger in M8a step 3.

The conservative family's prediction (rates 1, 2, 2) was measured in M8b step 5 with the Burgers study; that the norm is part of the result was measured there too, and the design did not anticipate it. The record of step 5 first credited the flux-divergence form for why the defect stays local; it was amended after step 5 to credit conservation, with the prediction made before the run.

Interface stencils were decided in M2. Reducing the order instead of shifting was rejected: a symmetric window at the
first ghost layer collapses to order 2 regardless of `p` — and by the
interface-order rule above, order-2 ghost data feeding a
second-derivative stencil leaves an `O(1)` interface truncation error,
capping global convergence at *first* order (measured in M3).

The operators per centering were decided in the M8 design, with the empty conservative vertex row; the vertex rows were measured in M8a steps 2 (exactness) and 3 (convergence).

The bounded prolongation began as TreeGRRMHD's AMR-4, a *limited* conservative prolongation ("strongly wanted" for its TOV surface), which TreeHydro had also priced without asking for it: its static Sedov run fires the floors only where the unlimited order-3 prolongation spans the shock, and `p = 1` fires none for 0.5 % of L1. It was assessed on 2026-10-13, recorded as proposed and deferred, and implemented the same day at Erik's request as the request specified it: `Operators(…; limiter = :minmod | :mc)`, a Barth–Jespersen scaling of minmod or MC slopes, and so not a tensor product; keeping the tensor product's mixed terms under a limiter was not attempted, since the bound `[m, M]` is proved for the gradient form. Three ways into the kernel were weighed: a kernel of its own (against "one kernel for every transfer"), a type parameter of the group (which would split a schedule's group vector by type), and a small code on the group passed as a run-time `Val`, which was taken because the stencil orders already go through such a dispatch, so nothing new is dispatched and the unlimited path compiles as before. Reading the child's side off the stencil column rather than the target position was what made mirrored, clamped, rotated and packed transfers work unchanged; a test with the side inverted fails the oracle at once. TreeGRRMHD's acceptance list named two TreeHydro checks that did not fit TreeHydro as it stood — an entropy-wave L1 rate, which passes even at `p = 1` because L1 cannot see the face, and "floors no cell", which TreeHydro's own tests assert the opposite of for unlimited `p = 3` — so the measurement took the L∞ rate and the Sedov floor counts instead; adopting the bound in TreeHydro was left to a session of its own. Measured with minmod slopes in the same runs as the tables in [CODE.md](CODE.md#operators): Sedov floor / reset / ghost hits 0 / 0 / 0 in 2D and 3D, L1 4.4183e-2 (2D) and 1.739e-3 (3D), energy drift 1.5e-15 in both; interface-order L∞ rates 1.981 (`D = 1`) and 1.956 (`D = 2`), L1 rates 1.981 and 2.032, and a finest 2D L∞ error 1.36× the unlimited one, where MC's is within 3 %. The launch-path check, on Symmetry (amddebugq, 2026-10-13, three runs each, ±0.1 s): `test/mpi_workload.jl` compiles 931 methods in 108.8 s against `main`'s (06c06bf, before the outflow faces and AMR-1 to AMR-5) 915 in 107.0 s, the whole branch's cost, its limited case included.

Erik then objected, the same day and before the branch was pushed, to hard-coding limiters into the mesh: it reversed the original sketch's "hydro-aware limited interpolation lives in application packages", and the next request would be a third slope. Two alternatives were weighed. One was a plug-in: an exported `abstract type Prolongator`, a generic `prolongate(p, w, σ)` that applications extend, called per variable with a lazy view `w` of the coarse window and the child's side `σ`, the mesh keeping the window, the side and the plumbing, and the application's method bound by a contract — conservative, odd (parity and rotation signs are applied after it), equivariant under axis flips and permutations (mirrored and rotated rows are evaluated in the image's frame) — checked by an exported `check_prolongator`; minmod and MC would have moved to TreeHydro, which already has them as `slope`. The other was to keep one operator in the mesh, named by its guarantee rather than by a limiter. What decided it was Erik's plan for TreeGRRMHD: EntropyEOS, which provides con2prim and prim2con, also decides admissibility, cell by cell; the ghost fill prolongates the primitive variables, and the regrid the conserved ones, whose result EntropyEOS then repairs. That leaves nothing physics-specific to plug in. What the mesh still has to provide is that a prolongated primitive does not leave its neighbours' range, since projecting an overshoot afterwards resets it to the atmosphere (the example in [CODE.md](CODE.md#operators)) — a property of the interpolation, not of the physics. For primitives the per-variable bound is also the right shape, which it is not for conserved variables, where bounded components do not bound the pressure. So the plug-in was dropped, the menu became `bounded = true`, and the slope was fixed to MC, the better of the two measured; the kernel, its plumbing and its tests stayed. At Erik's request `bounded = true` is also accepted at conservative order 1, which is bounded already (a child copies its parent), so that an application can switch orders without touching the flag; the point-value family's order 2, linear interpolation with positive weights and so bounded too, was considered and left out. A further application-side option was noted for the regrid, needing nothing from the mesh: scale each sibling group of a new block toward its mean, the parent's admissible state, by the largest `θ ∈ [0, 1]` that leaves every child admissible (Zhang–Shu), which conserves where a cell-by-cell repair does not.


Bounded point values are TreeGRRMHD's AMR-10, requested on 2026-10-15 after Erik decided its ghost fill: primitives prolongated in the fill, bounded, and the conserved ghosts built from them, with the conservative bounded operator kept for the regrid of the conserved variables. The request, `bounded = true` with `PointValue` at every even width and every centering, in the fill and the regrid, specified the value as `u_lin + φ(u_w − u_lin)` with the largest `φ ∈ [0, 1]` in the bracket's range, and left the construction to TreeAMR, and it was implemented the same day. The formula turned out to be a clamp, since `u_lin` lies in the range, so no multilinear value is formed at all: what the kernel needs is only which points are the bracket. The bracket's position in the window varies by column (shifted restriction windows, clamped prolongation windows), so it could not be read off the order-`p` weights as the conservative bound reads the child's side. Three carriers were weighed: a second stencil tuple on the group (a second set of arrays in every kernel launch, whose argument tuple is heap-allocated per launch), a new field of `Stencil1D` (five places rebuild a stencil from its fields and would have had to carry it), and the multilinear weights stacked below the order-`p` ones in the same matrix, which was taken: nothing that remaps rows needed to change, and the launch carries what it did. The `bounded` field of a group became a mode, an `Int8` in the byte the `Bool` had. That the derived wall row of a reflecting vertex-like face is an interpolation at the prolongation order, and so bounded too even in a copy group, was found while writing the oracle: unbounded, an even surface at the wall derives a negative wall point. The launch-path check, for AMR-7 to AMR-10 together (laptop, 2026-10-15, `main` and this tree interleaved, two runs each): `test/mpi_workload.jl` compiles 971 methods in 45.2 s against `main`'s (0f260c5) 931 in 42.8 s, its four new cases (bounded point values, symmetric walls, the relative hook, a staggered conservative set) included. A first comparison, before the stage builders took the bound rule under `@nospecialize`, found them compiled once per caller's closure: 28 methods more than `main` with the new cases left out.

The scaling's guard `S > eps(zero(S))` is of 2027-01-01. It was `S > 0`, and eschnett/TreeAMR.jl#84, an outside evaluation of 0.3.11 with ForwardDiff, found `NaN`s, values included, in ghosts of a field flat to rounding: dual numbers compare by their derivatives where their values are equal, so `0/0` was formed. The report proposed the guard. It gave the results of `S > 0` bit for bit on nine million random and nearly flat stencils (`Float64`, `Float32` and `Float32x2`, `D = 1, 2, 3`). `minmod`, which the report suspected too, compares and selects but never divides, and was left. The report also noted that a forest whose geometry type is a dual number is refused (the extents are converted to `Rational{BigInt}`); nothing was done about that.

The conservative family on staggered sets is TreeGRRMHD's AMR-9 (2026-10-15). Its vector potential lives on edges and was transferred with the point-value family, which interpolates along each edge, so the flux through a plane drifted across levels while every rate stayed consistent to rounding. Until then the conservative family was refused along a vertex-like dimension, with order-`(p+1)` Lagrange recorded as the candidate for the operator there, since nothing needed it. The request offered a keyword or a family of its own and left the shape to TreeAMR; Erik chose the keyword, `vertex_prolongation`, with no default. The candidate width `p + 1` was not adopted as a default for the same reason no order has one. Whether `bounded = true` should be accepted with it was left to TreeAMR, since TreeGRRMHD does not need it; it is refused as not implemented rather than generalising `bounded_sum` to a mixed group.

`glue_positive` is TreeGRRMHD's AMR-18, implemented on 2026-12-23. The
request asked for a bounded interpolation across a glue at every order,
`glue_bounded`, the value clamped into the range of its `2^D` sources:
for the matter, so that a surface or a shock crossing a glue makes no new
extremum, and for the neutrinos' optical depth, whose sweeps did not
converge on a ball and kept its step 31 from finishing. It had tried the
clamp and the one-point stencil, found 180 media with 10% noise in the
opacity settled by either, and preferred the clamp as the more accurate.
Reviewing it, the two needs came apart: the optical depth takes a minimum
over neighbours, sweep after sweep, and needs a monotone fill, which a
bound on the value does not give. Measured on the laptop with a copy of the
sweep on TreeAMR's glue plan (`SevenPatchBall(1, 3, (2, 1))`, `N = 8`,
`G = 1`, flat space, 30 media a case, 3000 sweeps at most), the runs that
reached an exact fixed point:

| opacity, type | start | value clamped | one point |
|---|---|---|---|
| ±10%, `Float32` | zero / random | 30 / 30 of 30 | 30 / 30 of 30 |
| ±90%, `Float32` | zero / random | 26 / 25 of 30 | 30 / 30 of 30 |
| over 2, 3 and 4 decades, `Float64` | zero / random | 82 / 83 of 90 | 90 / 90 of 90 |
| over 2, 3 and 4 decades, `Float32` | zero / random | 82 / 83 of 90 | 90 / 89 of 90 |

What did not settle flickered in its last digits, but for a few that
changed by 6% or 26% a sweep for ever; the one-point run that did not
flickered in the last digit, from a random start, from which floating
point promises nothing. From random starts the largest change of a sweep
grew in 10 of 200 runs under the clamp and in none with one point.
The keyword as built settled all 480 of the runs at ±90% and over
decades, at both types and from both starts.
TreeGRRMHD's session agreed, for the optical depth only, named the
keyword and added that the sweep must not enlarge a difference, since a
run makes one sweep a step. It expects first order at the glue to cost
the matter its second order there, unmeasured, so the bound at `glue ≥ 4`
was dropped from the request, and a stencil that also reads the target
patch's own last cell, second order with weights that are not negative,
was left for later.

The element-local family is M16's. The proposal of 2026-10-15 had the
coarse ghost as the `L²` projection of the two fine polynomials, exact
to the element's degree, so that the interface-order rule would cost
nothing, and named mortar projections that satisfy the
summation-by-parts compatibility condition as the known remedy if a
coarse-fine face lost the energy estimate. On 2026-10-30 Erik chose the
energy-compatible coarse ghost, `R = M_c⁻¹ Iᵀ M_f`, so that the discrete
energy stays an exact invariant across coarse-fine faces, at the price
of one degree tangentially. In step 5 a fill with the projection in
place of `R` was checked to fail the oracle test, as it should. The
family takes no orders and refuses every option, since `P` is the
set's.

### Conservation at coarse-fine faces

The conservative right-hand side is the "two phases" of the original sketch, with the fixup named. The
original plan tied this to M8 and left applications non-conservative at
coarse-fine interfaces until then (fine for the wave equation and the
Einstein equations); the M8 design of step (ii) follows.

The interface restriction was designed in M8 and implemented in M8b step 4; the design survived contact with the code. "Face directions only" was decided correcting a first draft that also listed edge directions for edge-centered fields. Across a rotating seam it was designed for M12 on 2026-10-03 and confirmed in M12 step 4 the same day.

### Regridding

Buffering was added post-M4, and amended to *box-as-source* after the first implementation measured Refine-keyed dilation to be inert at a steady-state frontier.

The conservation of the transfer was measured in M4. The conservative operator family landed early (pre-M5).

Per-set boundary hooks in `regrid!` (`fs => (schedule, hook)`) and the several-set initial-data cycle came on 2026-10-13, as TreeGRRMHD's AMR-2 and AMR-3. AMR-2 offered an alternative — document that with `boundary = nothing` the outward ghosts keep what the caller put there, so a caller may fill each set with its own hook just before `regrid!` — which holds, but costs a fill per set per regrid; the API form was taken. In AMR-3 a set paired with `nothing`, only resized, was added for TreeGRRMHD's ghost-free flux set, which has no initial data.

A group's and a pair's hooks in `regrid!` are TreeGRRMHD's AMR-22, which its step 28 (rung P4, the kinked glue in 2D) found, implemented on 2026-12-11: M25's `group => schedules` filled a group before its transfers with the call's single `boundary`, while each of the vector potential's chart members has hooks of its own (its Dirichlet data, its prescribed walls), so its rung P5, a ball refined across an outer sphere, could not regrid with the outer condition. The request proposed `group => (schedules, hooks)`. A review the same day found that a tuple as the call's `boundary` already reached the group's fill unchecked, since `regrid!` passed it through to `fill_ghosts!(group, …)`, but that every set in the call without a hook of its own would be handed the tuple too; and that AMR-2's alternative, a fill with the hooks just before `regrid!`, still holds, at a fill per regrid. Erik took the request's form with the review's additions: the pair's form, `pair => ((schedule_a, schedule_b), hooks)`, through the same code path; `group => (nothing, hooks)` refused as `fs => (nothing, hook)` is; a hooks tuple of the wrong length refused among the collective checks; a member whose hook is `nothing` taking `boundary`, as a set without one does; and a tuple as `boundary` refused, saying where the hooks go. The request's acceptance, a group of two sets on a brick regridded with its hooks against its members alone with theirs, was kept and strengthened: the same regrid on the brick cut in two with swapped axes, where a member fills only with its group, against the brick, refining a corner block whose prolongation reads its parent's outer ghosts, with a negative control in which, without the hooks, the `NaN` those ghosts held reaches the created block. The gate on the head a9d5da3, on Symmetry, passed: bounds 504 s, threads 502 s, MPI 624 s, device `Float64` 523 s, `Float32` 548 s, device MPI 226 s; the downstream suites are under [Downstream checks](#downstream-checks).

A group and a pair as elements of the several-set initial-data cycle are TreeGRRMHD's AMR-23, which its step 29 (rung P5, the balls) found, implemented on 2026-12-13: `evolve!`'s adaptive run adapts every set in one cycle of the tuple form, which took `FieldSet` elements only, while on a ball the vector potential's chart members are refused one by one across the kinked glues that exchange axes, so an adaptive run on a ball was refused downstream. The one-set group form and `regrid!`'s group element (AMR-22) already held the cycle's pieces. A review of the request against the source the same day, sent to the downstream session at Erik's request, found that its bit-for-bit condition, "a forest without a kinked glue", was wrong across a turned glue that copies, where a member reads from the member the glue carries it onto, and that the request left open what the criterion receives in a group's slot, what a member whose hook is `nothing` gets, whether one callback may serve every member, and where the hooks act when the cycle's `regrid!` moves no data; and it proposed a pair element alike and a test of the hooks with a negative control. The downstream session took all seven points into the request, and Erik had them implemented here: the criterion receives the group or the pair itself, not its members spread as the state functions spread them, so that slot `i` stays element `i`; a member without a hook takes `boundary`, as in `regrid!`; one callback serves every member, as in the one-set form; and a tuple as the call's `boundary` is refused, as `regrid!` refuses it since AMR-22. The acceptance places a vertex set beside the group, not the request's cell set, because a cell set with ghosts reaches the disk's patch corners at `N = 4`.

`kept_blocks` was added on 2026-12-14 for TreeGeneralizedHarmonic,
whose plan for its binary (H5) runs the orbit on the ball reduced by the
half turn about `z` and the mirror in `z`, a quarter of the cost of the
full ball. Its `glue_frozen` and `glue_kept` restated the rule `regrid!`
keeps blocks by, and treated every face of the cube as glued, so they
froze the mirror plane and the seam, which M21 lets regrid freely, and
its mesh builder refused the quarter ball's mesh. `glue_kept` also
called the internal `glue_read_leaves`. A query for the kinked faces
alone (`on_kinked_glue`) was proposed first; Erik asked for the property
itself, which blocks a regrid keeps, so the query takes the pairs
`regrid!` takes and answers from the mask `regrid!` acts on. A
downstream caller that has no schedule yet, such as a mesh built before
its field sets, cannot ask it, since the stencils' reads depend on the
schedule: its check moves to where the schedule exists, rather than
TreeAMR offering half the answer. The rule's kinked-face filter, written
out three times, became `kinked_faces`.

An element set's regrid coarsens by the exact `L²` projection (M16,
decided in its specification on 2026-10-30). The ghost fill's `R` was
the alternative, one table fewer; it was rejected because it loses a
degree, and energy, the reason for `R`, is not conserved across a regrid
anyway. The pre-transfer fill is skipped for element sets, since their
transfer reads owned points only, which puts `P` into the layout
`check_regrid_set!` compares across ranks.


### Point interpolation

Point interpolation was added in M11, for the horizon finder of TreeGeneralizedHarmonic, which carried a stopgap of its own; the points below were decided in its design. Compared with the stopgap: the stopgap searched each ancestor in turn, `maxlevel` searches per point; it wrapped a periodic point for location only, not for the stencil, a latent bug no Dirichlet case could see; its excluded-region guard threw, because a horizon inside the damping layer is a bug there; and it moved to `threaded_foreach` precisely so that its refusal reached the caller readable. Mirroring a point beyond a reflecting face was decided with Erik.

Folding through a rotating seam was designed for M12 on 2026-10-03 and implemented in M12 step 5 as specified. Its second-derivative rule was amended on merging the second derivatives from `main`.

Derivatives were first order until 2026-10-03, when the second order was added.

Point location refuses a forest of patches (M17 step 5, 2026-11-02), as the plan decided, in `PointGeometry`, which every path to it builds, so that the distributed interpolation refuses on every rank before anything is gathered. The step made the refusal cover a forest of one patch built through the `patches` form as well, a self-glued wrap among them, whose wrap `PointGeometry` would not see: the conservative choice, left open for Erik. He decided (2026-11-03) to keep it: the brick form builds and locates in every one-patch forest that matters. He also set the direction for lifting the refusal: a mechanism that maps a global coordinate to a `(patch, local coordinates)` tuple, which point location will then take as its input, with folding done on the global coordinate before the patch lookup, so that only patch boundaries needing a fold in local coordinates stay refused ([CODE.md](CODE.md#point-interpolation)).

Interpolation on element sets and patches (M19) was designed with Erik on 2026-11-08, for TreeWaveOLDG's annulus and seven-patch ball, an apparent horizon finder and a viewer ([CODE.md](CODE.md#interpolation-on-element-sets-and-patches)). It follows the direction of 2026-11-03 above: the application's atlas is the map from a global coordinate to a `(local coordinates, patch)` pair, and a `PatchPoint` is that pair as an input. The one fold it keeps in local coordinates is the mirror at a reflecting face, for the parity. Erik decided: to extend `interpolate` rather than give the API a new name; that the atlas returns a `ξ` inside its patch's box, rather than TreeAMR following a glue for one just outside it; that the chain rule runs on the calling rank, not on the block's owner; that the grids and `element_lattice` belong to the interpolator, not to visualization export (M9b); and that an atlas is recognised by its methods alone. An abstract type `Atlas`, like TreeAMR's other extension points, was recommended and declined. He dropped a Newton helper for inverting the map (not needed now, and a problem for the package that owns the patch system), left a per-variable rank table for later, and decided that on a forest of patches no stencil reads ghosts for now: no stencil clamped to owned points next to a glue, perhaps later as an opt-in, and `Lagrange` there only once inter-patch ghosts are filled by interpolation. Averaging over shared nodes was first taken as an opt-in of `ElementPolynomial`, then dropped the same day as more complicated than anticipated: face ghosts do not reach the sharers across a block's edges and corners, and the seven-patch ball has three elements around each cube edge.

`Lagrange` on a forest of patches was allowed on 2026-11-30 (M23), on the condition of 2026-11-08 above: M20's `glue = :interpolate` fills the ghosts across a glue — faces, edges and patch corners — by interpolation onto each patch's own grid. Until then `check_interpolation` refused `Lagrange` on every forest of patches. The refusal now covers only a set that copies across a kinked glue; a set that copies on a forest whose glues are all turned, aligned by construction, takes it too, a choice made in the implementation within the refusal's own reason, and tested bit for bit against the brick seam the forest re-expresses.

The type a batch is located in was settled on 2026-11-09, planning M19's implementation: `locate(T, forest, xs)` with `T` defaulting to the forest's geometry type, and `interpolate` refusing a batch of another type than the field set's, rather than converting its positions, which would not be bit for bit M11's path at a face for a `Float32` set (Erik's choice of the two offered).

`ElementPolynomial` did not run on a device until 2026-11-16. Its weights' `element_series` ended in an `ntuple` closure over the series `c`, which its loop reassigns, so `c` was boxed and every weight came back as `Any`: on the CPU a dynamic call, on CUDA a kernel that allocates and does not compile, and on Metal a crash in LLVM's inliner. TreeWaveOLDG's waveform extraction found it on an H200 (its M8e); every test had run on the CPU, and `gpu_tests.jl` evaluated only `Lagrange` on a device. The series' last step became a function of `c` (`element_derivatives`), as `lagrange_series` had always done for the same reason; a test now holds both bases' weights to be inferred, and `gpu_tests.jl` evaluates `ElementPolynomial` on the backend.

Under M7 the routing was "the one place this design will change". It was designed on 2026-10-01 under "Distributed meshes" and implemented in M7's step 5, with the kernel unchanged except for the block offset. The serial path measured the same before and after.

### Folds over points

The fold was asked for by TreeGeneralizedHarmonic (TreeGH) on 2026-10-22,
and designed with it in a draft that went back and forth once before
anything was written. The analysis row of its `test/octant_runs.jl`
(branch `eschnett-claude/black-hole-binary-merger-d20a2d`, commit
`1b8a4ea` onwards) is shaped like this:

- it holds norms over the whole evolved region, by point and by volume,
  per refinement level, over the boundary band, and over six spherical
  shells about the moving center `c(t)`, plus, with the split on, each
  shell's trailing and leading half: twelve half-shells;
- each number was its own `mesh_mapreduce`, about 280 a row without the
  split and 70 more with it;
- each shell re-ran `gh_constraint!`, `adm_constraint!` and `gh_error!`
  with a mask, and each half-shell the last two.

TreeGH's own H200 benchmark of 2026-10-21 placed the cost. It ran the
moving, spinning hole at `h = 1/32`: 856 blocks, 28 M points, one H200.

- A row without the split cost about 30 s, as much as 240 right-hand
  sides.
- The split added about 54 s a row for its twelve half-shells, about
  4.5 s each. Six reductions would have come to about 0.7 s, so the
  re-run monitors are the cost: about 4 s per ADM and error pair, or
  140 ns a point.
- A reduction costs at most about 15 ms.
- The monitors had never been rewritten for the device. TreeGH's
  `CODE.md` lists them among the kernels that still have closures.

Three facts settled the design:

- the monitors' values at an evolved point do not depend on the mask;
- TreeGH's recorded series need not stay bit-identical, which allows a
  per-point weight;
- one field set per fold, `p.level` and a host-side `tag(key)` are
  enough. The boundary band is "touches an outer face that is neither a
  mirror nor a seam", decided per block. Everything else is a point
  criterion on `p.x`, and "evolved" is `DIAG_MASK` in `p.u`.

TreeGH asked for `Min` for its validity rows (`min_α`, `min_detγ`), and
for a typed `combine` over hand-written `op`s, as less error-prone. It
also proposed two things:

- **A smaller accumulator.** It records 7 numbers per shell, not the
  draft's 19, by folding ℳ and `C_a` into one sum of squares each. That
  changes what its `mom_l2` and `gauge_l2` mean, and is TreeGH's choice.
- **No device tuning yet.** Next to a 4 s monitor pass, register spilling
  and the choice between one fold and three barely matter, so the
  register budget can wait.

The alternatives the draft weighed:

- **A tuple-valued `mesh_mapreduce`.** `f` already may return one, but it
  still sees one value at a time and no position.
- **A batched `mesh_mapreduce_many`.** It would keep today's numbers bit
  for bit, but the monitor re-runs would stay; it was not needed once
  bit-identity was not.
- **A TreeGH-only interim fix:** run the monitors once, keep the unmasked
  values in spare slots, and mask per shell with a trivial kernel. That
  is clumsy and keeps every reduction. TreeGH preferred to wait for the
  fold.
- **Bin indices written into `diag`.** That is still one sweep per bin.
- **Device atomics** and **a custom `MPI.Allreduce`** were rejected, for
  the reasons `CODE.md` gives.

### Checkpoint and restart

The history of the checkpoints — the design of M9a, the parallel-I/O
facts checked before M7 and the survey of formats — went with them to
the companion package TreeIOHDF5 in 0.2.0 and came back with them in
M26 ([Code structure](#code-structure)); what follows was written there
in the meantime, TreeIOHDF5's releases and all. The milestone records,
M9a and M7 steps 6 and 6b, are under [Milestones](#milestones).

*(Designed 2026-09-29 as M9a, before implementation, and decided with
Erik the same day except where marked; implemented, and its throughput
measured, the same day — see "Throughput and filters" below.)*

The checkpoint (M9a) was designed on 2026-09-29, before implementation, and decided with Erik the same day; it was implemented, and its throughput measured, the same day. Format version 1 was written through M7's step 6; version 2, the files per I/O process, came with step 6b (decided 2026-10-02 with Erik). The checksums were added in M7 on 2026-10-02, decided with Erik after a parallel file came back damaged; not using HDF5's own checksums was decided the same day with Erik, and checked. Version 2 bumped the format after all, for the part files, which a reader must understand; the checksums alone would not have. The element-type name was amended in the implementation: the design said `string(T)`. `sync = true` was added on 2026-09-29, after the first implementation, which left it as an open question. Rotating forests were designed for M12 on 2026-10-03 and amended in M12 step 6 the same day (the attribute and the feature go together). Forests of patches were added for M17 on 2026-11-02, under the feature `patches` and with no format bump; TreeAMR's plan for M17 had said, in its PLAN.md, "a format version", and the precedent of M12, M14 and M16, each a feature without a bump, decided it (the reasons are in CODE.md, "Forests of patches"). The original plan was that under M7 each rank compresses its own chunks.

**Parallel I/O and M7** (the facts checked 2026-09-29 against the HDF
Group's "Collective Calling Requirements in Parallel HDF5
Applications", "A Brief Introduction to Parallel HDF5" and "HDF5
Parallel Compression", and HDF5.jl's MPI page; the design is not
decided).

- In parallel HDF5 only raw data transfers — `H5Dwrite`, `H5Dread` —
  may run independently per rank, and any number of them. Every call
  that creates or changes the file's structure or metadata is
  collective: creating, opening, flushing and closing the file;
  creating groups, datasets and attributes; writing an attribute;
  extending a dataset. All ranks make the same call with the same
  arguments, so every rank pays for every object, and that cost does
  not fall as ranks are added. A layout whose object count grows with
  the blocks or the ranks — one dataset per variable, level and
  component, as in CarpetIOHDF5 — makes metadata the part that does not
  scale.
- Writing a filtered (compressed) dataset in parallel needs HDF5 ≥
  1.10.2 and collective writes. A chunk that several ranks write is
  given one owner, and the others send it their parts.
- This layout keeps the object count fixed: about a dozen, two more per
  field set, plus the application's plain data, and none of it depends
  on the number of blocks or ranks. Each rank's blocks are one
  contiguous hyperslab of every dataset, since an M7 rank holds a
  contiguous range of the curve and the curve is the block axis. And a
  chunk is one block, so under compression every chunk has one writer
  and none moves between ranks.
- The alternative many codes use is one file per I/O process plus a
  wrapper file (CarpetIOHDF5's per-process output, AthenaK's per-rank
  restart, a Conduit Blueprint root file). It is easy to write and
  needs no collective metadata, but it is awkward to read back on a
  different rank count, where each reader must find the files that
  hold its range; SAMRAI's restart requires the same process count
  unless a separate redistribution tool is run.
- **Decided:** M9a is serial. Which parallel design M7 uses is
  benchmarked first, on Symmetry and other HPC systems; this layout is
  the candidate, not a commitment. If the shared file does not hold up,
  M7 bumps `format_version`, and that is accepted. *(Amended
  2026-10-01, decided with Erik: parallel HDF5 into this layout is part
  of M7, with `format_version` unchanged, and the benchmark became M7's
  step 6 instead of a precondition — the shared file is built and then
  measured, and the per-process files remain the fallback if it does
  not hold up. The design, and the check that the stock HDF5_jll is
  already a parallel build, are under
  [Distributed meshes](CODE.md#distributed-meshes).)* *(Step 6 of M7 built it:
  the version-1 layout written and read by every rank of a distributed
  forest at once, a file loading on any rank count; what it settled is
  under "Parallel checkpoints" there.)* *(Measured on Symmetry's
  BeeGFS in step 6, 2026-10-02: the shared file lost data between
  nodes until ROMIO's read-modify-write was turned off, and its rate
  did not grow with nodes; it is to be replaced by files per I/O
  process, decided that day with Erik. The account is under "Parallel
  checkpoints".)* *(Step 6b, decided 2026-10-02 with Erik: the shared
  file is replaced by one file per I/O process and an index — the
  alternative of the fourth bullet — with every file written by one
  process and opened by one, and `format_version` becomes 2. The
  awkwardness that bullet names is met by an index that lists every
  part's block range, so a reader on any rank count knows which part
  holds which blocks; the design is "Checkpoints without parallel I/O"
  in [Distributed meshes](CODE.md#distributed-meshes).)*

**Formats considered** (a survey, 2026-09-29). No existing standard
fits a leaf-only octree checkpoint. VTKHDF has no non-overlapping AMR
type: its `OverlappingAMR` must be sorted by level, and VTK's
non-overlapping AMR exists only in the XML `.vthb` format. Conduit
Blueprint associates fields with vertices or elements only, so it has
no face or edge centering. openPMD's mesh-refinement extension is still
an open pull request. AMReX, Chombo and Carpet store overlapping
hierarchies, with coarse data under fine. For checkpoints the norm is a
code's own versioned HDF5 schema — Parthenon, FLASH, Athena++,
CarpetIOHDF5 — or its own binary format (AMReX, AthenaK, p4est).
Parthenon's `.rhdf` is the closest model, and the one followed here:
one dataset per variable over all blocks in Z-order, a block table,
collective hyperslab writes with one block per chunk, restart on any
rank count, and one integer format version. What is done differently
is keys relative to their root, no stored coordinates, and a features
list beside the version. JLD2 is set aside because it records Julia
type names, which ties a file to the definitions that wrote it, and
because it has no MPI.

M9a left open (2026-09-29) the parallel I/O design for M7: one shared file, as the version-1 layout allows, against one file per I/O process plus a wrapper file, to be benchmarked on Symmetry and other HPC systems first. Decided 2026-10-01 with Erik: the shared file, with its throughput on a cluster file system to be measured in M7's step 6. Measured there, 2026-10-02: on BeeGFS the shared file lost data between nodes until ROMIO's read-modify-write was turned off, and did not get faster with nodes; it was replaced by one file per I/O process with an index file, decided that day with Erik. The missing-filter refusal was found on 2026-09-29, measuring M9a.

#### A limb type's name on Julia 1.14

Until 2026-12-06 a limb type was named in a file, and matched on load,
by what `show` printed in a module importing only Base, which already
replaced `string(T)` in M9a (above). On 2026-12-06 the suite, run
against M24 branch on Symmetry, whose site Julia is
1.14.0-beta2, failed four tests in `checkpoint_tests.jl`: Julia 1.14
prints `MultiFloat{Float32, 2}` by its alias, `Float32x2`, so a file
written under 1.13 — the version-1 fixtures among them — refused to load
under 1.14 even with `types = (Float32x2,)`. The same suite passed in
full under Julia 1.13 on Trillium, so M24 was not involved. The name is
now formed from the type's structure (CODE.md, "Element types" under
"Checkpoint and restart"), which spells every type as 1.13 printed it,
except where 1.13 itself chose an alias (`MultiFloats.Float16x{3}`). A
load still accepts the printed spelling, and an alias the type's own
module binds to it, so files written either way load under either
version. The format is unchanged: a file that holds a name the new code
writes differently (an alias, or `NTuple{4, Float32}` for a tuple of
limbs) still loads by the printed spelling, and needed no bump
("Versioning"). The refusal that lists the types a caller passed names
them the new way, and the tests assert on names that do not depend on
the running Julia.

#### Every stored state unified

TreeAMR 0.3.3 (2026-12-01) made it a rule that every state an
application stores is unified (Erik's decision that day): each
right-hand side ends with `unify!(du, …)`, and a regridded state is
filled with the new schedule before it is gathered; `isunified` checks
it. The library needed no change, since a checkpoint stores and loads
the state bit for bit. Its tests did not follow the rule: the quadrant's
and the MPI workload's right-hand sides did not unify, the chunked
drivers saved the working array straight from `regrid!`, and the
`name => fs` form was documented as right for a working array from
`fill_by_coordinates!` or `regrid!`, neither of which is unified on a
set with a vertex-like dimension. 0.2.2 brings them under the rule and
checks with `isunified` that a restart's state loads unified, serially
and at every rank count. The compat entry became `=0.3.3` alone, not
appended to (Erik, 2026-12-01): the suite calls `isunified`, which
earlier versions lack, and only versions the suite runs against are
listed; a user of TreeAMR 0.3.0 to 0.3.2 keeps TreeIOHDF5 0.2.1, which
0.2.2 adds no library code to.

TreeAMR 0.3.4 (2026-12-03) changed nothing under its `src/`; it is the
first release that holds the shared test code of the Tree* packages.
0.2.3 is the compat-only release that appends `=0.3.4`. The suite ran
against TreeAMR's commit before that release was registered, as a
cluster job from a scratch copy whose `[sources]` named TreeAMR's
checkout (TreeAMR's `jobs/downstream.toml`), on a CPU node of Fir, job
8372730: 1247 tests passed on 8 threads in 3 min 49 s.

TreeAMR 0.3.5 (2026-12-04) refuses two layouts that its glues cannot
unify: an edge or face set across a glue that exchanges two axes, also
when the set is interpolated across its glues or built as a unify
schedule, and a patch corner's line in a unify schedule for a set that
copies across its glues. Neither touches the companion interface, and
no checkpoint the suite writes uses such a layout. 0.2.4 is the
compat-only release that appends `=0.3.5`. The suite ran against
TreeAMR's commit 0221112 the same way, on the 24 host cores of one of
Trillium's H100 nodes (an EPYC 9654), its GPU unused, since Symmetry's
AMD nodes were all taken and Nibi's queue had a four-hour wait: job
1485226, 1247 tests passed on 8 threads in 4 min 27 s.

TreeAMR 0.3.6 (2026-12-06) lets a field set declare its variables as
components of Cartesian tensors (its M24). `FieldSet` gains the field
`components`, which a checkpoint does not store: a set declared by
components holds in `parity`, `rotation` and `halfturn` what the
keywords would, so it reloads with identical tables, and saving the
components is a later feature of the format. 0.2.5 is the compat-only
release that appends `=0.3.6`. The suite ran against TreeAMR's commit
7a47855, whose code is the released 0.3.6's, on Julia 1.13 on the host
cores of one of Trillium's H100 nodes, since Symmetry's AMD nodes were
down or reserved: job 1488568, 1250 tests passed on 8 threads in 8 min
12 s. Run first on Symmetry under its site Julia, 1.14.0-beta2, it
failed 4 tests that name MultiFloats' type, which Julia 1.14 prints by
its alias; that is fixed apart from this release (eschnett/TreeIOHDF5.jl#22).

#### M25: sets declared by components

M24 (0.3.6) let a field set be declared by its tensor
components, from which it derived the keyword declarations; TreeIOHDF5
saved those keywords, so a set declared by components came back declared
by keywords, and no `SetGroup`, which needs components, could be formed
from it. M25 (TreeGRRMHD's AMR-16) added components in a
patch's chart basis, whose sets have no keyword declaration at all. Erik
decided on 2026-12-07, in TreeAMR's review of M25, that TreeIOHDF5
saves the components of every set declared by them and lists a feature
only for a file holding a chart set, rather than refusing chart sets or
saving the derived tables, which would tie the file to a layout M25
itself changed (TreeAMR's `HISTORY.md`, M25). The components are plain
arrays beside the keywords (`CODE.md`, "Sets declared by components"),
and the feature is `chart_basis`. Written by this branch, a Cartesian
set's file loads in TreeIOHDF5 0.2.7 with TreeAMR 0.3.6 as the same set,
declared by keywords, and a chart group's file is refused there by the
feature. The tests that compared a restarted set's `factors` and
`rotvars`, and the oracle that counted groups by `factorcol`, compare
and count by M25's tables, through TreeAMR's `tables.jl`, copied as its
other test helpers are. Until TreeAMR released M25, the branch took
TreeAMR from M25's branch through `[sources]`; 0.2.9 takes it from
General again and appends `=0.3.9`, the release that carries M25.

#### M21: a symmetry of the patches' own

TreeAMR 0.3.1 (its M21, 2026-11-30) gave a forest of patches faces of its
own and turned glue entries, and `patch_keywords` new fields. TreeAMR was
released before TreeIOHDF5 was tested against it; with `[compat]
TreeAMR = "=0.3.0"` that was safe, since nothing installed the two
together, but merely appending `=0.3.1` would have saved such a forest
without its symmetry. 0.2.1 adds the feature `patch_symmetry`, its own
attribute for the turn's plane rather than the brick's `rotating`, and
appends `=0.3.1`. The suite passes against both TreeAMR 0.3.0 and 0.3.1;
the round trips of a quarter turn as glue entries (2D, and 3D under a
patch's own mirror), a half turn, and two swapped patches with mirror and
outflow faces of their own are bit for bit in the forest's arguments,
its digest and the fill, and each damaged file is refused with its
reason.

#### M20: the appendix

M20 (ghosts interpolated across a glue) gives a vertex set over
a forest of patches an appendix: the glued high face planes its blocks
own, after the cores in the state vector, a number of points that varies
from block to block. Erik chose on 2026-11-24 how a checkpoint stores it,
between two layouts:

- **A dataset of its own** (chosen): `data` stays the cores, and each
  part gets an `appendix` of its blocks' appendices and an
  `appendix_crc32c`, one checksum per block. Exactly the owned points;
  about 200 lines, since the appendix needed a stream of its own, its
  pieces cut by per-block lengths that both ends derive from the leaves.
- **Closed blocks**: such a set stored as `(N+1)^D` per block, the
  planes a block does not own padded. The per-block streaming and
  checksums would have served unchanged, about 60 lines, and a Python
  reader would get a regular array. Against it: the padding on most block
  faces, which a reader must skip and a renderer would show as seams, and
  the storage, `((N+1)/N)^D − 1` for every block of the set — 42 %, 20 %
  and 9.7 % in 3D at `N = 8`, 16 and 32 (27 %, 13 % and 6.3 % in 2D) —
  against about 3.6 % for the appendix itself on TreeMultiPatch's
  seven-patch ball at `N = 32`. Closed blocks with real values on every
  plane, which visualization wants for any vertex-centered set, need a
  ghost fill with the application's hook, and are the visualization
  sidecar's (M9b) to write.

TreeAMR 0.3 (its M22, closed blocks) made the question moot: every block
owns both face planes of a vertex-like dimension, so the state vector is
the closed blocks with real values on every plane, and the appendix is
gone from TreeAMR and from here. Ported in M22 step 10
(2026-11-26): a set with a vertex-like dimension stores its closed
blocks under the feature `closed_blocks`, the `appendix` datasets and
the part table's `appendix_crc32c` are no longer written, and a file of
the half-open layout with a vertex-like set (M20's appendix included) is
refused, as the review of M22's step 10 plan decided pending Erik's
answer on what such a file becomes. The `walls` attribute of AMR-8's
symmetric walls went with them: TreeAMR 0.3 has no `walls` keyword.

Erik decided the four questions of the port on 2026-11-26, each a reply
to the option put to him: the feature `closed_blocks` on every file
written from 0.3 ("yes"); a half-open file with a vertex-like set
refused with a pointed message ("refuse"), so no converter is built and
its cell and element sets load on their own; `interpolated_glue` files
of the half-open layout refused ("yes"); and TreeIOHDF5 0.2.0 released
right after TreeAMR 0.3.0 ("yes"). The refusal now says why the missing
planes cannot be recovered without a fill, and that the file's other
sets load.

The checkpoint of a forest of patches (M17 step 6, 2026-11-02) is a feature of TreeIOHDF5, `patches`, in place of `brick`, with no format-version bump. PLAN.md's M17 had said "a format version and a release of its own", and the implementation plan no bump; the step settled it for the feature, on the precedent of M12's `rotating`, M14's `halfturn`, the outflow faces, AMR-8's symmetric walls and M16's `elements`, all features without a bump, and of TreeIOHDF5's own CODE.md, which named a multi-block connectivity as the example of a feature. A bump would have made every file the new version writes, bricks included, unreadable to the 0.1 readers for nothing they misread. Checked: a brick's `forest/` group is identical, as `h5dump` prints it, between TreeIOHDF5 0.1.6 with TreeAMR 0.2.7 and the branch, the whole files differing only in the save id, the time and the environment texts; 0.1.6 reads the branch's brick file and refuses its patches file by the feature. The file stores exactly `patch_keywords`, nothing the forest derives. TreeIOHDF5's branch was cut from its element-centering branch (1d46124), not from its `main`, which was still 0.1.5 without element sets; M17's element-set checkpoints need those. Its design is "Forests of patches" and "Versioning" under [Checkpoint and restart](CODE.md#checkpoint-and-restart) in CODE.md.

## Application interface

The interface sketch was updated for the M8 design; through M6 `G` was a forest keyword and `regrid!` took bare field sets; `reflecting` and `parity` are M10's. The third launch range of `map_blocks!` was amended for TreeHydro.

`WithPatch` is M17 step 5 (2026-11-02), the way the plan asked for it: a wrapper as `AllVariables` is, so that no current caller's signature moves. Two of its choices were the step's. `WithPatch(AllVariables(f))` was built, not left out, because the reason for `AllVariables` — not redoing a per-point conversion `nvars` times — applies even more to a curvilinear map evaluated per point, and the nesting rule, the patch inserted right after the position of whatever form it wraps, made it one method per surface; that order rather than the reverse, which reaches a `WithPatch` called as a callback and says so. `Relative(WithPatch(f))` was refused rather than built: two more kernels, and nothing in the milestone asks for it, though a cubed sphere's outer radial faces with a relative condition in physical coordinates would; it was left to Erik, who decided (2026-11-03) to keep it refused until a downstream asks for it ([CODE.md](CODE.md#application-interface-sketch)). Each form is a kernel of its own beside the old one rather than a `patches`-or-`nothing` argument threaded through the old kernels, so that no launch path any current caller takes changed, which would have needed a compile-timing comparison that could not be run.

## Time integration

The interiors-only state vector was decided early. The alternative — handing the padded working array to the integrator, with `du = 0` in ghost cells — was rejected: it makes the RHS mutate `u` and spends integrator bandwidth on ghost memory.

Several field sets in one state vector were specified in the M8 design, to be implemented with the first application that needs it. That was TreeGRRMHD (constrained-transport GRMHD), whose AMR-1 asked for it with the segment accessors `staterange` and `stateview`; it landed on 2026-10-13. The request's consistency check compared each set's block count with `nleaves`, which would have refused every rank but one of a distributed forest; the implementation compares with `length(blockrange(forest))`. The whole-vector `volume_weighted_norm` was added beside it, which the request did not ask for, since an adaptive integrator needs the norm of the vector it advances.

Through M3 only fixed-`dt` integrators are exercised,
with `dt` chosen by the application from a minimum-spacing query.

The volume-weighted norm for adaptive integrators was documented in the design and implemented post-M3.

## Parallelism

Bit-identical results were decided in M5 and narrowed after M8 to promise floating-point sums to roundoff only.

`map_blocks!`'s `workgroupsize` came on 2026-10-13, as TreeGRRMHD's AMR-5 (also on TreeGeneralizedHarmonic's list). It reaches a device launch only; the CPU ignores it rather than refusing it, since overriding the block-per-workgroup launch would move blocks off their owners' threads, and backend-agnostic code should not have to branch on the backend to pass it.

The phase as one parallel loop was amended in M5: each phase was flattened into slices of roughly equal cell count, never crossing a batch, dealt out largest first, one task per thread, each slice launching as a single inline workgroup. It was amended again on 2026-09-23: still one parallel loop with every batch split across all threads, but by owner rather than by size.

Pinning KernelAbstractions to its *static* schedule,
 so that a chunk of an ndrange always lands on the same thread, was
 measured as the alternative and rejected: with first-touch placement
 it reproduced the left-hand column to within noise (RHS 10.0, scatter
 5.5, norm 19.3), for exactly the reason above — stability within one
 kernel does not make a page local to all the kernels that touch it.
 *(Revisited 2026-09-23:* right for the reason given and for one kernel
 alone, but most of what it was meant to fix was not placement. With
 the ghost fill given the same block-to-thread map as the kernels, the
 static schedule recovers 2.4x on the RHS; see "What one process
 loses" below.)

The NUMA investigation of 2026-09-23 on Symmetry first read its eight unsynchronized copies as a 3x gap to one process; it was amended the same day to 2.2x after re-measuring in shared windows, and the conclusions were amended where they depended on the difference. The plan it decided (no NUMA-aware page placement inside one process) was confirmed in M7's step 7, which measured one pinned 64-thread process against 8 ranks of 8 threads.

The backend chosen once at allocation was decided in M6. That the schedule has to move with the data was found in M6; the design had not anticipated it. The second form of two callbacks was found in M6 as well.

In M6 the boundary hook's region form was the only way to express reflection, which M10 moved into the schedule. M6's `firing_boxes` ran one work item per block, each looping its own cells: integer min/max is order-independent and every item owned its output slots, so the M5 determinism discipline carried over with nothing added; after M8 it became the two-launch reduction.

- **The two per-block reductions are the weak rows, by choice**
  (revisited after M8, below). `volume_weighted_norm` and
  `firing_boxes` both run one work item per *block*, so 960 work items
  on a device that wants tens of thousands. A hierarchical reduction
  would fix that and would give up the property that makes these
  functions trustworthy: one work item per block, each accumulating
  its own cells in its own order, is deterministic without a word of
  extra care, which is the M5 discipline. Neither is on the
  per-evaluation path — one is a diagnostic, the other runs at regrid
  frequency — so the trade is paid where it is cheap. It would have to
  be revisited if `volume_weighted_norm` were ever wired in as an
  adaptive integrator's `internalnorm`, which is still an open
  question above.

The two-launch device reduction and `mesh_mapreduce` were decided after M8, amended before implementation (the first version said a tree in local memory), implemented and measured on 2026-09-22, and amended after review (the lanes were a static workgroup of 256, and the norm's domain volume was summed separately). The first design of `mesh_mapreduce` combined across ranks with `Allreduce` once M7 existed, with `+`, `max` and `min` mapped to the builtin operations and anything else to a custom one; it was amended on 2026-10-01 to an `allgather` of per-rank partials.

M8 was decided to precede M7, so that the exchange would be layout-generic before MPI existed. The original MPI bullet said prolongation and restriction happen on the owner of the finer data; it was amended on 2026-10-01, when M7 was specified: the sender computes, so a prolongation runs on the coarse side.

### Distributed meshes

*(Designed 2026-10-01 as M7, before implementation. Four choices were
decided with Erik that day and are marked so; the rest follows from
them and from the sections cited, and is open to amendment as the
implementation measures it. The steps are in the M7 entry under
[Milestones](#milestones). Implemented in them by 2026-10-02, the
amendments marked where they were made. Measured on Symmetry the same
day: steps 7 and 8 in full, and step 6, whose multi-node run lost data
and led to the decision to replace the shared-file checkpoint; the
findings are in the steps, and amend the bullets below where marked.
The replacement, checkpoints without parallel I/O, was specified,
built and measured the same day as step 6b.)*

The design left the cost of replication at thousands of ranks for the weak-scaling smoke test (step 7) to measure. Step 7 found that of the replicated passes two grew to dominate a rank's regrid — the buffer's neighbour search when many blocks report boxes, and the classification of every new leaf — both of which could be made `O(local)` without changing a result; both were, the same day.

The forest digest was first specified as `hash(forest.leaves)`, which for `MortonKey` is defined from the fields; it was amended in M7 step 3, where the check was implemented, to the bullets under "Every forest mutation is collective" in CODE.md. `regrid!`'s checks joined the same gather in step 4.

Ranks without blocks: one host-side step did not guard: the
  `AllVariables` boundary hook checks its callback's tuple length at a
  point of block 1, and an empty rank has none, so it threw there while
  the other ranks went on to the next collective. TreeHydro, the only
  caller of that form, found it when it first ran over MPI; the
  workload's empty rank had been on a periodic line, where no hook runs.
  The check now returns early on an empty rank, as
  `fill_by_coordinates!` already did. A search of `src/` for any other
  step that assumes a block 1, and a scratch run of every public
  operation at four ranks over two leaves (CPU and Metal), found
  nothing else. Fixed in 0.1.6.

MPI+GPU was implemented in M7 step 8. The design had the pack and receive buffers allocated once per schedule (amended in step 2: and variable count), sent to MPI directly when MPI is device-aware, as `MPI.has_cuda()` says for CUDA, with a CUDA-aware MPICH opting in through `JULIA_MPI_HAS_CUDA`; step 8 amended it so that the caller decides, and recorded that Symmetry's MPI is CUDA-aware. A regrid stage was first built per regrid, its mirrors with it, CUDA unpinning them when they were collected; the buffer pool was added after step 8, on 2026-10-02.

**The receive into a new device buffer** (2026-12-11). The first run of
`jobs/mpi-gpu-frontier.toml` on Frontier (OLCF job 6158743, study
`treeamr-frontier-3`; AMDGPU 2.8.0, Cray MPICH 9.1.0, ROCm 7.0.2, one
node's eight MI250X GCDs) passed through host mirrors at 2, 4 and 8
ranks. The direct path was silently wrong, the more so with more ranks: 1,
9 and 26 lines of the workload differed from the serial run in `Float64`.
A rerun gave the same wrong hashes. Turning Cray MPICH's GPU IPC off
(`MPICH_GPU_IPC_ENABLED=0`), or setting OLCF's
`HSA_ENABLE_IPC_MODE_LEGACY` and `GTL_ENABLE_HSA_IPC_SIGNAL_CACHE`, changed
how many lines were wrong but did not fix it (job 6159908). A reproducer with
MPI.jl and AMDGPU.jl alone (`~/src/jl/AMDGPUMPIRepro`, run through SimLaunch;
its PLAN.md, "Filling a Frontier node", has the details) separated the
suspects:
- **Job 6160394:** every way of handing MPI a buffer that is ready
  passed, element by element, at 2 and 8 ranks, with IPC on and off. That
  covered allocations from AMDGPU.jl's pool, `hipMalloc` and other pools,
  views at an offset, fresh and reused buffers, kernel writes, and
  blocking and nonblocking calls.
- **Job 6160439:** recreated TreeAMR's order. A new receive buffer zeroed on
  the stream, `irecv` posted before a synchronization, and a peer that was
  ahead gave every element as the zeroing's value in nearly every round.
  The same with a synchronization before the receive passed.

`new_stagebuffer` zeroes a new stage buffer with `fill!`, which on a device
is queued on the stream (GPUArrays' kernel for `Float64`, a memset for
`Float32`). `send_stages!` posts the receives into it before the pack's
synchronization. The wrong lines were those after a regrid, which makes new
stage buffers, and their count followed the IPC settings because those
change the timing. `new_stagebuffer`, `glue_buffers!` and `mean_buffers!`
now synchronize when they make a device buffer. With that, the acceptance
run passed on Frontier through host mirrors and directly, at 2, 4 and 8
ranks, in `Float64` and `Float32` (OLCF job 6160847, study
`treeamr-frontier-4`, 23 minutes). CUDA has the same hazard,
since CUDA.jl's `fill!` is queued too, and passed on Symmetry by timing. On
Metal the direct path does not run: MPI.jl has no `MPI.Buffer` for an
`MtlVector`.

**Every rank needs to reach the other GCDs** (2026-12-17). On LUMI, whose
GPU nodes are Frontier's, `jobs/mpi-gpu-lumi.toml` (the Frontier run with
SimLaunch's recipe `cray-gpu`: Cray MPICH 8.1.32 and its GTL; AMDGPU
2.13.1, ROCm 6.3.4) passed through host mirrors at 2, 4 and 8 ranks.
Every direct run failed at its first message, the GTL reporting
`hsa_amd_ipc_memory_attach: HSA_STATUS_ERROR_INVALID_ARGUMENT` and
`MPI_Waitall` failing (job 24583478). With Frontier's
`--gpus-per-task=1 --gpu-bind=closest`, each rank's process could reach
its own GCD only, and could not map a peer's buffer through IPC. Turning
IPC off would have staged every intra-node message through the host;
instead (Erik's choice) each rank's step reaches all the run's GCDs
(`--gpu-bind=none`), and a wrapper narrows each rank to its own through
`ROCR_VISIBLE_DEVICES`, as LUMI's `select_gpu` does, the GCD next to its
cores first (SimLaunch's `wrap`). Then the run passed through host mirrors
and directly at 2, 4 and 8 ranks in `Float64` and `Float32`, 194 checks
per type (job 24585602, 20 minutes). The rank uses the first GCD it sees,
as on Frontier.

The design's example for an empty rank's partial said that `max` over negative data from `init = 0` is right serially, and would be wrong if an empty rank's `0` entered the fold; M7 step 3 found the example wrong and replaced it with the weighted one. The `Allreduce` that the `mesh_mapreduce` bullet had planned was superseded by the allgather of per-rank partials. The buffer's neighbour search was replicated until step 7. The regrid transfer's buffer was first specified as shaped like the new block's owned box; that was amended while specifying, since it is right for a copy and a prolongation, but a restriction's target is one child's part of it, and a coarsened block's children may have had up to `2^D` different owners. Until step 7 a rank classified every new leaf. The regrid's distribution was implemented in step 4, which also decided that the ghost fill's checks stay rank-local.

Distributed interpolation was implemented in M7 step 5, which amended the design in two places: the design had the outside points agreed after the values returned, and said every rank throws the same `ArgumentError`.

**What an MPI test costs** (measured the same day). One `mpiexec -n 3`
subprocess, two threads per rank, that loads MPI and TreeAMR, builds a
forest and does one `Allreduce`, takes 1.7–1.8 s of wall clock in three
runs, 1.04 s of it inside the script on rank 0. The M5 workload,
`test/thread_workload.jl`, run under `-n 3` with each rank doing the
whole of it, takes 29.8 s, against 24.0 s for one process at two
threads. The ranks compile in parallel, so a rank count costs about one
serial workload plus a quarter. Two such subprocesses (`-n 2`, `-n 3`)
would add about a minute to the suite, and the serial reference can run
in-process. CI runners have three or four cores, while `-n 3` at two
threads wants six, and MPICH polls while it waits; on CI the ranks
should therefore run one thread each.

**The serial reference left the test process** (2026-11-17 and 18,
Erik's choice). SimLaunch's first Symmetry run of the suite on CUDA
(study `jobs1`, jobs 601143–601145 on the H200 node cn111, a Xeon Gold
6442Y, Sapphire Rapids, 2026-11-16) failed "A distributed run prints
what a serial run prints" in all three jobs, on `L2 physical` and `L2
positions`, M19's located batch through the workload's polar atlas
(`f81c8f…` and `acd953…` in the reference, `121a9b…` and `0e8e57…` at
two and three ranks, on the laptop, and on CI). A probe of the case
(`located_case("L2")` with the atlas's steps written out point by
point) found Base's `hypot`, `atan`, `mod`, `sin` and `cos` bit for bit
the same on the laptop and on the Intel login nodes of Symmetry (Cascade
Lake) and Nibi (Sapphire Rapids) in a fresh process, and on a Nibi
Granite Rapids node (job 27630282) fresh, at one and eight threads,
with and without the rest of the workload, and after the five test
files that precede `mpi_tests` in its group, together and one at a
time. The difference was the depot: the study's held caches compiled
with `JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all"` for
its AMD jobs, which an Intel CPU loads as their generic x86-64 clone,
without an FMA, and `Pkg.precompile` took them as valid and built no
native ones. FastPower 1.5.1's precompile workload computes
`fastpower(ComplexF64(1.25), 2.0)`, which reaches `hypot(::Float64,
::Float64)` through `abs`, so its image carries a compiled `hypot` of
its own; once loaded it runs in place of the system image's, through
dispatch and from freshly compiled callers alike, and `hypot` chooses
its algorithm by `Core.Intrinsics.have_fma`: correctly rounded with an
FMA, within an ulp without. The test process loads FastPower through
OrdinaryDiffEq for `imex_tests.jl`; the ranks never do. With every cache
in a scratch depot built for that target, on Symmetry's login node,
the probe after `imex_tests` printed cn111's two digests and without it
the laptop's, and a bisection of OrdinaryDiffEqLowOrderRK's 89
dependencies by prefix named FastPower. Of the five functions only
`hypot` changed.

Three fixes were weighed. Comparing the case to roundoff, as the `NaN`
order of 2026-10-22 was settled, would loosen the one claim the test
makes. Writing the atlas from correctly rounded operations only (a
rational parametrization of the quarter circles) would fix this case
and leave every other case's initial data, through `sin`, `cos`, `exp`
and `tanh`, open to the same mechanism. Erik chose the third: the
reference runs in a process of its own, launched like the ranks with the
test process's flags and project, beside them where there is room and
first where there is not, and the workload ends with a compared
`packages` line, a digest of the names of the packages it loaded, with
a `#` line listing them. The in-process reference would have failed that
line on every machine, since the test process has loaded `Test` and the
suite's other packages. The reference compiled the workload alone in
78 s and 1.9 GB on the laptop; it no longer reuses what the test files
before it compiled. That the study's depot runs generic code on the
H200 nodes went to SimLaunch.

**A partition balanced per class of leaves was built and parked** (M13 step 4, 2026-10-19 and 20). The contiguous split puts a nested mesh's prolongation sources, one stretch of the curve per level, on one or two ranks, and the sender computes. Erik decided to add a balanced partition as an option, `Forest(…; partition = :levels)`, rather than change the default, and chose its rule from the counts of `bench/partition_cost.jl`, which prices candidate owner functions from the serial schedule without timing anything: the face-aware rule, whose class is a level and the kind of prolongation source a leaf is (none, across an edge or corner only, across a face). It was built with an immutable `Partition` per generation in `ForestState`, a new export `ownedleaves`, `blockrange` refusing under the option, a reorder of the flags' gather into curve order, and tests under a round-robin test policy. Timed on Symmetry on 2026-10-20 it balanced the packing and made the fill slower at every rank count, on the CPU and on H200s, because it multiplied the phase-1 halo; Erik parked it the same day. It stays on the branch `eschnett-claude/partition-levels`; the design, the tables and the reasons are in the M13 entry under [Milestones](#milestones), and what is left to try under "Performance work left for later" in [CODE.md](CODE.md#distributed-meshes).

"Performance work left for later" was recorded on 2026-10-02 after the buffer pool; none of it blocked M7. Its item on compression where the data are was added in step 6b.

The multi-block check was made on 2026-10-01 and amended by the M12 design on 2026-10-03, and again by M17 on 2026-11-02, when the forest it watched for was built: it now watches for what M17 leaves out.

**The communicator verbs became public** (2026-11-24, TreeGRRMHD's
AMR-13, Erik). TreeHydro and TreeGeneralizedHarmonic each combined host
values over the ranks — diagnostics' sums, decisions from the clock or
the file system — by calling `commrank`, `commsize`, `allgather` and
`allgatherv` qualified, through the field `forest.comm`, and each
carried the same helpers around them: `rank_reduce`, `agree_any`,
`agree_refusal` and `isroot`. TreeGRRMHD, about to write a third copy,
offered two forms: the four verbs exported, taking a communicator or
anything with one, or TreeHydro's `rank_reduce` and `agree_refusal`
exported beside `mesh_mapreduce`. The verbs were made `public` rather
than exported, since `allgather` and `commsize` are generic names to put
into every `using TreeAMR` namespace and the downstreams' qualified
calls already have the right form. Instead of a method of each verb
for a forest and a field set, `communicator(forest)` and
`communicator(fs)` return the forest's communicator, which keeps one
method per verb and communicator type and leaves the MPI extension as
it was. `alltoallv`, `bcast`, `commnodes` and the point-to-point verbs
stayed internal: a collective on the package's duplicate is matched in
call order, which every rank keeps, but an application's point-to-point
message there could match one of the package's. `allgatherv` gained the
`isbits` check `allgather` had, on the serial communicator too, so that
a gather that would fail over MPI fails in a serial test. `isroot` and
`agree_any` are one line each over the public verbs and did not become
API; `rank_reduce` and `agree_refusal` were left to the applications
and recorded as open in [CODE.md](CODE.md#distributed-meshes).

**The cluster's MPI through mpi_abi_wrapper** (2026-11-13, Erik). Until
then a cluster run chose between MPICH_jll, which runs anywhere but over
TCP, and the system MPI through MPIPreferences' system binary, whose ABI
MPI.jl identifies per implementation. Erik asked for the system MPI
through [mpi_abi_wrapper](https://github.com/eschnett/mpi_abi_wrapper)
1.2.0 instead, which gives any MPI the standard ABI of MPI 5.0, the one
MPIABI_jll has on the laptop. It was built on both clusters from the
wrapper's `main` (6292cb1) and tried with Julia 1.13.3 and MPI.jl
0.20.29; "A cluster's own MPI" in `docs/src/index.md` has the
instructions that came out of it.

- *Symmetry*, over HPC-X 2.20's Open MPI 4.1.7
  (`nvhpc-hpcx-cuda12/24.9`, built with `CC=gcc OMPI_CC=gcc`, installed
  in `~/claude/hpcx-2.20-mpi-abi`); nothing needs the module loaded at
  run time. `test/mpi_tests.jl` passed, 109 tests in 4m46 on one Milan
  node (job 598121), and `test/mpi_workload.jl` by hand gave the same
  lines serially and at three ranks. The first attempt (job 598117) asked
  for one SLURM task of 64 CPUs, and Open MPI's `mpiexec` refused to
  start three ranks on one slot. Two-node ping-pong in one job on
  cn087–cn088 (job 598119), half a round trip, best of five:

  | | 8 B | 64 KiB | 16 MiB |
  |---|---|---|---|
  | wrapper | 1.44 µs | 10.6 µs | 12.0 GB/s |
  | HPC-X directly (`abi = "OpenMPI"`) | 1.41 µs | 10.7 µs | 12.0 GB/s |
  | MPICH_jll, `srun --mpi=pmi2` | 22.6 µs | 109 µs | 1.85 GB/s |

- *Nibi*, over the Open MPI 4.1.5 of `StdEnv/2023` (installed in
  `~/claude/openmpi-4.1.5-mpi-abi`, libraries in `lib64/`). juliaup's
  Julia could not load it: the Alliance stack is built against the glibc
  2.37 and the loader of its Gentoo prefix, the host has glibc 2.34, and
  Julia runs under the host's loader, which does not find the prefix's
  `libze_loader.so.1` (needed by hwloc). `LD_LIBRARY_PATH` set to the
  prefix's `usr/lib64` kills Julia, and adding that directory to the
  wrapper's RPATH reached the prefix's `libpciaccess.so.0`, which needs
  `GLIBC_ABI_DT_RELR` (glibc 2.36). A copy of the juliaup installation
  whose interpreter `setrpaths.sh` had switched to the prefix's loader
  loaded it, and was used from then on; the `julia/1.13.0` module needs
  `StdEnv/2026` and was not tried. With it `test/mpi_tests.jl` passed,
  109 tests in 2m27 on one Granite Rapids node (job 27228459), and three
  ranks started under both the wrapper's `mpiexec` and `srun`. Two-node ping-pong on
  c161 and c177 (job 27228460, `--switches=1`):

  | | 8 B | 64 KiB | 16 MiB |
  |---|---|---|---|
  | wrapper, `srun` (PMIx) | 2.64 µs | 13.1 µs | 24.2 GB/s |
  | wrapper, `mpiexec` | 2.80 µs | 13.0 µs | 24.2 GB/s |
  | Open MPI directly, `srun` | 2.65 µs | 13.6 µs | 24.2 GB/s |
  | MPICH_jll, `srun --mpi=pmi2` | 18.9 µs | 76.7 µs | 3.41 GB/s |

- *Trillium* (2026-11-15, Erik), over the same Open MPI 4.1.5 of
  `StdEnv/2023` (installed in `~/claude/openmpi-4.1.5-mpi-abi`, `lib64/`),
  with juliaup's Julia 1.13.4 copied and patched by `setrpaths.sh` as on
  Nibi; unpatched, it failed to load the wrapper there as well. The first
  jobs ran without the module, as on Nibi, and broke: Open MPI then
  chose libfabric's PSM3 provider, every rank printed `unknown link speed
  0x80` on its standard output, which made four comparisons of
  `test/mpi_tests.jl` fail (105 of 109, job 2864095), and the wrapper's
  `mpiexec` between two nodes hung in `Failed to modify UD QP to INIT …
  Operation not permitted` (job 2864094, cancelled after 28 minutes).
  `srun` worked on that path, at 1.34 µs and 47.8 GB/s on two adjacent
  nodes. The module sets `OMPI_MCA_btl=^openib,ofi`, `OMPI_MCA_mtl=^ofi`,
  `OMPI_MCA_coll=^hcoll` and `SLURM_MPI_TYPE=pmix`; with `module load
  StdEnv/2023` in the job, `test/mpi_tests.jl` passed, 109 tests in 1m45
  on one Turin node (job 2864226), three ranks started under both
  launchers, and "A cluster's own MPI" now says to load the module at run
  time, which the Nibi runs had not needed on Ethernet. Two-node
  ping-pong on tri1039 and tri1090 (job 2864225):

  | | 8 B | 64 KiB | 16 MiB |
  |---|---|---|---|
  | wrapper, `srun` (PMIx) | 2.35 µs | 7.45 µs | 47.4 GB/s |
  | wrapper, `mpiexec` | 2.34 µs | 7.44 µs | 47.4 GB/s |
  | Open MPI directly, `srun` | 2.28 µs | 7.35 µs | 47.4 GB/s |
  | MPICH_jll, `srun --mpi=pmi2` | 14.1 µs | 66.2 µs | 3.24 GB/s |

  Whether the PSM3 path's lower latency holds on the same pair of nodes
  is not measured.

- *Fir* (2026-11-15, Erik), over the same Open MPI 4.1.5 of
  `StdEnv/2023` (installed in `~/claude/openmpi-4.1.5-mpi-abi`, `lib64/`),
  with juliaup's Julia 1.13.4 copied and patched by `setrpaths.sh`;
  unpatched, it failed to load the wrapper, as on Nibi and Trillium. Fir
  loads `StdEnv/2023` by default, in jobs as well, so the module's Open
  MPI settings were there from the start and no warnings appeared.
  `test/mpi_tests.jl` passed, 109 tests in 3m52 on one Turin node (job
  4277065), and three ranks started under both launchers. Two-node
  ping-pong on fc30556 and fc30559 (job 4277064, `--switches=1`, 200
  Gbit/s InfiniBand):

  | | 8 B | 64 KiB | 16 MiB |
  |---|---|---|---|
  | wrapper, `srun` (PMIx) | 1.47 µs | 8.58 µs | 24.6 GB/s |
  | wrapper, `mpiexec` | 1.49 µs | 8.56 µs | 24.6 GB/s |
  | Open MPI directly, `srun` | 1.48 µs | 8.52 µs | 24.6 GB/s |
  | MPICH_jll, `srun --mpi=pmi2` | 13.5 µs | 41.1 µs | 5.04 GB/s |

- *Rorqual* (2026-12-12 and 13, with SimLaunch's site profile for it,
  eschnett/SimLaunch.jl#7), over the same Open MPI 4.1.5 of `StdEnv/2023`
  through mpi_abi_wrapper 1.2.1 (`~/claude/openmpi-4.1.5-mpi-abi`), with
  Julia 1.13.5 patched by `setrpaths.sh`; juliaup's Julia could not load
  the wrapper, which needs `libze_loader.so.1`, as on Nibi. The recipe
  starts its ranks with `srun --mpi=pmix` and loads `cuda/12.9` as well.
  `test/mpi_tests.jl` passed and `bench/mpi.jl` ran 16 ranks on two CPU
  nodes (job 29232654). On a GPU node (four H100 SXM, NVLink between every
  pair) a run takes its GPUs from an `srun` step whose tasks are its
  ranks, so the default recipe serves GPU jobs too, which Fir's does not.
  `jobs/mpi-gpu.toml` passed there (job 29308297) after two changes to
  the profile: `--gpu-bind=none` on the step, since with `closest` a task
  saw only the pair of GPUs nearest its cores and messages between the
  pairs went through the host (32 against 123 GB/s, probe jobs 29302957
  and 29303724); and `JULIA_CUDA_MEMORY_POOL=none`, since UCX staged the
  stream-ordered pool's memory through the host (35 GB/s) where it moves
  plain device memory over NVLink with cuda_ipc (123 GB/s). The two-level
  right-hand side at four GPUs then took 2.84 ms direct and 3.09 ms
  staged, against 2.76 and 2.92 on Symmetry's H200s. A run that starts
  its own `mpiexec` (`test/mpi_device_tests.jl`) is one task of its
  step, so Open MPI counts one slot there and needs
  `OMPI_MCA_rmaps_base_oversubscribe=1`, as the gate's runs have. No
  ping-pong was measured.

MPIPreferences 0.1.12 does not recognize the wrapper's version string
(`impl = "unknown"`), so `abi = "MPIABI"` has to be given.

### Checkpoints over MPI

Checkpoints without parallel I/O were decided on 2026-10-02 with Erik, as M7's step 6b, replacing the shared file: one writer and one opener per file, the removal of `TreeAMRHDF5MPIExt`, `open_parallel_file`, `librarycomm` and the hints, `io = :node` as the default, and the file names were decided then; the integer `io` clamp and the contiguous groups for non-contiguous nodes were decided while implementing it. The external links for tools were recommended to Erik and included.

M7 step 6b implemented the checkpoints without parallel I/O on 2026-10-02 and amended its design. After the first Symmetry run, job 568077, the gathering changed: there each member's blocks were one message, received and then written with nothing in flight, and one I/O process for eight ranks on a node saved at 0.80 GB/s, against 1.47 for step 6's shared file. The pipelined form (checksums first, pieces of at most 64 MiB, the next piece in flight) measured again made no difference that the noise lets one see; it is kept for the memory it bounds, and the likelier reason is under step 6b's record.

**What the feasibility check found** (2026-10-01, in a scratch
environment on the development machine: Apple M3 Pro, HDF5.jl 0.17.4,
HDF5_jll 2.2.2+0, which is libhdf5 2.2.0, and MPI.jl 0.20.27).

- *Parallel HDF5 needs nothing chosen.* Every one of HDF5_jll 2.2.2's
  60 artifacts is an MPI build, tagged by MPI ABI: `mpich`, `mpiabi`,
  `openmpi` and `mpitrampoline`, all four on `x86_64-linux-gnu` and on
  `aarch64-apple-darwin`, and `microsoftmpi` on Windows. MPIPreferences
  selects the one matching the MPI binary. So `HDF5.has_parallel()` is
  `true` out of the box, and has been all along under M9a, which loads
  the same MPI build and never opens a file in parallel.
- *Both binaries work.* On Julia 1.11.9 with the default binary,
  MPICH_jll 5.0.2, the `mpich` artifact loads. On Julia 1.13.1 it is
  MPIABI_jll with the `mpiabi` artifact, because a `LocalPreferences.toml`
  in the global v1.13 environment selects it on this machine. That
  preference stacks into every project, and subprocesses must see the
  same one as the `mpiexec` that launches them; launching them with
  `MPI.mpiexec()` from a parent with the same load path ensures that.
- *What was run.* Under `mpiexec -n 2` and `-n 3`,
  `h5open(path, "w", comm, info)` created a file with an attribute and
  a dataset written by column, on both Julia versions. On 1.13, a
  contiguous dataset and a chunked one with `Deflate(1)` were written
  collectively by last-axis hyperslab, one chunk per column, with one
  rank's slab empty, and read back correctly, serially and in
  parallel.
- *What was not.* Linux CI was not run. Its artifact exists for the
  default binary, and step 3, which adds MPI to the test environment,
  will show it there. `MPI.has_cuda()` exists in MPI.jl 0.20.27 and
  returns `false` for MPICH_jll here.

#### Parallel checkpoints

**Parallel checkpoints** (parallel HDF5 in M7, decided 2026-10-01 with
Erik; *superseded 2026-10-02*, decided with Erik, by "Checkpoints
without parallel I/O" below, after the four-node account at the end of
this item. What follows is kept as the record of the design that was
built in step 6 and measured, and as the reason for its replacement.)
One shared file, with the version-1 layout unchanged:
`format_version` stays 1, and a file restarts on any rank count, serial
included, which is what "No coordinates, and no partition" was for.

- *Where the code goes.* The MPI-specific calls —
  `h5open(path, mode, comm, info)`, the `mpio` file access, the
  collective transfer property — come from HDF5.jl's own MPI
  extension, which loads only with MPI. So they go into a second
  extension, `TreeAMRHDF5MPIExt`, triggered by HDF5 and MPI together.
  `TreeAMRHDF5Ext` gains hooks, dispatched on the forest's communicator
  type, for opening the file, for creating objects and for the slab
  each rank reads and writes, with today's code as the serial methods.
- *Collective metadata.* Every rank creates every group, dataset and
  attribute with the same arguments, which the layout keeps to a fixed
  dozen or so at any rank count (see "Parallel I/O and M7" under
  [Checkpoint and restart](CODE.md#checkpoint-and-restart)). Attribute values
  must agree, so the provenance is formed on rank 0 and broadcast,
  since `created`, `hostname` and `nthreads` differ between ranks. It
  gains `nranks` (decided 2026-10-01 with Erik), an additive field
  whose obvious default for an older file is 1, so the format does not
  change.
- *Raw data by hyperslab.* Each rank writes and reads the last-axis
  hyperslab of its own blocks, `blockrange`, in every dataset: the leaf
  columns `root`, `level` and `coords`, and each field set's `data`.
  The transfers are collective, as a filtered dataset requires. With
  filters a chunk is one block and variable, so every chunk has exactly
  one writer. A rank with no blocks takes part with an empty slab.
- *Durability.* The write still goes to `path * ".partial"`. Under
  `sync = true` the flush has to reach every rank's writes, not only
  rank 0's: on a parallel file system each client caches its own, and
  an `fsync` on rank 0 flushes none of the others'. So the ranks make a
  collective `H5Fflush`, which the MPI-IO driver turns into
  `MPI_File_sync` on every rank (confirmed in step 6 against libhdf5
  2.2.0's source, below), and then close the file collectively. Rank 0 then
  flushes the file itself as today (`F_FULLFSYNC` on macOS, where a
  plain `fsync` does not reach the drive), renames it and flushes the
  directory. A barrier follows, so that no rank returns before the
  rename.
- *Errors.* Everything that can be refused — the field sets, the
  forest, the path, the plain data — is checked before the first
  collective HDF5 call, and the verdict is agreed by `allgather`, so a
  refusal is raised on every rank with the same reason. An error inside
  a collective HDF5 call on one rank cannot be recovered portably,
  since the others are waiting in it. It is fatal to the job, as in any
  MPI code, and documented as such.
- *Plain data and the do-block are collective.* `write_plain` and the
  `f(app)` callback run on every rank with the same data, because an
  attribute written collectively has one value. `write_plain` checks
  this by gathering a digest of the encoded bytes, and refuses data
  that differ between ranks; that is step 6's refusal test.
- *Loading.* Every rank reads all of the leaf columns, since the forest
  is replicated, builds the forest with `comm` through the validated
  `leaves` path, and reads its own slab of each field set into its
  state vector.

*(Step 6, where this was implemented; what it settled, and where it
amends the bullets above:)*

- *Where the code goes* (amended). `TreeAMRHDF5MPIExt` holds one call,
  `open_parallel_file(::MPI.Comm, path, mode)`, which is HDF5.jl's
  `h5open(path, mode, comm, info)`. The collective transfer property is
  HDF5.jl's own `dxpl_mpio = :collective`, which needs no MPI, and
  everything else is in `TreeAMRHDF5Ext` beside the serial code. The
  hooks dispatch not on the communicator type, which the HDF5 extension
  cannot name (it is `TreeAMRMPIExt`'s, and the load order of two
  extensions is not defined), but on an `Access` chosen by `commsize`:
  `Alone` for one rank, whose methods are M9a's calls unchanged, and
  `Ranked` otherwise. The extension reaches MPI through two stubs in
  `src/`: `librarycomm(comm)`, whose method in `TreeAMRMPIExt` returns
  the duplicate, and `open_parallel_file`, whose fallback refuses with
  the reason. A forest over a one-rank MPI communicator takes the
  serial path, and its file is a serial file with `nranks = 1`.
- *Who writes what.* Every rank creates every group, dataset and
  attribute with the same arguments, and writes every attribute. A
  dataset over the blocks — `root`, `level`, `coords` and each `data` —
  is written by last-axis hyperslab in one collective transfer, an
  empty rank with an empty selection (`H5Sselect_none`, which HDF5.jl
  does not wrap). Every other dataset — the extents, the provenance,
  the plain data — is written by rank 0 alone with an independent
  transfer, and read by every rank. That is legal because parallel
  HDF5 allocates an unfiltered dataset's storage when it creates it
  (`H5D__create` in `H5Dint.c`), and it keeps a value from being written
  `P` times over to the same bytes.
- *No variable-length data in a parallel file* (found in step 6).
  libhdf5 refuses to write variable-length data through the MPI-IO
  driver (`H5D__write`: "Parallel IO does not support writing VL or
  region reference datatypes yet"), from any number of ranks, and
  HDF5.jl stores an array of strings as variable-length. Attributes are
  not affected (the `features`, `centering` and `parity` arrays wrote
  and read back), nor are scalar strings, which HDF5.jl stores at a
  fixed length. So in a parallel file a plain-data array of strings is
  fixed-length UTF-8, NUL-padded to its longest string; `read` returns
  the same `Array{String}`, so the item reads back the same, with the
  same `type` and `eltype`, and the format version is unchanged. A
  string in such an array that holds a NUL is refused before anything
  is written, since the padding would lose it. The M9a reader (0.1.4)
  reads a parallel file, fixed-length strings and filtered data
  included (checked).
- *Provenance* is rank 0's, gathered to every rank by an `allgatherv` to
  which the other ranks contribute nothing, so no broadcast verb was
  added. `nranks` follows `nthreads`; a serial file carries `nranks = 1`
  (decided here: the field is then in every file M7 writes, and a file
  without it is from before M7, which `read_provenance` reads as 1).

- *Durability, confirmed.* In libhdf5 2.2.0, `H5Fflush` reaches
  `H5F__flush` (`H5VLnative_file.c`), which calls `H5F__flush_phase2`
  with `closing = false` and so `H5FD_flush` and the driver's
  `H5FD__mpio_flush`, which calls `MPI_File_sync` unless the file is
  closing (`H5FDmpio.c`). So a flush as the file closes does not sync,
  and the explicit collective flush before the close is needed. In
  MPICH's ROMIO, `MPI_File_sync` is `ADIOI_GEN_Flush`, an `fsync` on
  each rank that wrote through its own descriptor, which under
  collective buffering are the aggregators that did the writing. Then
  rank 0 does what a serial save does — `F_FULLFSYNC` on macOS, where
  the ranks' `fsync` stops short of the drive, then the rename, then the
  directory — and an `allgather` of whether it succeeded is the barrier,
  so every rank returns once the checkpoint is in place, or throws.
  Whether BeeGFS honours each client's `fsync` is the file system's,
  and is not something a test here can see.
- *Collective metadata reads are not enabled.* Each rank reads the
  file's metadata independently, which is always correct, and keeps a
  do-block that reads on rank 0 alone legal. At thousands of ranks the
  independent reads of one small object header may become the cost
  (`H5Pset_all_coll_metadata_ops` is the remedy); the Symmetry
  measurement is where that would show. *(At up to 8 ranks on one node,
  and at 32 on four nodes, step 6, it did not.)*
- *Errors inside a collective call* remain fatal, as above. A
  `write_plain` refused in the do-block is agreed, so every rank leaves
  the block together and closes the file collectively, and the partial
  file is removed (tested).

*(Step 6 on four nodes of Symmetry, 2026-10-02: what amends the bullets
above, and withdraws the step's earlier reading that its one-node
measurement stood for the design. The account, with the jobs, is in the step's record under
[Milestones](#milestones).)* **The shared file is to be replaced**
(decided 2026-10-02 with Erik, after what follows): writing one file
from several nodes is judged not reliable enough, and the parallel
checkpoint becomes one without parallel I/O — a subset of the ranks are
I/O processes, each writes a file of its own, an index file ties them
together, and on reading each file is opened by one process. The
checksums and the reproducers below carry over to it; the hints and the
shared-file layout need not.

- *No read-modify-write* (amends "Raw data by hyperslab", which took a
  rank writing only its own bytes to be enough). A checkpoint saved by
  32 ranks on four nodes came back with one rank's slab of the leaf
  coordinates zeroed. ROMIO, the MPI-IO of MPICH and MPICH_jll, knows
  no BeeGFS and drives it with its generic POSIX driver ("UFS"), which
  turns some writes into a read-modify-write of a wider range: data
  sieving, for an independent write with a noncontiguous file view,
  under an `fcntl` write lock over the extent; and collective
  buffering, which writes each aggregator's whole file domain after
  reading it if anything in it is not being written, under no lock
  outside atomic mode (read in MPICH 5.0's `ad_write_str.c` and
  `ad_write_coll.c`). On a POSIX file system that is safe, since a
  write that has returned is visible to every reader and a lock
  excludes every other locker. Symmetry's BeeGFS clients break both:
  they hold a node's writes until a flush (`tuneFileCacheType =
  buffered`), and their `fcntl` locks are local to the node
  (`tuneUseGlobalFileLocks = false`, in `/etc/beegfs/beegfs-client.conf`
  and the client's `/proc` view). The first is shown directly: a rank's
  completed `write`, read after a barrier by a rank on another node,
  was not there in 5 of 300 trials, and never between ranks of one
  node (28 of the 32 pairs tried). The second is read from the
  configuration and was not tested. HDF5 had placed the first chunks of the filtered data before the leaf
  columns, so rank 0's write of its chunks spanned the columns; data
  sieving read them while another node still held a rank's
  coordinates, and wrote the zeros back. The explanation is the one
  consistent with all of the evidence in the step's record — under data
  sieving the loss is always whole slabs of ranks on nodes other than
  rank 0's, the rank whose write spans them, and under collective
  buffering whole file domains of aggregators; it vanishes with both off,
  it appears below HDF5 with nothing but MPI-IO calls, and the file
  system's configuration and visibility are as described — but no
  trace of an individual write's journey was taken. The destroyed write
  itself took no lock, so global locks alone would not have saved it.
- *The hints* (the remedy for ROMIO). Every parallel file is opened
  with `romio_ds_write = disable` and `romio_cb_write = disable`, so
  each rank writes exactly its own bytes. On the reproducer (four nodes,
  32 ranks, filtered saves through `save_checkpoint`) damaged saves went
  from 12 in 200 (6 %) to 0 in 1000, where the old rate predicts about
  60; and at two nodes, in the throughput benchmark, saves without the
  hints were refused by the checksums in both of two rounds and saves
  with them never. The cost is in filtered saves of data that compress
  well, where each chunk becomes a write of its own: blast with zstd(1)
  at 16 ranks saved at 1.40 GB/s with the hints against 1.88 without,
  while unfiltered saves and pulse did not change (the step's record).
  **Not covered: Open MPI.** Its own MPI-IO, OMPIO, the default of the
  HPC-X that step 7 measured between nodes, ignores the
  `romio_` keys; whether OMPIO reads or writes back anything it was
  not given was not established, since HDF5_jll's Open MPI build loads
  its own Open MPI rather than HPC-X's and the run was stopped by the
  change of plan above. Enabling `tuneUseGlobalFileLocks` on the BeeGFS
  clients, which only the administrators can do, would restore ROMIO's
  locking between data-sieving ranks, but not, by the reading above,
  the visibility of unlocked writes that the observed loss needed.

- *NFS, for comparison.* ROMIO on the NFS `/home` of the same nodes —
  whose NFS driver locks around its writes, though which driver ran was
  not checked — lost nothing with data sieving (0 damaged in 1000) or with collective
  buffering forced on (0 in 200). Plain `pwrite`s of adjacent ranges
  from several nodes, no MPI-IO involved, lost whole pages there in 98
  of 200 trials — NFS's page cache, and the reason ROMIO locks — while
  on BeeGFS the same `pwrite`s were exact in 200 of 200. Neither file
  system is coherent between nodes; they fail differently, and a
  shared file is safe only when the MPI-IO layer knows how each fails.

**After M26** (2026-12-19, job 644500 on two EPYC 7543 nodes, 8 ranks a
node at 8 threads, MPICH_jll through `srun --mpi=pmi2`). The part-file
benchmark of M7 step 6b, `checkpoint-mpi.jl` on the default mesh (3296
blocks; `pulse` is now 259 MB, closed blocks storing `N + 1` points
along a vertex-like dimension, against 216 MB then), one and two nodes,
`io = :node` and `:all`, every filter, to show that bringing the code
back into TreeAMR cost nothing. It ran on Julia 1.14.0-beta2, the site's
default then, since the spec named no version (it names 1.13 since).
GB/s save / sync / load, against the M7 step 6b table of 2026-10-02:
blast unfiltered 0.92 / 0.91 / 1.19 (0.77 / 0.71 / 0.99) on one node
with `:node`, 2.52 / 2.21 / 5.33 (2.45 / 4.16 / 4.64) with `:all`, 1.71 /
1.59 / 1.79 (1.28 / 1.34 / 1.58) on two with `:node`, 3.28 / 2.31 / 8.01
(2.55 / 2.59 / 6.78) with `:all`; blast with zstd(1) 0.55 / 0.55 / 0.73,
3.59 / 3.58 / 3.98, 1.00 / 1.00 / 1.25 and 3.83 / 3.80 / 6.24 (0.49 /
0.48 / 0.59, 2.96 / 2.88 / 2.77, 0.72 / 0.73 / 1.07, 3.49 / 3.60 /
5.36); pulse unfiltered 0.88 / 0.86 / 1.07, 2.56 / 2.35 / 4.36, 1.44 /
1.50 / 1.62 and 2.60 / 3.02 / 6.03 (0.71 / 0.67 / 0.78, 1.72 / 2.13 /
3.11, 1.18 / 1.16 / 1.08, 2.07 / 1.63 / 4.33). Every rate is at or above
the old one but the synced unfiltered blast with `:all`, which the old
table had faster synced than not; a different Julia and file-system fill
ten weeks apart, so the comparison bounds a loss rather than measures a
gain. The compression ratios: pulse 1.17–1.36, blast 4.85–6.24.

## Code structure

**The checkpoints left TreeAMR** (2026-10-08, decided with Erik), into
the companion package TreeIOHDF5, to make TreeAMR smaller: it had no
other user inside the package, and it was the only reason for the HDF5
weak dependency, the `CRC32c` dependency and TreeAMR's `__init__` (the
error hint saying to load HDF5). TreeIOHDF5 owns and exports the five
functions; TreeAMR dropped them, which is an API break, so 0.2.0. The
file format did not change — the group `/TreeAMR.jl`, the format names
and version 2, and `treeamr_version` still TreeAMR's — and gained the
additive provenance field `treeiohdf5_version`, so files written before
the split load as they did. A point-interpolation package was
considered the same week and not split off: it would remove about a
tenth of the source and couple the ghost exchange's internal tables
(`fs.factors`, `fs.rotvars`) to another package.

**Physics and companion packages** (2026-10-08, Erik's distinction): a
physics package uses only the exports, which semantic versioning covers;
a companion package, which provides infrastructure itself, may use the
companion interface and pins exact TreeAMR versions. Erik asked for a
suggestion on how to express the tighter coupling in versions; the
exact-version lists of CODE.md's "Companion interface" were it, chosen
over tilde bounds and over a run-time interface version, until M26
ended them (below).

**In TreeIOHDF5** (2026-10-08 to M26). Before the split the checkpoints
were TreeAMR's package extension `TreeAMRHDF5Ext` over the weak
dependency HDF5 (`[compat]` 0.17), because TreeAMR's only hard
dependency was KernelAbstractions, and an application that never
checkpoints should not load HDF5 and its binaries; `src/checkpoint.jl`
held the docstrings, stubs without methods, and an error hint that said
to load HDF5 while the extension was not loaded. The test that the
functions say to load HDF5 when it is not loaded went with the error
hint. Outflow faces came on 2026-10-13
([Domain and boundaries](#domain-and-boundaries)), stored with the
reflecting faces in one field of face kinds, so the field TreeIOHDF5
read, `forest.reflecting`, went away; it read `reflecting_faces` and
`outflow_faces` instead, and its files gained the `outflow` attribute
and feature. TreeIOHDF5 supported Julia 1.11 and later until 0.1.1; its
0.1.2 took the floor of 1.13 that Erik set for all the Tree* packages on
2026-10-16, with TreeAMR 0.2.3, nothing else changing. The rename rule
had given 1.11 as the reason not to use `mv(…; force = true)`, which
there removed the target before renaming; on 1.13 it tries a plain
rename first but, when that fails, still removes the target and
retries, so the rule stands without the version.

**The checkpoints came back** (M26; proposed by Erik on 2026-12-15,
decided 2026-12-19). Erik judged the split a mistake: the two packages
stayed too tightly coupled. The record bore it out. In the ten weeks
after the split TreeIOHDF5 made 26 releases (0.1.1 to 0.2.14), 13 of
which changed nothing in its `src/` and only appended a TreeAMR version
to its exact-version list, among them the last five; every other one
followed a TreeAMR milestone (M17, M21, M22, the unified state, M24,
M25), whose format decisions — the `chart_basis` feature for one — were
taken in TreeAMR's design. The companion interface had grown to about
thirty internal names and fields, some of which (`bcast`, `commnodes`)
existed only for the checkpoints; TreeIOHDF5's suite copied TreeAMR's
oracles and test applications verbatim, and keeping them so took a pull
request of its own (eschnett/TreeIOHDF5.jl#31); and the four downstreams
that checkpoint — TreeHydro, TreeGeneralizedHarmonic, TreeGRRMHD and
TreeWaveGR, all on TreeAMR 0.4 on their GitHub `main` that day — could
not resolve to a new TreeAMR before TreeIOHDF5 had released for it.
What the split had bought was small: about 3,300 lines against
TreeAMR's 21,700, and a weak dependency that costs an application that
never loads HDF5 nothing.

Erik took every answer the revised plan proposed
([M26](#m26--checkpoints-back-in-treeamr)): the
checkpoints come back as the extension `TreeAMRHDF5Ext`, on HDF5 alone,
since they use no MPI-IO and send every message through the
`Communicator` verbs; each function's stub gets a fallback method that
says to load HDF5, in place of the error hint, which had needed
`__init__`; the release is a 0.4 patch release, 0.4.2, rather than 0.5,
since adding exports breaks nothing and TreeIOHDF5's exact pins keep any
of its releases up to 0.2.14 from loading beside it; TreeIOHDF5 makes a
last release, 0.2.15, that re-exports TreeAMR's functions, so that the
downstreams take both without a change of their own, and is then
archived; the companion interface and its exact-version lists go, the
physics packages' half staying ("Downstream applications" in
[CODE.md](CODE.md#downstream-applications)); most checkpoint tests go
to the gate tier; the MPI checkpoint workload stays a workload of its
own; and the files are copied from TreeIOHDF5's be81e82 (0.2.14)
without their git history, which stays in TreeIOHDF5's repository. New
files no longer record `treeiohdf5_version`; the reader still returns
it, and a fixture written by TreeIOHDF5 0.2.14 is loaded, and saved
again to the same file, by every later TreeAMR.

## Open questions

The 180° rotation was deferred on 2026-10-03 with Erik, when M12 was designed, and taken up on 2026-10-21 as M14, when Erik asked for it. His decisions that day: a keyword of its own, `halfturn = (d1, d2)`, rather than an angle on `rotating`; a field-set keyword of its own too, `halfturn`, rather than `rotation` with a second meaning; exactly M12's refusals of periodic, reflecting and outflow faces on the plane's dimensions; and the axis on a root boundary ("the origin is at the edge of a box"), so `roots[d2]` even. The integrator's own passes were raised by TreeGeneralizedHarmonic on 2026-09-25, after it adopted the ownership policy; Erik decided the same day not to optimise the OrdinaryDiffEq path further, Polyester included. The working array's layout and the state that lives in the working array were raised on 2026-10-05. Element-local DG stencils were recorded as a proposed open question on 2026-10-15, beside TreeWaveOLDG's prototype on unrefined forests, and answered by M16 (2026-10-30 and 31); what M16 leaves open is in [CODE.md](CODE.md#open-questions). The multi-patch forest was recorded as an open question on 2026-11-02 and built as M17 the same day; Erik's decisions on its shape are under [Domain and boundaries](#domain-and-boundaries), and what it leaves open is in [CODE.md](CODE.md#open-questions).

## Milestones

The milestone numbers are the order the milestones were planned in; **M8 is done before M7** (decided in the M8
design, see the M8 entry), and so are M10, which was added after M8,
and M11, added after M10 for a downstream horizon finder. **So is M9a,
checkpoint and restart** (decided 2026-09-29), because the downstream
applications need to restart long runs before they need MPI. M9 is
split for it: its second half, M9b (visualization export), stays after
M7. M9a's layout was chosen so that M7 need not change it, subject to
M7's benchmarks (in the end it did change it: format version 2, M7 step
6b). The list below is in execution order. M7 is done (2026-10-02).
M12, the rotating symmetry, was added after it on 2026-10-03 and done
the same day, so it comes before M9b, which follows it. So does M13,
the nested-mesh ghost fill, added on 2026-10-19 for a downstream report
and done on 2026-10-20, and M14, the half turn, specified and built on
2026-10-21 beside it, on a branch of its own, which is why it took the
next number when the two were merged. M15, the folds over points, came
on 2026-10-22 for a downstream analysis, and M16, the element centering,
was specified on 2026-10-30 for TreeWaveOLDG's refined forests and done
on 2026-10-31; both come before M9b too. So does M17, the multi-patch
forest, specified and implemented on 2026-11-02 for TreeWaveOLDG's
curvilinear domains, and not done until its downstream acceptance and
its release.

M9b was split from M9, "I/O and visualization", on 2026-09-29, when its checkpoint half became M9a.

M12 was decided with Erik, after M7 and before M9b.

### M0 — Scaffolding

- **M0 — Scaffolding.** Package skeleton, test harness, CI, docs stub.
  *(Skeleton exists.)*

### M1 — Tree core

- **M1 — Tree core (serial, D-generic).** Morton keys over a brick of
  roots, sorted leaf array, neighbor finding, refine/coarsen, 2:1
  balance enforcement, block storage, periodic wraparound. *Accept:*
  hand-rolled property tests with a seeded RNG (tiling, balance,
  neighbor soundness/completeness — exact reciprocity only at equal
  levels, see neighbor asymmetry above — and periodicity) on random
  refinement patterns in D = 1, 2, 3. *(Done.)*

### M2 — Ghost exchange and default operators

- **M2 — Ghost exchange and default operators.** The cached exchange
  schedule, the phased ghost fill (three cases, level-ordered
  prolongation), periodic boundaries, physical-boundary hooks, default
  operators of configurable order with the `G`-sufficiency check —
  written as KernelAbstractions kernels (CPU backend). *Accept:*
  polynomial data reproduced exactly up to operator order (degree
  `p − 1` and no further) across all face/edge/corner and three-level
  configurations. Periodic wraparound is tested by its definition
  instead — an `M`-root periodic domain reproduces the middle tile of an
  explicit `3M`-root tiling bit for bit (amended in M2: polynomials are
  not periodic, so polynomial exactness across the seam is unattainable;
  only constants are periodic polynomials). *(Done.)*

### M3 — Wave equation and OrdinaryDiffEq

- **M3 — Wave equation + OrdinaryDiffEq.** Scalar wave in 2nd-order
  form (state `(u, ∂ₜu)`, 2nd-order centered Laplacian), periodic cube,
  static two-level refinement over a sub-box, manual `f!`, fixed-`dt`
  RK4. *Accept:* volume-weighted L2/L∞ errors against the exact
  sine-mode solution converge at 2nd order — which requires **order-4
  operators and `G = 2`** (amended in M3; see the interface-order rule
  under [Operators](CODE.md#operators)), verified in D = 1, 2 with a 3D smoke
  test. The wave equation lives in the tests: the package has no
  physics. *(Done.)* *(Amended in M8a: the wave study is
  **vertex-centered** from M8 on — `test/wave_tests.jl`, with its own
  rate table under [Operators](CODE.md#operators) — and this cell-centered
  study is kept verbatim as `test/wave_cell_tests.jl` so the M3 numbers
  stay under test.)*

### M4 — Regridding

- **M4 — Regridding.** Flag → balance → rebuild → transfer; the
  initial-data cycle; integrator reinit. *Accept:* the initial-data
  cycle converges to a fixed-point hierarchy; a moving refined region
  tracks a travelling pulse with the accuracy of the *uniformly finest*
  mesh at fewer cells (measured error ratio 1.00 — matching that
  reference is what "without artifacts" means operationally); transfer
  conservation as stated under [Regridding](CODE.md#regridding) (amended in M4
  from the original blanket "conservation of transferred data", which
  refinement cannot deliver without conservative operators). *(Done.)*

### M5 — Multi-threading

- **M5 — Multi-threading.** Threaded loops over blocks. *Accept:*
  results match serial to roundoff; scaling measurement on a many-core
  node. Delivered stronger than asked on the first count: results are
  **bit-identical** across thread counts, checked by running a full
  adapt/evolve/regrid/evolve cycle in subprocesses at different thread
  counts and comparing digests of the state vector, the leaf array, the
  schedule shape and the reductions — the floating-point sums among
  those narrowed to a roundoff promise after M8, see
  [Parallelism](CODE.md#parallelism); the digests still agree, because the CPU
  fold did not change. Scaling on a 64-core AMD EPYC 7532
  (8 NUMA domains, 960 blocks of `32^3`): **36.3x** on the RHS path,
  59.5x on the compute-bound initial-data pass, with the table and the
  two findings that got it there — a phase must be one parallel loop,
  and pages must be interleaved — under [Parallelism](CODE.md#parallelism).
  `bench/scan.sh` reproduces the measurement. Re-measured on a Milan
  node on 2026-09-23 ("Where the 64-thread efficiency goes" and "What
  one process loses", same section): the remaining gap is not page
  placement but the loss of data-to-core affinity between launches,
  which the block-ownership launch policy recovers in one process
  (implemented the same day: 38.6x on the RHS path at 64 threads,
  pinned). *(Done.)*

### M6 — GPU

- **M6 — GPU.** CUDA backend via KernelAbstractions; device-resident
  data. Floating-point-type genericity *(landed early, after M5)* is a
  prerequisite that is now in place: the geometry and the interpolation
  weights no longer evaluate in `Float64` on their way into a `Float32`
  field, so nothing on the per-cell path needs hardware fp64. See
  "Precision" under [Core concepts](CODE.md#core-concepts). *Accept:* M3
  convergence results reproduced on GPU; kernel benchmarks. The backend
  is a keyword on `FieldSet` and `GhostSchedule` and nothing else; what
  the milestone did *not* anticipate, and what most of the work was, is
  that the exchange schedule has to become device-resident and that two
  application callbacks — the boundary hook and the flagging function —
  needed a second, cell-wise form, both recorded under
  [Parallelism](CODE.md#parallelism). The whole suite passes on CUDA (NVIDIA
  H200) in `Float64` *and* `Float32`, and on Metal (Apple M3 Pro) in
  `Float32`, a backend with no hardware fp64 at all. The M3 convergence
  result is reproduced on both: L2 rate **1.99** in `Float64` and
  **1.99** in `Float32`, with order-4 operators and `G = 2` over the
  two-level mesh. The `Float32` study has to be run at coarser
  resolutions, and for a reason worth recording: the error measured is a
  truncation error, the same number in every precision, while the
  roundoff floor it must clear moves — and the step count grows with
  `N`, so in `D = 1` the floor is already reached at `N = 64` (the rate
  over `N = 16…128` collapses to 0.73). That is the positive-assertion
  form of the caveat "Precision" records for negative ones.
  `bench/gpu.jl` produces the kernel benchmarks in the format
  `bench/threads.jl` uses, so a device run and a host run read side by
  side; `bench/symmetry_gpu.sh` is the cluster job that runs both.
  *(Done.)*

- **AMD, on Frontier** (2026-12-10, Erik's request). `gpu_tests.jl`
  learned `TREEAMR_TEST_BACKEND=amdgpu` (`AMDGPU.jl`, `ROCBackend()`),
  and passes in the gate tier on one GCD of an MI250X, device only, a
  process per type: **1040** checks in `Float64` in 417 s and **1036**
  in `Float32` in 406 s (OLCF job 6145873, Julia 1.13.5, `main` at
  0.3.8). The H200 takes 540 / 579 s for the same runs. TreeAMR allows
  KernelAbstractions 0.9 only (M18 in `PLAN.md`), and AMDGPU 2.11 and
  later need 0.10, so the resolver takes **AMDGPU 2.8.0** with
  KernelAbstractions 0.9.48; that version finds the system ROCm itself
  (`module load rocm/7.0.2`) and needs no ROCm artifacts. AMDGPU
  reports `gpu_mean_gather_kernel!` as starting "global hostcalls"
  (`malloc_hostcall`, in 2D and 3D, both types): the kernel allocates
  on the device. Frontier is reached only through Erik, by a
  Globus relay of bundles (a code snapshot, a `prepare.sh` for the login
  node and batch scripts) that he submits; SimLaunch has no Frontier
  site yet. The next day it had one, and the same runs from a spec,
  `jobs/gpu-frontier.toml`, one after the other on one GCD, passed again
  on the same code (OLCF job 6156150, 2026-12-11; AMDGPU 2.8.0,
  KernelAbstractions 0.9.48, Julia 1.13.5): 1040 checks in `Float64`,
  1036 in `Float32`. Since Frontier charges a job for its whole node,
  the spec then put the two runs side by side, a GCD each, and
  `jobs/mpi-gpu-frontier.toml` became the MPI+GPU acceptance run on a
  node's eight GCDs: the device workload (`amdgpu` now among its
  backends) at 2, 4 and 8 ranks, staged and direct, under Cray MPICH,
  each rank count a run of the job and compared afterwards by
  `mpi_device_tests.jl` from the runs' files. Neither form has run yet.

  *The allocation* (found the same day, from the laptop). The flagged
  instances are exactly those of stage A on a forest that applies no
  map but the identity, where `run_glue_means!` passed the means buffer,
  a float matrix, as the unread variable table (the axis's instances,
  with real `Int32` tables, were not flagged). The kernel's
  `Int(vars[v, c])` then compiled as a float-to-integer conversion,
  whose throwing branch builds an `InexactError` through its
  `@nospecialize` vararg constructor, boxing the value: one
  `gpu_gc_pool_alloc(16)`, a type tag and a double, which AMDGPU's
  run-time library serves by a malloc hostcall. Reproduced without a
  device by compiling the kernel through AMDGPU 2.8's compiler job for
  `gfx90a` with libraries off (Julia's LLVM on macOS has no AMDGPU
  back-end, so the datalayout given by hand): with a float table, the
  optimized module calls a non-inlined `InexactError` constructor at 12
  sites, and that constructor calls `gpu_gc_pool_alloc`; with an `Int32`
  one, neither. Metal's compiler removes the dead
  box itself, so its IR never showed it. The stand-in is now the
  points' own member column table, `Int32` like a variable table and of
  the same array type, so the glue and the axis share one instance where
  they did not (three compiled instances in the Metal probe before, two
  after); `CODE.md` states the rule. The `@inbounds` around the kernel's
  body also did not reach its `term` closure, a function of its own, so
  every read in it was bounds-checked: 108 exception sites in the GCN
  module, which an `@inbounds` inside the closure removes. Metal's
  `gpu_tests` pass on the device only (1053 tests in `Float32`, 325 s),
  and the glue, group and MPI files on the CPU. The serial
  `mpi_workload` under `--trace-compile-timing`, three alternating
  rounds on the laptop: 89.0, 87.5 and 90.7 s with 1851 roots against
  89.5, 89.6 and 89.7 s with 1853 for `main`, one CPU instance of the
  kernel fewer (four before, three after), and the same output.
  Frontier confirmed it: `jobs/gpu-frontier.toml` on `main` at
  `6314bbf`, which has the fix (OLCF job 6161598, 2026-12-11, AMDGPU
  2.8.0), passed 1056 checks in `Float64` in 423 s and 1052 in `Float32`
  in 448 s, and AMDGPU reported no hostcall; job 6156150, on the code
  before the fix, still had.

- **AMD, on LUMI** (2026-12-16 and -17, Erik's request). LUMI's GPU
  nodes are Frontier's (one EPYC 7A53, four MI250X), reached with ssh, so
  SimLaunch's `lumi` site submits directly and `jobs/gpu-lumi.toml` is
  `jobs/gpu-frontier.toml` for it. AMDGPU 2.13.1 with KernelAbstractions
  0.10.9 used the system's ROCm 6.3.4, Julia 1.13.5 compiling on the Zen 2
  login node for the Zen 3 compute nodes. On `228ab07` both types passed
  side by side, a GCD each, in `dev-g`: **1056** checks in `Float64` in
  397 s and **1052** in `Float32` in 417 s (job 24585184). In the first
  run (job 24583018) the two ran one after the other, since each srun step
  had taken the job's two GCDs and all its memory; SimLaunch's LUMI profile
  fixed that. The project's CPU hours were spent, so CPU jobs, among them
  the gate's `[site.lumi]`, were refused.

### M8 — Every centering, per-field-set ghost width, conservation, Burgers

- **M8 — Every centering, per-field-set ghost width, conservation,
  Burgers.** *(Done.)* Done before M7 (decided): the MPI exchange is
  built over the schedule, and with the schedule layout-generic first, M7
  distributes ghost fill, interface restriction and regrid transfer for
  every centering in one design, instead of building the cell-centered
  exchange and retrofitting it twice. The design is under
  [Centerings](CODE.md#centerings), [Ghost filling](CODE.md#ghost-filling),
  [Operators](CODE.md#operators) and
  [Conservation](CODE.md#conservation-at-coarse-fine-faces); the conservative
  cell-data operator family *(landed early, pre-M5, with its
  regrid-transfer conservation already verified)* is its foundation. The
  test problem is Burgers' equation, in the tests, as the wave equation
  is; an Euler hydro toy is a separate package, as TreeWave is for the
  wave equation. Two halves:
  - **M8a — layout.** `G` (per dimension) and `centering` on the field
    set, `Forest` without `G`, `coordinates` in place of `cell_center`,
    `GhostSchedule(fs, ops)`, per-dimension stencil widths, the vertex
    rows of the operator table, `regrid!` over `fs => schedule` pairs,
    and the wave test split into vertex- and cell-centered halves.
    *(Done.)* See "**Implemented in M8a step 1**", "**step 2**" and
    "**step 3**" under [Centerings](CODE.md#centerings) for what the design
    left open and the implementation settled. Nothing changed a measured
    cell-centered number, as predicted: the whole suite passes at one
    and eight threads with the M3 wave tables unchanged, and the
    thread-independence digests still agree byte for byte. The
    centering's own acceptance tests pass — the M2 exactness claim over
    all `2^D` centerings in `D = 1, 2, 3` at `p = 2` and `p = 4`, the
    write-count partition of the stored points including the shared
    plane and with `G = 0` along a stagger, bit-for-bit injection on
    position-determined data (with the cell-centered control showing
    *no* coincident points across levels at all), the `G ≥ p/2 − 1`
    bound, the conservative refusal, and the regrid transfer exact for
    every centering — and so does the wave equation on top of them: the
    predicted rates **1 and 2** at prolongation orders 2 and 4, measured
    0.99 / 1.99 in `D = 1` and 1.01 / 1.99 in `D = 2`, at **`G = 1`**,
    with the restriction order and the second ghost plane both
    bit-for-bit inert, the M4 pulse tracked to the uniformly finest
    mesh's accuracy (0.0240 against 0.0233, at 176 cells against 256),
    and two staggered cycles in the thread workload. The table is under
    [Operators](CODE.md#operators).
    *Accept:* the M2 exactness test (degree `p − 1`, face/edge/corner,
    three levels) over all `2^D` centerings in `D = 1, 2, 3`, the oracle
    averaging along cell-like dimensions and sampling along vertex-like
    ones *(amended in M8a step 2: the averaging half has no consumer,
    since the conservative family is refused along a stagger — see
    [Centerings](CODE.md#centerings))*; vertex restriction bit-for-bit
    injection on arbitrary data; **the wave equation is vertex-centered
    from here on**, with the M3 study
    repeated on it — predicted rates **1 and 2** for prolongation orders
    2 and 4 at *any* restriction order, since restriction is exact, and
    `G = 1` sufficient at order 4 where cell centering needs 2 — while
    the cell-centered study is kept verbatim as `wave_cell` so the M3
    numbers stay under test; the thread digests. The cell-centered
    stencils are the same rational weights as before, so M8a changes no
    measured number. *(All of this is measured; see above.)*
  - **M8b — conservation.** *(Done.)* `InterfaceSchedule` /
    `restrict_interfaces!`
    *(step 4; see "**Implemented in M8b step 4**" under
    [Conservation](CODE.md#conservation-at-coarse-fine-faces))*,
    `map_blocks!(…; closed = true)`, and Burgers' equation
    `∂ₜu + Σ_d ∂_d(u²/2) = 0` on a periodic box in `test/burgers.jl`:
    finite volume, linear reconstruction (unlimited for the smooth
    studies, so the measured rate isolates the interface and not a
    limiter's clipping at extrema; minmod wherever there is a shock),
    Rusanov flux, `SSPRK33` from `OrdinaryDiffEqSSPRK` (a new test
    dependency — conservation to roundoff holds for any Runge–Kutta
    method, since every stage's `du` sums to zero, but only a
    strong-stability-preserving one keeps the shock monotone), `G = 2` on
    the state and `G = 0` on the fluxes, a gradient criterion through
    `firing_boxes` with the M4 travelling margin. Data depending on
    `s = Σ_d x_d` solve the one-dimensional equation in `s` with speed
    factor `D`, so `u = u₀(s − D·u·t)` with `u₀ = ū + a·sin(2πs/L)` is
    exact in any `D` up to `t_b = L/(2πaD)`, solved per cell by Newton and
    compared as *cell averages*; after `t_b` a shock travels at `D·ū`.
    *Accept:* **total mass conserved to roundoff across coarse-fine
    faces** — a shock crossing a refined region that follows it, regrids
    in between, `|Δ Σ h^D u| ≤ c·eps(T)·Σ h^D|u|·nsteps` — with the
    negative control (fixup skipped) measured and its drift recorded
    here; the interface-order rule for the conservative family measured
    (predicted rates 1, 2, 2 for `p = 1, 3, 5`) and tabulated under
    [Operators](CODE.md#operators); a tracked shock matching the uniformly fine
    reference at fewer cells, as the M4 pulse did; the interface
    restriction equal to a hand-computed average over the finer
    neighbors, and each target written exactly once per phase; the
    Burgers cycle in the thread-independence workload and in the device
    suite. *(All of this is measured, in M8b step 5;
    `test/burgers.jl` and `test/burgers_tests.jl` are the study.)*
    **Mass is conserved to 0.5-2.5 ulp** of the domain integral, and the
    drift does not grow with the step count; the negative control leaks
    3.8e-5 to 3.2e-4 in the same runs, eleven orders of magnitude more,
    with the full table and the `Float32` caveat under
    [Conservation](CODE.md#conservation-at-coarse-fine-faces). A **uniform**
    mesh conserves with or without the fixup, which is what pins that on
    the coarse-fine faces rather than on the scheme. The interface-order
    rule comes out as predicted — L∞ rates **1.00 / 1.97 / 1.97** in
    `D = 1` and **0.84 / 1.81 / 1.77** in `D = 2` for `p = 1, 3, 5`,
    with `p = 3` and `p = 5` matching the *unrefined control's* own rate
    — and the **norm turned out to be part of the result**: an integral
    norm sees none of it, because a flux divergence leaves the defect on
    the interface instead of radiating it as a second derivative does
    (both under [Operators](CODE.md#operators)). The tracked shock matches the
    uniformly fine reference at **6.6e-4** against that mesh, where the
    uniform coarse mesh is **5.2e-3** — 7.9x worse — using 80 cells
    against 128, and with the travelling buffer removed the refined
    region falls off the shock entirely. The Burgers cycle is in the
    thread workload (bit-identical at 1 and 8 threads) and in the device
    suite, where Metal in `Float32` reproduces the CPU numbers bit for
    bit.

### M10 — Reflecting boundaries

- **M10 — Reflecting boundaries.** *(Done.)* Done before M7, for M8's reason: M7
  then distributes mirror transfers as the ordinary transfers they are,
  rather than retrofitting them. `reflecting` per face on the forest,
  `parity` per variable and dimension on the field set, and the mirror
  transfers and the derived upper wall point under
  [Ghost filling](CODE.md#ghost-filling). Until now a reflection could only be
  written as a region-form boundary hook. That form is CPU-only, has to
  repeat the mirror index arithmetic per centering, and reads stale
  ghosts at a mixed edge or corner region whose tangential neighbor is
  coarser. *Accept:*
  - refusals, each saying why: periodic and reflecting in one dimension,
    a missing parity, `NoParity` in a reflected dimension;
  - the M2 exactness test with data even or odd about the wall, of
    per-dimension degree `p − 1`, over three levels touching the wall,
    at `p = 2, 4`, for every centering. It covers the derived upper wall
    point: zero for odd data, exact for even. The conservative family
    is tested on cell averages;
  - a reflecting domain reproducing the mirrored doubled domain on
    arbitrary data, to roundoff, including a coarser tangential neighbor
    at the wall;
  - every ghost written exactly once, the hook never handed a
    reflecting region;
  - **no ghost undefined, and none read before it is defined**, for
    every combination of periodic, outer and reflecting faces in
    `D = 1, 2, 3` and every centering: `NaN`-prefilled storage with
    finite owned data, checked for `NaN` after one fill;
  - the regrid transfer exact at a wall;
  - the wave equation with odd and with even data on a reflecting half
    domain agreeing with the full domain, and converging at the
    predicted rate at a vertex-centered upper wall;
  - a reflecting cycle in the thread workload and in the device suite.

  *(All of this is measured; `test/reflect_tests.jl` is the study, with
  its oracles at the end of `test/ghost_oracles.jl`.)* The design needed
  no amendment: the mechanism above went in as specified, and every
  mirror point landed inside the tangential stencil's range, as
  `N ≥ 2G + 2c` promises. Four things are worth recording.

  - **The doubled domain is reproduced to roundoff.** It is bit for bit
    in `D = 1`, and within 4.4e-16 in `D = 2` and 1.6e-15 in `D = 3` over
    up to 221184 stored values, on arbitrary data. That holds cell-centered
    at either wall and vertex-centered at the low one. The residue is
    summation order: a mirrored stencil adds the same terms as the
    doubled domain's, reversed.
  - **The `NaN` test catches the ordering bug it is there for.** It
    covers 235 cases: 10 in `D = 1`, 100 in `D = 2`, and in `D = 3` the
    125 face combinations with the centering rotating. All are clean, and
    the values are exact to 1.2e-14. As a check that the test is not
    vacuous, mirrored prolongations were moved into phase 1, where the
    hook used to run: it then failed 39 to 41 of the 42 2D cases with a
    reflecting face, and all 234 in 3D. 1D has no mirrored prolongation
    to misplace. The 2D count varies between processes because the order
    of the groups within a phase does: a misplaced prolongation reads its
    source stale only if it runs before the group that fills it. That
    order is free precisely because phase 1 is order independent. It costs about 11 s warm, most of it the 3D sweep.
  - **The wave equation keeps its rate.** Order-4 operators on a box
    with reflecting walls at `x₁ = 0` and `L/2`, `N = 8, 16, 32`, give
    L2 rates **1.91 / 2.02** (vertex, odd / even) and **1.99 / 2.00**
    (cell) in `D = 1`, and **1.96 / 1.99** and **1.99 / 2.00** in
    `D = 2`. The periodic box with the same refinement gives 1.99–2.00.
    The derived upper wall point therefore costs no order, as the
    interface-order rule predicts. The lowest of the eight, vertex-odd in
    1D at 1.91, is inside the 0.15 the periodic studies are held to; its
    L∞ rate is 1.95. Why that one case sits lowest was not
    investigated.

    The half box also evolves as the periodic box it folds.
    Cell-centered, at `N = 16`, the L∞ errors of the two agree to a
    relative 3.0e-11 (`D = 1`) and 2.6e-13 (`D = 2`) after 128 and 91
    RK4 steps, on half the blocks.
  - **Cost.** The suite went from 89168 tests in 3m31 to 89961 in 4m49,
    at 8 threads. The M10 testsets add up to about 42 s of that, and the
    device subset (Float32 compilation on the CPU backend) and the two
    reflecting cycles in each thread-workload subprocess about 8 s more.
    The rest is inside the run-to-run noise at this length. On Julia 1.10,
    in one thread, it was 97744 tests in 2m53. The 3D order-4 exactness
    sweep was then dropped as a duplicate of the `NaN` test's, which left
    89836 tests in 3m37 in one thread on the current Julia.

### M11 — Point interpolation

- **M11 — Point interpolation.** *(Done.)* `interpolate` and
  `locate_point`, as specified under [Point
  interpolation](CODE.md#point-interpolation). Asked for by
  TreeGeneralizedHarmonic, whose apparent-horizon provider carried a
  stopgap — 3D, vertex-centered, host-only, `maxlevel` searches per
  point — and listed it as its first upstream prerequisite; porting it
  onto this is that package's next step. *Accept:*
  - `locate_point` agreeing with exact rational leaf boxes (half-open,
    the upper domain face to the last leaf, a periodic upper face to the
    first) on random forests in `D = 1, 2, 3`, on the finest lattice as
    well as at random;
  - exactness on tensor polynomials of degree `n − 1`, value and every
    first derivative, through three levels, at nodes, on block faces and
    at the domain's corners, for `n = 2…6` in `D = 1, 2` and `n = 3, 4`
    in `D = 3`, for cell, vertex and face centering; and at `G = 0` and
    `G = 1`, where the stencil shifts;
  - not exact one degree higher, and converging at rate `n` (value) and
    `n − 1` (gradient);
  - continuity inside a block on random data, across nodes and
    midpoints;
  - a point one period away agreeing to roundoff; beyond a reflecting
    face the parity-signed mirror, gradients included, exactly for data
    of definite parity, over six combinations of face kinds and
    centerings;
  - the ellipsoid test agreeing with enumeration bit for bit, and the
    flags through `interpolate` agreeing with the stencils
    `query_stencil` names;
  - the kernel's value equal to the contraction, with exact rational
    weights, of the block's own stored points over that stencil, on
    random data;
  - refusals with reasons; `Float32` and `Float32x2` exact and never
    widened; device agreement with the host; a line in the thread
    workload.

  *(Measured 2026-09-25; `test/interpolate_tests.jl`, `bench/interpolate.jl`.)*
  The design needed no amendment. Five things are worth recording.

  - **Allocation and hidden arithmetic, audited.** For `Float64` and
    `Float32` a batch allocates a fixed ~3 KB of host setup (the origins
    and spacings vectors, the variable list) plus the 4-byte block index
    per point, and nothing per point in the kernel; the kernel's LLVM
    IR calls no `Rational`, `BigInt` or `BigFloat` code and no generic
    dispatch. `Float32x2` did not pass at first: 535 bytes and 15 µs per
    point, from `pointoffsets` (`storage.jl`) converting `1//2` through
    `BigFloat` at run time — which every position-forming kernel in the
    package shares, `fill_by_coordinates!` included. It is now `one(h) /
    2`, the same value in every binary type, and `Float32x2` allocates
    what `Float64` does; with the innermost closures marked `@inline` it
    takes 12 µs per point, 14 times `Float64`, against 10.5 times for a
    bare double-float multiply-add loop.

  - **Rates.** A smooth 2D field, `N = 8 → 16`, over a three-level
    mesh: value **2.96 / 3.20** at `n = 3` (cell / vertex), **3.97 /
    4.08** at `n = 4`, **5.04 / 5.11** at `n = 5`; gradient **1.79 /
    2.06**, **3.05 / 3.27** and **3.86 / 4.01**. The suite holds them to
    `n − 0.4` and `n − 1.4`.
  - **Cost against the stopgap** (`bench/interpolate.jl`,
    `bench/symmetry_interpolate.sh`; the stopgap is a verbatim copy of
    TreeGeneralizedHarmonic's core run on the same batches). The
    horizon finder's workload: points in a shell through three levels,
    20 variables, value and gradient, `Lagrange(4)`, vertex-centered with
    `G = 2`, 176 leaves, a 249 MiB working array; best of 50 whole
    `interpolate!` calls. On a Symmetry AMD EPYC 7532 node (64 cores, 8
    NUMA domains, threads pinned), in ns per point:

    | threads | 496 points | stopgap | 49600 points | stopgap |
    |---|---|---|---|---|
    | 1 | 2083 | 1926 | 2214 | 1904 |
    | 8 | 356 | 312 | 267 | 258 |
    | 16 | 256 | | 135 | |
    | 64 | 288 | 643 | 42.1 | 43.9 |

    So the finder's own batch takes **0.13–0.14 ms from 16 threads up**,
    against the stopgap's 0.32 ms at 64; a large batch scales 53-fold
    to 64 threads. Serially this is 8–16 % behind the stopgap on the
    EPYC, and 25 % ahead on an Apple laptop (781 against 1042 ns): the
    stopgap accumulates all 20 variables in one `SVector`, which AVX2
    vectorizes across the variables, where this contracts one variable
    at a time. Contracting the variables in static chunks is the
    recorded way to close that if it ever matters; at eight threads the
    gap is 3 %, and at 64 it has reversed. Three measured causes were
    fixed on the way: a `Val` for the derivative multi-indices (run-time
    ones made the selections dynamic tuple indexing, 21 % serially), the
    closure boxing above, and a floor of 32 points per CPU task (the
    496-point batch took 0.29 ms at 64 threads without it, 0.14 at 16).

    **NUMA does not matter here.** A point is not owned by any thread,
    so a query reads its block from wherever first touch put it — and
    eight threads bound to one domain with their memory there run at
    the pinned eight-thread rate (264 against 267 ns), and 64 pinned
    threads beat `numactl --interleave=all` (42.1 against 49.7). A batch
    touches too little of the array for remote reads to show.

    `locate_point` is 113 ns per point on the laptop and 125 on the
    EPYC, against 249 for the per-level descent. The allocation is a
    fixed ~10–20 KB of host setup per batch plus four bytes per point,
    against the stopgap's 890 bytes per point.
  - **Suite cost.** 92054 tests in 4m35–4m54 at eight threads after M11,
    against 4m49 for M10 (within the run-to-run noise at this length);
    the new file takes about 20 s on its own, almost all of it
    compiling one kernel per (dimension, order, centering) case, and
    the thread-workload subprocesses about 2 s each. On Julia 1.10, in
    one thread, 99962 tests in 3m10. The device suite passes on Metal
    (`Float32`) and on an H200 (`bench/symmetry_gpu.sh`: 93348 tests,
    `Float64` and `Float32`, in 10m09), the interpolation's agreement
    with the host included.
  - **On a device** (one H200, `bench/symmetry_interpolate.sh cuda`), the
    same batches: 496 points in **0.26 ms** (`Float64`) and 0.28
    (`Float32`), which is latency — the small uploads of the leaves and
    the geometry, the launch, the on-device check for outside points,
    the synchronization — and so no better than the node's 16 host
    cores (0.12 ms). Large batches are throughput: **6.4 ns per point**
    in `Float64` and 4.7 in `Float32` at 496000 points, against 178 on
    the 16 cores. For a device-resident run the comparison that matters
    is with the stopgap's `hostcopy` of the whole field set per find;
    caching the uploads per forest generation would take the small
    batch down further, and is not done. The host allocates a constant
    17 KB per batch: the outside check is reduced on the device, so only
    a batch with an outside point copies its block indices back (the
    first version copied them always, 2 MB at 496000 points, and ran at
    12.2 ns per point before the `Val` for the multi-indices).
  - **Second derivatives** *(amended 2026-10-03)*. The check moved from
    `|m| ≤ 1` to `|m| ≤ 2`, and the tests now claim: every second
    derivative of a degree-`(n − 1)` tensor polynomial, through the same
    three levels, centerings and `n` as the first, and at `G = 0` and
    `1` where the stencil shifts — worst error 7.4e-12 against
    8e-14 for first derivatives, the `h⁻²` the roundoff picks up, held
    to 1e-9; the Hessian beyond a reflecting face in the six face and
    centering cases; the kernel against the exact rational contraction
    with the basis polynomials' exact derivatives (expanded, not the
    package's series); `(2, 0)` and `(1, 1)` in `Float32` and
    `Float32x2` (at most 1302 `eps(T)` of the value scale, held to
    16384); `∂ₓ²` on a device against the host; the Hessian through
    the in-process distributed path and `∂ₓ∂ᵧ`, `∂ᵧ²` in the MPI
    workload; and the refusal moved to total order 3. `(1, 1)` through
    `Lagrange(2)` is allowed, being first order along each dimension.
    *Rates*, the same smooth 2D field, `N = 8 → 16`, cell / vertex:

    | `n` | `p` | `∂ₓ²` | `∂ₓ∂ᵧ` |
    |---|---|---|---|
    | 3 | 4 | 0.90 / 0.86 | 1.74 / 1.76 |
    | 4 | 4 | 1.71 / 2.08 | 3.09 / **2.14** |
    | 4 | 6 | 2.01 / 2.08 | 3.09 / 2.80 |
    | 5 | 6 | 2.99 / 2.93 | 3.80 / 3.85 |

    The bold entry is the exchange's limit, `p − |m| = 2`, and is why the
    rate is written with `p` in it: raising `p` to 6 gives `∂ₓ∂ᵧ` back
    its `n − 1`. At `N = 16 → 32 → 64` the same case runs 1.69, 2.50
    at `p = 4` and 3.05, 2.96 at `p = 6`, and the `n = 3, 5` rows do not
    move with `p`, since `p − 2` does not limit them there. The suite
    holds `∂ₓ²` to `n − 2.4` and `∂ₓ∂ᵧ` to `min(n − 1, p − 2) − 0.4`.
    *Cost*: the interpolation file takes 35.4–36.0 s against 33.6–34.9
    for the previous one on the same `src/` (two runs each, Julia
    1.13), the extra `M = 2` kernels; the suite 110993 tests in 7m27 at
    eight threads, against 110658 in 6m28 after M7 step 6b, which is
    run-to-run noise at this length since the file accounts for 1 s of
    it. The device test passes on Metal (`Float32`, `∂ₓ²` included).

### M9a — Checkpoint and restart

- **M9a — Checkpoint and restart.** *(Done.)* Done before M7
  (decided): TreeHydro's long runs and TreeGeneralizedHarmonic's
  production runs, estimated at 38–149 h, outlast any queue's day and
  need to stop and resume before they need MPI, and
  TreeGeneralizedHarmonic and TreeGRRMHD were waiting for M9.
  Serial. A forest from a validated leaf list, and `save_checkpoint`,
  `load_checkpoint`, `write_plain` / `read_plain` and
  `checkpoint_environment` in the package extension `TreeAMRHDF5Ext`,
  as specified under [Checkpoint and restart](CODE.md#checkpoint-and-restart).
  *Accept:*
  - the forest from a leaf list: random refinement patterns round-trip,
    checked against the oracles, and a gap, an overlap, a duplicate, an
    unsorted list, an unbalanced list and a root out of range are each
    refused with the reason;
  - **the round trip is bitwise**, in `D = 1, 2, 3`, for cell, vertex,
    face and edge centering, in `Float64`, `Float32` and `Float32x2`,
    with periodic, reflecting (with parity) and outer faces: after
    `scatter!` and `fill_ghosts!`, the leaves, the forest's parameters,
    the field-set metadata, the state vector byte for byte and the
    working arrays all equal the saved ones;
  - **a restart continues bit-identically through regrids**: a chunked
    driver saves after chunk `k`, drops every object, loads into fresh
    ones and continues, and its leaves and state vector equal an
    uninterrupted run's byte for byte. This is checked for the
    vertex-centered wave study (`test/wave.jl`, RK4) and for the
    conservative Burgers study (`test/burgers.jl`, `SSPRK33`, the
    interface fixup), whose face flux sets with `G = 0` are not saved.
    The time is part of the plain data;
  - refusals, each saying why: a newer `format_version`, an unknown
    feature, a `Float32x2` file loaded without `types`, a field set
    over another forest, a value outside the plain-data types;
  - an atomic write: a do-block that throws leaves the earlier file
    intact and no `.partial` file behind;
  - plain data round-tripped exactly (`Rational`s, `Symbol`s, nested
    NamedTuples and Dicts, tuples, arrays, `nothing`,
    `VersionNumber`s), and `checkpoint_environment` writing the
    `Project.toml` and `Manifest.toml` that were stored;
  - a device round trip in the device suite;
  - **throughput measured** (`bench/checkpoint.jl`): save and load rates
    and file sizes, uncompressed and with `Shuffle` + `Deflate(1)`, and
    with zstd and bitshuffle where those packages are available, on a
    smooth wave pulse and on a Burgers shock, recorded here with the
    recommended filter chosen from them;
  - TreeWave and TreeHydro still green against it, the change being
    additive.

  *(Measured 2026-09-29; `test/checkpoint_tests.jl`,
  `bench/checkpoint.jl`.)* The design needed one amendment, the name a
  limb type is recorded under (see "Element types" under
  [Checkpoint and restart](CODE.md#checkpoint-and-restart)); the
  implementation fixed the spellings the design had left to it, and
  chose `rename` over `mv(…; force = true)`, which on Julia 1.11 removes
  the old file before the new one is in place. Four things are worth
  recording.

  - **Restarts are bit-identical, and the test would see it if they
    were not.** Both studies continue byte for byte through regrids
    after the restart point, and both fail on a one-ulp error in the
    restored time, which was checked. The device round trip passes on
    the CPU backend in the suite, and on Metal in `Float32` (the testset
    run on its own).
  - **Throughput** (the table and the reasons are under "Throughput and
    filters" in [Checkpoint and restart](CODE.md#checkpoint-and-restart)). On
    the development laptop an unfiltered save reaches the page cache at
    5–7 GB/s and stable storage at 3–5, and a load of the 540 MB state
    runs at 3.6 GB/s on six threads, half of that time the HDF5 read. The
    recommendation is no filter, and `Shuffle()` with `ZstdFilter(1)`
    when size matters: 6.1-fold at 1.0 GB/s on a state that is mostly
    atmosphere, and 1.3-fold on a smooth one.
  - **Suite cost.** 93686 tests in 4m16 at one thread and 93738 in 4m47
    at eight threads, against 92054 in 4m35–4m54 at eight after M11;
    93686 in 3m48 on Julia 1.11.9 (with `sync`, 2026-09-29; 93677,
    93729 and 93677 before it). `checkpoint_tests.jl` (541 tests) adds
    about 30 s at one thread inside the suite, and takes about 57 s on
    its own, most of it compilation.
  - **The downstreams are green.** Against the M9a checkout, developed
    into scratch copies, at one thread: TreeWave 310 tests in 1m12, and
    TreeHydro 11893 in 4m16. Neither calls the new functions yet; each
    gains them with `using HDF5` once a release carries them.

### M7 — MPI

- **M7 — MPI.** *(Done, 2026-10-02. Measured on Symmetry the same day:
  the weak-scaling table of step 7 at up to four nodes and the H200 run
  of step 8, both paths, pass. The checkpoint of step 6, measured on
  four nodes the same day, lost data on BeeGFS until ROMIO's
  read-modify-write was turned off, and was replaced the same day by
  one without parallel I/O — part files per I/O process and an index
  file, decided with Erik — which is step 6b, measured on one, two and
  four nodes with every save verified and 1000 stress saves without
  damage. Left open, as later work rather than as part of the
  milestone: the items under "Performance work left for later" in
  [Distributed meshes](CODE.md#distributed-meshes) — the H200 re-measurement
  of the staged regrid with the buffer pool, `interpolate!` at 32 ranks
  under Open MPI, compression at the members under `io = :node`, the
  pool's own rules, and what only many more ranks will show.)* Curve partitioning, distributed ghost exchange (for
  every centering, and the interface restriction with it, since both are
  transfers over the same schedule machinery), distributed regridding,
  and the `Allreduce` inside `mesh_mapreduce` (the planned global
  reduction under [Parallelism](CODE.md#parallelism)), the one place a
  communicator appears in a reduction. *(Amended 2026-10-01: the
  reduction is an `allgather` of per-rank partials folded in rank
  order, not an `Allreduce`, and parallel checkpoints are part of M7;
  both are under [Distributed meshes](CODE.md#distributed-meshes), which
  specifies the milestone. Interpolation routing is added with them.)*
  *Accept:* results match serial to roundoff — bit-identical for
  everything but floating-point sums, as [Parallelism](CODE.md#parallelism)
  states; weak-scaling smoke test; then MPI+GPU with CUDA-aware MPI. In
  steps, each ending green and committed, with what it measured recorded
  here and in the commit body. Every step runs the full suite at one
  thread and at eight, with the thread-independence digests byte for
  byte, and from step 3 on the MPI tests with it:
  - **Step 0 — specification.** *(Done, 2026-10-01.)*
    [Distributed meshes](CODE.md#distributed-meshes), after two feasibility
    checks recorded there: the stock HDF5_jll is a parallel build and
    works under `mpiexec` with MPICH_jll on Julia 1.11 and MPIABI_jll
    on 1.13, and an `mpiexec -n 3` subprocess costs about a serial
    workload and a quarter.
  - **Step 1 — local blocks, no messages.** `communicator.jl`, the
    forest's `comm` field and keyword, the split helper shared with
    `threadchunks`, and `blockrange`. Every block-index site becomes
    local: allocation, `blockkey` and the coordinate and fill origins in
    `storage.jl`; `block_origins` and `block_spacings`; the schedule's
    block count and `BoundaryPlan`; the block-count checks in
    `ghosts.jl` and `interfaces.jl`; `combine_blocks` and the volume
    loop in `state.jl`; `flag_blocks`, `regrid!`, the scratch forest and
    `firing_boxes` in `regrid.jl`; and `interpolate.jl`. *Accept:* the
    whole suite passes unchanged. New in-process tests, through a
    test-only `PartitionCommunicator(rank, size)` that answers rank and
    size and sends nothing, check the partition: the ranges tile
    `1:nleaves` in order and differ in length by at most one, ranks
    beyond `nleaves` are empty, and `blockkey` on every rank names the
    leaf that rank owns. *(Done, 2026-10-01.)* What it settled, and
    where it went beyond the plan:
    - *The split.* `equalsplit(n, p, i)` in `threading.jl`, the closed
      form of `threadchunks`' old loop, is the one helper:
      `threadchunks` returns its parts, and `blockrange(forest)` is part
      `commrank + 1` of `commsize`. The test compares it against the old
      loop for every `n ≤ 40` and `p ≤ 9`, and `threadchunks` against it
      at the suite's thread count.
    - *The keyword.* `Forest(…; comm = nothing)`, and
      `communicator(nothing)` is the `SerialCommunicator`, so the default
      is spelled the same way the MPI case will be. A `Communicator`
      subtype lacking a verb is refused at that verb by name, through a
      fallback method on the abstract type, rather than with a
      `MethodError` inside a reduction; that is what lets the test-only
      communicator answer rank and size alone. The serial `isend` and
      `irecv` refuse any peer, since a serial rank has none, and the
      serial `waitall` accepts only an empty list.
    - *The geometry per local block.* `block_origins(forest)` and
      `block_spacings(forest)` take the forest, not a field set, and are
      per local block through `blockrange`, so every kernel that reads
      them is unchanged. Tree queries — `nleaves`, `find_leaf`,
      `neighbor_keys`, `locate_point` — stay global, and `flag_blocks`
      walks the local range and passes the local index.
    - *The schedules build their local part* (amended: the plan had them
      untouched until step 2). `GhostSchedule` and `InterfaceSchedule`
      walk the rank's own targets in global leaf indices and then keep
      the transfers with both ends on the rank, shifted to local
      indices, together with the boundary regions of the rank's blocks.
      That is step 2's *local* class already; the test checks it against
      the serial schedule restricted to each rank's range, mirrored
      transfers and three levels included, over 2 and 3 fake ranks.
    - *What refuses a distributed forest until its step*: `fill_ghosts!`
      and `restrict_interfaces!` (step 3), `regrid!` (step 4),
      `interpolate` (step 5) and `save_checkpoint` (step 6), each with an
      `ArgumentError` naming the step; a reduction is refused by the
      missing `allgather` of a communicator that lacks one.
    - *The reduction is already written* (amended: the plan put it in
      step 3). `combine_blocks` gathers `(hasvalue, partial)` per rank
      and folds the ranks that have a value, in rank order, as
      "Reductions" above specifies — but at one rank it returns its own
      fold without calling `allgather`, so the serial value is unchanged
      by construction and a serial reduction keeps accepting a
      non-`isbits` partial, which `allgather` refuses. The multi-rank
      fold is first exercised by step 3's workload.
    - *Empty ranks.* `launch_by_owner!` skips an empty `ndrange` on a
      device too, `firing_boxes` returns an empty vector, and the
      `AllVariables` fill returns before checking its callback at a
      block that does not exist.
    - *Docs.* The `docs/src/api/distributed.md` page that step 9 was to
      add exists now, with `communicator`, `blockrange` and the internal
      verbs, since Documenter refuses a docstring that is on no page.
    - *Suite cost.* 98818 tests in 4m44 at one thread and 98870 in 4m51
      at eight; the difference from M9a's 93686 and 93738 is exactly
      `partition_tests.jl`'s 5132, so no existing test moved. The docs
      build.
  - **Step 2 — the distributed schedule.** The candidate remote targets,
    the three classes, the sorted layouts, the stages, and the
    packed-buffer accessors. *Accept,* in process, over 1–5 fake ranks,
    in `D = 1, 2, 3`, with periodic, reflecting and outer faces, every
    centering, three levels and the interface schedule:
    - the union over ranks of the local, send and recv transfers
      equals the serial schedule's transfer set exactly;
    - rank `r`'s send layout to `s` equals `s`'s receive layout from
      `r`;
    - every target is written exactly once;
    - a pack-then-unpack round trip, with every rank's buffers wired
      directly in one process, reproduces the serial `fill_ghosts!`
      bitwise, in `Float64`, `Float32` and `Float32x2`, including an
      odd variable that is zero at a reflecting wall (the `−0` case).

    *(Done, 2026-10-01.)* What it settled, and where it went beyond the
    plan:
    - *The data structures.* `GhostSchedule` keeps `phase1`, `phase2`
      and `levels`, which now hold the transfers *local* to the rank,
      and gains `stages`, a vector of `ExchangeStage`s in tag order:
      phase 1, then one per phase-2 target level. A stage holds its
      `tag`, its local groups and a `remote` part, which is `nothing`
      when the stage has no messages on this rank. Serially every stage
      is `nothing`-remote and its local groups *are* the phase (the same
      vector). `InterfaceSchedule` gains `stages` the same way, one per
      face dimension. A `RemoteStage` holds, per direction, the peers
      ascending with their segment lengths in points; one `LayoutEntry`
      per buffer slot (peer, `GroupKey`, global target and source,
      offset and size in points), kept on the host; the pack and unpack
      groups; the slot offsets on the backend; and the buffers. A
      `GroupKey` has an explicit total order (`keyorder`: kind ranked,
      then direction, offset, level, mirror state), so a layout never
      depends on `Dict` order.
    - *The tags*: phase 1 is 1, the level-`ℓ` stage `2 + ℓ`, interface
      dimension `d` is `40 + d`, and 50 is reserved for the regrid.
      They ascend in the order the stages run.
    - *The classification.* `split_received!` splits the transfers
      found for the rank's own targets into local ones, which are
      shifted to local indices, and received ones, kept global.
      `sent_transfers` runs the builder's own search (`block_sources!`
      or `interface_sources!`) for every candidate remote target,
      `remote_neighbors` in `forest.jl`, and keeps those with a local
      source. `leafowner` inverts the split in `O(1)`, through
      `equalsplit_part` beside `equalsplit`. `remote_stage` builds one
      stage's messages. It takes the target and source owners and
      ranges separately, so that step 4's regrid stage — targets in the
      new partition, sources in the old — is a call of it, and is not
      built here.
    - *Packs and unpacks.* A pack is the serial group's stencils with
      every target range moved to start at 1, `targetblocks` the slots,
      `sourceblocks` the local sources, sorted by (source, slot), and
      no parity column. An unpack is a width-1, weight-1 group from the
      slot into the serial target box, sorted by (target, slot), with
      the parity column. On the CPU, `run_phase!` bisects
      `sourceblocks` when the destination is a packed buffer, through
      `ownerblocks` and `ownercount`; the device path is the per-group
      one, unchanged.
    - *The driver.* `run_stage!` runs the five steps through the
      communicator verbs. `exchange_ghosts!` and `exchange_interfaces!`
      are the bodies of `fill_ghosts!` and `restrict_interfaces!` after
      their checks, and a serial fill now goes through them. The two
      public functions still refuse a distributed forest, so step 3
      removes the refusal and adds the MPI methods of the verbs.
      `run_stage!` takes the forest rather than its communicator: the
      `comm` field is abstractly typed, and passing it made every stage
      of a serial fill a run-time dispatch of 48 bytes (measured, then
      removed).
    - *Tests*, in `test/exchange_tests.jl`. They cover 1–5 simulated
      ranks (and `nleaves + 1` in 1D, which leaves a rank empty), `D =
      1, 2, 3`, periodic, outer and reflecting faces, `faces_forest`'s
      three levels, every centering, both operator families, and the
      interface schedule over every centering with a face dimension.
      They check the candidates against the serial schedule's readers.
      They check the union of the local transfers and the matched
      sent and received halves against the serial set, per stage, with
      every slot consistent with its layout entry. They check both
      ends' layouts entry by entry and the per-stage write counts
      against the serial ones, at most one write per point. They run
      the bitwise lockstep round trip, the boundary hook between the
      stages included: `Float64` over every centering, `Float32` and
      `Float32x2` over a subset, and the interface restriction in
      `Float64` and `Float32x2`. Finally the staged driver itself runs
      over an in-process mailbox communicator, one task per rank, in
      `D = 2, 3` at 3 and 5 ranks, for the ghosts and the interfaces,
      bitwise against serial. `gpu_tests.jl` runs the lockstep round
      trip on every backend; on Metal (Float32) it passes, with the
      rest of that file.
    - *Serial cost* (`bench/ghosts.jl` at its defaults: `D = 3`,
      `N = 8`, 4³ roots, 10 variables, order 4; best of 400 fills and 40
      builds, HEAD before and after, alternated). The fill is unchanged
      at one thread: 2.71–2.78 ms against 2.71–2.73 ms on the uniform
      mesh, 11.8–14.5 ms against 12.0–15.0 ms on the two-level one, with
      identical allocations (10912 and 97536 bytes). At four threads
      the uniform fill measured 0.51–0.52 ms against 0.64–0.65 ms; the
      cause was not traced. The schedule build is within noise,
      0.40–0.43 ms against 0.41 ms and 3.0–3.3 ms against 3.0–3.2 ms.
      It allocates 2.8 % more on the uniform mesh (389 KB against 379 KB)
      and 3.1 % more on the two-level one (4.65 MB against 4.51 MB),
      nearly all of it the per-key stencil memo below.
    - *Distributed build cost* (one thread, `D = 3`, `N = 8`, `G = 2`,
      order 4, the bench's two-level periodic mesh, slowest rank of `P`
      fake ranks). At 120 leaves the serial build is 3.4 ms and a rank's
      is 3.6, 3.1 and 2.6 ms at `P = 2`, 4 and 8. At 960 leaves (8³
      roots) the serial build is 9.7 ms and a rank's 11.0, 9.2 and
      7.3 ms. So at these sizes a rank's build costs about the serial
      one, not `1/P` of it. A profile of one of the eight ranks at 960
      leaves puts a third of the time in the search for the sent
      transfers and another third in building the remote stages. At
      120 blocks a rank, a 3D halo is about as many blocks as the
      rank's own, so that is the `O(local + halo)` the spec predicts,
      not a defect. It is a regrid-frequency cost, about 1,300–2,100
      sent transfers a rank here. The host stencils are memoized per
      group key, which the stage builder asks for again (10 % of the
      rank build).
    - *What was not done.* The regrid's stage, which is step 4, has
      only its builder's interface, as above.
    - *Suite cost.* 108338 tests at one thread, in 5m29 and 5m51 over
      two runs, and 108390 at eight, in 5m35 and 5m54. The increase over
      step 1's 98818 and 98870 is exactly the 9506 tests of
      `exchange_tests.jl` and the 14 of the CPU entry of the new
      `gpu_tests.jl` testset (7380 of the 9506 check the owner inverse),
      so no existing test moved. The thread-independence digests are
      unchanged. The new file takes about 50 s standalone, almost all of
      it compilation of the `Float32` and `Float32x2` kernels and of the
      3D centerings; that is most of the 45–65 s the suite grew by, and
      what to trim first if the suite has to shrink. The docs build.
  - **Step 3 — the MPI extension and the exchange.** `TreeAMRMPIExt`,
    the staged `fill_ghosts!` and `restrict_interfaces!`, the
    `combine_blocks` allgather, and the forest digest check; MPI in
    `[weakdeps]` and `[extensions]`, and in `test/Project.toml`. A new
    `test/mpi_workload.jl`, a standalone script like
    `thread_workload.jl`, prints on rank 0 digests of the leaves and of
    the state gathered in curve order, the integer and max reductions
    exactly, and the sums to `%.17g`. A new `test/mpi_tests.jl` runs it
    under `MPI.mpiexec()` at `-n 2` and `-n 3`. *Accept:* against a
    serial run, every line byte-identical except the sum lines, which
    agree to roundoff, over the vertex and cell waves, Burgers with the
    fixup, a reflecting box, three levels, and a rank with no blocks;
    the digest check refuses a forest mutated on one rank only, on
    every rank; and what the subprocesses add to the suite is measured,
    with the rank counts trimmed if it is large.

    *(Done, 2026-10-01.)* What it settled, and where it went beyond the
    plan:
    - *The extension.* `ext/TreeAMRMPIExt.jl` defines `MPICommunicator`
      (the duplicate, with its rank and size read once) and one method
      per verb, each a single MPI.jl call: `MPI.Allgather` of the
      `isbits` value, `Allgatherv!` after a gather of the lengths,
      `Alltoallv!` after an `Alltoall` of the counts, `Isend`, `Irecv!`
      and `Waitall`. `communicator(::MPI.Comm)` refuses MPI not
      initialized (or finalized), `COMM_NULL` and a thread level below
      `THREAD_SERIALIZED`, each saying what to do; the duplicate and its
      cache are as amended under "The communicator layer". A message
      buffer must be an `Array` or a `UnitRange` view of one, which
      MPI.jl passes as a pointer and a count: the exchange's per-peer
      segments are exactly such views, and anything else is refused
      rather than sent as a derived datatype. The fill and the
      interface restriction lose their refusals and run through
      `run_stage!` unchanged from step 2; the reduction needed nothing,
      since step 1 had written it.
    - *The digest*, in `forest.jl` (`ForestDigest`, `agree_on_forest`,
      `digest_verdict`, `collective_checks`), as amended under "Every
      forest mutation is collective": a fold over every leaf, the brick,
      the layout, and a refusal flag, so that a refusal on some ranks is
      raised on all. `GhostSchedule` and `InterfaceSchedule` run their
      argument checks through `collective_checks`; `regrid!` will in
      step 4. The in-process fakes of steps 1 and 2 answer the digest
      gather alone, by replication — their ranks are copies of one
      forest — so they still refuse every other verb they lack.
    - *The workload.* `test/mpi_workload.jl` prints, on rank 0, lines
      that do not depend on the rank count: per case the leaf count, the
      maximum level and a digest of the leaves; the serial transfer
      count, as the sum over ranks of local and received transfers, and
      whether the totals sent and received agree; digests, gathered to
      every rank in block order, of the working arrays *with their
      ghosts* after a fill, of the state after the steps, and of the
      working arrays after a last fill; and the reductions — a count,
      `linf`, `min`, a `max` of negative data and a weighted `max` from a
      non-neutral `init` exactly, the norm and the mass on `sum` lines.
      The cases: the cell-centered wave in 1D on two periodic leaves,
      which leaves a rank empty at `-n 3`, and on three levels against
      outer faces; the vertex-centered wave in 2D on three levels with
      the hook; the cell-centered wave in 3D, periodic, three levels; a
      reflecting box in 2D, vertex-centered with walls at both ends
      (the derived wall plane) and cell-centered with low walls, the
      first variable odd across x₁; Burgers in 2D on three levels with
      the fixup, the fluxes digested after it and mass conservation
      asserted; and every centering through one fill and, where a
      dimension is vertex-like, one interface restriction — cell,
      vertex and both faces in 2D, vertex, a face and an edge in 3D —
      over pseudo-random data that is a function of the global leaf and
      the stored index, so that no stencil reproduces it by accident
      and the injection at a vertex-like face is not a no-op. Lines
      starting with `#` depend on the rank count and are checked on
      their own: the refusals, the duplicate cache, `alltoallv` and
      `allgatherv` with empty contributions, and the negative control.
      Without the argument `mpi` the forests are serial.
    - *The test.* `test/mpi_tests.jl` runs the serial reference in
      process (the script in a module of its own, printing into a
      buffer), then `MPI.mpiexec()` at `-n 2` and `-n 3`, one thread a
      rank, with `Base.julia_cmd()` and the active project, under a
      deadline, and compares: every line byte for byte except the `sum`
      lines, within `rtol = 1e-12`. It checks the comparison itself on
      the serial output (a flipped digest character is caught, a sum
      moved by `10⁻⁹` is caught, one moved by three ulps is not). The
      negative control rewrites one rank's received ghosts from its last
      receive buffer with one value moved by an ulp, and asserts that
      the gathered digest changes. The refusals are a `refine!` on rank
      1 only (`GhostSchedule`) and on rank 0 only
      (`InterfaceSchedule`), other operators on rank 1, and an argument
      only rank 1's checks refuse; each is raised on every rank, and the
      test asserts the reasons. In process, the verdict is tested on
      digests of real forests, and a forest over `COMM_WORLD` in a
      process without `MPI.Init` is refused.
    - *The launcher's environment.* `MPI.mpiexec()` returns a `Cmd`
      carrying an environment — the library paths of the MPI binary —
      which interpolating it into a larger command drops. The test
      launches `setenv(cmd, mpiexec().env)`.
    - *What was measured.* At `-n 2`, `-n 3` and `-n 4` with one thread
      a rank, and at `-n 3` with two, every line agrees with the serial
      run byte for byte except the `sum` lines, which differ in the last
      one or two digits of 17 where they differ at all (`l2`, `mass`;
      Burgers' mass 16 against 15.999999999999998); at `-n 1` the output
      is the serial output exactly. Each `mpiexec` run of the workload
      takes 27–29 s of wall clock at any of these rank counts, and the
      serial run 25 s, nearly all of it compilation. Inside the suite
      `mpi_tests.jl` takes 58.4 s at one thread and 58.9 s at eight
      (timed around its `include`): the serial reference in process,
      which reuses the suite's compiled kernels, and the two `mpiexec`
      runs. That is the minute "What an MPI test costs" predicted, so the
      rank counts were not trimmed.
    - *Julia 1.11.* In the manifest-free copy, Julia 1.11.9 resolves
      MPI.jl 0.20.27 with MPICH_jll (its global environment's preference),
      against MPIABI_jll on 1.13.1 here, where the global v1.13
      `LocalPreferences.toml` selects it; `Pkg.test` copies the merged
      preferences of the load path into its sandbox (Pkg's
      `Operations.jl`, read, not measured), so the suite's ranks run the
      same binary as its `MPI.mpiexec()` either way. `mpi_tests.jl` alone
      passes there (32 tests, 1m04), and so does the whole suite, 108376
      tests in 5m08.
    - *Suite cost.* 108376 tests at one thread, in 6m10 and 6m00 over
      two runs, and 108428 at eight, in 6m01. The increase over step 2's
      108338 and 108390 is 38: the 32 of `mpi_tests.jl` and the 16 of the
      in-process verdict test, less a net 10 in the refusal assertions
      steps 1 and 2 made of `fill_ghosts!` and `restrict_interfaces!`
      over a distributed forest (11 removed, and one added: a fill over
      a communicator that answers rank and size alone now stops at
      `irecv`, by name). The thread-independence digests are
      unchanged. The docs build.
  - **Step 4 — the distributed regrid.** The flag gather, the transfer
    stage with the repartitioning, and `adapt_to_initial_data!`.
    *Accept:* the tracked pulse and the Burgers shock through regrid
    cycles in the workload, with leaves and state byte-identical to
    serial and mass conserved to roundoff across ranks; a regrid that
    migrates blocks between ranks, and one that coarsens a block whose
    children had different owners.

    *(Done, 2026-10-01.)* What it settled, and where it went beyond the
    plan (the design decisions are recorded under "Regridding" in
    [Distributed meshes](CODE.md#distributed-meshes)):
    - *The driver.* `regrid!` runs its checks through
      `collective_checks`, gathers the canonical marks with one
      `allgatherv`, completes them replicated, and per field set fills
      the old mesh's ghosts (the distributed fill), zero-fills the new
      local array and runs the regrid stage through `run_stage!` from
      the old array into the new one, waiting for its sends before the
      next field set; then `rebuild_leaves!`. `fs => nothing`
      reallocates to the new local count, `transfer = false` moves
      nothing, and "nothing changed" returns `false` on every rank,
      since every rank decides it from the same gathered marks. The
      step-1 refusal is gone; `adapt_to_initial_data!`, `firing_boxes`
      and `total_mass` needed no change.
    - *The workload.* `test/mpi_workload.jl` gains the tracked pulse (a
      right-moving Gaussian, vertex-centered, outer faces with the hook,
      flagged through `firing_boxes` with a buffer, three regrids with
      RK4 steps between), Burgers' shock through three regrids with the
      fixup (conservative operators, the fluxes `=> nothing`; mass
      conserved across each regrid and the run, and on `sum` lines),
      `adapt_to_initial_data!` from a single leaf with the host callback
      and with a `firing_boxes` flag vector (two of three ranks start
      empty at `-n 3`), and a case that refines the first blocks of a
      uniform mesh and coarsens them back, and refines three of four
      roots and coarsens them back, over three field sets at once (cell,
      `nvars = 2`, `G = 2`, order 4; vertex, `nvars = 1`, `G = 1`,
      order 2; a face, `nvars = 3`, `G = 2`, order 4), then a regrid
      that changes nothing. The second half runs again in `Float32` and
      `Float32x2` over the cell-centered set, so both types cross MPI in
      the regrid stage and the exchange. After each regrid the leaves
      and every moved field set's array, ghosts zero, are digested
      before any fill, so the transfer itself is compared bit for bit.
      `#` lines count the blocks that moved up and down the ranks and
      the coarsened blocks whose children had more than one owner, and
      the test asserts at each rank count that both directions and the
      straddling case occur. Four more refusals: a bad flag box on rank
      1, a flag vector of the wrong length on rank 0, another `buffer`
      on rank 1, and a forest refined on rank 1, each refused on every
      rank, the forest untouched by the first three.
    - *In process*, `test/regrid_exchange_tests.jl`. The lockstep test
      builds the regrid stage of every simulated rank, packs from its
      slice of the old array, delivers every segment, runs the local
      groups and unpacks, and requires the result bit for bit equal to
      the serial `regrid!` on every rank's new blocks; the union of the
      local and received transfers equal to the serial transfer set;
      both ends' layouts entry for entry; and every sent transfer naming
      its source's old owner and its target's new one. It covers `D =
      1, 2, 3`, every centering, the periodic, outer and reflecting
      faces of `exchange_tests.jl`, PointValue and Conservative, 1–5
      ranks and one more than the leaves in 1D (empty ranks), and, in
      3D, 7 ranks, which is the first count at which a coarsened group
      of that mesh straddles a rank boundary; `Float32` and `Float32x2`
      over a 2D subset. Then `regrid!` and `adapt_to_initial_data!`
      themselves run with one task per rank over a communicator whose
      collectives are rendezvous between the tasks and whose messages
      go through step 2's mailbox: two field sets and a flux `=> nothing`
      with mixed bare and boxed flags and a buffer, in 2D and 3D at 3
      and 5 ranks, bitwise against serial, and `transfer = false`; both
      criterion forms from a single leaf at 3 ranks, with the serial
      passes and data; and the refusals.
    - *Measured.* The workload at `-n 2`, `3` and `4` with one thread a
      rank, and at `-n 3` with two, prints the serial lines byte for
      byte except the `sum` lines, which differ in the last one or two
      of 17 digits where they differ (`l2`; Burgers' mass 16 against
      15.999999999999998 and 16.000000000000004); 39–42 s of wall clock
      per run, against 27–29 s in step 3. Blocks moved up and down at
      every rank count (the uniform mesh: 3, 6 and 5 up on the refine,
      as many down on the coarsen, at 2, 3 and 4 ranks), and 1, 2 and
      2 coarsened blocks had children of more than one owner.
    - *Serial cost* (a scratch script, best of 15: `D = 3`, `N = 16`,
      the 4³-root mesh of `bench/threads.jl` with its middle refined, a
      field set of 2 variables, `G = 2`, order 4, and a face-centered
      flux `=> nothing`, refining a slab of 128 blocks and coarsening it
      back; HEAD before and after, alternated). At one thread the
      refine took 37.1–38.4 ms before and 37.2–38.3 ms after, the
      coarsening 23.2–23.7 against 23.4–23.7; at four threads the
      refine 12.6–13.2 ms against 12.7–14.3 and the coarsening 7.4–7.9
      against 7.5–7.9. On a host-heavier mesh (`N = 6`, 8³ roots, 1856
      leaves after the refine) 26.3–27.0 ms against 26.4–27.2 and
      28.2–28.3 against 28.0–30.7. A regrid allocates 0.1–0.8 % more
      (38.55 MB against 38.50, 34.86 against 34.57): the marks and the
      layout hash. `bench/ghosts.jl`'s fill is unchanged, 2.57–2.59 ms
      against 2.57–2.58 and 11.45–11.46 against 11.48, with 16 and 32
      bytes less allocated per fill.
    - *Julia 1.11.* In the manifest-free copy, Julia 1.11.9 passes
      `partition_tests.jl`, `exchange_tests.jl`,
      `regrid_exchange_tests.jl`, `regrid_tests.jl` and `mpi_tests.jl`
      (2m38 together); the whole suite was not run there.
    - *Suite cost.* 108827 tests at one thread in 6m57 (7m02 in a
      second run, timed by file) and 108879 at eight in 6m57: 451 more
      than step 3 at each — the 430 of `regrid_exchange_tests.jl`, 22
      more in `mpi_tests.jl`, and one fewer in `partition_tests.jl`,
      whose two regrid refusals became one. `mpi_tests.jl` now takes
      96.6 s inside the suite, against step 3's 58.4 s, and
      `regrid_exchange_tests.jl` 12.4 s: about 50 s more in all. The
      `Float32x2` and `Float32` workload cases cost about 2 s each per
      run and the three-field-set case the most compilation; those are
      what to trim first. The thread-independence digests are
      unchanged. The docs build.
  - **Step 5 — interpolation routing.** *Accept:* an interpolation line
    in the workload, bit-identical to serial; a rank that passes no
    points; and an outside point refused on every rank with the same
    reason. *(Amended in step 5: every rank refuses together, but a rank
    that passed an outside point names its own, and the others name the
    first rank's; see "Point interpolation" in
    [Distributed meshes](CODE.md#distributed-meshes).)*

    *(Done, 2026-10-01.)* What it settled, and where it went beyond the
    plan (the design decisions are recorded under "Point interpolation"
    in [Distributed meshes](CODE.md#distributed-meshes)):
    - *The driver.* `interpolate!` over a distributed forest goes to
      `interpolate_distributed!` in `interpolate.jl`: the serial
      argument checks, factored into `check_interpolation`, run inside
      one agreed gather together with the cheap forest check, a hash of
      the arguments that must agree and the rank's first outside point;
      then the host location, the route by a stable counting sort and
      `alltoallv`, the kernel over the received points through
      `launch_interpolation!` — the serial launch, factored out, with
      the block offset — and the return of the values, and of the flags
      when there is a region, into the caller's order. `interpolate`
      itself defers a refusal of `derivs` to `interpolate!` over a
      distributed forest, so that it too is agreed. The step-1 refusal
      is gone; `refuse_distributed` now serves only the checkpoint.
    - *In process*, `test/interpolate_exchange_tests.jl`, over
      `regrid_exchange_tests.jl`'s rendezvous communicator, which gains
      an `alltoallv`. Every simulated rank queries an uneven slice of
      one point list — rank 1 none — and must reproduce its part of the
      serial `interpolate` bit for bit: value and gradient of two
      variables in reverse order with an excluded ball, the value alone
      of every variable without a region, and `interpolate!` into
      caller-supplied outputs from points given as vectors. The points
      run beyond periodic dimensions and reflecting walls, sit on every
      leaf's lower corner (so on every rank boundary) and on the
      domain's corners, over random data in every stored point. The
      cases are `D = 1` with a reflecting wall at 2 and 3 ranks and
      periodic at `nleaves + 2` ranks (two of them without blocks);
      `D = 2` reflecting at both ends and periodic, vertex-centered, at
      3 ranks, outer and cell-centered at 5, and a face-centered
      `Float32` set at 3; `D = 3` with a reflecting, an outer and a
      periodic dimension at 4. The refusals at 3 ranks: an outside
      point on rank 1 (its message and the others'), outside points on
      ranks 0 and 2 with rank 1 passing none, `derivs` only rank 0's
      checks refuse, `vars` and `exclude` that differ on one rank, and
      a forest refined on one rank.
    - *The workload.* `test/mpi_workload.jl` gains a 2D case, periodic
      in x₁, reflecting below in x₂ and outer above, three levels and an
      odd variable, over pseudo-random data with the ghosts filled:
      every rank asks for its own uneven slice (rank 1 none) of 301
      points running half a period and half a domain beyond the faces,
      and rank 0 digests the gathered answers, which are then in
      global order — value and gradient of two variables with an
      excluded ellipse and its flags in `Float64`, the value alone in
      `Float64` and `Float32x2`. A `#` line refuses an outside point on
      rank 1, and `mpi_tests.jl` asserts it is refused on every rank
      with rank 0 naming rank 1's point.
    - *Measured.* The workload at `-n 2`, `3` and `4`, one thread a
      rank, prints the serial lines byte for byte except the `sum`
      lines, which differ in the last one or two of 17 digits where they
      differ, as in step 4; the five interpolation lines are
      byte-identical at every rank count. 44–47 s of wall clock per
      run, against 39–42 s in step 4, the serial run 38 s. On Metal, a
      scratch script found the device path bitwise equal to the serial
      Metal call (the device bullet under "Point interpolation" in
      [Distributed meshes](CODE.md#distributed-meshes)); it is not in the suite.
    - *Serial cost* (`bench/interpolate.jl` with `N = 8`, 4³ roots and
      176 leaves, 20 variables, value and gradient with an excluded
      ball, best of 200 calls; HEAD before and after, alternated, four
      runs each). At one thread the 496-point batch took 0.353–0.368 ms
      before and 0.363–0.370 ms after, 4960 points 3.61–3.66 ms against
      3.64–3.71 ms; at four threads 0.109–0.114 ms against
      0.110–0.114 ms and 0.981–0.998 ms against 0.979–0.992 ms. That is
      within the run-to-run spread. A call allocates 32 bytes more at
      one thread (10320 against 10288) and 96 more at four (13232
      against 13136), the block offset in the kernel's arguments.
    - *Julia 1.11.* In the manifest-free copy, Julia 1.11.9 passes `interpolate_tests.jl`, `partition_tests.jl`,
      `exchange_tests.jl`, `regrid_exchange_tests.jl`,
      `interpolate_exchange_tests.jl` and `mpi_tests.jl` (3m06
      together); the whole suite was not run there.
    - *Suite cost.* 109038 tests at one thread in 7m49 and 109090 at
      eight in 8m09: 211 more than step 4 at each — the 204 of
      `interpolate_exchange_tests.jl` and 7 more in `mpi_tests.jl`;
      `partition_tests.jl`'s interpolation refusal became a refusal by
      verb, one test for one. The thread-independence digests are
      unchanged. The docs build. The step-4 tree, run the same day on
      the same machine, took 7m02 at one thread, so the suite grew by
      about 47 s; of that the new tests account for about 24 s when run
      standalone — `interpolate_exchange_tests.jl` 13.5 s, nearly all of
      it compilation, and `mpi_tests.jl` 125 s against the step-4 tree's
      114 s — and the rest was not separated from the run-to-run spread.
      The `Float32` and 3D cases of the new file are what to trim first.
  - **Step 6 — parallel checkpoints.** `TreeAMRHDF5MPIExt` and the hooks
    in `TreeAMRHDF5Ext`. *Accept:* save at `-n 3`, then load at `-n 2`,
    at `-n 1` and serially, each continuation byte-identical to the
    uninterrupted run; a serial file loaded at `-n 3`; a rank with no
    blocks; plain data that differ between ranks refused on every rank;
    `MPI_File_sync` confirmed under the collective flush; and
    `bench/checkpoint.jl` run under MPI on Symmetry, with the shared
    file's throughput recorded on its parallel file system — the
    benchmark "Parallel I/O and M7" asked for. The per-process files
    are revisited only if the shared file does not hold up.

    *(Done, 2026-10-01; measured on Symmetry on 2026-10-02, on one node
    and then on two and four, where the shared file lost data until
    ROMIO's read-modify-write was turned off, which with its rate led to
    the decision to replace it; see the last items.)*
    What it settled, and where it went beyond the
    plan (the design decisions are recorded under "Parallel checkpoints"
    in [Distributed meshes](CODE.md#distributed-meshes)):
    - *The code.* `ext/TreeAMRHDF5MPIExt.jl` (`[extensions]`
      `TreeAMRHDF5MPIExt = ["HDF5", "MPI"]`) opens the shared file;
      `TreeAMRHDF5Ext` gains the `Access` hooks (`open_file`,
      `write_whole`, `write_slab` / `read_slab`, `put_value`,
      `agree_values`, `flush_ranks`, `publish`), the agreement
      (`agreed`), the plain-data walk (`plain_hash`) and the
      fixed-length string arrays; `src/` gains the stubs `librarycomm`
      and `open_parallel_file`, `load_checkpoint`'s `comm` keyword, and
      the docstrings' collective contract. `refuse_distributed` is gone,
      its last caller with it.
    - *The serial file is unchanged but for `nranks`.* A scratch script
      wrote the same checkpoint — two field sets, `Float64` with parity
      and a `Float32x2` vertex set, a reflecting face, every kind of
      plain data and a do-block `write_plain` — with HEAD before the step
      and after it, unfiltered and with `Shuffle` + `Deflate(1)`; `h5dump`
      of the two files differs in `created` and the new `nranks = 1`
      only, and `h5dump -p` also in the storage offsets, which the 8-byte
      dataset shifts.
    - *The workload.* `test/mpi_workload.jl` gains `checkpoint_case`:
      the tracked pulse as a chunked driver (RK4 steps, the flags and a
      regrid per chunk), run uninterrupted for three chunks, then saved
      after the first — the bare `name => fs` form, plain data with a
      Rational and an array of strings including an empty one —
      unfiltered and with `Shuffle` + `Deflate(1)`, dropped, loaded at
      the same rank count and continued; the mesh refines again after
      the save (39 leaves, then 87). Its lines must be the serial
      run's, and the continued digests the uninterrupted run's. A 1D
      forest of two leaves is saved and loaded too, which at three ranks
      leaves one rank without blocks both times. `checkpoint_cross` then
      loads every file the earlier runs wrote at another rank count, at
      this one and, under MPI, a second time over `MPI.COMM_SELF`, on
      `#` lines. `mpi_tests.jl` runs the serial reference, `-n 3` and
      `-n 2` (in that order now) over one `TREEAMR_CHECKPOINT_DIR`, then
      the serial loads in process: so the serial file loads at 3 ranks
      and at one; the 3-rank files at 2, at one inside the 2-rank job
      (a one-rank MPI communicator — what a separate `mpiexec -n 1`
      would test, without a third launch) and serially; the 2-rank files
      serially. Every load reproduces the saved digests and every
      continuation the uninterrupted ones. The refusals, at every rank
      count: plain data that differ between ranks; an `application` only
      rank 1 refuses; filters that differ on rank 1; a `write_plain` in
      the do-block of a value that differs, after which the earlier file
      is intact and no partial file is left; a load whose `fieldsets`
      differ on rank 1; a load of a missing file, which rank 0 alone
      looks for. Each is raised on every rank.
    - *In process*: `checkpoint_tests.jl` passes unchanged but for two
      deliberate assertions, `nranks == 1` and a file without `nranks`
      reading as 1; `partition_tests.jl`'s save over the test-only
      communicator now stops at its missing `allgather`, by name, like
      the interpolation.
    - *Measured by hand.* The workload at `-n 2`, `3` and `4`, one thread
      a rank, prints the serial lines byte for byte except the `sum`
      lines, which agree to roundoff, as in step 5; every cross load at
      every count reproduces the digests. 53–57 s of wall clock per run,
      against 44–47 s in step 5, and the serial run 44 s, against 38;
      most of the difference is compiling HDF5.jl's paths in each rank.
      `mpi_tests.jl` alone takes 2m34, against step 5's 125 s.
    - *Throughput, locally only* (`bench/checkpoint.jl`, now runnable
      under `mpiexec` with the argument `mpi`; the development laptop of
      "Throughput and filters", its internal SSD, one thread a rank,
      MPICH_jll 5.0.2, the same day and the same in-use conditions).
      GB/s of state, aggregate over the ranks, the slowest rank's time;
      `-n 1` is the serial path over a one-rank communicator:

      | data | filter | serial | `-n 1` | `-n 2` | `-n 4` |
      |---|---|---|---|---|---|
      | blast, save | none | 7.49 | 7.50 | 6.66 | 6.90 |
      | blast, sync | none | 4.58 | 4.66 | 4.52 | 4.47 |
      | blast, load | none | 1.24 | 1.28 | 2.28 | 3.89 |
      | blast, save | `Shuffle` + `Deflate(1)` | 0.34 | 0.34 | 0.67 | 0.92 |
      | blast, load | `Shuffle` + `Deflate(1)` | 0.51 | 0.51 | 0.96 | 1.57 |
      | pulse, save | none | 5.66 | 7.46 | 6.51 | 4.55 |
      | pulse, load | none | 1.20 | 1.21 | 2.03 | 3.09 |
      | pulse, save | `Shuffle` + `Deflate(1)` | 0.11 | 0.11 | 0.21 | 0.38 |
      | pulse, save | bitshuffle + LZ4 | 0.62 | 0.62 | 1.12 | 1.80 |

      So on one SSD the unfiltered save stays at the page cache's rate
      and the flush at the drive's whatever the rank count, while what
      is per rank — compression, the load's allocation, first touch and
      `scatter!` — divides among the ranks: the filtered save 2.7 times
      faster at 4 ranks, the unfiltered load 3.1 times. This is the
      point "Compression is serial" made, that under M7 a filter
      parallelizes. File sizes are the serial ones (90.0 MB for blast
      with Deflate). H5Zzstd and H5Zlz4 were not in the environment, so
      their rows are missing; H5Zbitshuffle was, from the default
      environment. One run each; the M9a table varied by 15–60 % run to
      run on this machine. These are not the parallel file system's
      numbers, which are the point of the measurement.
    - *`MPI_File_sync`* is confirmed by reading libhdf5 2.2.0's and
      MPICH 5.0's sources (the chain is under "Parallel checkpoints"),
      not by tracing a run: the call is made, but no test here can see
      a write reach stable storage, and macOS's `fsync` does not.
    - *Symmetry, one node only* (measured 2026-10-02, job 567854 on
      cn106, AMD EPYC 7543, 64 cores, 8 NUMA domains; Julia 1.13.1,
      MPICH_jll 5.0.2 through `srun --mpi=pmi2`, HDF5_jll's MPICH build
      of libhdf5 2.2.0 with `HDF5.has_parallel()`; the files on BeeGFS
      under `/mnt/beegfs/eschnetter/claude`; `bench/symmetry_checkpoint_mpi.sh`
      as amended in the step's script commit, `TREEAMR_BENCH_REPS = 3`,
      `64 / P` threads a rank, ranks in blocks so that 8 are one per
      domain). GB/s of state, aggregate, the slowest rank's time, save
      (`sync = false`) / sync / load; the default mesh, 3296 blocks,
      216 MB of `pulse` and 540 MB of `blast`; `-n 1` is the serial
      path over a one-rank communicator:

      | data | filter | `-n 1` | `-n 2` | `-n 4` | `-n 8` |
      |---|---|---|---|---|---|
      | blast | none | 1.53 / 1.60 / 1.52 | 1.56 / 1.26 / 2.82 | 1.44 / 0.96 / 4.03 | 1.37 / 0.84 / 4.56 |
      | blast | `Shuffle` + `Deflate(1)` | 0.22 / 0.22 / 0.42 | 0.40 / 0.38 / 0.70 | 0.52 / 0.52 / 1.40 | 0.81 / 0.77 / 2.51 |
      | blast | shuffle + zstd(1) | 0.64 / 0.64 / 0.70 | 0.89 / 0.85 / 1.02 | 1.18 / 1.01 / 2.50 | 1.46 / 1.28 / 3.83 |
      | blast | bitshuffle + zstd(1) | 0.51 / 0.51 / 0.68 | 0.77 / 0.74 / 1.28 | 1.01 / 0.96 / 2.41 | 1.15 / 1.06 / 3.65 |
      | pulse | none | 1.26 / 1.34 / 1.20 | 1.35 / 1.11 / 2.31 | 1.34 / 0.90 / 2.36 | 1.15 / 0.77 / 3.27 |
      | pulse | `Shuffle` + `Deflate(1)` | 0.07 / 0.07 / 0.19 | 0.12 / 0.12 / 0.45 | 0.19 / 0.18 / 0.74 | 0.25 / 0.23 / 1.33 |
      | pulse | shuffle + zstd(1) | 0.30 / 0.30 / 0.42 | 0.35 / 0.34 / 1.05 | 0.42 / 0.36 / 1.79 | 0.42 / 0.34 / 2.43 |

      File sizes are the serial ones (blast 89.9 MB with Deflate, 87.9
      with zstd(1); pulse 161–164 MB). The mesh with 6³ → 12³ roots has
      12648 blocks (the refinement follows a surface, so 3.8 times the
      blocks, not 8; 829 MB of pulse and 2.07 GB of blast): at `-n 1`
      pulse unfiltered 1.25 / 1.48 / 1.35, blast zstd(1) 0.62 / 0.63 /
      0.69; at `-n 2` pulse unfiltered 1.48 / 1.32 / 2.55, blast
      unfiltered 1.48 / 1.13 / 2.96 — the default mesh's rates, so the
      table is not a small-file effect. What it shows:
      1. **An unfiltered save from one node is 1.2–1.6 GB/s at every
         rank count**, and the flush costs more with more ranks (blast
         sync 1.60 → 0.84 GB/s from 1 to 8), every rank's
         `MPI_File_sync` being a BeeGFS client round trip. One node's
         client, or the servers, set that rate; which, only the
         multi-node run can say.
      2. **A filter parallelizes**, as "Compression is serial"
         predicted: blast with zstd(1) saves at 1.46 GB/s at 8 ranks,
         2.3 times its one-rank rate and about the unfiltered rate,
         for a file 6.1 times smaller; Deflate 3.7 times faster. Pulse,
         whose data compress to 1.3 only, gains less (zstd(1) 1.4
         times).
      3. **The load scales** (blast unfiltered 1.52 → 4.56 GB/s), but it
         reads a file the node just wrote, so this is the client's
         cache and the per-rank allocation and `scatter!`, not BeeGFS's
         read rate.
      4. Collective metadata reads were not needed at these counts.

      The log of 567854 was copied later and is complete; the larger
      mesh at `-n 4` and `-n 8`, which the table above lacked, is pulse
      unfiltered 1.28 / 0.94 / 3.41 and 1.43 / 0.89 / 4.24, blast
      unfiltered 1.57 / 1.08 / 4.82 and 1.63 / 0.90 / 5.64.
    - **The multi-node run lost data** (job 567855, 2026-10-02: cn092–095,
      8 ranks a node, `TREEAMR_CKPT_ONENODE = 0`). Every setting at 2
      nodes on both meshes and at 4 nodes on the default one, and at 4
      nodes on the larger mesh through shuffle + zstd(3), loaded back; then a load of blast with
      shuffle + LZ4 on the larger mesh was refused on every rank by the
      forest: leaves 5538 and 5539 "out of curve order", the second a
      key with coordinates `(0, 0, 0)`. The last file was still on
      BeeGFS and was read serially on another node (job 567907,
      `bench/checkpoint_inspect.jl`): `root`, `level` and all 63240
      chunks of `data` were intact, and in `coords` exactly the 395
      rows of rank 14 (on cn093) were zero, bytes [160993, 165733) of
      the file. Every reader agreeing, the damage was in the file, not
      in a read. `bench/checkpoint_layout.jl` showed the trigger: HDF5
      had put the first 9 chunks of `data` (rank 0's first two blocks)
      at [6672, 8110), in free space before the leaf columns at
      [31309, 246325), and the rest from 250501 on, so rank 0's file
      view for its chunks spanned the columns. ROMIO reported its
      generic driver (`romio_filesystem_type` "UFS"), `romio_cb_write`
      and `romio_ds_write` "automatic", and the BeeGFS client
      `tuneFileCacheType = buffered` (512 KiB a file),
      `tuneUseGlobalFileLocks = false`, `tuneRemoteFSync = true`; the
      file was striped over 4 targets on 2 servers in 512 KiB chunks.
      The mechanism this points to is under "Parallel checkpoints" in
      [Distributed meshes](CODE.md#distributed-meshes); here is what tested it.
    - *The reproducers* (`bench/checkpoint_stress.jl`, run by
      `bench/symmetry_checkpoint_stress.sh`; four nodes, 32 ranks,
      MPICH_jll 5.0.2, files on BeeGFS unless marked; a save is damaged
      when either of two serial readers on different nodes finds a row
      that is not what was written). The 12648-leaf partition of the
      failing run, at 4³ cells a block:

      | layer | case | damaged | jobs |
      |---|---|---|---|
      | `save_checkpoint`, Shuffle + Deflate(1) | as in 0e71c75 | 12 / 200; 13 / 200 with `sync` | 567917 (and 567915) |
      | | `romio_ds_write` off (hint file) | 0 / 200 | 567917 |
      | | `romio_ds_write` and `romio_cb_write` off | 0 / 200 | 567917 |
      | | with the fix (the hints in the code) | 0 / 1000 | 567930 |
      | `save_checkpoint`, unfiltered | as in 0e71c75 | 0 / 200; 0 / 200 with `sync` | 567915 |
      | | with the fix | 0 / 300 | 567930 |
      | HDF5 alone, contiguous hyperslabs | defaults | 0 / 200 | 567915 |
      | MPI-IO, the checkpoint's pattern, independent | defaults | 1 / 200; 3 / 2000 | 567917, 567930 |
      | | data sieving off | 0 / 200; 0 / 2000 | 567917, 567930 |
      | MPI-IO, the same, collective | defaults (falls back to independent) | 0 / 200; 0 / 200 with sync-barrier-sync | 567917 |
      | | collective buffering forced on | 151 / 200; 176 / 200 | 567917, 567930 |
      | | the same, data sieving off | 147 / 200 | 567917 |
      | | both off | 0 / 200 | 567930 |
      | MPI-IO, adjacent unaligned ranges | `write_at_all`; `write_at` | 0 / 200; 0 / 200 | 567915, 567917 |
      | POSIX `pwrite`, adjacent unaligned ranges | — | 0 / 200 | 567915 |
      | POSIX, a rank's write read by the next rank after a barrier | — | unseen 5 / 300, always across nodes; file after close intact | 567958 |
      | NFS `/home`: MPI-IO pattern, independent; collective buffering on | defaults | 0 / 1000; 0 / 200 | 567959 |
      | NFS: MPI-IO adjacent ranges; POSIX `pwrite`s | — | 0 / 200; 98 / 200, whole pages | 567959 |

      Under data sieving the loss was always one or more whole slabs
      of ranks on cn093–cn095 (31 damaged saves, ranks 9 to 30), never
      of ranks 1–7, which share rank 0's node; under collective buffering,
      whole aggregator file domains. Under the old rate, 0 damaged in
      1000 has a probability of about e⁻⁶⁰. The collective MPI-IO case
      with defaults saw no damage either way, so it says nothing about
      sync-barrier-sync. What was not done: a trace of individual
      writes, a cross-node `fcntl` lock test, a run with
      `tuneUseGlobalFileLocks = true` (root only), and any Open MPI run
      — HDF5_jll's Open MPI build failed to load HPC-X's library (job
      567937), and the pure MPI-IO runs under OMPIO were cancelled when
      the shared file was dropped.
    - *Measured with the fix* (job 567938, cn092–095, the same day,
      `TREEAMR_BENCH_REPS = 3`; every save now checked by a load, 8 a
      setting, all of which passed): GB/s save / sync / load, as above.

      | data | filter | 2 nodes, 16 ranks | 4 nodes, 32 ranks |
      |---|---|---|---|
      | blast | none | 1.69 / 0.92 / 5.45 | 1.72 / 0.93 / 6.10 |
      | blast | `Shuffle` + `Deflate(1)` | 0.76 / 0.74 / 2.94 | 1.18 / 1.05 / 3.94 |
      | blast | shuffle + zstd(1) | 1.29 / 1.16 / 4.27 | 1.79 / 1.57 / 4.76 |
      | blast | bitshuffle + zstd(1) | 1.22 / 1.03 / 4.28 | 1.68 / 1.34 / 4.68 |
      | pulse | none | 1.33 / 0.81 / 2.84 | 1.38 / 0.81 / 3.00 |
      | pulse | `Shuffle` + `Deflate(1)` | 0.38 / 0.35 / 1.62 | 0.56 / 0.48 / 1.85 |
      | pulse | shuffle + zstd(1) | 0.64 / 0.49 / 2.56 | 0.89 / 0.62 / 2.43 |

      The larger mesh: at 2 nodes pulse unfiltered 2.00 / 0.88 / 5.13,
      blast unfiltered 1.85 / 1.13 / 7.90, blast zstd(1) 1.26 / 1.06 /
      5.21; at 4 nodes 1.72 / 1.05 / 5.49, 1.98 / 0.95 / 9.18 and 1.95 /
      1.58 / 8.23. One node with the fix (job 567939, which overlapped
      the cost measurement below on the same file system, on cn112): at `-n 8` blast unfiltered
      1.47 / 0.94 / 3.82 and zstd(1) 0.80 / 0.72 / 2.96, against 1.37 /
      0.84 / 4.56 and 1.46 / 1.28 / 3.83 without (567854); `-n 1`, the
      serial path, which the hints do not touch, unchanged (blast
      zstd(1) 0.64).
    - *The hints' cost* (job 567964, 2 nodes, 16 ranks, alternating with
      and without them in a scratch copy, two rounds, at the same time
      as 567939): blast zstd(1) 1.40 and 1.40 GB/s with, 1.88 without;
      shuffle + LZ4 1.37 and 1.40 against 2.08; Deflate(1) 0.95 and 0.91
      against 1.16 and 1.15; blast unfiltered 1.73 and 1.79 against 1.68
      and 1.84; pulse unchanged, unfiltered and filtered. With the
      hints data sieving is replaced by one write a chunk (ROMIO's
      "naive" strided path, `ad_write_str_naive.c`), and blast's chunks
      compress to about 5 KB. Without the hints both rounds were
      refused by the checksums, on every rank — round 1 at
      bitshuffle + LZ4, round 2 at shuffle + zstd(1) — which is the
      checksums catching the original loss in the benchmark itself.
    - *What it says about the shared file.* An unfiltered save is 1.3–2.0
      GB/s at one, two and four nodes alike, so its rate is that of one
      file, presumably its four storage targets, and not of the
      clients; a filter parallelizes up to that rate (blast zstd(1)
      1.95 GB/s at 32 ranks on the larger mesh); a load of a file just
      written reaches 9 GB/s at 32 ranks. Whether the shared file's
      rate grows with nodes past one node's was the question; it does
      not, and with the losses that settles it: **the shared file is to be replaced** by files per I/O
      process (decided 2026-10-02 with Erik; see "Parallel
      checkpoints"). The checksums, the self-checking benchmark and the
      reproducers carry over to the replacement.
    - *Julia 1.11.* In the manifest-free copy, Julia 1.11.9 passes
      `partition_tests.jl`, `checkpoint_tests.jl` and `mpi_tests.jl`
      (2m53 together), the parallel checkpoints and every cross load
      included; the whole suite was not run there.
    - *Suite cost.* 109107 tests at one thread in 8m10 and 109159 at
      eight in 8m02, against step 5's 109038 in 7m49 and 109090 in 8m09:
      69 more at each — 67 in `mpi_tests.jl` (the checkpoint lines, the
      cross loads at each rank count and in process, the refusals, and
      the extension's presence) and the two `nranks` assertions of
      `checkpoint_tests.jl`. `mpi_tests.jl` takes about 28 s more than in
      step 5 standalone (2m34 against 125 s), which is the HDF5 code
      compiled in each `mpiexec` run and the in-process loads; at one
      thread the suite grew by about 20 s. The thread-independence
      digests are unchanged. The docs build.
  - **Step 6b — checkpoints without parallel I/O.** The design under
    "Checkpoints without parallel I/O" in
    [Distributed meshes](CODE.md#distributed-meshes), decided 2026-10-02 with
    Erik, replacing step 6's shared file: I/O groups and the `io`
    keyword, part files and an index (format version 2, the reader
    reading 1 and 2), the verbs `commnodes` and `bcast`, and the removal
    of `TreeAMRHDF5MPIExt`. *Accept:* serially, the single file with its
    inline part round-trips as before, and version-1 files written by
    the old writer (fixtures committed under `test/fixtures/`) still
    load; under MPI, saves at `-n 3` with `io = :all`, `io = 1` (or
    `:node` on one node) and an `io` between, loaded at `-n 2`, at one
    rank and serially, each continuation byte-identical, and the
    version-1 fixtures loaded at every rank count; refused on every
    rank: a part from another save, a block damaged in a part, a missing
    part; orphans removed and nothing else; an I/O process failing
    mid-save, after which the previous checkpoint loads and no new part
    is left; and no file opened by more than one process, by a test hook
    that records every open. Then `bench/checkpoint.jl` under MPI with
    `io = :node` and `io = :all` on one, two and four nodes of Symmetry,
    on BeeGFS, every save verified, compared with step 6's shared file;
    and the stress reproducer's `save_checkpoint` modes on four nodes,
    hundreds of verified saves, with no damage.

    *(Done, 2026-10-02.)* What it settled (the design decisions made
    while implementing are under "Checkpoints without parallel I/O" in
    [Distributed meshes](CODE.md#distributed-meshes)):
    - *The code.* `ext/TreeAMRHDF5MPIExt.jl` and its `[extensions]` entry
      are gone, with `open_parallel_file`, `librarycomm` and the hints;
      `src/communicator.jl` gains `bcast` and `commnodes`, each with a
      serial method and an MPI one; `TreeAMRHDF5Ext` replaces the
      `Access` hooks with the I/O plan (`io_plan`, `groupblocks`), the
      gathering (`send_blocks`, `write_blocks!`), the index
      (`write_index!`), the cleanup (`previous_parts`, `remove_stale`),
      the image (`share_index`, `index_image`) and the scattering
      (`part_readers`, `open_part`, `read_blocks!`), with `agree_errors`
      after every step that runs on some ranks only.
    - *The tests.* `checkpoint_tests.jl` checks the single version-2
      file (its part inside the index, the part table, the save id), a
      damaged block, a block whose checksum was recomputed with it
      (refused by the index's checksum of the part's checksums), the
      required checksums, an I/O process failing after its first write
      (a test hook, `FAIL_PART`), the NUL refusal, and two version-1
      fixtures written by the step-6 writer (`test/fixtures/`, 42 KB
      together; generated without an active project, so that they hold
      no environment texts). `mpi_workload.jl` saves the chunked pulse
      run with `io = :all`, `io = 2` and `:node` (one part on one node),
      with messages cut at 4 KiB by the hook `MAX_MESSAGE`, so that a
      rank's blocks travel in several; continues from each at the same
      rank count; loads the version-1 fixtures, on lines that must be
      the serial run's; and refuses on every rank a block damaged in
      the last part, a part from another save copied over one of this
      save's, and a missing part. It checks that a save removes an
      orphan and the previous save's parts and nothing else, that an
      I/O process failing mid-save fails the save on every rank and
      leaves the previous checkpoint loadable with no new part and no
      partial index, and that no file is opened by two processes in a
      save with two I/O groups or in a load (a hook, `OPEN_LOG`,
      records every open on every rank). `mpi_tests.jl` loads every
      file at the other rank counts, at one rank and serially, as
      before, now for the three files, and follows the external links
      of the three-rank `io = :all` index into its parts with HDF5.jl,
      as a tool would.
    - *Checked by hand.* TreeAMR 0.1.4, from the registry, refuses a
      version-2 file with its format-version refusal, saying it was
      written by a newer TreeAMR. Julia 1.11.9, in the manifest-free
      copy, passes `partition_tests.jl`, `checkpoint_tests.jl` and
      `mpi_tests.jl`, 5899 tests in 2m48.
    - *Suite cost.* 110606 tests at one thread in 6m32 and 110658 at
      eight in 6m28, against 110525 in 7m16 at one thread at 67c9153 the
      same day: 81 more, in `checkpoint_tests.jl` (593 tests, 1m08 on
      its own), `mpi_tests.jl` (173, 1m07 on its own) and
      `partition_tests.jl`. The thread-independence digests are
      unchanged. The docs build.
    - *Measured on Symmetry* (2026-10-02: AMD EPYC 7543 nodes, 8 ranks a
      node at 8 threads, one per NUMA domain; Julia 1.13.1, MPICH_jll
      5.0.2 through `srun --mpi=pmi2`, libhdf5 2.2.0 used serially; files
      on BeeGFS, then 91 % full; `bench/symmetry_checkpoint_mpi.sh`,
      `TREEAMR_BENCH_REPS = 3`, every save verified by a load). GB/s of
      state, save (`sync = false`) / sync / load, aggregate, the slowest
      rank's time; the default mesh, 3296 blocks, 216 MB of `pulse` and
      540 MB of `blast`; the parts in parentheses. `:all` is from jobs
      568075 (two and four nodes, cn095 and cn102–104) and 568077 (one
      node, cn084), `:node` from their repetition after the amendment
      to the gathering, 568119 (cn107) and 568120 (cn093–096); the last
      column is step 6's shared file on four nodes, with the hints
      (567938):

      | data | filter | 1 node, `:node` (1) | 1 node, `:all` (8) | 2 nodes, `:node` (2) | 2 nodes, `:all` (16) | 4 nodes, `:node` (4) | 4 nodes, `:all` (32) | shared, 4 nodes |
      |---|---|---|---|---|---|---|---|---|
      | blast | none | 0.77 / 0.71 / 0.99 | 2.45 / 4.16 / 4.64 | 1.28 / 1.34 / 1.58 | 2.55 / 2.59 / 6.78 | 2.22 / 2.17 / 3.18 | 2.70 / 2.37 / 8.24 | 1.72 / 0.93 / 6.10 |
      | blast | `Shuffle` + `Deflate(1)` | 0.20 / 0.20 / 0.39 | 0.94 / 0.94 / 1.94 | 0.32 / 0.32 / 0.73 | 1.45 / 1.46 / 3.66 | 0.57 / 0.57 / 1.26 | 1.94 / 1.92 / 4.99 | 1.18 / 1.05 / 3.94 |
      | blast | shuffle + zstd(1) | 0.49 / 0.48 / 0.59 | 2.96 / 2.88 / 2.77 | 0.72 / 0.73 / 1.07 | 3.49 / 3.60 / 5.36 | 1.45 / 1.46 / 2.00 | 4.50 / 4.32 / 7.46 | 1.79 / 1.57 / 4.76 |
      | blast | bitshuffle + zstd(1) | 0.39 / 0.39 / 0.53 | 2.40 / 2.42 / 2.65 | 0.60 / 0.60 / 1.00 | 2.92 / 2.92 / 5.15 | 1.23 / 1.21 / 1.81 | 3.93 / 3.80 / 6.95 | 1.68 / 1.34 / 4.68 |
      | pulse | none | 0.71 / 0.67 / 0.78 | 1.72 / 2.13 / 3.11 | 1.18 / 1.16 / 1.08 | 2.07 / 1.63 / 4.33 | 1.76 / 1.76 / 2.29 | 1.62 / 2.08 / 4.33 | 1.38 / 0.81 / 3.00 |
      | pulse | `Shuffle` + `Deflate(1)` | 0.06 / 0.06 / 0.19 | 0.38 / 0.38 / 0.99 | 0.12 / 0.12 / 0.36 | 0.46 / 0.45 / 1.98 | 0.24 / 0.24 / 0.63 | 0.55 / 0.55 / 2.94 | 0.56 / 0.48 / 1.85 |
      | pulse | shuffle + zstd(1) | 0.25 / 0.25 / 0.35 | 1.53 / 1.57 / 1.80 | 0.45 / 0.46 / 0.66 | 1.40 / 1.45 / 3.14 | 0.83 / 0.85 / 1.07 | 1.51 / 1.44 / 3.95 | 0.89 / 0.62 / 2.43 |

      The larger mesh (12648 blocks, 829 MB of pulse and 2.07 GB of
      blast), blast unfiltered: 1.37 / 1.35 / 1.69 and 3.47 / 3.06 /
      9.07 at two nodes with `:node` and `:all`, 2.01 / 2.02 / 3.66 and
      2.92 / 2.99 / 12.46 at four, against the shared file's 1.85 / 1.13
      / 7.90 and 1.98 / 0.95 / 9.18; blast with zstd(1) 0.76 / 0.75 /
      0.99 and 4.20 / 4.14 / 5.88 at two, 1.19 / 1.19 / 1.82 and 5.60 /
      5.25 / 10.60 at four, against 1.26 / 1.06 / 5.21 and 1.95 / 1.58 /
      8.23; pulse unfiltered 1.13 / 1.15 / 1.63 and 3.17 / 3.02 / 6.35 at
      two, 2.24 / 2.38 / 3.11 and 2.70 / 2.57 / 8.02 at four. On one
      node the shared file had saved blast at 1.47 / 0.94 / 3.82 and
      with zstd(1) at 0.80 / 0.72 / 2.96 (567939, 8 ranks). What it
      shows:
      1. **A part per rank (`io = :all`) is the fastest setting
         measured, everywhere.** Unfiltered it saves at 1.2–1.9 times
         the shared file's rate, and its flush to stable storage costs
         nothing measurable (sync ≈ save, where the shared file's
         per-rank `MPI_File_sync` cost 40–55 % of the rate); a filter
         parallelizes over the ranks (blast with zstd(1) at 4.50 GB/s on
         four nodes, 5.60 on the larger mesh, 2.5 and 2.9 times the
         shared file); and the load reaches 4–12 GB/s. The unfiltered
         save does not grow from two nodes to four (2.55 → 2.70 GB/s,
         3.47 → 2.92 on the larger mesh), so at about 3 GB/s it is the
         file system's rate for these writes, not the clients'.
      2. **A part per node (`io = :node`, the default) grows with the
         nodes** — blast unfiltered 0.77, 1.28 and 2.22 GB/s on one, two
         and four nodes — at 0.5–0.8 GB/s per I/O process. On one node
         that is half the shared file's rate; on four, it is above it
         unfiltered (2.22 against 1.72, and 2.17 against 0.93 synced)
         and below it filtered (1.45 against 1.79 with zstd(1)), since
         one process per node runs the node's compression, serially (see
         "Compression where the data are" under "Performance work left
         for later"). A load with one part per node is read by one rank
         per node, 0.8–3.7 GB/s.
      3. **The amendment to the gathering made no measurable
         difference** (568119/568120 against 568075/568077, the `:node`
         runs of the same jobs: blast unfiltered 0.77 against 0.80 on
         one node, 1.28 against 1.36 on two, 2.22 against 2.76 on four,
         inside this file system's run-to-run spread). It is kept for the
         memory it bounds — two 64 MiB buffers on an I/O process instead
         of two the size of a member's share — but the guess that
         motivated it was wrong. What is consistent with the numbers,
         and not traced: MPICH makes no progress on a posted receive
         while the process is inside HDF5 (it has no asynchronous
         progress by default), so the transfer from the members —
         2.7–2.8 GB/s for 1–64 MiB between two ranks of one node,
         `pingpong` job 568132 — and the write add up rather than
         overlap. A write task on another thread while the calling task
         waits in MPI, or MPICH's asynchronous progress, would test it.
      4. **Every save was verified**, by a load that compared the leaves
         and the state bit for bit on every rank and verified every
         checksum: none failed, against both rounds of step 6's
         measurement without the hints.
    - *The stress reproducer on four nodes* (job 568076, cn093–096, 32
      ranks, the 12648-leaf partition of step 6's failure at `4³` cells
      a block, every save loaded serially and compared by a reader on
      cn093 and then one on cn096): shuffle + `Deflate(1)` with `io =
      :node`, 400 saves; the same with `io = :all` and `sync = true`, 300
      saves; unfiltered with `:node`, 300 saves: **0 damaged in 1000**,
      in 10m30. Step 6's shared file lost 12 of 200 filtered saves of
      this mesh (567917); at that rate 0 in the 700 filtered saves here
      has a probability of about e⁻⁴³.
    - *What was not done.* An Open MPI run (nothing in the package needs
      MPI-IO any more, so its OMPIO question is moot for checkpoints);
      a cold-cache load; more than four nodes, where the metadata cost
      of `:all`'s file per rank is the open question; and a trace of
      where an I/O process's time goes.
  - **Step 7 — weak-scaling smoke test.** `bench/mpi.jl` holds the
    blocks per rank fixed and times the RHS, the ghost fill, a regrid
    and the norm; `bench/symmetry_mpi.sh` runs one rank per NUMA domain
    at eight threads, on one, two and four nodes, with the system MPI
    through MPIPreferences. *Accept:* the table recorded here, with
    what limits it named, the replicated regrid bookkeeping and the
    overlap of the exchange with the local groups among them.

    *(Done, 2026-10-02: built and run locally, then on Symmetry at up to
    four nodes, 32 ranks; the table and what limits it are the
    "Symmetry" items below.)* What it settled:
    - *The benchmark.* `bench/mpi.jl` (under `mpiexec` with the
      argument `mpi`, in the test environment) builds a mesh of `TILES`
      identical tiles of `ROOTS^D` roots stacked along `x_D`, periodic,
      `TILES` the rank count unless set. The roots are numbered with
      `x_D` slowest and every tile has the same leaves, so the
      equal-count split gives rank `r` exactly tile `r`: the blocks per
      rank are fixed by construction, and the halo per rank is constant
      from three ranks on. Two tiles: *two-level*, the leaves with `x₁`
      in the lower half and `x_D` in the upper half of the tile refined
      once (176 blocks at `ROOTS = 4` in 3D), so a coarse-fine face
      crosses every rank boundary and phase 1, the prolongation stage
      and the interface restriction all carry messages; and *uniform*
      (64 blocks), copies only. Timed in synchronized windows — an
      `MPI.Barrier`, the call, the slowest rank's time by `allgather` —
      as the minimum and the median over the repetitions: the wave RHS
      (`scatter!` → `fill_ghosts!` → `map_blocks!`), the fill alone and
      its three parts run separately through the internals (the stages'
      local groups, the packs, the unpacks), `scatter!`, the norm, a
      `mesh_mapreduce` max, `restrict_interfaces!` on a set
      face-centered along `x_D`, `interpolate!` of 1000 points a rank
      spread over the whole domain, the two schedule builds, a regrid
      that refines the lowest layer of roots of tile 0 — the start of
      the curve, so every later rank's range shifts and blocks migrate
      — and one that coarsens it back, and the triad. `#` lines give per
      rank, as min/mean/max, the messages, bytes, transfers and peers of
      a fill and of an interface restriction (read from the stages),
      the blocks a regrid made a rank take from another, and ns per cell
      of the whole job. `TREEAMR_BENCH_BACKEND` and
      `TREEAMR_BENCH_DEVICEAWARE` choose a device and its message path,
      `TREEAMR_BENCH_TILES` the mesh of a `P`-rank run for a serial
      control, `TREEAMR_BENCH_LABEL` the column name. The tab-separated
      lines carry the minimum *and* the median, so `bench/scan.sh`'s
      awk does not read them; `bench/mpitable.awk` is the matching
      parser (efficiency against the first run, then both times) and
      `bench/mpiscan.sh P…` launches each count through
      `MPI.mpiexec()` and prints the table.
    - *Laptop smoke run, not a scaling result* (Apple M3 Pro, 6
      performance and 6 efficiency cores, one memory system; MPIABI_jll
      through the global preference; `D = 3`, `N = 16`, `ROOTS = 4`, 2
      variables, `G = 2`, order 4, Float64, 10 windows; `bench/mpiscan.sh
      1 2 4`, one thread a rank). Minimum ms, two-level mesh, with the
      weak-scaling efficiency `t(1)/t(P)`:

      | phase | 1 rank | 2 ranks | 4 ranks | eff. 2 | eff. 4 |
      |---|---|---|---|---|---|
      | rhs | 16.65 | 20.12 | 22.56 | 0.83 | 0.74 |
      | fill_ghosts | 10.22 | 14.00 | 16.38 | 0.73 | 0.62 |
      | — its local groups | 9.91 | 11.43 | 14.16 | | |
      | — its packs | – | 1.63 | 1.68 | | |
      | — its unpacks | – | 0.29 | 0.30 | | |
      | scatter | 2.56 | 2.61 | 2.69 | 0.98 | 0.95 |
      | norm | 6.15 | 6.25 | 6.46 | 0.98 | 0.95 |
      | interfaces | 0.025 | 0.046 | 0.073 | | |
      | interpolate (1000 pts/rank) | 0.148 | 0.272 | 0.396 | 0.54 | 0.37 |
      | ghost_schedule | 3.82 | 6.30 | 6.57 | 0.61 | 0.58 |
      | interface_schedule | 0.13 | 1.23 | 1.35 | | |
      | regrid, refine | 46.0 | 57.4 | 65.5 | 0.80 | 0.70 |
      | regrid, coarsen | 30.4 | 45.5 | 44.7 | 0.67 | 0.68 |
      | triad reference | 0.61 | 1.22 | 2.20 | 0.50 | 0.28 |

      A fill sends, per rank, 2 messages at 2 ranks and 3 at 4 (phase 1
      to both neighbours, the prolongation stage to one), 717 KB each way
      in both cases, 560 transfers sent and 560 received against 4224
      local (4784 serially); the interface restriction one message of
      32 KB, 32 transfers. The uniform mesh: one stage, 410 KB, 288
      transfers; its rhs 3.26 / 4.25 / 4.56 ms, fill 1.19 / 1.70 / 2.51,
      build 0.40 / 1.20 / 1.26, refine 32.2 / 39.1 / 46.1. The refine
      makes ranks take 0/28/56 blocks from another (min/mean/max) at 2
      ranks and 0/42/84 at 4, the coarsening as many. At two threads a
      rank the two-level rhs is 8.72 / 11.53 / 22.47 ms (efficiency 0.76
      and 0.39) — eight threads on this machine reach its efficiency
      cores, and the window is the slowest rank's.
    - *What limits it here, named.* (1) **Memory bandwidth is shared**:
      the triad's aggregate is about 120 GB/s at any rank count, one
      core nearly saturates it, and so the per-rank triad halves with
      each doubling. Whatever streams memory cannot weak-scale on this
      machine, and the local groups of the fill do not (9.9 → 14.2 ms
      for *fewer* transfers); only the phases bound by one core's
      arithmetic do (`scatter`, the norm, 0.95). That is the reason the
      numbers are not a scaling result. (2) **The sender computes**: the
      packs are 1.6–1.7 ms, about a tenth of the fill. They are the
      halo's copies, restrictions and prolongations, evaluated into the
      send buffer rather than into ghosts, and the unpacks (0.3 ms) are
      the extra pass that copies them into place. (3) **The overlap**: the fill less its local groups, packs
      and unpacks is 0.7 ms at 2 ranks and 0.2 ms at 4, so over shared
      memory almost nothing of the messages is left unhidden behind the
      local groups; between nodes is what Symmetry will show. (4)
      **Per-call collectives on small work**: an interpolation of 1000
      points a rank costs an `allgather` and four `alltoallv`, 0.40 ms
      at 4 ranks against 0.06 ms in one 4-thread process over the same
      4-tile mesh (`TREEAMR_BENCH_TILES=4`); there the rhs and fill were
      within 5 % of the 4-rank run (22.1 against 22.7 ms, 15.9 against
      16.8), the schedule build 3.9 against 6.7 ms, the interface
      schedule 0.14 against 1.35 ms and the refine 48.8 against 65.4 ms.
      The interface schedule's growth is `remote_neighbors`, which
      searches all `3^D − 1` directions of every local leaf (about 1 ms
      here) for a builder that needs only faces, and which each
      schedule build repeats.
    - *Does the schedule build stay flat with `P`?* Yes. Step 2's
      finding — a rank's build costs about the serial one at 120 blocks
      a rank — was strong scaling: the halo is as large as the local
      part, so the build does not shrink with `P`. At a *fixed* number
      of blocks per rank it does not grow either. `bench/replicated.jl`
      simulates rank `P÷2` of `P` in one process, over a communicator
      that answers the digest gather by replication, hands `regrid!` the
      global marks and makes every message a no-op, over this tile mesh
      (176 blocks a rank, `N = 16`); best of 3–5, ms, at one thread and
      at four:

      | leaves (`P`) | 1408 (8) | 11264 (64) | 90112 (512) | 180224 (1024) |
      |---|---|---|---|---|
      | digest, fold over every leaf | 0.024 | 0.15 | 1.14 | 2.27 |
      | `GhostSchedule` on the rank, 1 thread | 6.3 | 6.7 | 8.1 | 9.1 |
      | the same, 4 threads | 4.3 | 4.4 | 5.6 | 6.8 |
      | `remote_neighbors`, 1 thread | 1.04 | 1.19 | 1.29 | 1.34 |
      | `complete_marks`, the slab, no buffer | 0.025 | 0.13 | 1.01 | 1.90 |
      | `balance!` alone | 0.005 | 0.033 | 0.26 | 0.52 |
      | `regrid_sources`, 1 thread | 0.17 | 1.27 | 12.1 | 29.0 |
      | the same, 4 threads | 0.17 | 1.01 | 8.7 | 19.4 |
      | `split_regrid` | 0.015 | 0.026 | 0.11 | 0.21 |
      | `complete_marks`, every block a `(Keep, box)` source, buffer 4, 1 thread | 8.2 | 74 | 672 | 1407 |
      | the same, 4 threads | 2.3 | 21 | 204 | 436 |
      | `regrid!` on the rank, refine, 1 thread | 21.7 | 21.9 | 51.7 | 67.2 |
      | `regrid!` on the rank, refine, 4 threads | 11.4 | 12.7 | 17.7 | 44.0 |
      | marks gathered per rank and regrid | 0.05 MB | 0.36 MB | 2.9 MB | 5.8 MB |

      Over 128 times the leaves the rank's build grows by 2.8 ms at one
      thread, 2.2 ms of it the digest, the rest the `log n` of the
      searches; so it is weak-scaling-flat, and the digest is the only
      `O(nleaves)` part of it (13 ns a leaf, single-threaded, folded up
      to three times per generation: `regrid!`, each `GhostSchedule`,
      each `InterfaceSchedule`). The `regrid!` times are noisy, the
      garbage collector's share included; a profile of one rank at 90112
      leaves (one thread, 20 regrids, 29 ms each) put 38 % in
      `regrid_sources`, 25 % in the fill before the transfer, 22 % in
      allocating and zeroing the new array (local, first touch), 7 % in
      `complete_marks` and
      7 % in the transfer stage.
    - *The replicated regrid bookkeeping, and what to do about it*
      (proposed here, and the first two implemented the same day; what
      was done, and measured, is the next item). Two passes become the
      regrid's cost long before the forest's memory does:
      1. **The buffer's recruit search** in `buffered_flags`, about
         5.8–7.8 µs per source leaf at one thread and 1.6–2.4 at four,
         over every source of the whole forest on every rank. With
         every block a source it overtakes the whole local regrid
         between 1408 and 11264 leaves (8.2 and 74 ms against 22) and
         is 13 times it at 90112 (672 against 52); at 32 ranks
         of 176 blocks (four Symmetry nodes) it would be some 35–40 ms
         at one thread, by the 1408- and 11264-leaf points, against a
         local regrid of 11–22 ms — an extrapolation, not measured
         there. The share of sources is the share of blocks whose
         criterion fired (`firing_boxes`), so a run with a wide feature
         pays it. *Remedy:* the recruits of a source are found from the
         tree alone, so each rank can search for its own sources only
         and gather the `(leaf, level)` pairs beside the marks; applying
         them only raises a mark to `Refine` below a level or lifts a
         `Coarsen` at or below one, which does not depend on their
         order, so the result is bit for bit the replicated one, at
         `O(local sources)` per rank and one `allgatherv` of the pairs.
      2. **`regrid_sources`** classifies every new leaf on every rank,
         with a `Dict` of every old leaf and a vector per new one: 12 ms
         at 90112 leaves, 29 ms at 180224, 38 % of a rank's regrid at
         512 ranks. *Remedy:* a rank needs only the new leaves it will
         own and those whose sources it owns now. Refinement and
         coarsening keep the curve order, so the second set is one
         contiguous range of new indices, found by two binary searches
         over the new leaves at the keys of the rank's first and last
         old leaf, and an old leaf is found by `searchsortedfirst`
         instead of the `Dict`: `O(local · log n)`. The layouts are
         sorted explicitly (`stage_layout`), so restricting the list
         changes no message.
      3. Smaller and left as they are: the digest (cache its leaf fold
         per generation if it ever shows; 1.1 ms at 90112 leaves is
         14 % of a build), `complete_marks`' own passes and `balance!`
         (1–2 ms at 10⁵ leaves, replicated in AMReX and Parthenon too),
         and the marks' `allgatherv`, 32 bytes a leaf to every rank,
         which a gather of the marks that are not a bare `Keep` would
         shrink when it matters.
    - *What was done about it* (2026-10-02, after the measurement; the
      results are unchanged, bit for bit):
      1. **The recruits.** `buffered_flags` is now two passes, both
         internal: `buffer_recruits`, the neighbour search over a run of
         sources, which returns `Recruit(leaf, level)` pairs in source
         order, and `apply_recruits!`, the serial rewrite of the marks.
         The public function runs both over every leaf, as before.
         `regrid!` runs `regrid_marks` instead: each rank searches from
         its own sources, reduces its recruits with
         `strongest_recruits`, gathers them in a second `allgatherv`,
         and applies the union to the gathered marks; then the
         completion, which is `complete_marks` after the buffer
         (`completed_leaves`). Serially nothing is gathered and the
         recruits are applied as found, which is `buffered_flags`.
         *Why the order does not matter*, checked against the code
         rather than assumed: the rewrite is two statements per recruit
         `(j, L)` at a leaf of level `l` — a `Coarsen` with `l ≤ L`
         becomes `Keep`, then anything with `l < L` becomes `Refine`.
         `Refine` is never undone, and a `Keep` made from `Coarsen` is
         only ever raised to `Refine`. So a leaf ends as `Refine` if any
         recruit asks it for more than its level, as `Keep` if it was
         `Coarsen` and some recruit asks for its level exactly, and as
         it was otherwise: a function of its own reported mark and of
         the largest level asked of it, whatever the order of the
         recruits and however often one repeats. Recruitment reads the
         *reported* marks, never the rewritten ones, so the search
         itself does not depend on the order either. That is also what
         lets a rank keep, per leaf, only its largest request, and drop
         a request at a leaf already finer, which changes no mark; so
         gathering in global source order, the fallback had the rewrite
         been order-dependent, was not needed. *Why a second gather and
         not the marks' own*: merging the two would need a
         byte-level encoding of a vector of padded structs with its
         per-rank counts, to save one collective whose cost is below
         the marks' gather. Measured over MPI on this laptop (one tile
         a rank, one thread, every block a `(Keep, box)` source, buffer
         4), at 2, 4 and 8 ranks: the recruits' `allgatherv` 0.015,
         0.034 and 0.078 ms with 1600 bytes from a rank, the marks'
         0.021, 0.074 and 0.188 ms with 5632; the whole `regrid_marks`
         0.97, 1.12 and 1.93 ms against the replicated `buffered_flags`
         1.88, 4.11 and 11.8 ms, with the same leaves at every count.
      2. **`regrid_sources`** takes `oldrange` and `newrange` and
         classifies `newrange` and `overlapping_leaves(oldrange)`: the
         new leaves from the one that covers the start of the rank's
         first old leaf (that leaf or an ancestor, at or before it in the
         curve's pre-order, else its first descendant, directly after
         it) through the last one at or before the deepest last
         descendant of its last old leaf. Without the ranges it
         classifies every leaf, as before, which is what the serial
         `regrid!`, `transfer_groups` and the tests use. A plain
         `searchsortedfirst` in place of the `Dict` was *slower* for the
         full classification — 14.1 against 11.6 ms at 90112 leaves,
         30.9 against 29.6 at 180224 — so the serial regrid would have
         paid for the distributed one. The search therefore starts at the
         previous target's sources (`findfrom`: four steps along the
         curve, then a binary search over the rest), since the sources
         of ascending new leaves are non-decreasing old leaves; that
         made the full classification faster than the `Dict`. The
         in-process lockstep test now builds every rank's stage from its
         own classification and checks that `split_regrid` keeps the
         same transfers from it as from the full one.
      3. **The digest's fold is not cached.** A cache per forest and
         generation goes stale whenever the leaves change without
         `rebuild_leaves!`, and nothing prevents that: `forest.leaves`
         is a public `Vector`, and `test/regrid_tests.jl` itself
         empties and refills one at generation 0. The digest exists to
         catch a forest that changed outside the collective contract,
         so it should not trust the generation to say the leaves are
         unchanged. Where to keep the cache is a second problem:
         `Forest` is immutable, and its positional constructor is called
         from `complete_marks`. The saving would be at most 1.1 ms a
         build at 90112 leaves.

      `bench/replicated.jl` (rank `P÷2`, 176 blocks a rank, ms, best of
      3–5) now also times the rank's own buffer and classification.
      Before and after on the same machine, run back to back, a stale
      copy of the tree for the "before":

      | leaves (`P`) | 1408 (8) | 11264 (64) | 90112 (512) | 180224 (1024) |
      |---|---|---|---|---|
      | every block a source, buffer 4: replicated `complete_marks`, 1 thread | 7.6 | 71 | 650 | 1365 |
      | on the rank: `regrid_marks` / with the completion, 1 thread | 1.0 / 1.1 | 1.1 / 1.6 | 1.4 / 5.4 | 1.6 / 9.6 |
      | replicated, 4 threads | 2.3 | 21.7 | 212 | 422 |
      | on the rank, 4 threads | 0.45 / 0.52 | 0.53 / 0.93 | 0.64 / 3.8 | 0.78 / 7.5 |
      | `regrid_sources`, every leaf, `Dict` (before), 1 thread | 0.165 | 1.26 | 11.6 | 29.6 |
      | the same by `findfrom` | 0.134 | 0.99 | 8.1 | 18.1 |
      | the rank's own (what `regrid!` runs) | 0.021 | 0.019 | 0.017 | 0.016 |
      | `regrid!` on the rank, refine / coarsen, 1 thread, before | 21.6 / 22.7 | 22.4 / 23.0 | 33.6 / 42.6 | 73.1 / 68.1 |
      | after | 21.9 / 22.9 | 22.7 / 22.8 | 20.7 / 21.0 | 23.2 / 23.6 |
      | the same, 4 threads, before | 11.1 / 11.0 | 11.4 / 11.7 | 22.5 / 17.4 | 35.7 / 41.4 |
      | after | 11.3 / 9.9 | 9.8 / 11.4 | 17.0 / 9.4 | 15.4 / 11.4 |

      So a rank's regrid no longer grows with the forest here: at
      180224 leaves it costs what it costs at 1408, within the noise
      the four-thread column shows. What remains replicated is the
      completion. It is the 4–8 ms above at 90112–180224 leaves when
      every block is a source, since these marks then refine every
      coarse leaf beside a fine one and `balance!` has a level 2 to
      check; with the slab's marks it is the 0.9–2.0 ms of item 3. A
      recruit gathers as 8 bytes, 0.82 MB a rank at 90112 leaves in
      that case, against 2.9 MB of marks.

      *Tests.* A new in-process testset in
      `test/regrid_exchange_tests.jl` runs `regrid_marks`, the
      completion and `regrid!` itself (one task per simulated rank, over
      the rendezvous communicator) on random forests with random bare and
      boxed flags, `D = 1, 2, 3`, buffer 0–4 and 1–7 ranks, a roots-only
      forest among them so that most ranks are empty, and requires every
      rank's marks and leaves to be the serial `buffered_flags` and
      `complete_marks` ones. Each of four deliberate breakages fails it
      or the lockstep test: skipping the gather, dropping a recruit at a
      leaf of the requested level, and moving either end of
      `overlapping_leaves`. The suite passes at one thread (110511
      tests, 8m08) and at eight (110563, 7m57), and the MPI workload at
      2, 3 and 4 ranks prints the serial lines byte for byte, apart from
      the 20 `sum` lines, which agree to roundoff (11, 11 and 9 of them
      byte for byte).
    - *A device.* `TREEAMR_BENCH_BACKEND=metal TREEAMR_BENCH_N=8
      TREEAMR_BENCH_REPS=3 TREEAMR_BENCH_PROJECT=<env> bench/mpiscan.sh
      1 2` (a scratch environment that develops this checkout and adds
      Metal, MPI and KernelAbstractions) runs in Float32 through the
      staging path at 2 ranks, every phase included; its numbers, two
      ranks sharing one GPU, say only that the path works.
    - *Symmetry* (measured 2026-10-02, job 567847 on cn092–cn095: AMD
      EPYC 7532, the Rome nodes of `amdq`, 64 cores and 8 NUMA domains
      each, ConnectX-6 HDR100 InfiniBand; Julia 1.13.1; HPC-X 2.20's Open
      MPI 4.1.7 over UCX 1.17, `nvhpc-hpcx-cuda12/24.9`, through
      MPIPreferences' system binary). `bench/symmetry_mpi.sh` as amended
      in the same step's script commit: one rank per NUMA domain bound by
      `numactl`, 8 threads, `D = 3`, `ROOTS = 4`, 2 variables, Float64,
      10 windows, the minimum over them. Launching took four fixes to
      the script and none to the package: `amddebugq` takes one node a
      job, so the job ran on `amdq`; SLURM 21.08 ignores
      `--ntasks-per-node` in a step unless `--ntasks` is given;
      MPICH_jll starts under `srun --mpi=pmi2` but runs TCP over IPoIB,
      2.1 GB/s and 40 µs ping-pong between nodes (job 567845), while
      HPC-X runs 12.0 GB/s and 2.2 µs (job 567846) and is not built with
      SLURM's PMI, so it is launched by its own `mpiexec`; and Open MPI
      hands each rank a pseudo-terminal, into which the juliaup launcher
      writes a terminal title, so the ranks run the julia binary itself.
      Minimum ms, two-level mesh (176 blocks a rank), one node at 1–8
      ranks, then 2 and 4 nodes at 8 a node; efficiency `t(1)/t(P)`:

      | `N = 16` | 1 | 2 | 4 | 8 | 16 | 32 | eff. 32 |
      |---|---|---|---|---|---|---|---|
      | rhs | 7.75 | 11.98 | 12.99 | 12.78 | 13.59 | 14.41 | 0.54 |
      | fill_ghosts | 4.37 | 8.40 | 8.86 | 8.87 | 8.93 | 9.64 | 0.45 |
      | — its local groups | 4.33 | 5.18 | 3.90 | 5.29 | 5.31 | 5.55 | |
      | — its packs | – | 2.73 | 2.97 | 2.98 | 2.95 | 2.93 | |
      | — its unpacks | – | 0.51 | 0.78 | 0.80 | 0.79 | 0.80 | |
      | scatter | 1.84 | 1.84 | 1.84 | 1.95 | 1.91 | 1.91 | 0.97 |
      | norm | 2.96 | 2.09 | 2.09 | 2.08 | 3.34 | 3.00 | 0.99 |
      | interfaces | 0.13 | 0.70 | 0.62 | 0.74 | 0.72 | 0.52 | |
      | interpolate (1000 pts/rank) | 0.24 | 0.77 | 0.83 | 0.61 | 0.69 | 10.24 | 0.02 |
      | ghost_schedule | 8.38 | 11.79 | 11.65 | 12.10 | 11.70 | 11.73 | 0.71 |
      | interface_schedule | 0.33 | 1.54 | 1.23 | 1.63 | 1.36 | 1.36 | |
      | regrid, refine | 25.6 | 28.9 | 26.4 | 27.0 | 24.9 | 32.5 | 0.79 |
      | regrid, coarsen | 21.9 | 28.9 | 33.9 | 30.5 | 33.7 | 38.8 | 0.56 |
      | triad reference | 1.70 | 1.74 | 2.13 | 2.18 | 2.26 | 2.15 | 0.79 |

      | `N = 32` | 1 | 2 | 4 | 8 | 16 | 32 | eff. 32 |
      |---|---|---|---|---|---|---|---|
      | rhs | 37.9 | 47.7 | 49.4 | 58.2 | 55.0 | 55.9 | 0.68 |
      | fill_ghosts | 18.7 | 29.2 | 28.6 | 27.7 | 29.8 | 30.1 | 0.62 |
      | — its local groups | 18.7 | 17.0 | 17.0 | 17.0 | 16.9 | 17.1 | |
      | — its packs | – | 8.58 | 8.58 | 8.55 | 8.96 | 9.07 | |
      | — its unpacks | – | 2.04 | 1.73 | 1.77 | 1.99 | 2.09 | |
      | scatter | 8.02 | 8.69 | 8.71 | 9.38 | 9.96 | 11.98 | 0.67 |
      | norm | 15.5 | 15.2 | 15.9 | 16.2 | 16.0 | 16.9 | 0.92 |
      | interpolate | 0.19 | 0.78 | 0.94 | 0.63 | 0.86 | 8.28 | 0.02 |
      | ghost_schedule | 13.2 | 16.0 | 16.4 | 16.2 | 16.2 | 16.3 | 0.81 |
      | regrid, refine | 162 | 174 | 192 | 163 | 154 | 162 | 1.00 |
      | regrid, coarsen | 134 | 172 | 224 | 225 | 217 | 217 | 0.62 |
      | triad reference | 13.3 | 13.6 | 13.8 | 14.5 | 14.4 | 13.8 | 0.96 |

      A fill sends, per rank, 2 messages at 2 ranks and 3 from 4 on
      (716800 bytes each way at `N = 16`, 2.3 MB at 32; 560 transfers
      sent and 560 received against 4224 local); the regrid makes ranks
      take 0/50/108 blocks from another (min/mean/max) at 32 ranks. The
      uniform mesh (64 blocks a rank, one stage): rhs 2.05 / 3.75 / 2.62 /
      3.92 / 3.85 / 3.83 ms at `N = 16` (efficiency 0.53 at 32) and 9.84
      / 13.4 / 15.3 / 16.3 / 16.2 / 16.9 at 32 (0.58). What it shows:
      1. **The step from one rank to two is the whole loss, and the
         network is not in it.** From 2 to 32 ranks, across one, two and
         four nodes, the two-level rhs grows by 20 % at `N = 16` (12.0 →
         14.4 ms) and 17 % at 32 (47.7 → 55.9): efficiency 0.83 and 0.85
         against 2 ranks. The fill less its local groups, packs and
         unpacks — what the messages left unhidden — is −0.2 to 0.4 ms
         at `N = 16` and 0.4 to 2.0 ms at 32 at every count, inside the
         error of subtracting separately measured minima; 2.3 MB over
         UCX at 12 GB/s is 0.2 ms. The overlap does its job, and
         between nodes too.
      2. **The packs are the cost**: 2.7–3.0 ms of an 8.9 ms fill at
         `N = 16`, 8.6–9.1 of 30 at 32, against local groups of 5.3 and
         17.0 ms for 7.5 times as many transfers. So a packed transfer
         costs about 4 times a local one. The likely reason, not
         measured: pack groups run by the owner of the *source* block
         ("Ownership" under "Pack and unpack are transfers"), and the
         sources of a rank's halo are the bottom and top layers of its
         tile, which sit at the two ends of its curve range and so in
         the first and last thread chunks: at 8 threads the packs for
         the rank below run on one thread, those for the rank above on
         about four. The sender-computes rule moves the halo's
         arithmetic to the sender, as designed; what costs is that the
         block-ownership partition then gives it to a few threads. A
         pack split over all threads by transfer, not by owner, would
         trade affinity for balance, which is a design question.
      3. **The schedule build and the regrid are flat from 2 ranks on**,
         as `bench/replicated.jl` predicted: the build 11.7–12.1 ms at
         `N = 16` and 16.0–16.4 at 32 at every count from 2 to 32; the
         refining regrid 25–33 ms and 154–192 ms. The coarsening regrid
         rises from 1 to 4 ranks, by 55 % at `N = 16` and 67 % at 32,
         and is flat after at `N = 32`; at 16 it rises again at 32 ranks
         (not traced).
      4. **`interpolate!` at 32 ranks jumps to 8–10 ms**, from 0.6–0.9
         ms at 2–16 ranks; at 16 ranks (two nodes) its *median* is
         already 9.9 ms. Nothing else in the table does this, and
         MPICH_jll over TCP at 16 ranks takes 2.0 ms (below), so it is
         the collectives — an `allgather` and four `alltoallv` — inside
         this Open MPI at that scale, not the work. A job that repeats
         the 16- and 32-rank runs with HPC-X's HCOLL collectives on and
         off (567858) was queued and its result not collected; the cause
         is open.
      5. **Phases without messages slow by the slowest of 32 ranks**:
         `scatter` 8.0 → 12.0 ms at `N = 32` and the uniform mesh's
         local groups 2.5 → 4.3, while the triad stays at 0.96. The
         window is the slowest rank's.
    - *One node, the same mesh: 8 ranks against one process* (the same
      job; the control is 64 threads over the 8-tile mesh in one
      process). The one process wins the per-evaluation phases. Minimum
      ms, two-level, 8 ranks / one process pinned with first touch
      (`JULIA_EXCLUSIVE=1`) / one process interleaved:

      | | `N = 16` | `N = 32` |
      |---|---|---|
      | rhs | 12.78 / 7.98 / 11.97 | 58.2 / 39.4 / 50.5 |
      | fill_ghosts | 8.87 / 4.78 / 7.82 | 27.7 / 19.8 / 28.2 |
      | ghost_schedule | 12.1 / 16.7 / 17.1 | 16.2 / 23.0 / 19.9 |
      | regrid, refine | 27.0 / 48.1 / 44.3 | 163 / 233 / 245 |
      | regrid, coarsen | 30.5 / 48.9 / 41.4 | 225 / 221 / 218 |

      One pinned process runs the rhs 1.6 times as fast at `N = 16` and
      1.5 times at 32 (the uniform mesh 1.3 and 1.6), because the 8-rank
      run pays the packs and unpacks of item 2 and the one process pays
      nothing for the same halo: its local groups are the 8 ranks' local
      groups plus the halo, at about the same time (4.95 against 5.29
      ms at `N = 16`). That settles what "What one process loses" left
      for this step: the ownership policy recovers inside one process
      everything one rank per domain was expected to, and on one node
      ranks are a loss for the rhs. The replicated host passes go the
      other way — the schedule build and the refining regrid are
      1.4–1.8 times faster over 8 ranks, being per rank `O(local)` work
      on fewer threads — but they run at regrid frequency. So the
      layout to recommend is one process per node, its threads pinned,
      and ranks between nodes.
    - *The default binary between nodes* (job 567857, cn109–cn110, the
      Milan EPYC 7543 nodes, MPICH_jll 5.0.2 through `srun --mpi=pmi2`,
      `N = 16`; compare within the job only). On one node it matches
      HPC-X's shape (two-level rhs 6.32 / 11.83 / 12.31 / 13.66 ms at
      1–8 ranks); on two nodes the rhs is 18.52 ms and the fill 13.42,
      against 13.66 and 9.48 at 8 ranks, so TCP over IPoIB adds 4 ms a
      fill that UCX does not (efficiency 0.34 at 16 ranks, against 0.57
      for HPC-X at 16 in job 567847). Between nodes the system MPI is
      not optional.
    - *The replicated costs on a rank's domain* (`bench/replicated.jl`
      in job 567847, one domain of cn092, 8 threads, 176 blocks a rank;
      ms):

      | leaves (`P`) | 1408 (8) | 11264 (64) | 90112 (512) | 180224 (1024) |
      |---|---|---|---|---|
      | digest | 0.036 | 0.19 | 1.40 | 2.79 |
      | `GhostSchedule` on the rank | 11.9 | 11.7 | 13.0 | 14.3 |
      | `regrid_sources`, every leaf / the rank's own | 0.40 / 0.17 | 1.94 / 0.18 | 15.8 / 0.16 | 32.3 / 0.17 |
      | every block a source: replicated `complete_marks` | 3.6 | 33 | 290 | 596 |
      | on the rank: `regrid_marks` / the completion | 0.78 / 1.04 | 0.84 / 2.15 | 0.89 / 12.2 | 1.26 / 20.4 |
      | `regrid!` on the rank, refine / coarsen | 23.1 / 18.5 | 19.2 / 22.8 | 19.5 / 19.4 | 22.4 / 23.9 |

      So the laptop's finding holds on the cluster: a rank's regrid
      costs at 180224 leaves what it costs at 1408. What remains
      replicated and grows is the completion after the buffer, 20 ms at
      180224 leaves when every block is a source, about a regrid's
      worth; the build grows by 2.4 ms over 128 times the leaves, the
      digest most of it.
    - *What was not done.* The benchmark itself changed nothing in
      `src/`, so the suite was not rerun for it; the follow-up above
      did, and it was.
      The fill's overlap is read from the difference of its parts, not
      traced inside `run_stage!`. The benchmark's mesh is periodic, so
      the boundary hook is not timed.
  - **Step 8 — MPI+GPU.** Device-resident buffers, the device-aware
    check and host staging. *Accept:* the workload on Metal through the
    staging path, and on an H200 on Symmetry, agreeing with the serial
    device run as [Parallelism](CODE.md#parallelism) states for a device.

    *(Done locally, 2026-10-01, and on Symmetry's H200s, both paths, on
    2026-10-02.)*
    What it settled, and where it went beyond the plan (the design
    decisions are recorded under "MPI+GPU" in
    [Distributed meshes](CODE.md#distributed-meshes)):
    - *The code.* `run_stage!` in `ghosts.jl` is the one place every
      stage runs — the ghost fill, the interface restriction and the
      regrid transfer — so it is the one place that stages: it asks the
      new verb `hoststaging(comm, buffer)`, and when the answer is yes it
      posts the receives into host mirrors, downloads the packed buffer
      after the pack's synchronization, sends from the mirror, and
      uploads the receive mirror before the unpack. `stagemirrors`
      allocates the mirrors once per stage and variable count, kept in
      `RemoteStage`'s new `mirrors` field, and page-locks them with
      `KernelAbstractions.pagelock!`. The MPI extension gains the
      `deviceaware` keyword of `communicator` and a field of
      `MPICommunicator` for it, answers `hoststaging`, and checks a
      message buffer against the setting. No new dependency, weak or
      otherwise.
    - *An inference fix found by the new test.* The in-process staging
      test defines a fourth test `Communicator` with an `allgather`
      method, and with it `type_tests.jl`'s `@inferred total_mass` and
      `@inferred volume_weighted_norm` failed: `combine_blocks` calls
      `allgather` on the abstractly typed `comm` field, and with that
      many methods inference returns `Any` for the call, and the fold
      over its result with it. Nothing about a reduction's type should
      depend on how many communicator types a process has loaded — an
      application with its own would have hit it too — so the gather is
      now asserted, `allgather(comm, partial)::Vector{typeof(partial)}`,
      which every `allgather` returns.
    - *The device workload.* `test/mpi_device_workload.jl`, standalone and
      not in `Pkg.test`, since the test environment has no device package
      and must not gain one: the vertex-centered wave on three levels with
      the hook, a reflecting box with an odd variable, a periodic 3D
      mesh, each filled and stepped with RK4; Burgers with the interface
      fixup and its conservation; the tracked pulse through two regrids
      flagged by `firing_boxes` on the device; and refinements of the
      first blocks and their coarsening, which move blocks up and down
      the ranks and coarsen siblings with different owners, over a
      conservative cell-centered set and a vertex-centered one. Rank 0
      prints digests of the arrays downloaded and gathered in block
      order, ghosts included, the exact reductions, the sums, and `#`
      lines with how many of each schedule's stages had messages and how
      many were staged, and how blocks migrated. Every callback computes
      in the coordinates' type (the forests' extents are in `T`), since
      Metal has no Float64. `TREEAMR_TEST_BACKEND` chooses `cpu`, `metal`
      or `cuda`, `TREEAMR_TEST_T` the type, and
      `TREEAMR_TEST_DEVICEAWARE=1` the direct path; on a node with several
      devices each rank takes device `local rank mod devices`.
      `test/mpi_device_tests.jl` runs it serially and under `mpiexec` at
      `TREEAMR_TEST_RANKS` (default `2 3`), one thread a rank, and
      requires every line to be the serial device run's, the `sum` lines
      to `rtol = 10⁻⁵` in Float32 and `10⁻¹²` in Float64; every stage with
      messages to have been staged on a device that is not device-aware,
      and none otherwise; and the migrations to have happened.
    - *Measured on Metal* (Apple M3 Pro, Metal.jl in a scratch environment
      that develops this checkout and adds Metal, MPI, KernelAbstractions,
      SHA and Test; MPICH_jll 5.0.2; two and three ranks sharing the one
      GPU). `TREEAMR_TEST_BACKEND=metal julia --project=<env>
      test/mpi_device_tests.jl` passes, 36 tests in 1m45: the serial run
      31 s, `-n 2` 36 s and `-n 3` 38 s of wall clock, nearly all of it
      compilation. In Float32 every line but the sums is the serial Metal
      run's byte for byte, at both counts; at `-n 3` the sums move in the
      seventh or eighth of 9 digits (Burgers' mass 15.999999 against 16,
      `l2` by 1–2 × 10⁻⁷ relative). At `-n 3` 9, 8, 6, 9 and 5 stages of
      the five schedules had messages, and all of them were staged;
      6 blocks moved up the ranks on the refinement, 6 back down on the
      coarsening, and 2 coarsened blocks had children of two owners. As a
      negative control, with the upload of the receive mirror removed the
      `-n 2` run differs from the serial one in 53 lines. The same driver
      on the CPU (the direct path, nothing staged) passes in 59 s.
    - *In process*, the staging path on the CPU: a communicator in
      `regrid_exchange_tests.jl` that answers `hoststaging` with `true`
      for every buffer, over the rendezvous communicator, and records the
      arrays every message is handed out of. At 3 ranks in 2D, vertex-
      centered, outer and reflecting faces with the hook, the staged ghost
      fill, the interface restriction and `regrid!` reproduce the serial
      results bit for bit; every buffer handed to the communicator is one
      of the stages' mirrors and none is a stage buffer; a second fill
      reuses the mirrors and gives the same bits. With the upload removed
      it fails, 7 of its 31 tests. `mpi_workload.jl` gains a `#` line that
      checks, under MPI, that a device-aware communicator shares the
      duplicate, and that a buffer which is not contiguous host memory is
      refused before anything is sent, naming the setting.
    - *The CPU path is unchanged.* `bench/ghosts.jl` at its defaults, one
      thread, best of 200, HEAD before and after, alternated twice: the
      serial fill allocates exactly what it did, 10896 bytes on the
      uniform mesh and 97504 on the two-level one, and the schedule build
      392832 and 4656880; the fill took 2.660–2.719 ms against
      2.667–2.670 ms and 12.09–12.22 ms against 11.87–11.92 ms, the second
      1.5–3 % slower in both rounds, though the serial path runs no
      changed line (the stage without messages returns before the new
      code); not traced further. A distributed CPU fill (the same
      two-level mesh, 10 variables, `mpiexec` with one thread a rank,
      best of 50) allocates exactly what it did, 130320 bytes on each rank
      at `-n 2` and 151856 / 189168 / 151856 at `-n 3`, in 7.0 ms and
      6.1–6.9 ms both before and after.
    - *The CPU workload by hand*, `test/mpi_workload.jl` at `-n 3` against
      the serial run (before the inference fix above, which changes no
      value): every line but the `sum` lines and the `#` lines identical,
      the sums agreeing to the last one or two of 17 digits, as in step 6.
    - *Symmetry* (measured 2026-10-02 on cn111, one node of 8 H200s
      with 4 of them allocated, NVLink between every pair; Julia 1.13.1,
      CUDA.jl's CUDACore 6.4.1; `bench/symmetry_mpi_gpu.sh` as amended
      in the step's script commit, on `h200q`, since `h200debugq`'s QOS
      allows a group 2 GPUs and 24 CPUs). One rank per GPU, one thread a
      rank, `TREEAMR_TEST_RANKS = "2 3 4"`:
      - **Host staging, MPICH_jll 5.0.2** (job 567852):
        `test/mpi_device_tests.jl` passes in Float64 and in Float32, 52
        tests each, every line of every distributed run the serial CUDA
        run's but the sums, every stage with messages staged. The first
        job (567850) had failed at `-n 2`: CUDA refuses to page-lock an
        empty range, and a stage this rank only sends in, or only
        receives in, has an empty mirror, which Metal and the CPU never
        refused. `pagelock_mirror!` now skips an empty mirror (the
        step's fix commit), and nothing else changed between the jobs.
      - **Symmetry has a CUDA-aware MPI**: HPC-X 2.20's Open MPI 4.1.7
        (`nvhpc-hpcx-cuda12/24.9`, through MPIPreferences' system
        binary), whose `ompi_info` says `opal_built_with_cuda_support`
        and for which `MPI.has_cuda()` is `true`. Over it (job 567856)
        the test passes through host staging and through the direct
        path, `communicator(COMM_WORLD; deviceaware = true)`, in
        Float64 and in Float32: four times 52 tests, the direct runs
        with no stage staged. So the direct path, which no device here
        could run, is checked — MPI.jl hands the `CuArray` views to the
        library by device pointer, and UCX moves them. The probe of
        `MPI.has_cuda()` has to run under `mpiexec -n 1`: a singleton
        `MPI.Init()` of this Open MPI inside a SLURM job waits forever
        for the daemon it spawns (job 567853, cancelled).
      - **What the two paths cost** (`bench/mpi.jl` on CUDA through
        `bench/mpiscan.sh 1 2 4`, `N = 32`, `ROOTS = 4`, Float64, 5.8 M
        cells a rank, the four GPUs of one node, HPC-X; minimum ms,
        staged / direct):

        | phase | 1 rank | 2 ranks | 4 ranks |
        |---|---|---|---|
        | two-level rhs | 2.07 / 2.06 | 2.89 / 2.72 | 2.92 / 2.76 |
        | two-level fill_ghosts | 1.71 / 1.70 | 2.49 / 2.29 | 2.52 / 2.35 |
        | — its local groups | 1.69 / 1.67 | 1.44 / 1.41 | 1.44 / 1.43 |
        | — its packs | – | 0.52 / 0.51 | 0.51 / 0.50 |
        | — its unpacks | – | 0.44 / 0.44 | 0.44 / 0.44 |
        | uniform rhs | 0.31 / 0.31 | 0.63 / 0.61 | 0.71 / 0.63 |
        | two-level regrid, refine | 5.2 / 5.2 | 25.4 / 7.1 | 48.0 / 8.7 |
        | two-level regrid, coarsen | 3.6 / 3.6 | 26.1 / 7.3 | 52.6 / 8.2 |
        | interpolate (1000 pts/rank) | 0.11 / 0.11 | 0.55 / 0.55 | 0.47 / 0.50 |

        The rhs weak-scales at 0.71 staged and 0.74 direct to 4 GPUs.
        As on the CPU, the messages are not the cost: the fill less its
        parts is under 0.2 ms either way. The packs and unpacks are,
        0.95 ms of a 2.5 ms fill, and on a device that is launches —
        one per group, for groups of a few thousand points (the
        uniform mesh's single stage has 0.12 + 0.12 ms of them for a
        fill of 0.16 ms serially). The direct path saves 0.16–0.2 ms a
        fill, the two copies. **The staged regrid is the surprise**: 48
        ms at 4 ranks against 8.7 direct and 5.2 serially. A regrid
        stage is built per regrid, so its host mirrors are allocated,
        zero-filled and page-locked afresh each time, for up to 84
        blocks of `32³ × 2` values; that is the likely cost (not
        traced), and MPICH_jll's staging (job 567852) shows the same
        48.4 ms. A regrid that staged through pageable memory, or kept
        its mirrors, would not pay it; left open, since a regrid runs at
        regrid frequency and the direct path exists. *(Followed up the
        same day with the buffer pool, the next bullet; the H200
        re-measurement is pending.)*
    - *The buffer pool* (the follow-up, 2026-10-02; the design is "The
      buffer pool" under "MPI+GPU" in
      [Distributed meshes](CODE.md#distributed-meshes)). Stage buffers and host
      mirrors are leased from the forest's pool, the regrid stage's
      returned at the end of its transfer and a stale schedule's
      reclaimed at the next lease, so that a regrid reuses what the
      earlier ones allocated and, on CUDA, page-locked. Measured locally
      only (Apple M3 Pro, MPICH_jll 5.0.2, one thread a rank, Symmetry
      being in use by another job):
      - *Reuse.* In process, `regrid_exchange_tests.jl`'s new test runs
        a refine-and-coarsen cycle three times at 3 ranks with every
        message staged on the CPU, schedules rebuilt after each regrid
        and filled, with the serial bits throughout and no buffer
        allocated in the third cycle. A script running five cycles of
        the same setup shows the three ranks' pools allocating 8, 10
        and 8 buffers in the first cycle (half of them mirrors) and none
        in the four after it. `mpi_device_workload.jl` runs its
        moving-blocks cycle twice and prints the ranks' pool counts after
        each: on Metal at `-n 3`, 42 buffers (21 mirrors) and 48 (24)
        after the first cycles of its two meshes, the same after the
        second, and `mpi_device_tests.jl` now asserts that, 52 tests
        passing on Metal (staged) and on the CPU (direct, no mirrors).
        `bench/mpi.jl` over its six regrid cycles at `N = 16`: rank 0's
        pool allocates 20 buffers at 2 ranks and 18 at 4 in the first
        cycle, staged on Metal or forced-staged on the CPU, 10 and 9
        direct on the CPU, and nothing after.
      - *Negative controls.* With reclaiming disabled, the pool's unit
        test fails 4 of its 9 tests; with a leased buffer left on the
        free list, the unit test fails 2 and the cycle test's overlap
        check fails on all 3 ranks — while its bits stayed serial,
        since the in-process mailbox copies a message when it is sent,
        which is why the overlap is checked directly.
      - *Host allocation per regrid*, rank 0, `bench/mpi.jl`'s last
        refine / coarsen (`@allocated`, `N = 16`, `ROOTS = 4`, 2 / 4
        ranks), before and after: forced staging on the CPU 57.0 / 48.4
        and 55.2 / 52.2 MB to 46.8 / 35.5 and 41.4 / 35.6; direct on the
        CPU 51.9 / 42.0 and 48.3 / 43.9 to 46.8 / 35.5 and 41.3 / 35.6;
        staged on Metal (Float32) 5.3 / 6.5 and 6.3 / 7.4 to 2.7 / 3.2
        and 2.8 / 3.2. What remains on the CPU is mostly the new
        working arrays, which a regrid allocates by design.
      - *Time: no change that the noise lets one see* — the cost the
        pool removes is not one this machine has. Two runs each,
        alternated, minimum ms, refine / coarsen at 2 and 4 ranks:
        forced staging on the CPU 61.2–62.8 / 50.2–50.9 and
        69.1–72.6 / 48.4–48.7 before, 61.5–63.8 / 49.6–54.5 and
        71.3–71.6 / 44.0–44.5 after; Metal 40.2–51.1 / 40.0–42.4 and
        51.4–56.0 / 50.5–50.8 before, 47.9–50.3 / 40.7 and 51.2–52.8 /
        48.2–49.9 after (the ranks share one GPU, so the Metal
        distributed numbers are not weak scaling). Neither backend
        page-locks, and the allocation and zero-filling the pool does
        save here are evidently lost in a 40–70 ms regrid.
        So the local runs show that the pool works and is safe, not
        what it buys on CUDA: whether step 8's 40 ms were the pinning
        is still to be measured on Symmetry (pending; see "Performance
        work left for later" under
        [Distributed meshes](CODE.md#distributed-meshes)).
      - *Unchanged elsewhere.* `bench/ghosts.jl` at one thread: the
        serial fill allocates 10896 and 97504 bytes and the schedule
        build 392832 and 4656880, as in step 8; the distributed CPU
        fill of step 8 allocates 130320 bytes a rank at `-n 2` and
        151856 / 189168 / 151856 at `-n 3`, as before.
    - *What was not checked* (before the Symmetry run, which checked the
      direct path on CUDA). The direct path on any device: Metal has no
      device-aware MPI, and the CPU's direct path is not the device's
      code path for MPI.jl, which hands a `CuArray` over through its
      own CUDA extension. A checkpoint or an interpolation from a device
      field set under MPI was not run (both go through the host, as steps
      5 and 6 recorded).
    - *Julia 1.11.* In the manifest-free copy, Julia 1.11.9 passes
      `partition_tests.jl`, `exchange_tests.jl`,
      `regrid_exchange_tests.jl` (the staging test included),
      `type_tests.jl` after them (the inference fix) and `mpi_tests.jl`
      (3m21 together); the whole suite was not run there.
    - *Suite cost.* 109140 tests at one thread in 7m55 and 109192 at eight
      in 7m51, against step 6's 109107 in 8m10 and 109159 in 8m02: 33
      more at each, the 31 of the staging test and the device-aware line
      at two rank counts. The thread-independence digests are unchanged.
      The docs build.
  - **Step 9 — wrap-up.** A `docs/src/api/distributed.md` page
    (`communicator`, `blockrange`), a guide section in `index.md`, the
    status there and in `README.md`, and CLAUDE.md's architecture row,
    MPI test commands and suite cost. *Accept:* the docs build; TreeWave
    and TreeHydro green in scratch copies against the checkout, with
    the audit for `nleaves`-sized per-block arrays done in all three
    downstreams; M7 marked *(Done.)*. Tagging the release is left to
    Erik. *(Amended in step 9: M7 is marked implemented rather than
    done, since the acceptance's weak-scaling table and the H200 run
    are scripted and not run; see the milestone's heading.)*

    *(Done, 2026-10-02.)* What it settled:
    - *Suite cost, and what was trimmed.* After step 8 the suite took
      about 8 minutes at one thread, against M9a's 4m16, and
      `mpi_tests.jl` was the largest file: 123–128 s, the serial
      reference in process and then `mpiexec -n 3` and `-n 2` one after
      the other, each launch about 55 s of wall clock and, by a timed
      copy of the workload, almost all of it compilation (a fresh serial
      process spends about 20 s compiling `main`'s call tree before its
      first case runs, and the cases' own time is about 19 s). Nothing
      orders the launches but the checkpoint cross loads, so they now
      overlap. Each run leaves an empty marker beside its checkpoints
      once they are written, and `TREEAMR_CHECKPOINT_FROM` names the
      rank counts whose files a run waits for and loads; every rank
      waits on its own, sleeping, so none spins in MPI meanwhile, and a
      run by hand without the variable loads whatever it finds, as
      before. A new helper, `test/mpi_jobs.jl`, starts both jobs at the
      start of the suite where the machine has room for five ranks
      beside it — eight threads and 24 GB, since a rank measured about
      2 GB resident — and `mpi_tests.jl` collects them; elsewhere, a CI
      runner among them, the three-rank job runs beside the serial
      reference and the two-rank job after it. *(Amended 2026-10-06:
      there the three ranks now start after the reference. Beside it,
      on CI's macOS runners — 3 cores, 7 GB, Julia 1.13 — three ranks
      of about 2.4 GB each compiling beside the reference and the
      suite's process missed the job's 900 s deadline: once on `main`
      on 2026-10-04, and in two cells of the copy-kernel change, whose
      first version had also slowed the workload's compilation (see
      [The copy kernels on a device](CODE.md#the-copy-kernels-on-a-device)).
      On a laptop the MPI test alone takes 3m46 that way, against 1m47
      with both jobs beside the reference.)*
      `TREEAMR_TEST_MPI_CONCURRENT=0` or `1` overrides the choice. Two
      type repeats went, each of a path covered elsewhere: the
      workload's `Float32` regrid case (`Float32` crosses MPI as a
      native type, its regrid stage is checked bitwise in process by
      `regrid_exchange_tests.jl`, and `Float32x2`, which MPI sends
      through a derived datatype, stays), and `exchange_tests.jl`'s
      pack/unpack round trip in `Float32` in 1D and 3D and in `Float32x2`
      in 1D, 29 tests (`Float32` stays in 2D, `Float32x2` in 2D and 3D,
      where remote mirrored transfers exist). No claim of an acceptance
      list went with them: every case the step-3 to step-6 acceptances
      name is still in the workload, at both rank counts, and every type
      the step-2 round trip names is still in it. The thread-independence
      test was not touched.

      Per file, one thread, timed around each `include` in a scratch
      copy of `runtests.jl` (s; before and after on the same machine,
      the same day):

      | file | before | after |
      |---|---|---|
      | inline M1 tests | 10.7 | 14.7 |
      | `ghost_tests.jl` | 14.2 | 18.0 |
      | `centering_tests.jl` | 25.7 | 30.5 |
      | `reflect_tests.jl` | 28.7 | 29.5 |
      | `interpolate_tests.jl` | 18.0 | 23.4 |
      | `interface_tests.jl` | 5.2 | 5.1 |
      | `partition_tests.jl` | 8.8 | 8.2 |
      | `exchange_tests.jl` | 40.1 | 32.8 |
      | `regrid_exchange_tests.jl` | 20.3 | 19.0 |
      | `interpolate_exchange_tests.jl` | 13.2 | 12.9 |
      | `allvariables_tests.jl` | 8.3 | 8.1 |
      | `state_tests.jl` | 7.6 | 7.5 |
      | `regrid_tests.jl` | 10.4 | 10.8 |
      | `wave_tests.jl` | 4.2 | 4.2 |
      | `wave_cell_tests.jl` | 2.3 | 2.3 |
      | `burgers_tests.jl` | 16.6 | 17.2 |
      | `imex_tests.jl` | 5.6 | 5.3 |
      | `type_tests.jl` | 12.8 | 13.4 |
      | `checkpoint_tests.jl` | 26.6 | 28.6 |
      | `thread_tests.jl` | 50.2 | 50.3 |
      | `mpi_tests.jl` | 127.8 | 15.0 |
      | `gpu_tests.jl` | 27.5 | 27.0 |
      | whole run | 489.6 | 386.5 |

      The files that run while the jobs compile lose 4–6 s each, about
      20 s in all, to the five ranks on the other cores (an M3 Pro, six
      performance and six efficiency cores); the net is 103 s. On the
      sequential path, which is CI's, `mpi_tests.jl` alone takes 1m47
      (130 tests), against step 6's 2m34 for three launches in a row,
      and the whole suite, forced onto that path here with
      `TREEAMR_TEST_MPI_CONCURRENT=0`, 7m52 (110484 tests), within the
      run-to-run spread of the 7m55 before (steps 5–8 measured 7m49 to
      8m10). So the trim is a local saving: a CI cell, whose runner has
      no room for the jobs beside the suite, is not expected to get
      faster, and launching them there anyway was not tried, since a
      `macos-latest` runner has 7 GB for the main process and five ranks
      of about 2 GB.
    - *CI.* `.github/workflows/CI.yml` needed no change for MPI: MPI.jl's
      default binary is MPICH_jll, an artifact on both runners'
      platforms, and the parallel HDF5_jll build matching it is chosen
      by MPIPreferences with nothing configured ("What the feasibility
      check found"); the ranks run at one thread whatever
      `JULIA_NUM_THREADS` says, and inherit `--check-bounds=yes` and,
      on the single-threaded cells, `--code-coverage` through
      `Base.julia_cmd()`, so their `.cov` files are merged with the
      rest. The job gained a `timeout-minutes` of 120, since a process
      stuck outside the test's own deadlines would hold a runner for
      GitHub's default six hours. **None of it has run on GitHub**: the
      branch is not pushed. What is unverified there: that MPICH's
      launcher starts on the hosted macOS runner; the memory of a
      `macos-latest` runner (7 GB) against the main process and three
      ranks of about 2 GB each, which may swap; and the time of the
      coverage cells, whose ranks are instrumented too (the deadline is
      900 s a launch, against about 55 s uninstrumented here).
      *(Linux, 2026-10-02: in a fresh clone of the branch at 12a6cd6 on
      one Symmetry node each — jobs 567843 on cn106 and 567844 on cn109,
      AMD EPYC 7543 — `Pkg.test()` at one thread passes on Julia 1.11.9,
      110484 tests in 13m34 (`--check-bounds=yes`, which 1.11's
      `Pkg.test` sets), and on 1.13.1, 110484 in 11m18, the MPI jobs
      started early on both, with MPICH_jll 5.0.2 resolved by default.
      `HYDRA_LAUNCHER=fork` was set, so that MPICH's launcher forked its
      ranks as on a runner without SLURM, rather than starting them
      through `srun`. So the MPI tests work on Linux; GitHub's runners
      are what CI is for.)*
    - *Docs.* A guide section, "Running distributed", in
      `docs/src/index.md`; the status there and in `README.md`; the
      distributed API page pointing at the guide. Two examples that
      were right only serially were fixed: `firing_boxes`' verdict used
      `level(forest.leaves[b])`, and the regridding section named
      `forest.leaves[b]` as the way to tell blocks apart; both are
      `blockkey(fs, b)`. The docs build.
    - *Fixed upstream from the audit.* `buffered_flags` now refuses a
      flag vector that is not one per leaf, as `complete_marks` already
      did: TreeGeneralizedHarmonic calls it with `flag_blocks`' flags,
      which over a distributed forest are a rank's local blocks, and
      without the check it buffered around leaves `1:nblocks` and wrote
      global recruit indices into the local vector — silently. The
      `DimensionMismatch` says to pass the local flags to `regrid!` with
      `buffer` instead. And `block_mapreduce`'s docstring had shown
      `maximum(block_mapreduce(…))` as a refinement scale, the
      rank-local pattern two downstreams copied; it shows
      `mesh_mapreduce` now and says why.
    - *The downstreams*, each copied to scratch with this checkout
      developed into the copy, at one thread: TreeWave 310 tests in 1m22
      (`Pkg.test`'s summary; 310 in 1m12 against the M9a checkout);
      TreeHydro 12447 in 5m00 (11893 in 4m16 then; it has grown since);
      TreeGeneralizedHarmonic, whose whole suite takes about 19 minutes,
      a subset of 1760 tests in 7m04 — `precision_`, `prerequisite_`,
      `stencils_`, `stepping_`, `interface_`, `refinement_`, `horizon_`,
      `checkpoint_` and `type_tests.jl`, the files that reach TreeAMR
      most directly (its names, the partition, the exchange, the
      buffer, `interpolate`, checkpoints, the element types). All pass,
      so the local block indices, the new check in `buffered_flags` and
      the rest of M7 change nothing serially for them.
    - *The audit* (read-only, of each downstream's `src/` and `bin/`
      against the list under "What an application must make global
      itself"). None of the three passes `comm` to a `Forest` yet, so
      today an `mpiexec` launch runs a full serial copy per rank, and
      nothing below is wrong until one does. None indexes
      `forest.leaves` by a block index or sizes a per-block array by
      `nleaves`, with the exceptions named. What would go wrong once it
      is distributed:
      - *TreeWave.* `field_scales` (`src/refinement.jl:112`) is
        `maximum(block_mapreduce(…))`, so the Löhner reference amplitude
        becomes per rank: the mesh would depend on the rank count, and an
        empty rank would throw on `maximum` of nothing and leave the
        others in the next collective. `blast_coverage`
        (`src/blast.jl:281–295`) and `track_pulse`'s tracking measure
        (`src/supergaussian.jl:188–195`) are rank-local diagnostics.
        Its integrators are fixed-step, so no adaptive norm. The viewers
        in `bin/` would plot one rank's blocks.
      - *TreeHydro.* Five functions combine `block_mapreduce` on the host
        — `max_signal_speed` (`src/evolution.jl:477`), `floor_hits`
        (`:505`), `ghost_floor_hits` (`:578–585`), `indicator_scales`
        (`src/refinement.jl:189–190`), `peak_compression`
        (`src/sedov.jl:512`) — and the first is the CFL speed: `evolve!`
        derives each chunk's step count from it (`src/driver.jl:857–860`),
        so the ranks would take different numbers of steps and hang in
        the exchange; `entropywave_errors`, `sedov_static` and the
        `check_cfl` calls do the same. Its time-based checkpoint triggers
        read each rank's own clock (`src/driver.jl:910–917`), so some
        ranks would enter the collective `save_checkpoint` and others
        not. The run state it checkpoints holds the rank-local counts and
        speeds, which `write_plain`'s agreement would refuse on every
        rank. `tracked_share`, `reduce_to_grid`, `mode_amplitude`,
        `max_y_kinetic_energy`, `shock_radius` are rank-local
        diagnostics, and `src/kelvinhelmholtz.jl:544` records
        `nblocks` where the mesh's block count is meant.
      - *TreeGeneralizedHarmonic.* Its reductions are already
        `mesh_mapreduce` (the speed, the bounds, the constraint norms),
        and its integrator is fixed-step. But `indicator_flags` passes
        local flags to the public `buffered_flags`
        (`src/refinement.jl:739`) — now refused, above — and
        `clamp_marks` (`:762`) and `refinement_centroid` (`:816`) index
        `forest.leaves[b]` by a local block, the centroid's sums staying
        per rank too; `nfiring` (`:743`) is a local count. Its
        time-based checkpoint triggers read each rank's clock
        (`src/driver.jl:1287–1293`), its run state holds wall-clock fit
        costs and the rank-local centroids (`:1312`), which the agreement
        would refuse, and its non-finite check (`:741`) reads the local
        state only, so one rank would throw alone. Its horizon finder
        passes every point on every rank, which is correct under M7's
        collective `interpolate` and only redundant.
      None of these is fixed here: they are the downstreams' to fix
      when they distribute.
    - *Julia 1.11.* In the manifest-free copy, Julia 1.11.9 passes the
      whole suite, 110484 tests in 6m46 at one thread, with the MPI jobs
      started early as on 1.13. It resolves MPICH_jll there, the binary
      CI's runners get, against MPIABI_jll on 1.13.1 here (the global
      preference), and IMEXRungeKutta 1.3.0 from `main`, against the 1.1.0
      the 1.13 test manifest holds.
    - *Suite cost.* 110484 tests at one thread in 6m25 and 110536 at
      eight in 6m21 (`Pkg.test`), against 7m55 and 7m51 after step 8.
      The differences from the step-7 follow-up's 110511 and 110563 are the
      29 tests of the round trip and two new `buffered_flags`
      assertions. The thread-independence digests are unchanged. The
      docs build.

### M12 — Rotating symmetry

- **M12 — Rotating symmetry.** *(Specified 2026-10-03. Done 2026-10-03.)*
  A 90° rotating symmetry about the axis where the low faces of two
  dimensions meet: one quadrant of the plane is simulated, as Cactus's
  RotatingSymmetry90 does, for a spinning black hole, which no
  reflection in `x` or `y` maps onto itself; with M10's reflection at
  `z = 0` it gives an octant. `rotating = (d1, d2)` on the forest,
  `rotation` on the field set, the oriented neighbor search with
  conformity at the seam, the virtual-frame transfers with the axis map
  and the signed variable map, and `RotationPair` for the field sets
  whose layout is not symmetric in the plane, all as specified under
  [Domain and boundaries](CODE.md#domain-and-boundaries) and "Rotating seams"
  in [Ghost filling](CODE.md#ghost-filling), with the additions under
  [Conservation](CODE.md#conservation-at-coarse-fine-faces),
  [Point interpolation](CODE.md#point-interpolation) and
  [Checkpoint and restart](CODE.md#checkpoint-and-restart). It comes after
  M7, so unlike M10's mirrored transfers, which M7 distributed as the
  ordinary transfers they are, the rotated ones are distributed by M12
  itself; the MPI path needs the pack to permute and the unpack to
  sign, and nothing else. The change is additive — new
  keywords and one new export — so it is a `0.1.x` release, 0.1.7.
  *Accept:*
  - **refusals**, each with its reason: every case listed for the
    forest and the field set under
    [Domain and boundaries](CODE.md#domain-and-boundaries), a leaf list that
    is not conforming at the seam, an asymmetric set filled alone where
    it has seam ghosts, and a `RotationPair` that is mismatched or
    whose maps compose to anything but the identity;
  - **the neighbor oracle**: the quadrant's oriented neighbors equal the
    images of the neighbors in an independently built *unfolded* forest
    of `2M × 2M` roots over `[−L, L]²`, made by rotating the quadrant's
    leaves with exact `Rational` boxes rather than with the package's
    arithmetic, on random refinements and then after `balance!`; the
    unfolded forest is 2:1 balanced by the oracle, and the seam is
    conforming;
  - **no ghost undefined, and none read before it is defined**:
    `NaN`-prefilled storage with finite owned data has no `NaN` after
    one fill, in `D = 2` and in `D = 3` with `z` periodic, outer or
    reflecting at its low face, for every centering symmetric under the
    swap;
  - **`rotating_vs_quadrupled`**, the definitional test after
    `reflecting_vs_doubled`: data covariant under the quarter turn and
    not polynomial — a scalar built from invariants such as
    `x⁴ − 6x²y² + y⁴`, and a vector field — on a refinement symmetric
    under the rotation that reaches the seam and the axis, where every
    stored point, ghosts included, equals the full domain's within
    `1e-13`, compared with `==` semantics so that `−0` counts; cell and
    vertex centering, `D = 2` and `3`; and the same for a paired
    face-centered `(B_x, B_y)` with `G > 0`, against the full domain
    filled set by set;
  - **write counts**: the schedule partitions the stored points, zero
    writes at owned points and one everywhere else, and every hook
    region's virtual position leaves through an outer face;
  - **the wave equation on a quadrant against the full box**, a scalar
    and a two-component vector wave that exercises the mixing: the same
    number of steps, `linf` equal to the full box's to `rtol = 1e-8`,
    the vertex-centered seam planes at `x = 0` and `y = 0` equal to each
    other — asserted as measured, bitwise if it holds — and the rate 2;
  - **a regrid across the seam**: conformity kept, no block moved by
    more than one level, and the ghosts afterwards equal to the
    oracle's;
  - **conservation through the seam**: advection by the rigid rotation
    `v = (−y, x)`, with face flux sets (`G = 0`, asymmetric, filled
    alone) and the fixup, conserves mass to roundoff while the field
    crosses the seam;
  - **interpolation beyond the seam**: the value and first derivatives
    of the covariant vector field at `r = 1, 2, 3`;
  - **checkpoints**: a round trip, a restart that continues byte for
    byte, and the old fixtures still loading;
  - **MPI in process**: a lockstep rotated pack and unpack in
    `exchange_tests.jl`, bitwise, with a rotated `−0`, and rotating
    cases in `regrid_exchange_tests.jl` and
    `interpolate_exchange_tests.jl`;
  - **the MPI workload**: a rotating case and a pair case in
    `mpi_workload.jl` at `-n 2` and `-n 3`, with seam transfers that
    cross ranks and a rank without blocks;
  - a rotating cycle in `thread_workload.jl`, and a rotating fill in
    `gpu_tests.jl`; `mpi_device_tests.jl` run by hand on Metal.

  Measured, as for every milestone: ordinary fills unchanged in time and
  allocation in `bench/ghosts.jl`, the quadrant against the full domain,
  the suite's cost, and TreeWave and TreeHydro against a scratch copy
  that develops this checkout. In steps, each ending green and
  committed, with what it measured in the commit body:
  - **Step 0 — specification.** *(Done, 2026-10-03.)* The sections
    above, before any code.
  - **Step 1 — forest.** *(Done, 2026-10-03.)* The keyword and its
    refusals, the oriented neighbor search, conformity in `balance!`,
    the checked `leaves` path and `isbalanced`, and the forest digest.
    The field, with `bench/ghosts.jl`'s allocation before and after, and
    the fold into one field with `reflecting` if a ninth field costs
    again (see "The buffer pool" under
    [Distributed meshes](CODE.md#distributed-meshes)); the outcome is recorded
    here either way.
    - *What was built.* `Forest(…; rotating = (d1, d2))` with every
      refusal listed under [Domain and boundaries](CODE.md#domain-and-boundaries);
      `neighbor_anchor` as the one place the seam's arithmetic lives, in
      global level coordinates, returning the orientation; the internal
      `oriented_neighbors(forest, k, δ) -> (r, keys)`, of which
      `neighbor_keys` returns the keys, so `remote_neighbors`,
      `buffer_recruits`, `balance!` and `isbalanced` see the seam
      through it; `real_direction` and `virtual_offset` (the table under
      "Rotating seams"); the seam rule in `balance!`, whose `level ≥ 2`
      shortcut now lets a level-1 leaf of a rotating forest through;
      the conformity refusal in the checked `leaves` path; `rotating` in
      the digest's brick. Until step 3, `GhostSchedule`,
      `InterfaceSchedule`, `interpolate` and `save_checkpoint` refuse a
      rotating forest ("not implemented yet in this step of M12"), so
      that no commit builds unrotated transfers across the seam or
      writes a checkpoint that would load without it; the later steps
      remove each refusal as they teach its reader the orientation.
    - *The field* (measured on the laptop, Julia 1.13.1, `-t 4`,
      defaults `D = 3`, `N = 8`, 4 roots, 10 variables, `p = 4`; bytes
      allocated per call, the median time of two runs). Before:
      uniform `fill_ghosts` 50208 B in 0.52 ms and `ghost_schedule`
      441888 B in 0.24–0.27 ms; two-level 310144 B in 4.03–4.06 ms and
      4976688 B in 2.65 ms. With `rotating::NTuple{2,Int}` the builds
      allocated 442048 and 4981584 B (+160, +4896). With
      `NTuple{2,Int8}`, and with the whole of step 1, every number is
      the baseline's: 50208, 441888, 310144 and 4976688 B, in 0.52,
      0.24–0.30, 4.1–4.3 and 2.63–2.65 ms, inside the run-to-run noise.
      The forest keeps its nine fields; no fold.
    - *Tests.* `test/rotate_tests.jl`, after `reflect_tests.jl`, with
      the unfolded-forest oracle at the end of `ghost_oracles.jl`
      (`unfolded_forest`, `seam_neighbor_mismatches`,
      `seam_conforming`): the refusals; the direction and offset maps
      against turned boxes; the oriented neighbors against the unfolded
      forest's, every leaf and every direction, on random quadrants
      before and after `balance!` in `D = 2` and in `D = 3` with the
      third dimension outer, periodic or reflecting below, over four
      orderings of the pair, every `(r, kind)` met; the unfolded forest
      balanced and the seam conforming; the conformity refusal and its
      acceptance after `balance!`; `complete_marks` moving no leaf by
      more than one level across the seam, with a buffer of 0 and 1;
      and mutual adjacency with `remote_neighbors` over cuts of the
      leaves. Deliberately breaking `virtual_offset` or
      `real_direction` (exchanging `r = 1` and `3`) makes the oracle
      report 58 mismatches on six balanced quadrants. The file holds
      885 tests and runs in about 10 s, nearly all compilation. The
      suite: 111503 tests at one thread in 8m12 (`Pkg.test`), every one
      passing; the docs build, doctests included.
  - **Step 2 — field sets.** *(Done, 2026-10-03, with step 3.)*
    `rotation`, the factor and `rotvars` tables, `RotationPair`.
    - *What was built.* `FieldSet(…; rotation)`, required on a rotating
      forest and checked as recorded under
      [Domain and boundaries](CODE.md#domain-and-boundaries) (step 2's note
      there says where each check lives). Two fields, `rotation` (the
      checked map) and `rotvars` (`nvars × 4` `Int32`, the composed
      variable `σ_r(v)` in column `r + 1`, on the backend), and
      `factors` grown on a rotating forest to `nvars × 3^D·4`, column
      `mirror column + 3^D·r`, each entry the target variable's parity
      factor times the sign of `Q^r`, formed in integers so that a zero
      is `+0`; `r = 0` is M10's table unchanged (`seamtables`). A
      symmetric set composes its own map three times; an asymmetric
      set alone holds zero factors and the identity for `r ≥ 1`, which
      no fill reads, since a plain fill refuses it. `RotationPair(a, b)`,
      exported, with every refusal of the design and one more (two
      symmetric sets: each turns into itself), builds both members'
      tables by alternating the maps, `(Q_a, Q_b, Q_a)` for `a`'s
      targets.
  - **Step 3 — schedule and kernel.** *(Done, 2026-10-03.)* The
    orientation in the group key and the axis map in the group, the
    rotated source accessor, the oriented source search, the single and
    paired fills, and `show`.
    - *What was built.* `GroupKey` gained `orientation::Int8`, last in
      `keyorder` (the old constructors give 0), and `TransferGroup`
      gained `orientation` and `plane` (see the amendment under "Ghost
      filling"). `block_sources!` and `mirror_sources!` search with
      `oriented_neighbors`, take a finer source's offset into the
      virtual frame (`seam_offset`), filter the wall side on it, and
      record `r`; a region with no source is the hook's whatever its
      `r`. `factorcol` is `mirror column + 3^D·r` whenever either is
      nonzero. In the kernel the source accessor
      `RotatedSource = (src, perm, flip, len, vars, col)` maps a
      virtual stored index to the real one (a run-time `perm` is read
      through a chain of selects, `tuplepick`, not a run-time tuple
      index) and reads `vars[v, col]`; `run_group!` builds it only for
      `orientation ≠ 0`, in a branch of its own, so an ordinary launch
      is the code it was. `altsrc` (the array odd orientations read:
      the partner's in a pair, the set's own otherwise) and `rotvars`
      are threaded through `run_group!`, `run_phase!`, `pack_stage!`
      and `run_stage!` beside `factors`. A rotated pack carries the
      orientation and the plane and computes the unscaled sum through
      the accessor; its unpack is the plain width-1 copy with the
      factor column, now holding the sign, so the serial `−0` stays
      bitwise. The step-1 refusal is gone from `GhostSchedule`; the
      plain fill refuses an asymmetric set with ghosts in the plane,
      naming the pair; `fill_ghosts!(pair, (sa, sb); boundary)` runs
      the merged stages (`exchange_pair!`), with one hook or two;
      `show` says "N rotated transfers" when there are any (and counts
      as mirrored only the groups whose mirror state is nonzero).
    - *Deviations*, each amended where the design states it: the
      odd-orientation refusal is decided from the layout, not recorded
      on the schedule; the group holds the orientation and the plane,
      not an `AxisMap`; the `G = 0` asymmetric case has no ghost
      schedule at all; and in 2D a half turn is only ever a copy (a
      region beyond both low faces belongs to the block at the axis,
      whose image there is itself), so rotated restrictions and
      prolongations at `r = 2` occur in 3D only, across the third
      dimension.
    - *The schedule build.* Building the groups inline, with the
      element type a run-time value there, made the new small fields
      a dynamic call's boxed arguments, 448 bytes more per build in
      `bench/ghosts.jl`. The groups are now built behind a function
      barrier (`local_groups`), where the type is static, which also
      removes the run-time type construction the build always did per
      group.
    - *Measured* (laptop, Julia 1.13.1, `-t 4`, `bench/ghosts.jl`
      defaults, bytes per call, two runs). Fills: uniform 50208 B in
      0.52–0.53 ms, two-level 310144 B in 3.8–4.2 ms, against 50208 B
      in 0.51 ms and 310144 B in 3.9 ms before, so unchanged. Schedule
      builds: 406592 B in 0.18–0.25 ms and 4653648 B in 2.08 ms,
      against 441888 B in 0.22 ms and 4976688 B in 2.63 ms: 8 % and
      6 % fewer bytes, and the two-level build 21 % faster, from the
      barrier. The quadrant against the full plane, every stored point:
      worst 2.2e-16 in 2D and 8.9e-16 in 3D (cell and vertex, both
      orders of the pair, the third dimension periodic, reflecting or
      outer), and 4.4e-16 for the pairs (face-centered `(B, F)` with the
      variables in swapped orders, `F` odd about a reflecting wall, and
      a cell-centered pair whose ghost widths alone are swapped) — not
      zero, since the formula's covariance is itself only to roundoff.
      The polynomial data of the `NaN` test is reproduced to 1e-10 or
      better in every case, with no `NaN` left. By hand (not yet in the
      suite; step 7), the lockstep driver of `exchange_tests.jl` over
      2, 3 and 5 simulated ranks reproduces the serial fill bit for
      bit, a symmetric set and a pair, in 2D and 3D, with 40 to 3184
      rotated `−0`s per case.
    - *Tests.* In `test/rotate_tests.jl`, with the oracles at the end of
      `ghost_oracles.jl` (`rotating_data`, `rotating_forest`,
      `undefined_rotated_ghosts`, `rotating_vs_quadrupled`,
      `rotating_pair_vs_quadrupled`, `hook_regions_leave`): the
      refusals of `rotation` and of `RotationPair`; the tables against
      hand-composed turns, and their `r = 0` block against M10's; the
      `NaN` test over every symmetric centering, `p = 2` and 4, `D = 2`
      and 3 with the third dimension periodic, outer and reflecting,
      every `(kind, r)` met; the quadrant and the pair against the full
      plane; the write counts and the hook regions, pairs included; and
      the plain fill's refusal and `show`.The file
      holds 1092 tests (885 after step 1) and runs in about 30 s at one
      thread and at four, nearly all compilation (the `NaN` test's 3D
      cases alone compile 12 s and compute 1.2 s, which is why the
      other orders of the pair there run cell and vertex only). The
      suite: 111710 tests at one thread in 6m51 (`Pkg.test`), every one
      passing; the docs build, doctests included.
  - **Step 4 — regrid, initial data and the interface schedule.**
    *(Done, 2026-10-03.)*
    - *What was built.* `regrid!` takes `pair => (sa, sb)` and fills the
      pair before its two transfers (`regrid_steps`); `check_regrid`
      checks both members as it checks a set (`check_regrid_set!`), adds
      the pair to the agreed layout, and refuses a plain asymmetric set
      with ghosts in the plane, with the pair named.
      `adapt_to_initial_data!` gained a pair form (amended under "Rotating
      seams"); both forms share `adapt_criterion`. The interface
      schedule's step-1 refusal is gone, its search is oriented, and a
      seam restriction is a bug check (amended under
      [Conservation](CODE.md#conservation-at-coarse-fine-faces)).
    - *Measured.* A regrid of the quadrant against a regrid of the full
      plane to the turned image of the quadrant's new leaves, the full
      plane's flags derived from the quadrant's moves in `Rational` boxes
      (`rotating_regrid_vs_quadrupled`): three passes — refine along the
      low face of `d1` near the axis, which conformity carries to the
      low face of `d2`; coarsen everything at level 2; refine along the
      low face of `d2` — take the 2D quadrant through 31, 16 and 34
      leaves and the 3D ones through 134 (or 176), 57 and 246. After
      every pass every leaf moved by at most one level, the quadrant is
      balanced and conforming, the full plane's leaves are exactly the
      four turns of the quadrant's, and every stored point after a fill
      equals the full plane's: worst 1.1e-15 in 2D and 3.6e-15 in 3D,
      cell, vertex and the face-centered pair, with the third dimension
      reflecting below or periodic. Without the pair's fill before the
      transfer the same comparison is off by 1.5. The interface
      schedule and the conservation test are recorded under
      [Conservation](CODE.md#conservation-at-coarse-fine-faces).
    - *Tests*, in `test/rotate_tests.jl` with the regrid oracle at the
      end of `ghost_oracles.jl` (`quadrant_preimage`, `regrid_move`,
      `formula_hook`, `rotating_regrid_vs_quadrupled`): the regrid
      against the full plane in `D = 2` and 3; the refusals and a pair's
      regrid, after which the pair fills again; the initial-data cycle
      on a quadrant, alone (3 passes to level 2) and as a pair, each
      reproducing polynomial data to 1e-10 after a fill; the interface
      schedule against the seamless leaves and its bug check; and the
      rigid-rotation advection, both orders of the pair. The file holds
      1334 tests (1092 after step 3) and runs in 50 s at one thread and
      42 s at four.
  - **Step 5 — interpolation.** *(Done, 2026-10-03.)*
    - *What was built.* The step-1 refusal is gone. `PointGeometry`
      carries the seam's pair; `fold_point` folds periodic and
      reflecting coordinates and then turns a point beyond the seam
      back, returning the orientation (amended under
      [Point interpolation](CODE.md#point-interpolation)); `locate_point`,
      the kernel and M7's host routing share it. The kernel reads
      variable `rotvars[v, r + 1]` and the factor column
      `mirror + 3^D·r`, and contracts with the exchanged multi-indices
      for an odd `r` (`contract_point!`, split out of
      `interpolate_point!` so that both calls see constant indices). A
      set with an asymmetric layout is handed no variable table and
      refuses a point beyond the seam after the launch, with the reason
      and the partner named. `inside`, `stencil_hits` and
      `stencil_position` are unchanged.
    - *Measured.* Polynomial data of degree 3 per dimension, which every
      operator and `Lagrange(4)` reproduce, at the images of 60 points
      under every turn (and the mirror below `z = 0` where `z` reflects),
      values and all first derivatives against the formula and its
      complex-step derivatives: within 1.6e-14 in 2D and 2.4e-14 in 3D,
      cell and vertex, both orders of the pair, the third dimension
      reflecting below or periodic. The value at a turned point is the
      preimage's, turned, **bit for bit**, every variable and derivative.
      Smooth data at 400 random points of the whole plane: within
      1.3e-16 of the full plane's value at the preimage, turned; at the
      point itself within 3.4e-14 for cell centering and 4.2e-3 (2D) and
      5.5e-3 (3D) for vertex centering, values and gradients, about 6e-5 for
      the values alone, which is the full plane's own lack of covariance
      (amended under [Point interpolation](CODE.md#point-interpolation)).
      `vars = [3, 2]` returns the same numbers bit for bit. Float32: the
      turned identity holds bit for bit there too, an `exclude` region
      flags a turned point as its preimage, and the values are within
      7.9e-6 of Float64's. Deliberately contracting an odd turn with the
      unexchanged derivatives puts the polynomial comparison off by 3.4.
    - *The ordinary path* (`bench/interpolate.jl`, laptop, Julia 1.13.1,
      defaults, two runs each against the 0.1.6 release): unchanged
      within the noise — at one thread 783–859 ns per point against
      799–919, at four 217–306 against 226–465, `locate_point` 96 ns
      against 93–97 — with 64 bytes more per batch (128 at four
      threads), the two new kernel arguments. The first version of the
      fold reassigned two tuples that its closures captured, which boxed
      them: 930 bytes allocated per point and 1.6x the time, on every
      forest. On a rotating quadrant (2D and 3D, `N = 16`, vertex,
      value and gradient, 49600 points) a batch allocates what an
      ordinary one does, and points spread over the whole plane, three
      quarters of them turned, cost 94 ns per point in 2D and 559 in 3D
      at one thread, against 75 and 455 for points inside the quadrant.
    - *Tests*, in `test/rotate_tests.jl`: the turned field in `D = 2` and
      3 (`turn_matrix`, `turned_values`, `complex_step`), Float32 with a
      region, and the asymmetric set's refusal, the outside points with
      the seam named, and `locate_point` beyond the seam. The file holds
      1388 tests (1334 after step 4) and runs in 60–84 s at one thread
      and 53–60 s at four. The suite, run once for steps 4 and 5
      together: 112006 tests at one thread in 8m27 (`Pkg.test`; 111710
      in 6m51 after step 3, on a machine less loaded), every one
      passing; the docs build, doctests included.
  - **Step 6 — checkpoint.** *(Done, 2026-10-03.)*
    - *What was built.* The step-1 refusal in `save_checkpoint` is gone,
      and with it the last caller of `refuse_rotating`, which went too.
      A forest with a seam writes `rotating`, `Int64[d1, d2]`, in
      `forest/`, and the file lists `features = ["brick", "rotating"]`;
      one without writes neither and lists `["brick"]`, as before M12,
      so that every file an unrotated run writes is still readable by
      0.1.6. The reader knows both features (`FEATURES`) and builds the
      forest with `rotating` through the checked `leaves` path. A field
      set with a map writes `rotation`, `Int64[nvars]`, in its group,
      read back into the constructor; the map is part of the save's
      agreed layout (`set_layout`). Both attributes are read only where
      present, so the version-1 fixtures and every version-2 file of
      0.1.6 load as before (amended under
      [Checkpoint and restart](CODE.md#checkpoint-and-restart)).
    - *Measured.* A quadrant with a symmetric vertex-centered set and
      a face-centered `RotationPair`, in 2D in `Float32x2` (polynomial
      data, which has no `sin`) and in 3D in `Float64` with a reflecting
      low face, round-trips bit for bit: the forest's pair, every set's
      map, `rotvars` and factor table, the state, and the working arrays
      after the same fill, the pair's through a pair rebuilt from the
      loaded sets. A quadrant wave — a ring about the axis, vertex-
      centered, refined where it is large, with a pair riding through
      every regrid as a pair — runs four chunks through 136, 142, 148,
      160 and 178 leaves, 25 to 29 refined blocks on the seam faces, and
      a restart after the second continues byte for byte, the wave and
      both members of the pair. The file without its feature, without
      its seam, with an unknown feature, with a pair out of range or not
      a pair, with a map that is not a signed permutation, of the wrong
      length, or missing, is refused with the reason each time.
    - *Tests*, in `test/checkpoint_tests.jl`, after the restarts: the
      round trip (`rotating_checkpoint_sets`), the restart
      (`quadrant_start`, `quadrant_chunk`, `quadrant_restore`, through
      `interrupted`), and the refusals; the step-1 refusal's test in
      `rotate_tests.jl` is gone. The file holds 658 tests (593 before)
      and runs in 77 s alone, the four new testsets about 10 s of it.
  - **Step 7 — MPI.** *(Done, 2026-10-03.)* The pack and unpack, and
    the workloads.
    - *What was built.* Nothing in `src/`: the rotated pack and unpack,
      the merged stages of a pair and the agreed refusals came with
      steps 3–5, and step 7 is their tests in process and over MPI. The
      transfer oracles of `exchange_tests.jl` carry the orientation
      (the pack supplies it, the unpack must be a plain copy with
      orientation 0), and `lockstep_pair!` runs a pair's stages merged
      as `fill_ghosts!(pair, …)` merges them. The paired fill's shared
      tags are safe as specified (amended under "Rotating seams" in
      [Ghost filling](CODE.md#ghost-filling)).
    - *In process.* On the quadrants of `rotating_forest` — 10 leaves in
      2D, 22 in 3D with the third dimension reflecting below and 29 with
      it periodic, 21 of 73, 155 of 517 and 217 of 737 transfers
      rotated — over 2, 3 and 5 simulated ranks, for a scalar and
      vector, cell- and vertex-centered, and for both members of a
      face-centered pair: the local and the sent-and-received transfers
      are the serial ones with their orientations and factor columns,
      both ends of every message derive one layout, and every point is
      written once per stage; 6, 8 and 14 rotated transfers cross
      ranks in 2D at 2, 3 and 5 ranks, 45–125 in 3D. In lockstep, and
      through `MailboxCommunicator` at 3 and 5 ranks, every rank's
      array, ghosts included, is the serial fill's bit for bit, the
      single set's and the pair's, with the turned `−0` of a zero
      component kept (38 to 609 per serial fill of a single set, 84 to
      996 of a pair). Over
      `GatherCommunicator`, `regrid!` of a single set and a pair
      together at 3 and 5 ranks, and `adapt_to_initial_data!` from one
      leaf at the axis at 3 ranks (two empty), alone and as a pair, give
      the serial leaves, passes and arrays bit for bit; routed
      `interpolate` over the whole plane (three quarters of the points
      turned back) is the serial one bit for bit at 3 ranks and at more
      ranks than leaves, and a point beyond the seam of a pair's member
      on one rank is refused on all three, that rank with its reason.
    - *Over MPI.* `mpi_workload.jl` gained a rotating quadrant: the
      wave, vertex-centered in 2D (`Q2v`, 27 leaves) and cell-centered
      in 3D over a reflecting low face (`Q3c`, an octant, 57 leaves); a
      single set with a zero `v_2` and a pair with zero second variables
      through a fill, a regrid that refines along the seam and coarsens
      off it, interpolation of 257 points of which 193 are turned back,
      and a checkpoint saved and loaded at this rank count and at the
      others (`rotating_cross`, `QC`), the pair rebuilt and refilled to
      the bytes it had (`Q2`); a single leaf at the axis (`QE2`), which
      leaves every rank but one empty, through the fill, the wave, a
      pair's fill, interpolation from rank 0 alone, a refinement that
      gives every rank blocks, the coarsening back and a checkpoint;
      and two refusals on rank 1 only, a point beyond the seam of a
      pair's member and such a member regridded alone where the others
      regrid the pair, each refused on every rank. Run by hand,
      serially in 53 s and at `-n 3` and `-n 2` (one thread a rank)
      in 66 s and 63 s against about 55 s before, every line agrees but
      the `#` lines, and the sums to `rtol = 1e-12`; 66 rotated
      transfers cross ranks at `-n 3`, 18 at `-n 2`. `mpi_tests.jl`
      asserts the new lines: 206 tests (179 before), in 1m11 alone on
      the concurrent path.
    - *Collective refusals.* Every refusal M12 added was checked for
      one rank refusing alone. The forest's are local and see the same
      arguments and the same replicated leaves on every rank. The field
      set's `rotation` and `RotationPair`'s checks are local, as every
      field-set check is, and depend only on the arguments; the plain
      fill's refusal of an asymmetric set depends on the layout alone
      (amended in step 3), so `fill_ghosts!`'s checks stay rank-local
      on purpose. `regrid!`'s pair checks and its refusal of an
      asymmetric set alone run inside `collective_checks`, and
      `interpolate`'s refusal beyond the seam is decided on the host
      before the routing and agreed with the outside points; the
      workload shows both refused on every rank. The checkpoint's map
      is in the agreed layout (step 6). As with `parity`, a `rotation`
      that differs between ranks is not caught: the schedule is built
      from the forest and the layout, not from the map, so it would
      fill wrong data without a hang; recorded, not changed.
    - *Tests.* `exchange_tests.jl` 9840 tests (9491 before) in 49 s
      alone (38 s), `regrid_exchange_tests.jl` 1951 (1857) in 31 s
      (24 s), `interpolate_exchange_tests.jl` 298 (204) in 16 s (14 s),
      `mpi_tests.jl` 206 (179). The suite, run once for steps 6 and 7:
      112635 tests at one thread in 7m27 (`Pkg.test`; 112006 in 8m27
      after step 5), every one passing; the docs build, doctests
      included.
  - **Step 8 — threads and device, and the wave.** *(Done, 2026-10-03.)*
    - *The wave on a quadrant against the full plane*, the acceptance
      test left from the list above (`test/rotate_tests.jl`,
      `rotating_wave`): the scalar wave and a two-component vector wave,
      state `(v_x, v_y, ∂ₜv_x, ∂ₜv_y)` with `rotation = (−2, 1, −4, 3)`,
      on the quadrant of `quadrant_and_full` (refinement to level 2 along
      both seam faces and at the axis) and on the full plane, order 4,
      RK4 to a quarter period, the exact solution in the hook on the
      outer faces of both. The exact solution is the sum of the four
      turns of one standing mode with no symmetry of its own, summed as
      `(t₀ + t₂) + (t₁ + t₃)`: at the turned point the terms come round
      as `(t₁ + t₃) + (t₂ + t₀)`, the same bits, since floating-point
      addition commutes; so the data is covariant bit for bit, and so is
      its gradient, the vector. The Laplacian adds the two neighbours
      before subtracting `2u₀`, which makes a point and its image compute
      the same bits too. *Measured* (`N = 16`, 143 steps on both):
      cell-centered, `linf` 0.0046035106829825 on the quadrant against
      0.0046035106829834 on the plane, and every stored point, ghosts
      included, within 1.9e-13 of the plane's (4.2e-13 for the vector).
      Vertex-centered, `linf` agrees to the last bit, but the stored
      points differ by 1.9e-4 (vector 3.2e-4), and that is the *full
      plane's* fault: its solution is not covariant itself, by 2.0e-3
      (3.7e-3) under a turn, because which block owns the shared plane
      of a coarse-fine face — the one above it — does not turn with the
      mesh, so a plane the coarse block evolves becomes, a half turn
      away, one the fine block evolves. The quadrant is covariant by
      construction; the test asserts it within the plane's own defect.
      The vertex-centered quadrant owns both seam planes, `x = 0` and
      `y = 0`, which are the same 63 points under the turn: after the
      evolution they are equal **bit for bit**, scalar and vector. Rates
      on the quadrant over `N = 8, 16, 32`, `l2` and `linf`: cell 2.04
      and 2.01 (scalar), 2.02 and 2.00 (vector); vertex 2.04 and 2.00,
      2.02 and 2.00. The two testsets take about 12 s, mostly
      compilation.
    - *Threads.* `thread_workload.jl` gained two rotating quadrants,
      cell-centered with `G = 2` (`D2ocq`) and vertex-centered with
      `G = 1` (`D2ovq`): a ring about the axis, so that the refinement
      reaches both seam faces and the axis, through the adapt, evolve,
      regrid, evolve cycle, interpolation over the whole plane, and a
      face-centered `RotationPair` filled as a pair (39 rotated
      transfers in the final schedule). Its output is the same at one
      thread and at four; the script takes 26.7 and 25.4 s.
    - *Device.* `gpu_tests.jl` gained a rotating fill — the `NaN` test
      of `undefined_rotated_ghosts`, cell and vertex, in 2D and in 3D
      over a reflecting low face, and a face-centered pair against the
      CPU — and interpolation through the seam against the host. The
      oracles' formulas had to be made device-clean: their constants are
      now converted to the argument's real type (`literal`), the data
      closure carries the third dimension's kind as a `Val` (a `Symbol`
      is not plain data), and `outofplane` no longer builds a `Set`;
      `Float64` results are unchanged bit for bit. On this laptop's
      Metal GPU (`Float32`, a scratch environment that develops this
      checkout and adds Metal): the rotating testsets pass, 23 tests on
      Metal and 46 on the CPU in 43 s, compilation included, and the
      `NaN` fill reproduces the polynomial data to 3.6e-7 in 2D and
      8.3e-7 in 3D on Metal, as on the CPU in `Float32`.
      `mpi_device_workload.jl` gained a rotating quadrant (`Q2v`, 15
      leaves, the vertex-centered wave) and a face-centered pair
      (`QP2`); `mpi_device_tests.jl` passes on Metal, 60 tests in 1m59
      (serial 35 s, `-n 2` 41 s, `-n 3` 42 s; 1m45 before M12), with 8
      staged messages for `Q2v` and 16 for `QP2` at `-n 3`.
  - **Step 9 — measurements**, as listed above. *(Done, 2026-10-03.)*
    All on the laptop (Apple silicon, 12 cores), Julia 1.13.1 unless
    stated.
    - *The ordinary fill.* `bench/ghosts.jl` at `-t 4` with its defaults
      (`D = 3`, `N = 8`, 4 roots, 10 variables, `p = 4`), this checkout
      against a pristine copy of 0.1.6 with the same manifest, run
      alternately twice each; seconds and bytes per call:

      | | 0.1.6 | M12 |
      |---|---|---|
      | uniform `fill_ghosts` | 0.641, 0.635 ms; 50208 B | 0.516, 0.517 ms; 50208 B |
      | uniform `ghost_schedule` | 0.217, 0.219 ms; 441888 B | 0.143, 0.141 ms; 406592 B |
      | two-level `fill_ghosts` | 3.81, 3.77 ms; 310144 B | 3.53, 3.53 ms; 310144 B |
      | two-level `ghost_schedule` | 2.52, 2.50 ms; 4976688 B | 1.86, 1.87 ms; 4653648 B |

      A fill allocates exactly what it did, and it is not slower: 19 %
      and 7 % faster in these runs, a difference not investigated (step
      3 measured the fills equal, 0.52 against 0.51 ms, on a quieter
      machine). The schedule builds are 8 % and 6 % smaller and 35 % and
      26 % faster, from step 3's function barrier (`local_groups`).
    - *The quadrant against the full plane*: step 8, and the single
      fills of steps 3–5.
    - *The suite.* 112715 tests at one thread in 7m52 (`Pkg.test`, 8m01
      wall clock) and 112767 at eight threads in 7m33 (7m43), every one
      passing, against 110606 in 6m32 and 110658 in 6m28 after M7. On
      Julia 1.11.9, on a copy without manifests (the procedure in
      `CLAUDE.md`): 112715 tests in 8m09, every one passing. M12 added
      about 2100 tests; `rotate_tests.jl` holds 1421 of them and takes
      about 56 s alone at four threads, nearly all compilation.
    - *Downstream*, each in a scratch copy whose `Project.toml` and
      `test/Project.toml` name this checkout under `[sources]`, the real
      repositories untouched: TreeWave 310 tests in 1m17 (1m22 against
      M7), TreeHydro 12447 tests in 5m08 (5m00), both at one thread and
      all passing; neither uses the seam. TreeGeneralizedHarmonic's
      suite takes about 19 minutes, so only its `prerequisite_tests.jl`,
      which names the unexported TreeAMR functions it relies on, was run:
      52 tests, passing.
  - **Step 10 — documentation and status.** *(Done, 2026-10-03.)* The
    `rotating` keyword is documented in `Forest`'s docstring and
    `rotation` in `FieldSet`'s, both already on their pages, and
    `RotationPair` is on the storage page; the guide gained a section,
    "Rotating symmetry", with a doctest of a quadrant, a velocity's map
    and a face-centered pair; README and the guide's status say M12;
    `CLAUDE.md` gained the architecture bullet "Rotating seams are
    oriented transfers", the oracles and the workloads in its tests
    paragraph, and the new timings. The docs build, doctests included.
    The repository keeps no changelog; the release commit says what
    changed. M12 is additive — the keywords `rotating` and
    `rotation`, the export `RotationPair`, the pair forms of
    `fill_ghosts!`, `regrid!` and `adapt_to_initial_data!`, and a
    checkpoint feature that only a rotating forest writes — so it is a
    `0.1.x` release: *released as 0.1.7 (2026-10-04)*, together with the
    interpolator's second derivatives from `main`.

### M13 — Nested-mesh ghost fill

- **M13 — Nested-mesh ghost fill.** *(Planned 2026-10-19. Done
  2026-10-20.)* TreeGeneralizedHarmonic reported
  (eschnett/TreeGeneralizedHarmonic.jl#11) that on a nested mesh a
  distributed `fill_ghosts!` does not strong-scale. Its mesh has four
  levels and three coarse-fine shells, 232 blocks of `32³`, `G = 3`,
  prolongation order 6, vertex-centered; the fill took 9.5 ms on one
  H200, 15–16 ms on four with HPC-X and 42 ms on four with MPICH_jll,
  and on the CPU prolongation was 600 ms of a 1266 ms right-hand side.
  The plan found two causes in TreeAMR: the prolongation stages ran one
  after another, each on the one rank that owns its level's coarse
  sources, so the critical path was the sum over the levels; and every
  prolonged point summed the full `6³` tensor product, although in
  vertex-centered refinement every other fine point along a dimension
  sits on a coarse node, whose column is an exact one among exact
  zeros. Steps 1 and 2 change neither a ghost nor a digest for finite
  data; step 3 measures them; step 4, a partition balanced per class
  of leaves, Erik decided to add as an option rather than as a new
  default, and parked after it was measured. The report's third
  request, receiver-side prolongation, and a sum factorization across
  targets, which would change the rounding, were left out of the
  round; the first is open in CODE.md, with its measurement.
  - **Step 1 — a column with one nonzero weight takes one tap.**
    *(Done, 2026-10-19.)* `Stencil1D` gained `single`, and
    `stencil_sum` branches on it along each dimension; the argument
    that it is bit-identical for finite data, and the test that
    compares every group with and without it, are in CODE.md ("A
    column with one nonzero weight takes one tap"). On the H200 it
    made each prolongation stage 2.27× slower (below), so the same day
    the flat launch, a device's, was made to take the full sum.
  - **Step 2 — independent levels run as one group of stages.**
    *(Done, 2026-10-19.)* `GhostSchedule`'s `stagegroups`, decided per
    rank from the host stencils (`stage_groups`), and one wait per
    group; deadlock freedom by induction on the level. The tests:
    "Independent prolongation levels run as one group", "A level that
    reads what the level below writes runs after it", "A grouped fill
    is the same in any order within the group", a mailbox test with
    messages at two and three ranks, and the nested octant at three
    ranks in `mpi_workload.jl` (case N3).
  - **Step 3 — measurements.** *(Done, 2026-10-20.)* `bench/nested.jl`
    is the downstream's mesh: the reflecting octant `[0,32]³` of `4³`
    roots, cubes nested to level 3, 232 blocks, 20 variables, `G = 3`,
    order 6, vertex-centered, `Float64`, `N = 16` on the CPU and 32 on
    the H200s. It times the fill, phase 1, every stage and stage group,
    the packs, unpacks and locals, per rank in synchronized windows,
    and counts each prolongation message's footprint.
    `bench/symmetry_nested.sh` runs it for several checkouts in one
    job. Times are the slowest rank's, in ms.
    - *Round 1* (2026-10-19; jobs 578814–578817; CPU cn082, EPYC 7532,
      one rank a NUMA domain; H200 cn113): 0.2.3 (a1f742f), step 1
      (3ea7129), and step 2 on top (055c935). On the CPU each
      prolongation stage went from 368 to 100 ms with step 1; on the
      H200 from 1.8 to 4.1 ms, the regression. Four H200s under HPC-X
      direct filled in 15.5, 25.0 and 14.9 ms.

      | fill, ranks × threads | 0.2.3 | step 1 | steps 1–2 |
      |---|---|---|---|
      | 1 × 1 | 1561 | 758 | 753 |
      | 2 × 1 | 1374 | 567 | 568 |
      | 4 × 1 | 1109 | 414 | 285 |
      | 8 × 8 | 352 | 112 | 74 |

    - *Round 2* (2026-10-20; jobs 578974–578978, 579035, 579048,
      579058 and 579059; CPU cn093 and cn102, EPYC 7543; H200 cn111
      and h200q): 0.2.3, the branch with the device's full sum under
      the contiguous split (5ec5db9, `curve`), and the same under
      `partition = :levels` (`levels`). `bench/ghosts.jl`, the
      cell-centered control, was within 1–4 % between 0.2.3 and the
      branch.

      | CPU, ranks × threads | 0.2.3 | `curve` | `levels` |
      |---|---|---|---|
      | fill, 1 × 1 | 1293 | 598 | 595 |
      | fill, 2 × 1 | 1157 | 462 | 541 |
      | fill, 4 × 1 | 949 | 236 | 300 |
      | fill, 8 × 8 | 305 | 58.3 | 93.1 |
      | phase 1, 4 × 1 | 96.2 | 95.5 | 150 |
      | phase 1, 8 × 8 | 17.5 | 17.3 | 29.5 |
      | phase 2 in sequence, 4 × 1 | 855 | 253 | 131 |
      | phase 2 grouped, 4 × 1 | – | 143 | 82.4 |
      | phase 2 grouped, 8 × 8 | – | 38.0 | 44.1 |

      At 4 × 1 the packs per rank (ranks 0–3) were, under `curve`,
      0 / 0 / 66.6 / 1.2 ms for level 2 and 0 / 62.5 / 0 / 0 for level
      3; under `levels` 13.8 / 11.6 / 13.5 / 13.5 and 19.0 / 18.5 /
      12.2 / 18.4. Each rank sent 26k–56k points in phase 1 under
      `curve` and 165k–186k under `levels`.

      | H200, fill | 0.2.3 | `curve` | `levels` |
      |---|---|---|---|
      | 1 GPU | 7.90 | 7.90 | 7.92 |
      | 2 GPUs, HPC-X staged | 10.5 | 7.39 | 19.2 |
      | 2 GPUs, HPC-X direct | 11.0 | 9.92 | 14.1 |
      | 2 GPUs, MPICH_jll | 18.4 | 17.5 | 57.1 |
      | 4 GPUs, HPC-X direct | 14.3 | 9.07 | 14.6 |
      | 4 GPUs, HPC-X staged | 23.8 | 14.9 | 26.4 |
      | 4 GPUs, MPICH_jll | 34.2 | 24.7 | 62.0 |
      | phase 1, 4 GPUs, HPC-X direct | 3.68 | 3.59 | 8.44 |
      | phase 2, 4 GPUs, HPC-X direct | 11.1 | 10.9 | 5.92 |
      | phase 2 grouped, the same | – | 5.45 | 5.43 |

      With the full sum each prolongation stage on one H200 took
      1.81 ms again. TreeGeneralizedHarmonic's `bench/mpi_breakdown.jl`
      (its commit 0742491), in a scratch copy, a whole time step and its
      speedup over one GPU (156.1 ms on 0.2.3, 156.5 on the branch):

      | step | 0.2.3 | `curve` | `levels` |
      |---|---|---|---|
      | 2 GPUs, HPC-X staged | 104.2 (1.50×) | 92.4 (1.69×) | 130.9 (1.19×) |
      | 4 GPUs, HPC-X staged | 111.0 (1.41×) | 87.2 (1.79×) | 127.2 (1.23×) |
      | 4 GPUs, MPICH_jll | 159.4 (0.98×) | 134.5 (1.16×) | 253.5 (0.62×) |

      Its fill at four GPUs under HPC-X staged took 24.0, 15.3 and
      24.5 ms.
    - *The footprint* of each prolongation message, the distinct
      coarse points its stencils read against the fine target points it
      carries: 0.55–0.70 at `N = 32` over eight ranks, 0.62–0.65 at
      `N = 16`, against CODE.md's earlier estimate that the two are
      about the same (in "The exchange: the sender computes" now).
  - **Step 4 — a partition balanced per class of leaves, as an
    option.** *(Built 2026-10-19; measured and parked 2026-10-20.)*
    Erik's decision was an option, the contiguous split staying the
    default, so that nothing changed for an application that did not
    ask, and the benchmarks and the downstreams would decide the
    default later.
    - *The rule, chosen by counting* (`bench/partition_cost.jl`,
      2026-10-19): each prolongation charged to its source's owner as
      target points times nonzero taps, the most-loaded rank against an
      even split, the stages in sequence and grouped, and the phase-1
      target points that cross ranks. Plain per-level, rotated, was
      2.26 in sequence and 1.39 grouped at four ranks; the face-aware
      rule, whose class is the level and the kind of prolongation
      source (none, across an edge or corner only, across a face; a
      face source costs some hundred times a corner source), with each
      class's pieces rotated, was the best, and Erik chose it:

      | P | contiguous, seq / grp | face-aware, seq / grp | phase-1 halo, contiguous / face-aware |
      |---|---|---|---|
      | 2 | 2.00 / 1.33 | 1.00 / 1.00 | 36k / 421k |
      | 4 | 3.42 / 1.87 | 1.05 / 1.01 | 175k / 680k |
      | 8 | 4.56 / 1.97 | 1.38 / 1.13 | 374k / 869k |

    - *What was built* (`partition = :levels`): each class's leaves,
      in curve order, cut into `P` equal pieces, piece `k` to rank
      `(k − 1 + s) mod P`, with `s = ⌊P · frac(ℓ/φ² + kind/2)⌋`, which
      depends on the class and `P` only, so a regrid moved no leaf of a
      class it left alone; the rotation by the class index that the
      counts were first taken with gave every source class one residue
      when 3 divides `P`. An immutable `Partition` per generation and
      rank count in `ForestState` (owner per leaf, the owned leaves,
      their inverse, every rank's runs); `ownedleaves` exported;
      `blockrange` refusing under the option, serially too, since an
      answer right only serially would pass every serial test, and a
      new return type would have broken every caller under the
      default; the flags' gather put back in curve order; the policy in
      the forest digest; every offset site going through the
      `Partition`; and the in-process exchange, regrid and
      interpolation tests under the contiguous split, `:levels` and a
      round-robin test policy, bit for bit against serial.
      `bench/replicated.jl` (cn093) priced its build at 227 ms for
      180224 leaves at four threads, and a whole `regrid!` on one rank
      at 384 / 270 ms refining / coarsening against 32 / 22 under the
      contiguous split.
    - *Parked* (2026-10-20, Erik). It balanced the packing, as counted,
      and multiplied the phase-1 halo, about four times at four ranks
      and 7–15 times at two, which cost more than the balance gained at
      every rank count (round 2 above). The commits stay on the branch
      `eschnett-claude/partition-levels`; `bench/partition_cost.jl`
      stays here as the record of the counts.
  - **Verification** (2026-10-20, the laptop, Apple silicon, Julia
    1.13.2, with the partition commits taken out of the branch): the
    suite passes, 130365 tests in 10m40 at one thread and 130417 in
    10m03 at eight; `thread_workload.jl` at one and four threads prints
    what 0.2.3 prints, and the serial `mpi_workload.jl` too but for the
    six lines of the new case N3; at three ranks the workload agrees
    with serial in every line but the `#` lines and the last digits of
    the `sum` lines; the docs build, doctests included.

### M14 — Half-turn symmetry

- **M14 — Half-turn symmetry.** *(Specified 2026-10-21. Done 2026-10-21.)* The π-symmetry
  of Cactus's RotatingSymmetry180, as specified in [PLAN.md](PLAN.md#m14--half-turn-symmetry),
  under "Half turn" in [Domain and boundaries](CODE.md#domain-and-boundaries)
  and *Half turns* under "Rotating seams" in
  [Ghost filling](CODE.md#ghost-filling). The decisions are under
  [Open questions](#open-questions). The design found one thing M12's
  deferral had not named: a half turn flips the dimension tangential to
  the seam, which a quarter turn never does, and in a vertex-like `d2`
  half-open ownership does not survive the flip, so the seam slab's
  partition along `d2` moves up a plane (checked by hand for every copy
  and restriction range in the design, then by the `NaN` test).
  *Accept:*
  - **refusals**, each with its reason: every case listed for the forest
    and the field set, a leaf list not conforming at the seam, and a
    `RotationPair` over a half-turn forest;
  - **the neighbor oracle**: the half plane's oriented neighbors equal the
    images of the neighbors in an independently built *unfolded* forest of
    `2M₁ × M₂` roots, made by turning the leaves with exact `Rational`
    boxes, on random refinements and after `balance!`; the unfolded forest
    is 2:1 balanced and the seam conforming;
  - **no ghost undefined, and none read before it is defined**, in
    `D = 2` and `3` with `z` periodic, outer or reflecting at its low
    face, for every centering, rotated restrictions and prolongations
    included (which a half turn has in 2D, at the seam's edges);
  - **`halfturn_vs_doubled`**: data covariant under the half turn and not
    polynomial, on a refinement symmetric under it that reaches the seam
    and the axis, where every stored point, ghosts included, equals the
    full plane's within `1e-13`, cell, vertex and face centering, under
    half-open and symmetric walls;
  - **write counts**: the schedule partitions the stored points, and every
    hook region's image leaves through an outer face;
  - **the wave equation on a half plane against the full box**, a scalar
    and a vector wave: `linf` equal to the full box's to `rtol = 1e-8`,
    the vertex-centered seam half-planes equal to each other as measured,
    and the rate 2;
  - **a regrid across the seam**, conformity kept, no block moved by more
    than one level, the ghosts afterwards equal to the oracle's;
  - **conservation through the seam** under the rigid rotation, with the
    fixup, to roundoff;
  - **interpolation beyond the seam**: values and first derivatives;
  - **MPI**: lockstep packs in process, bitwise with a turned `−0`, and a
    half-turn case in `mpi_workload.jl` at `-n 2` and `-n 3`; a cycle in
    `thread_workload.jl`, a fill in `gpu_tests.jl`;
  - **TreeIOHDF5**: a round trip and a restart that continues byte for
    byte.
  - **Step 0 — specification.** *(Done, 2026-10-21.)* CODE.md, PLAN.md
    and this record.
  - **Step 1 — the forest.** *(Done, 2026-10-21.)* The keyword and its
    refusals (`check_halfturn`), the signed encoding `(d1, −d2)` in
    `rotating` with `ishalfturn`, `seam_plane`, `halfturn_dims` and
    `seam_keywords`, and the real node through `unrotate_node`'s new
    argument `n2` (zero for a quarter turn, so its `r = 2` is the same
    map). Everything else in the tree — `real_direction`,
    `virtual_offset`, `balance_slack`, `balance!`, `isbalanced`,
    `check_leaves`, regrid completion, the buffer — needed no change,
    as the plan expected: conformity is "a face direction across a
    nonzero orientation", which a half turn's one face satisfies.
    `oriented_neighbors`, `seam_offset` and the schedule's `plane`
    read the raw pair and now go through `seam_plane`. The neighbor
    oracle, on random half planes before and after `balance!`, found no
    mismatch and met every `(r, kind)` for `r ∈ {0, 2}`.
  - **Step 2 — field sets.** *(Done, 2026-10-21.)* `halfturn` on
    `FieldSet`, stored beside `rotation`; `halfturns_of` with the
    shape checks shared with `rotation` (`signed_map`); `seamtables`
    puts the map itself in column 3; `symmetric_layout` is true for
    every layout; `RotationPair` refuses a half-turn forest.
  - **Step 3 — the schedule.** *(Done, 2026-10-21.)* `GroupKey.shift`,
    `target_range`'s shifted ranges (`shifted_range`), `seam_shift`, and
    the shift threaded through every stencil builder and the hook's
    regions and clamps. The kernel is unchanged. Measured: without the
    shift the `NaN` test leaves 9 to 4720 ghosts undefined in vertex-like
    `d2` cases (2D and 3D, `p = 2, 4`); with it, none, and the polynomial
    data is reproduced to 1.8e−15. Without state 2, the symmetric-walls
    exception, the same test with the low walls poisoned leaves 3 (2D)
    and 116–204 (3D) `NaN`s; with it, none. Against the full plane, the
    smooth data agree to 6.7e−16 where `d2` is cell-like; where it is
    vertex-like they differ by 4.1e−7 (2D) and 1.8e−4 (3D), at the
    points where levels meet along `d2` in the seam slab, and the pairs
    of differing points are each other's images, the half plane
    interpolated at one and the full plane at the other. This was not
    foreseen in the design, whose acceptance asked for `1e-13`
    everywhere; the half-open asymmetry M12 found for interpolation
    (step 5 of M12) reaches the ghosts here because the turn flips the
    tangential dimension. The test asserts the measured bounds.
  - **Step 4 — regrid, initial data, interface, conservation.** *(Done,
    2026-10-21.)* No source change beyond step 1's. A regrid against the
    doubled plane: exact for cell-like `d2` (2.7e−15), 4.2e−6 (2D) and
    1.9e−4 (3D) for vertex-like `d2`, the parent's differing ghosts
    carried in by prolongation. The rigid rotation conserves the mass to
    8.1e−15 over 136 SSPRK3 steps while 90 % of it crosses the seam; the
    negative control drifts 1.5e−4, less than M12's 1.9 %, because less
    of the bump crosses a refinement boundary.
  - **Step 5 — interpolation.** *(Done, 2026-10-21.)* `PointGeometry`
    carries the positive plane and a `half` flag; `fold_point` and
    `turn_point` turn about the centre plane. Polynomial data to
    2.2e−14, the turned identity bit for bit, and smooth data at the
    point itself 3.1e−14 (cell) and 4.1e−4 / 2.3e−3 (vertex, 2D / 3D),
    as for M12.
  - **Step 6 — MPI, threads, device.** *(Done, 2026-10-21.)* The test
    sites that rebuild a forest by hand splat `seam_keywords`. In
    process: transfers, layouts, write counts and values bit for bit
    with a turned `−0`, over 2, 3 and 5 ranks; a distributed regrid and
    interpolation. `mpi_workload.jl` gained `H2v` and `H2`; at 2 and 3
    ranks every line matches the serial run, with 52 and 44 rotated
    transfers received. `thread_workload.jl` gained `D2ovh`, the same
    bits at 1 and 4 threads. `gpu_tests.jl` gained a half-turn fill and
    interpolation, run on the CPU backend here; Metal by hand is still
    to do. No launch path changed (the kernel and `TransferGroup` are as
    they were; only the schedule's `plane` is computed differently), so
    no compile-time comparison was run.
  - **Step 7 — the wave.** *(Done, 2026-10-21.)* A scalar and a vector
    standing wave invariant under the half turn bit for bit. Cell
    centering agrees with the full plane to 3.0e−13 at every stored
    point. Vertex centering lies within the full plane's own covariance
    defect (2.1e−4 against 3.5e−3), and so does its `linf`. The two seam
    half-planes `(0, y)` and `(0, −y)` were expected to stay equal, as a
    quarter turn's seam planes do, and do not: they differ by 9e−6
    (`K = 1`) and 4.7e−5 (`K = 2`) after 143 steps, because the turn
    reverses `d2` along the seam, which exchanges an evolved low wall
    with a hook-filled high one and moves a coarse-fine face's shared
    point to the other block. On a uniform half plane with symmetric
    walls they stay equal bit for bit, which the test asserts; CODE.md
    records the rest under *Half turns*. Rate 2 in every case.
  - **Step 8 — measurements, documentation, release.** *(Done,
    2026-10-21.)* `bench/ghosts.jl` (D = 3, N = 8, 4 roots, 4 threads)
    against 0.2.3: the schedule build allocates 0.6 % more on the
    uniform mesh (422,416 bytes against 420,000) and 2.7 % more on the
    two-level one (4,892,672 against 4,763,872), from the larger
    `GroupKey`; fill times and allocations unchanged within the noise.
    The suite takes 8 min 49 s at eight threads, 116,813 tests, and
    after the merge with 0.2.4 9 min 39 s, 131,748 tests. The
    guide gained "Half turns" with a doctest; README, the guide and
    CODE.md say M14; the version is 0.2.5, additive. TreeIOHDF5 saves
    the forest's pair under a new feature `halfturn` and each set's map,
    on a branch of its own, with `=0.2.5` appended to its `[compat]`;
    its 889 tests pass against this checkout. Downstream, in scratch
    copies developing this checkout: TreeWave's 349 tests pass (1 min
    20 s), TreeHydro's 12,679 (5 min, with the TreeIOHDF5 branch).
    Tagging, registering and the TreeIOHDF5 release are Erik's.

### M15 — Folds over points

- **M15 — Folds over points.** *(Designed 2026-10-22 with
  TreeGeneralizedHarmonic. Done 2026-10-22.)* `mesh_fold` and
  `block_fold`, with the wrappers `Sum`, `Max` and `Min`, the typed `op`
  `TreeAMR.combine` and `addto`, as designed under
  [Folds over points](CODE.md#folds-over-points). How the design came
  about is in [Folds over points](#folds-over-points) above. The work is
  one change on branch `eschnett-claude/fold`.

  *Accept:*
  - **`test/fold_tests.jl`**, in `D = 1, 2, 3`, cell- and
    vertex-centered:
    - every owned point is visited once, its `p.x` bit for bit
      `coordinates`, and its spacing, level, block and index those of
      the tree, with no ghost read;
    - several variables at once from either array, each block
      bit-identical to a host fold in index order;
    - the extrema and counts of `mesh_mapreduce` exactly, its sums to
      roundoff;
    - shells and half-shells against a host loop, with points on the
      half-shells' plane in neither half;
    - a tag against a 0/1 weight;
    - the host path against the lane path at 7, 64 and 256 lanes;
    - the wrappers, including NaN and the `MethodError`s;
    - the lane count against the 64 KB cap;
    - a `Float32` set, with `@inferred`;
    - the refusals, each with its reason.
  - **`test/gpu_tests.jl`**: a binned, tagged fold against the host on
    every backend.
  - **`test/thread_workload.jl`**: a per-level fold line, bit-identical
    across thread counts.
  - **`test/mpi_workload.jl`**: fold lines, exact at any rank count, with
    the sum marked.

  *Measured* on one H200 on 2026-10-22 (job 580862 on cn113,
  `bench/symmetry_fold.sh`), with `bench/fold.jl` on 842 blocks of `32³`
  (27.6 M points, 22 variables, vertex-centered, `Float64`, the
  downstream's 856 blocks in the downstream's brick):

  | | time |
  |---|---|
  | one one-slot `mesh_mapreduce` | 0.27 ms |
  | 280 of them, the row's reductions | 81 ms |
  | the shells fold, 18 bins of 7 numbers (1,008 bytes) | 35 ms |
  | the levels fold, the whole region, the band and 4 levels | 12 ms |
  | the fused fold, both in one (1,344 bytes) | 56 ms |

  At `16³` (3.45 M points) the same five take 0.12, 37, 6.5, 5.0 and
  9.2 ms. From these numbers:

  - **A reduction is cheaper than TreeGH inferred.** It costs about
    0.3 ms, against TreeGH's upper bound of about 15 ms.
  - **The two separate folds beat the 280 reductions only modestly**
    (47 ms against 81). The fold's gain is the monitor re-runs it makes
    unnecessary, 30 to 80 s a row.
  - **The fused fold is slower than the two separate ones.** It reads
    the slots once, but its larger accumulator spills more, as TreeGH
    expected. At these times nothing is worth tuning, so the device's
    lane cap and register use stay untuned.

  The suite at eight threads on the laptop passes, 132,061 tests in
  10 min 35 s, with other work on the machine.

  The suite on the H200's CUDA backend ran 133,559 tests in 32 min:
  133,274 pass, including the fold's GPU testset in all four cases. None
  of the rest is in code this change touches:
  - **275 failures** in `ghost_tests.jl`'s "The flat launch and the copy
    path fill bit for bit" (D = 3). On cn113's Sapphire Rapids CPU the
    two CPU launch forms keep different NaNs where two NaNs meet in an
    addition. eschnett/TreeAMR.jl#29, merged beside this change, makes
    the test compare every NaN as one pattern.
  - **10 errors** in two older GPU testsets, "bounded point values are
    clamped on the device" and "symmetric walls are written on the
    device". Their test callbacks close over a `Type`, which CUDA refuses
    as a kernel argument; only a device shows it.

  TreeGH's own before-and-after timing of its row is TreeGH's to run. The
  version is 0.2.6, additive. No companion name changes, but TreeIOHDF5
  pins exact versions, so it needs `=0.2.6` appended to its `[compat]`.

### M16 — Element centering

- **M16 — Element centering.** *(Specified 2026-10-30. Done 2026-10-31,
  steps 1–8.)* An `:element` centering for element-local discontinuous
  Galerkin schemes, TreeWaveOLDG's OLDG first, whose refined forests it
  allows: `elementcentered(D)` with the order `P` on the field set, the
  `ElementLocal` family, a faces-only fill in one stage, and a regrid by
  `I` and the exact projection, as designed under *The element
  centering* in [Centerings](CODE.md#centerings) and the element-local
  family under [Operators](CODE.md#operators). The work is branch
  `eschnett-claude/element-centering`.

  *How the design came about.* TreeWaveOLDG ran OLDG on uniform forests
  only: its `check_layout` refused a refined forest, because the
  coarse-fine ghosts and the regrid transfer interpolated equally spaced
  cell centres. The proposal, "Element-local DG stencils (proposed)" in
  CODE.md's open questions (2026-10-15), had set out what fitted already
  and what a refined forest would need:
  - *What fitted already.* A block holds `E = N/(P+1)` elements per
    dimension; the node-duplicated layout owns as a cell-centered
    dimension does, and at `G = 1` the existing exchange already gave
    OLDG its outside value on a uniform forest: a same-level copy put
    the neighbour's low face node into the high ghost, the reflecting
    mirror put the face node into the low one, an outflow copy gave
    `ψ* = ψ`. So an application could run OLDG on an unrefined forest
    with `cellcentered(D)`, `G = 1`, operators that never ran, and node
    positions of its own, which TreeWaveOLDG did.
  - *What a refined forest needed.* A Gauss–Lobatto centering with `P` on
    the field set, positions and the GLL norm at the nodes, `N`
    divisible by `2(P+1)`, and an element-local operator family:
    prolongation by the coarse polynomial at the fine nodes, and
    restriction by the `L²` projection of the two fine polynomials,
    with the weights built in `BigFloat`. Point interpolation would need
    an element basis.
  - *What it worried about.* A ghost placed by its distance from the
    face would have to learn which side of the discontinuity it takes
    its value from; the summation-by-parts argument assumes conforming
    faces, so an interpolated neighbour might lose the energy estimate,
    with mortar projections as the known remedy; and the ghost operators
    would have to be tested for stability, not only order.

  Erik's decisions on 2026-10-30: an element centering with `P` a
  field-set property, as proposed, rather than an operator family on
  cell sets; the energy-compatible coarse ghost `R`, so that the
  discrete energy stays an exact invariant across coarse-fine faces;
  and, for TreeWaveOLDG, static refined forests first, then adaptive
  refinement, with its particle code still refusing refined forests.
  The specification added the faces-only fill, which makes the fill one
  stage and removes the structural change the proposal worried about,
  and the regrid's exact projection.

  *Steps.*
  1. **The tables** (`src/elements.jl`): GLL nodes and weights, offsets,
     per-node quadrature, the two halves of `I`, `R` and the exact
     coarsening, in 512-bit `BigFloat`, rounded once, memoised per
     `(P, T)`. Nodes, weights and offsets agree bit for bit with
     TreeWaveOLDG's for `P = 1 … 8` in `Float64` and `Float32`. Tested
     against closed forms for `P ≤ 4`; `M_c R = Iᵀ M_f` to 1e-140 in
     `BigFloat` and to 8 eps in `Float64`, `Float32` and `Float32x2`.
  2. **The centering**: `elementcentered(D)`, the `FieldSet` field and
     keyword `P`, and the refusals; `GhostSchedule` takes `P`, keeps it
     as a field and puts it in the layout digest.
  3. **Positions and weights**: `pointoffsets` gone, `nodeposition` at
     every site, bit for bit as before for equally spaced sets; the GLL
     norm and mass through `_block_fold`; `interpolate` refuses element
     sets. The suite passed, 152,085 tests in 11 min 19 s at one thread
     with the docs build running beside it.
  4. **The family**: `ElementLocal`, its refusals, and
     `check_operators(N, G, centering, P, ops)`.
  5. **The fill**: `element_stencil`, the faces-only filter, one
     `transfer_stage(key, P)`, `InterfaceSchedule`'s refusal. The oracle
     compares every face ghost with the Lagrange polynomials and the GLL
     quadrature evaluated at `coordinates`' positions, without the
     package's stencils; a fill with the projection in place of `R`
     fails it (checked by hand while building it, not kept as a test).
  6. **The regrid**: `I` and the exact projection, no pre-fill, `P` in
     `check_regrid_set!`'s layout.
  7. **Distributed, threads, device.** Element cases in
     `exchange_tests.jl`, `regrid_exchange_tests.jl`, `type_tests.jl`,
     `gpu_tests.jl` and both workloads. Serially and at three ranks
     (MPIABI_jll, one thread a rank) the 398 compared lines of
     `test/mpi_workload.jl` agree, every sum to 1e-12, and each element
     set's prolongations crossed ranks: 9, 5 and 12 of them for `EL2p`,
     `EL2r` and `EL3p`. `mpi_tests.jl` counts 24 changing regrids (18
     before), asserts the new `#` line of received prolongations, and a
     new refusal: an element order that differs on rank 1 only is
     refused on every rank. `test/thread_workload.jl`'s 190 lines are
     identical byte for byte at 1, 4 and 8 threads. All of
     `gpu_tests.jl` passes on Metal in `Float32` on an Apple M3 Pro, 62
     Metal testsets, run from a scratch environment that develops the
     checkout and adds Metal. The compile-timing comparison against
     `main` found the cell and vertex paths 5 % slower to compile, and
     the fix put element-only code behind barriers
     ([The copy kernels on a device](#the-copy-kernels-on-a-device)).
     The suite passed: 157,745 tests in 10 min 48 s at one thread,
     157,797 in 10 min 20 s at eight.
  8. **Documents.** CODE.md describes the built design and keeps open
     what is open; CLAUDE.md gained the rule on element sets and the
     barrier exception; `gpu_tests.jl`'s header describes the scratch
     environment instead of adding a device package to the test
     environment. The suite time was measured against `main` back to back
     at one thread on 2026-10-31, on the M3 Pro with other work on the
     machine (load averages 4.6–11): `main` (b33f73d) 132,009 tests in
     10 min 1 s, this branch 157,745 in 11 min 18 s. `element_tests.jl`
     alone, after the two oracle files, runs 24,530 tests in 66.6 s,
     most of the difference; the element cases added to the other files
     are the rest. CLAUDE.md's figure went from about 8 min, last
     measured on an idle machine after M7, to about 11.

  *Alternatives rejected*, each where its topic is: an operator family
  on cell sets instead of a centering, and refusing the boundary hooks
  ([Centerings](#centerings)); filling edges and corners
  ([Ghost filling](#ghost-filling)); the `L²` projection as the coarse
  ghost ([Operators](#operators)); `R` as the regrid's coarsening
  ([Regridding](#regridding)).

  *Companion and downstream.* TreeIOHDF5 saves an element set's
  centering as `"element"` and its order as a `P` attribute, under a new
  feature `elements` that a file lists only when it holds an element set,
  so the registered 0.1.5 refuses such a file by the feature, saying why;
  its suite, 974 tests, passes against this checkout in 2m06 at one
  thread. TreeWave (349 tests, 1m41) and TreeHydro (12679 tests, 5m28,
  and 5m36 with TreeIOHDF5's branch) pass against it unchanged
  (2026-10-31).

  The version is 0.2.7, additive. `FieldSet` and `GhostSchedule` gain
  the field `P`, which TreeIOHDF5 reads, so its release accepts `=0.2.7`
  only.

### M17 — Multi-patch forests (uniform)

- **M17 — Multi-patch forests (uniform).** *(Specified 2026-11-02.
  Implemented the same day, steps 1–8; accepted by TreeWaveOLDG on
  2026-11-07; done that day, released in TreeAMR 0.2.8 and TreeIOHDF5
  0.1.7.)* Several
  root bricks, patches, glued at their faces by signed axis
  permutations, on uniform meshes, so that an application can solve on
  an annulus or a cubed sphere: the patches form of `Forest`, the
  connectivity as its tenth field, neighbor finding across a glue, the
  ghost fill across it on every backend and across ranks, conformity at
  every glued face, `patch`, `block_patches` and `WithPatch`, and the
  refusals of patch corners and of point location, as designed under "A
  multi-patch forest" in [Domain and boundaries](CODE.md#domain-and-boundaries)
  and "Glued faces" in [Ghost filling](CODE.md#ghost-filling). The work
  is branch `eschnett-claude/multi-patch`, in TreeAMR and in TreeIOHDF5.

  *How it came about.* Erik's four decisions on the shape, and the
  alternatives they were chosen over, are under
  [Domain and boundaries](#domain-and-boundaries); the specification
  went into CODE.md's open questions and PLAN.md the same day (71827cc).
  An implementation plan then fixed the rest as decisions not to be
  revisited — patch corners refused, an element set never reaching one;
  orientation a signed permutation, both directions of every gluing
  listed and checked inverse; `periodic` refused, a wrap being a patch
  glued to itself; `locate_point` and `interpolate` refused; the
  connectivity a tenth field, abstract-typed as `comm` is, with a
  singleton for one brick — and reversed one decision of the
  specification, disjoint patch extents (under
  [Domain and boundaries](#domain-and-boundaries)). Claude agents built
  it from that plan one step after another in one checkout, each step
  committed when its tests passed, each keeping notes from which this
  record and CODE.md were written.

  *Steps.*
  1. **The connectivity** and 2. **neighbor finding** (8d7fd90, one
     commit). `Connectivity{D}`, `OneBrick`, `Patches` with its dense
     glue table of `GlueEntry`s and its `corners` flag; the patches
     form of `Forest` and its refusals; the brick form refactored into
     helpers both forms share (`check_N`, `face_kinds`, `check_brick`,
     `leaf_list`), every message unchanged; `patch`, `block_patches`,
     the patch-local `root_position`, `root_index`'s refusal and its
     patch form, `block_origin` per patch; `patch_keywords`; the digest
     over the patches and the glue, a brick's hash unchanged and tested
     against the formula from before; the regrid's positional rebuild
     threading the field. `Crossing` in place of the bare `r`,
     `glued_anchor`, `real_direction` and `virtual_offset` taking a
     glue's map, `wall_direction` per patch, and `balance_slack` zero
     across a glued face, which already made `balance!` and
     `isbalanced` keep the glue conforming. Neighbors across a glue
     were tested against an independent continuous oracle on a 1D loop
     with reversed glues, the 2D ring, a swapped and reversed 2D pair
     and a 3D cubed sphere; dropping `flip` in `glued_anchor` fails
     them. The tenth field: `sizeof(Forest{2,Float64})` 88 → 96 bytes.
     `bench/ghosts.jl`'s schedule-build allocation against 71827cc
     beside it in the same job: on Symmetry (cn080, EPYC 7532) at one
     thread, job 588200, `D = 3` uniform 383488/383520 → 383616/383648
     bytes, two levels 4623528/4623544 → 4628520/4628840, `D = 2`
     uniform 47808 → 47920, two levels 399848/399928 → 412152/412328;
     the last, +12.4 kB, was run-to-run noise, since `Profile.Allocs` of
     the same build at one thread (job 588216) gave 402744 → 403032,
     +288, in the `Forest` copies `collect_touching_leaves!` boxes. At
     eight threads (job 588192, three alternating repetitions) `D = 3`
     uniform +256 (0.05 %), two levels about +80 kB (1.6 %, but that
     figure moves by about 0.2 MB between jobs and nodes: job 588191 on
     cn106 gave 4870512 bytes for the new code, below the baseline's
     4989664–5015952 in 588192), `D = 2` +240 and about +600. On the laptop at one thread, deterministic, `D = 3`
     +128 and +4864, `D = 2` +112 and +560, which is what CODE.md
     keeps. Accepted, as the plan allowed, and not moved into
     `ForestState`, which the plan ruled out. The suite passed on
     Symmetry at eight threads, 161,020 tests in 25 min (job 588200).
  3. **The schedule and the kernel** (00dee24). `GroupKey.glue`;
     `TransferGroup` with `perm`, `flip` and `turned` in place of the
     plane, and `group_axes`; `run_group!` dispatching on `turned`; the
     identity `rotvars` over a forest of patches; `stage_groups`'
     conservative flag; `show` counting the transfers turned across a
     glue; `check_patch_corners` and the new `check_glue_layout`, both
     methods on the connectivity, empty on a brick. Tested on a brick
     cut into patches (every centering, `D = 1, 2, 3`, uniform and
     refined beside the glue, every stored point equal to the brick's),
     a brick cut at a patch corner, seven laid-out layouts with
     swapped, reversed and cycled axes, the annulus and the cubed
     sphere, and over 2, 3 and 5 simulated ranks. Reading through the
     inverse permutation fails the 3D cyclic layout (a 2D swap is its
     own inverse), dispatching on the orientation fails the swapped
     pair, and dropping `flip` the low-to-low one. *Compile time,
     interim*: `--trace-compile-timing` of 71827cc's
     `test/mpi_workload.jl`, serial, one thread, NUMA domain 0, three
     alternating rounds, outputs identical byte for byte (job 588228,
     cn097, EPYC 7543), 71827cc 102.96–103.17 s with 1288 roots, the
     tree at step 3 before its last cleanup 103.99–104.30 s with 1307
     roots: +1.0 s (1 %), +19 roots, most of them steps 1–2's brick
     helpers and `Crossing(::Int, ::Int)`, and step 3's
     `identity_axes` and `isturned` closures and an `Int8.` broadcast
     in the `TransferGroup` constructor, which the cleanup then
     removed. The cleaned-up step (job 588235, same node and setup):
     71827cc 102.50–103.14 s with 1288 roots, step 3 103.65–104.36 s
     with 1293, +0.8 s; the suite after it (job 588236) ran a test
     helper that raced (under [Ghost filling](#ghost-filling)) and is
     superseded by the final head's run below. `bench/ghosts.jl` on the
     laptop at one thread against step 2: the schedule build
     +416 and +25040 bytes (0.55 %) at `D = 3`, uniform and two-level,
     +400 and +512 at `D = 2`, the `TransferGroup` grown from 152 to 160
     bytes at `D = 3`; the fill's allocations identical (12560, 112480,
     3536 and 17440 bytes) and its times equal within noise. The suite
     passed on the laptop at eight threads, 161,453 tests in 11 min 4 s.
  4. **Conformity** (908c2bf). Nothing new to enforce, since step 2's
     `balance_slack` already did; the wording: the checked `leaves`
     path names both glued faces, with a reason of its own beside the
     seam's, which is back to its words from before M17, byte for byte,
     and `InterfaceSchedule` calls a coarse-fine face across a glue a
     bug in its own words; `glue_face`, the inverse of `glue_slot`. A
     forest refined beside the glue keeps its glued faces conforming
     and only its edges across the glue coarse-fine, which the step's
     tests assert.
  5. **The patch as a number, and the refusals** (098bc27). `WithPatch`
     and its four kernels beside the plain ones; the boundary plan's
     `patches`; the refusals of `Relative(WithPatch(f))`, of a
     misnested `AllVariables(WithPatch(f))`, and of point location
     through `PointGeometry`. Two patches on one chart box, filled
     through `WithPatch` so that they hold different data at one
     position, equal the brick through the layout in `D = 1, 2, 3` (to
     1e-13 for element sets, whose Gauss–Lobatto positions round
     differently when shifted); every boundary form hands each outer
     ghost its block's patch; `p = 1` in either new kernel fails the
     identical-extents test. With the tunnel down the suite was not run
     for steps 4 and 5; the test files each touches passed on the
     laptop at four threads (8.5 min for step 5's).
  6. **The checkpoint** (TreeIOHDF5 2666f4d and 787c3a9). The feature
     `patches`, no format bump (under
     [Checkpoint and restart](#checkpoint-and-restart)), the five
     datasets of `patch_keywords`, the refusals of a damaged file, and
     round trips of the annulus (cell, vertex and element sets), a
     swapped and reversed pair over `Float32x2` extents and the cubed
     sphere's element set through a fill and a regrid, bit for bit, and
     at 1, 2 and 3 ranks in its MPI workload. Its suite passed against
     098bc27 on the laptop at one thread, 1,088 tests in 2 min 45 s.
     This settles PLAN.md's step 6, which had read "a format version
     and a release of its own": a feature, and a release of its own.
  7. **Tests**, grown through the steps; their last two bullets
     (9d92e93) are thread and rank independence. `thread_workload.jl`
     gained the `P…` cycles and `mpi_workload.jl` `patch_case` and the
     glue-diverged refusal ([Tests](CODE.md#tests)); no `src/` change and
     no bug. Across ranks blocks on either side of a glue have
     different owners: the transfers received across a glue are 20, 20
     and 10 for the annulus's cell, vertex and element sets and 48 for
     the sphere at three ranks, 16, 16, 8 and 32 at two. Serially and
     at two and three ranks every compared line agrees;
     `mpi_tests.jl` on its own passes, 106 tests in 1 min 27 s, and no
     exact line count changed; `thread_tests.jl` at four threads passes,
     2,465 tests, the workload byte-identical at one and four threads.
     The cost, on the laptop at one thread, two alternating rounds:
     `thread_workload.jl` 34.0 and 34.8 s before, 38.4 and 37.6 s after,
     about 3.6 s a subprocess and so about 7 s of the suite, nearly all
     compilation; `mpi_workload.jl` serially 52.4 and 52.1 s before,
     55.7 and 55.6 s after, about 3.4 s, which each rank pays too.
  8. **Documents.** CODE.md describes the built design and marks open
     what is Erik's to decide; PLAN.md's M17 keeps what remains;
     README.md and the guide say M17 is implemented. The docs build,
     doctests included, passes locally.

  *Deviations from the plan*, each where its topic is: `glued_anchor`
  beside `stepped_node` rather than a generalised `stepped_node`
  ([Tree structure](#tree-structure)); the dense glue table, `periodic`
  refused on every forest of patches, and the normal-sign refusal
  ([Domain and boundaries](#domain-and-boundaries)); the exact
  patch-corner check, `check_glue_layout`, every glued prolongation
  alone in `stage_groups`, and the boundary plan's `patches`
  ([Ghost filling](#ghost-filling)); `WithPatch(AllVariables(f))`
  built and `Relative(WithPatch(f))` refused
  ([Application interface](#application-interface)); point location
  refused on a forest of one patch too
  ([Point interpolation](#point-interpolation)); and TreeIOHDF5's branch
  cut from its element-centering branch, with a feature rather than a
  format version ([Checkpoint and restart](#checkpoint-and-restart)).

  *The final head on Symmetry* (3d6aaf0, 2026-11-03, after the tunnel
  came back): the suite at eight threads passes, 161,827 tests in
  26 min 41 s (job 588436, cn082, EPYC 7532), and TreeIOHDF5's
  branch passes its suite against it, 1088 tests in 5 min 15 s at one
  thread (job 588437). `--trace-compile-timing` of 71827cc's
  `test/mpi_workload.jl` against 71827cc, in the setup of step 3, on
  cn080 (EPYC 7532, job 588468), outputs identical byte for byte:
  71827cc 137.39–137.77 s with 1288 roots, the final head
  137.43–139.53 s with 1294; best of three 137.39 against 137.43 s, so
  the boundary plan's type parameter costs nothing measurable. A first
  run on cn090 (job 588437) gave 135.5–138.2 s against 137.9–141.3 s,
  but its baseline alone spread over 2.6 s, so it is not the number.
  The suite at one thread passes too, 161,775 tests in 21 min 9 s (job
  588486, cn107, EPYC 7543; the count differs from eight threads' by
  the thread-dependent cases). `bench/ghosts.jl` at one thread, both
  trees in one job on cn079 (EPYC 7532, job 588487), two rounds: the
  schedule build at `D = 3` +1120 bytes uniform (383,488 → 384,608)
  and about +21.5 kB two-level (4,623,544–4,623,960 →
  4,644,776–4,645,880, +0.5 %); at `D = 2` +640 uniform (47,808 →
  48,448) and about −8.5 kB two-level (409,240–411,608 →
  401,704–401,800). The fill's allocations are identical (12,560,
  112,480, 3,536 and 17,440 bytes) and its times equal within noise.

  *Companion and downstream.* TreeIOHDF5's branch takes TreeAMR from
  the checkout beside it through `[sources]` path entries, with
  `[compat] TreeAMR = "=0.2.7"` unchanged, which the checkout's version
  satisfies; its release for M17 lists the new TreeAMR version alone,
  since its save calls `patch_keywords`, which 0.2.7 does not have, and
  comes after its 0.1.6, whose element sets M17's checkpoints use.
  TreeWave's and TreeHydro's suites pass against the checkout
  ([Downstream checks](#downstream-checks)).

  *Acceptance: TreeWaveOLDG's annulus* (2026-11-07). TreeWaveOLDG's
  scalar wave runs on the four-patch annulus against
  `eschnett-claude/multi-patch` (adc7edb): the `patch_ring` layout
  (four patches, identity glue), reflecting radial faces, element sets
  with `P = 2…5`, uniform. TreeWaveOLDG supplies the polar map through
  `WithPatch(AllVariables(…))` and passes the patch to `mesh_fold` as a
  block tag.

  - *Convergence.* The rotating Neumann Bessel mode, run a quarter
    turn across every glued face, converges at order `P`: `L²` rates
    1.93, 3.01, 3.82 and 4.88 for `P = 2…5` (Symmetry job 593191).
  - *Energy.* Exactly invariant across the glued faces: `dE/dt` is
    zero to `1e-13` of its terms, and a run loses only RK4's `dt⁵`.
  - *Glue.* Without a metric the ring's right-hand side equals the
    equivalent brick's — four times the roots along the angle,
    periodic there, reflecting radially — bit for bit, for `u` and
    both gradient sets with their parities.
  - *No TreeAMR change was needed.* `check_glue_layout` accepted the
    element sets with their face-only ghosts, and the reflecting
    parities on unglued faces behaved as on a brick. Precompilation,
    four threads and `--check-bounds=yes` are all clean.

  TreeWaveOLDG's own limits are the identity glue only — its
  per-dimension gradient sets cannot take a cubed sphere's axis swaps —
  and diagonal metrics only.

  *The releases (2026-11-07).* What PLAN.md had left after the
  acceptance: a TreeAMR release once TreeWave's and TreeHydro's suites
  passed against the checkout, then TreeIOHDF5's 0.1.6 (element sets)
  and a release of its own for the feature `patches`, with `[compat]
  TreeAMR` the new version alone, since its save calls
  `patch_keywords`, and its `[sources]` path entries removed. TreeAMR
  0.2.8 carries the branch (eschnett/TreeAMR.jl#35), with the CI tiers
  and the parallel test groups merged before it; TreeIOHDF5 0.1.6 came
  on 2026-11-01, and 0.1.7 (eschnett/TreeIOHDF5.jl#11) saves a forest of
  patches, `[compat] TreeAMR = "=0.2.8"`.

### M18 — KernelAbstractions 0.10

- **M18 — KernelAbstractions 0.10.** *(A stub since 2026-11-07, when a
  trial on 0.10.5 failed 932 of 966 tests on `CPU(; static=true)`;
  planned and decided on 2026-12-14, when an AMDGPU bug fixed only in
  AMDGPU 2.11, which requires 0.10, made the port pressing; built and
  measured 2026-12-14–15. The design is "The CPU backend" in
  [CODE.md](CODE.md#the-cpu-backend).)* The record:

  - *The trial.* With the bound widened to 0.10.9, `launch_by_owner!`'s
    `CPU(; static=true)` was the first failure; patched to one block per
    workgroup, PoCL refused a 4394-item workgroup (its cap 4096), and a
    test's initial data failed to link (`sum(f, 1:D)` recurses). Two test
    files took 77 s against 75 s on 0.9.42, so compilation was not the
    obstacle (a first estimate of 4x had compared against a run that
    skipped the errored testsets' work).
  - *Erik's decisions* (2026-12-14): every function a kernel calls must
    be device code on the CPU too, with a migration note; the port is
    0.4.0 with KernelAbstractions 0.10 only, nothing else breaking (the
    compatibility shims stay); measurement decides the owner launch and
    the CPU forms.
  - *Two owner launches.* A, one launch with a block (or a slab) per
    workgroup split by PoCL; B, a `@threads :static` loop launching each
    owner's range as a ranged ndrange. B showed that KernelAbstractions
    counts `@index(Global, Linear)` from a ranged ndrange's start (the
    fold, scatter and gather kernels had to stop using it). On Symmetry
    (2× EPYC 7532, pinned) both matched each other to 48 threads and
    beat 0.9 by 10–27% to 32; at 64 threads and TreeGeneralizedHarmonic's
    sizes A was faster (`bench/rhs.jl` variant `a` 12.4 ms against B's
    14.2 and 0.9's 29.1; the fused fold 28 ms against B's 283 and 0.9's
    75). A was taken, with a retry under a kernel's own workgroup cap,
    which KernelAbstractions gives only internally (3874 for the lattice
    kernel bounds-checked).
  - *The suite.* Three gate runs on Symmetry found the test functions
    that were not device code: reductions over ranges, captured
    `Symbol`s, boxed variables, a run-time `Val`, allocating helpers,
    random streams and tables (now `fill_on_host!`), `threadid` in a
    kernel (the ownership tests now record the launches), and exact
    comparisons of a kernel's `exp`/`sinh` with the host's (to 4 ulp).
    After the release, TreeIOHDF5's port (its 0.2.13) found one more in
    `ghost_oracles.jl`: `outofplane_factor`'s periodic branch, which a
    kernel compiles for every `other`, formed `π` in `Float32x2`
    through `BigFloat`; it takes `Float64(π)` now, the same `Float64`
    value, so that TreeIOHDF5's copy is verbatim again. No test here
    passes `Float32x2` there.
    In `src`, the point kernels' CPU workgroup, sized by hand for 0.9,
    exceeded a kernel's cap; they take PoCL's own.
  - *The full-node slowdown.* `bench/threads.jl`'s light phases were
    2–3x slower than 0.9 from 56 threads on (not at 48, so not the
    socket boundary). Idle-worker spinning and PoCL's own threads were
    ruled out; a sub-agent's probe (`bench/fill_probe.jl`, with
    `perf`, which Erik enabled on the AMD nodes) located it in the fill
    and in PoCL's host-kernel cache: one entry per kernel, a lock on any
    other workgroup size, and per-thread default workgroups that differ
    (fill at 64 threads 9.7 ms against 3.6; half the cycles waiting on
    the lock; 4.6 ms with the collector off). Reported upstream as
    [JuliaGPU/KernelAbstractions.jl#1020](https://github.com/JuliaGPU/KernelAbstractions.jl/issues/1020).
  - *Workgroups for the fill, tried and rejected.* One transfer per
    workgroup removed the queuing (5.8 ms at 64 threads) but cost a third
    everywhere else, 36.1 ms against 24.7 at TreeGeneralizedHarmonic's
    sizes; packing transfers into a workgroup was worse (16.7 ms at 64
    threads, partial workgroups running bounds-checked). The fill keeps
    PoCL's workgroup, faster than 0.9 at realistic sizes, with the
    light-kernel gap open. Erik accepted that gap for 0.4.0
    (2026-12-15), as the milestone's "done when" allows.
  - *Compile time* (`bench/firstcall.jl`, three runs each): 14.86 s
    against 14.31 traced in all, TreeAMR's own the same, the fill's first
    call 2.34 s against 3.31.
  - *The CPU's forms re-measured under PoCL (2026-12-17).* The shaped
    copy launch and the fold's one lane a block had been chosen on 0.9's
    CPU backend; at Erik's request they were measured against the
    device's forms on the CPU (`jobs/pocl-forms.toml`, Symmetry job
    642111, pinned), and both hold: flat copies cost the scatter 5.3
    times at one thread and 1.4 at 64, the fill 1.8 and 1.3; a device's
    lanes cost the fused fold 18 times at one thread and 17 at 64. The
    numbers are in `CODE.md`. The same job's `bench/copy_groups.jl`
    launched each transfer group whole, not by owner, in 8.9 ms in all at
    64 threads, against 29.8 ms for the fill by owner, at 20 variables;
    why, and whether a fill could keep that, is not measured.
  - *A workgroup cap for the launch by owner (0.4.1, 2026-12-16).*
    TreeGRRMHD's port found that a heavy kernel crashed PoCL in a
    workgroup PoCL accepted, a segfault rather than a refusal
    `launch_by_slab!` could retry: PoCL keeps a workgroup's
    private memory on the thread's stack, and KernelAbstractions' estimate
    of it (1 MiB a workgroup) did not hold. `POCL_MAX_WORK_GROUP_SIZE=64`
    stopped it. Erik chose to fix it here, and to size the cap per kernel
    from KernelAbstractions' internals, with a feature request upstream,
    only if a global cap cost something measurable. It did not: on
    Symmetry (cn084 and cn085, 64 threads, pinned) caps of 4096, 1024, 256
    and 64 agree to noise in `bench/threads.jl` (the right-hand side
    11.4, 11.9, 11.3 and 11.2 ms at 64 threads; 6.9 ms at 32 for all),
    `bench/rhs.jl` (variant `a` 12.0, 12.3, 12.2, 12.2 ms), `bench/copies.jl`
    (the fill 24.9–25.1 ms) and `bench/fold.jl` (the fused fold 38.9,
    34.3, 32.0 and 36.3 ms, no trend). So the cap is 64, global, set by
    `TREEAMR_CPU_WORKGROUP` at load time. A cap per kernel from PoCL's own
    figures would not have done: the crashing kernel is TreeGRRMHD's
    `ohm_kernel!` (its stage solve, 10 variables, blocks of `8³`), for
    which PoCL reports a cap of 166, and it crashed in slabs of 128 on its
    76th launch. With 0.4.1 and PoCL's limit at the device's 4096,
    TreeGRRMHD's `tabulated_tov_tests` and `neutrino_star_tests`,
    unchecked and with DD2, passed (310 tests, 1005 s at four threads,
    Symmetry cn085). The control at a cap of 4096 did not reach the
    crashing testset within its hour.
  - *A hook's `cos` that depended on the launch (2026-12-28).* The gate of
    eschnett/TreeAMR.jl#104, which changed nothing in `src/`, failed on
    Trillium (EPYC 9655, Zen 5) at four threads in "A grouped fill is the
    same in any order within the group: D=3": the first fill of a process
    differed from every later one in the same 47 values, by an ulp. It had
    been possible since 0.4.0; the gates before it had run on Symmetry's
    Zen 2 and 3. Found by tracing the input and output of each launch
    (job 3246003): `relative_kernel!`'s launch over `(9, 9, 2, 10)` alone
    differed on equal input. Shown by forcing KernelAbstractions'
    choice of variant: bounds-checked throughout, every fill was the
    first fill; split from the start, every fill was the later one. The
    kept object files say why: the checked kernel calls `cos`, the
    unchecked one `_ZGVdN4v_cos`. With PoCL's vector width held at 1 the
    two agreed. `transfer_kernel!` never differed, nor did any kernel
    of arithmetic alone. The same job showed more than the first launch:
    the later fills at four threads differed from those at 1, 2, 8 and 16,
    since the default workgroup follows the thread count; and that it is
    no matter of AVX-512, since kernels of one `cos`, `sin` or `exp`
    depended on their workgroup's size with PoCL held to AVX2 too. With
    workgroups that tile the block (job 3246076) the hooks, the initial
    data and `map_blocks!`-like kernels gave one result at 1, 2, 3, 4, 8
    and 16 threads, in both.
    Erik chose to change every launch that calls an application's function
    rather than the hooks and initial data alone, over a light kernel's cost
    on `17³` points. Rejected: warming the test up, which hides it, and a
    weaker claim. The cost, from a prototype
    (job 3246332, alone on a node, 512 blocks, two variables, medians at
    1, 8, 48 and 96 threads, new over old): the ghost fill with either
    hook 0.99–1.01 on `16³` and `17³`; a hook alone 0.89–1.20;
    `fill_by_coordinates!` 0.99–1.02; a seven-point stencil on `17³` 1.05,
    1.02, 1.22 and 1.13, on `16³` unchanged. `launch_by_owner!` passed its
    arguments on as a plain `args...`, on which Julia does not specialize,
    and dispatched dynamically at 0.6 µs and 400 bytes a launch, which the
    hooks, now launched through it, would have paid; it no longer does.
    On Zen 5 the tests added with it fail without it (job 3246499):
    `ghost_tests.jl`'s "A hook gives the same bits from its first launch on"
    for two of its three hooks, and the `H3v` lines of
    `thread_workload.jl` at four threads against one, two and eight.
    Compile time in a fresh process, `bench/firstcall.jl` in three rounds
    each (job 3246608): 6.86–6.99 s against 6.69–6.80 s before, the first
    ghost fill the same (2.13–2.16 s against 2.11–2.14).
  - *A kernel PoCL did not finish compiling (2026-12-30).* 0.4.4's
    dividing slabs cut a `20³` block into `20×2` where 0.4.3 took `20×3`,
    and TreeGRRMHD's coupled suite hung in the set-up of its tabulated
    star (jobs 659442 and 659583 on Symmetry), in LLVM's SLP vectorizer.
    TreeGRRMHD's request, AMR-25, asked for a keyword that bounds a
    launch's workgroup, or a default rule that avoids the case. Two scans
    of that one kernel, each shape from an empty cache (jobs 659732 and
    659736, Zen 2), showed that the size is not what matters: exactly the
    shapes whose last extent over 1 is 2 did not finish (stopped after
    10 to 16 minutes), from `2×1` to `32×2`, and the others took 109 to
    175 s, up to `20×4`, over the cap. Bounds checks, which 0.4.3's first
    launch had and 0.4.4's has not, were suspected and are not the cause:
    `20×3` compiles unchecked. So the rule changed and no keyword was
    added: a bound would have moved the hang to other block sizes (32 for
    `16³`), and would have left it to each application to know. Every
    shape gave the kernel's result bit for bit. Turning the SLP vectorizer
    off (`POCL_DEBUG_LLVM_OPTS`) also ends the hang, but takes 376 s and
    is a debugging option of PoCL's, for the whole process. With the rule
    the star's set-up at `N = 20` takes 142 to 221 s from an empty cache
    (job 659744), and TreeGRRMHD's four tabulated testsets of the coupled
    suite pass at one thread, at four, and bounds-checked, each from an
    empty cache, side by side with 0.4.3 on one node (jobs 659760 and
    659797, Zen 3), and no slower: the one that hung in 540–583 s against
    560–615 s unchecked, three runs each, the others in 592–917 s against
    597–1066 s, and bounds-checked in 1391–2042 s against 1544–2192 s. An
    empty cache is what makes them long: a first check, limited to 30
    minutes, ran out of time in all three modes and looked like a second
    hang. The cost to a light kernel (job 659745) is in `CODE.md`.

### M19 — Interpolation on element sets and patches

- **M19 — Interpolation on element sets and patches.** *(Designed with
  Erik on 2026-11-08; steps 1–7, TreeAMR's, implemented from 2026-11-09
  on the branch `eschnett-claude/m19-implementation-40c9c9` and released
  in 0.2.9 that day (eschnett/TreeAMR.jl#39); steps 8–9 are
  TreeWaveOLDG's, and not run.)* Point interpolation on element sets and forests
  of patches, as designed in
  [CODE.md](CODE.md#interpolation-on-element-sets-and-patches); the
  design's decisions are under [Point interpolation](#point-interpolation).
  The steps, each with what it measured:

  - *Step 1, location split from evaluation (2026-11-09).* `locate`,
    `LocatedPoints`, and `interpolate` at located points, with
    `outside = :mark` and `fill`, which the plan had under step 5 but
    which the inside flag made a few lines here. The per-point code of
    M11's kernel was cut into the location (`fold_point`, `locate_leaf`)
    and the evaluation (`evaluate_point!`), which the fused kernel calls
    in turn and the split one in two launches, so that the two agree by
    construction; the tests check it for every centering, fold and turn
    of M11's suite, and `thread_workload.jl` prints the split digest
    beside the fused one. A planning question, settled by Erik: the
    location converts the points to a type of its own,
    `locate(T, forest, xs)`, and `interpolate` refuses a batch of
    another type rather than converting it, so that the split stays bit
    for bit the fused path for a `Float32` set over a `Float64` forest.
    `bench/interpolate.jl` (laptop, 4 threads, best of 50, the horizon
    finder's 496 points and 20 variables) measured the fused path at
    0.112–0.115 ms on `main` over three runs and 0.115 ms after the
    cut, which is within that spread; the split path's `locate` takes
    0.015 ms and its evaluation 0.106 ms, so a second field set read at
    one location costs 0.106 ms rather than 0.115. At 49,600 points the
    location is 7 % of the fused time (0.76 ms of 10.8).
  - *Step 2, the basis interface by position (2026-11-09).*
    `stencilstart(basis, t, G, c, S)` returns the clamped first index and
    the offset from it, given the position in spacings; `stencil_place`
    and `stencil_position` carry the stencil's point positions to the
    `exclude` test, which before assumed equal spacing in its signature.
    No downstream package defines a basis (only `locate_point` is used
    outside TreeAMR), so the internal signature changed without a
    deprecation. The step first moved `stencil_hits` to the stencil's
    places as well, and TreeGeneralizedHarmonic's suite, run against the
    finished milestone, caught what that broke: its horizon guard
    overrides the six-argument `stencil_hits` that `Region`'s docstring
    invites, and the kernel no longer called it. The equally spaced
    stencil goes to that form again, unchanged, and only element
    stencils and atlas-mapped regions take places; a test now holds a
    `Region`'s override to being the method called. `Lagrange` is bit for bit M11's: the `interp` digests
    of `test/thread_workload.jl`, eleven configurations over every
    centering, wall, seam and half turn, equal `main`'s.
  - *Step 3, `ElementPolynomial` and the state-vector form
    (2026-11-09).* As designed. One finding changed the test, not the
    design: "a query at a node reproduces the node's value" holds for a
    node off the block's upper face only, since a point on that face
    belongs to the block above, whose element interpolates it to its
    own accuracy where the levels differ (an error of `5e-3` at `P = 2`
    in 2D, far above roundoff); inside a block an element face is read
    from the upper element, which holds the same value. Measured rates
    on `sin(2x+v)cos(3y−½)`, `N = 2(P+1)` against `4(P+1)`, three
    levels: value 1.88, 2.92, 3.90, 5.02 for `P = 1…4`; `∂ₓ` 0.94, 1.98,
    3.00, 4.13; `∂ᵧ` 0.87, 2.04, 2.98, 4.03; `∂ₓ²` 1.05, 2.08, 2.94 and
    `∂ᵧ²` 0.98, 1.97, 3.03 for `P = 2…4`; `∂ₓ∂ᵧ` 0.89, 2.17, 2.86, 4.07.
  - *Step 4, `PatchPoint` on a forest of patches (2026-11-09).* As
    designed: the search offset by the patch's first root, the patch's
    geometry built in the kernel from a table, `Lagrange` refused on a
    forest of patches, and the refusal of plain positions moved from
    `PointGeometry`, which now builds any patch's geometry, to
    `plain_geometry`, its message naming `PatchPoint` and the atlas
    instead of the maps that would lift it. The four-patch annulus at
    300 dyadic chart points, an element set at level 1 with the
    brick's data copied in, equals the brick of eight roots bit for bit,
    value and first and mixed derivatives; a point on a glued face goes
    to the last leaf of the patch it names.
  - *Step 5, the atlas, the chain rule and `outside = :mark`
    (2026-11-09).* `:mark` had come with step 1. The atlas's methods are
    declared in TreeAMR and checked with `hasmethod` before a launch;
    `chart_locate` runs in the locate kernel, the chain rule in a second
    launch after the evaluation, on the backend, with `J⁻¹` in closed
    form; an `exclude` region is physical through `MappedRegion`. Q₃ data
    on three levels, against the inverse maps differentiated by hand:
    affine (2D, 3D), `sinh` (2D, 3D) and shear maps agree to `7e-16` for
    the value, `2e-14` for the first derivatives and `8e-13` for the
    second. The identity atlas is bit for bit the call without one,
    across a reflecting wall, but for the sign of a zero, which the chain
    rule's sum from zero turns positive.
  - *Step 6, grids and `element_lattice` (2026-11-09).* As designed,
    with `positions` for any located batch and `AbstractPointGrid` as the
    grids' supertype. One trap the tests caught: a struct's default
    constructor takes the fields in order, so `UniformGrid((0, 0), (1,
    1), (3, 3))` with integer corners matched it, the high corner taken
    as the step, until inner constructors left the checking one alone.
  - *Step 7, distributed (2026-11-09).* As designed, with two choices
    the design left open. The plain-position form without an atlas keeps
    M11's routing rather than becoming `locate` then `interpolate`: one
    `allgather` per call instead of two, and its collective refusals word
    for word, which `interpolate_exchange_tests.jl` asserts; the split
    path gives the same bits there anyway. And the element lattice's
    batch is marked local, evaluated with the block offset and no
    message. The simulated-rank tests check element sets across a wall
    with `:mark`, `Lagrange` through `locate`, `PatchPoint`s and two
    atlases bit for bit at uneven splits of 2–5 ranks, and the refusals
    on every rank; `test/mpi_workload.jl`'s new `L2` case agrees at 1
    and 3 ranks. Writing it turned up that the workload's points
    `(jφ mod 1, jφ² mod 1)` lie on one line, since `φ² = 1 − φ`, so an
    excluded region off that line flagged nothing; `L2` takes the second
    coordinate from the plastic number instead. M11's `I2` case uses the
    same sequence and is left as it is.
  - *Compile time.* `--trace-compile-timing` of a serial
    `test/mpi_workload.jl` against `main` (laptop): the M11
    `interpolate_kernel!` specializations take 0.68 s against 0.64 s,
    within the spread between runs, and the whole workload 79.1 s against
    72.5 s, the difference being the new `L2` case (2.7 s of it the new
    locate, evaluation, chain-rule and lattice kernels).

### M20 — TreeMultiPatch, and finite differences on patches

- **M20 — TreeMultiPatch, and finite differences on patches.** *(Planned
  with Erik on 2026-11-22 and 2026-11-23, designed on 2026-11-23, step 4
  implemented on 2026-11-23 and 2026-11-24.)* The plan is in
  [PLAN.md](PLAN.md#m20--treemultipatch-and-finite-differences-on-patches).

  - *Where the patch systems live (2026-11-22).* Erik asked whether the
    multi-patch systems, then in TreeWaveOLDG, should become part of
    TreeAMR or a package of their own, with TreeWave,
    TreeGeneralizedHarmonic and TreeGRRMHD to use them. A package of
    their own, TreeMultiPatch, was proposed: TreeAMR's coordinates stay
    chart coordinates, the maps need ForwardDiff, StaticArrays and
    MultiFloats, and a new layout should not cost a TreeAMR release and
    the TreeIOHDF5 release that follows it.
  - *The coupling across a glue (2026-11-23).* Copying ghosts, which
    TreeAMR does, is consistent only where the maps join smoothly. On a
    cubed sphere `∂x/∂ξ` jumps at every glue, so a finite-difference
    stencil that reads across one differentiates a function with a kink
    in its own coordinate (argued, not yet measured; M20 step 4 measures
    it). Erik listed the ways to couple patches: fluxes, as TreeHydro and
    TreeWaveOLDG do; characteristics, awkward for the second-order
    generalized harmonic equations; and interpolation, whose form
    depends on whether the state holds global or patch-local tensor
    components. He chose interpolation as the best option for
    TreeGeneralizedHarmonic and TreeWave, its simplified version, with
    switching TreeGeneralizedHarmonic to OLDG as the alternative. Two
    candidates weighed before that were set aside with it: summation by
    parts with penalties, which would have needed an exchange of each
    side's own copy of the shared face plane, and copied ghosts with the
    patch-corner and reversed-axis refusals lifted, which leaves the
    kink.
  - *Global components (2026-11-23).* The states hold global tensor
    components, Cartesian, as TreeGeneralizedHarmonic's already do, so
    TreeAMR interpolates every variable as a scalar. Erik chose this
    over patch-local components, which would have needed a per-set
    callback transforming each interpolated tensor by the Jacobians of
    both maps.
  - *Symmetry at glued faces (2026-11-23).* Erik raised the asymmetry
    of half-open ownership in the central cube, and asked whether
    orienting the patches could make the seven-patch ball symmetric. It
    cannot: a coordinate reflection reverses every axis of the cube and
    both tangential axes of every shell, and so swaps each one's owned
    low face plane with its unowned high one, whatever the orientation.
    As TreeWaveOLDG builds the ball, all patches aligned with the global
    axes, the cube evolves its three low face planes and the shells its
    three high ones, the shell-shell glues are high-to-high (no owner),
    low-to-low (two) or mixed, and the outer sphere is evolved on three
    shells and the hook's on the other three. Erik suggested filling the
    owned low plane as a ghost during the inter-patch exchange, as
    symmetric walls (AMR-8) do at a domain face; that is the proposal in
    the plan, with the shells reoriented as mirror images, radial axis
    outward, for the outer sphere.
  - *One owner per face point (2026-11-23).* Erik decided that every
    face point is owned by one patch, and that extrapolating a face
    point, which writing both copies by the fill would have needed, is
    not worth its cost or risk. He expected the cube's faces to work out
    and asked what the best is between the shells: a rotational sense
    for the equatorial ring with a north-south difference, "as symmetric
    as possible", or averaging. Counting low faces settled it. The
    shells own all six cube faces (radial axis outward). Each ring of
    four shells around an axis has four low faces for four glues, so
    every glue has exactly one low side and each ring a rotational
    sense, all three rings and not only the equator; an enumeration of
    the shells' tangential orientations finds exactly 8 that work. Each
    leaves two antipodal corner lines of the eight owned by no shell,
    since each shell has one corner with both lateral faces low. With
    the same sense about each axis the pattern is symmetric under point
    inversion and the 120° rotations about one body diagonal. Averaging
    two evolved copies is not available under half-open ownership;
    averaging the right-hand sides is, and was proposed. The two
    unowned corner lines were left to Erik: extrapolation along them,
    or closed ownership at glued faces.
  - *Overlap points, and the prototype (2026-11-23).* Erik raised that
    ghost stencils restricted to the owned points of the patch across
    must be lop-sided or of lower order, and proposed a few overlap
    points, owned by both patches past each glue, which would also give
    the two corner lines owners. Step 3b's prototype, scripts on plain
    arrays outside both suites (`bench/coupling/`, `torus.jl` and the
    `torus_*.jl` that drive it), measured the couplings before any
    TreeAMR change. *Setup:* a 2D torus of two patches, periodic along
    `ζ`, glued at both normal faces, with `n` cells of chart spacing
    `1/n` on each axis. Patch 1 is affine, `x = −1 + ξ`. Patch 2 is `x =
    0.8η + 0.4η²`, `y = ζ + 0.3η(1 − η)`, so the spacing jumps from 1 to
    0.8 at one glue and to 1.6 at the other, and the grid lines meet at
    an angle. The scheme is TreeGeneralizedHarmonic's: vertex-centered,
    second-order form, `Δu = g^{ab}∂_a∂_b u + (Δξ^b)∂_b u` with
    fourth-order centered stencils, mixed derivatives as products of
    first ones, sixth-order Kreiss–Oliger dissipation `(ε/h)`, RK4 at
    CFL 0.25 on the largest speed in chart coordinates, `G = 3`, and
    6-point Lagrange ghosts per dimension unless noted. Checks: the
    Laplacian of exact data converges at 4 on the kinked torus, the
    interpolated ghosts at 6, and on a torus without a kink every
    coupling gives the same errors to the printed digits.

    *Convergence*, a plane wave `(2, 1)` to `t = 2`, `ε = 0`, L2 error at
    `n = 16, 32, 64, 128`:

    | Coupling | n = 16 | 32 | 64 | 128 | Rates |
    |---|---|---|---|---|---|
    | copied ghosts | 1.30e−1 | 1.25e−1 | 1.23e−1 | 1.23e−1 | 0.06 0.02 0.00 |
    | half-open | 2.27e−3 | 1.48e−4 | 9.53e−6 | 6.06e−7 | 3.94 3.95 3.98 |
    | half-open, averaged | 2.39e−3 | 1.53e−4 | 9.70e−6 | 6.11e−7 | 3.97 3.98 3.99 |
    | overlap `o = 0` | 2.51e−3 | 1.56e−4 | 9.92e−6 | 1.96e−5 | 4.01 3.97 −0.98 |
    | overlap `o = 1` | 2.61e−3 | 1.59e−4 | 9.88e−6 | 6.17e−7 | 4.04 4.01 4.00 |
    | overlap `o = 2` | 2.21e−3 | 1.62e−4 | 9.95e−6 | 6.19e−7 | 3.77 4.03 4.01 |
    | overlap `o = 3` | 2.46e−3 | 1.66e−4 | 1.00e−5 | 6.20e−7 | 3.88 4.05 4.01 |

    The L∞ error within four points of a glue converges at 4.0–4.1 for
    every coupling but the copy and `o = 0`. Copied ghosts do not
    converge at all, which confirms the argument about the kink. The
    lop-sided stencils of half-open ownership cost nothing measurable in
    accuracy against centered ones. `o = 0` was already growing at
    `n = 128`.

    *Stability*, random data of amplitude 10⁻³, energy
    `Σ √g (v² + g^{ab}D_a u D_b u)` to `t = 200` (about 90 crossings),
    as `E/E₀` at the end or the time it passed 10³:

    | Coupling | n | ε = 0.02 | 0.05 | 0.1 | 0.2 | 0.4 |
    |---|---|---|---|---|---|---|
    | half-open | 32 | t = 55 | 1.4e−2 | 5.0e−3 | 3.0e−3 | 1.9e−3 |
    | half-open | 64 | 3.1e2 | 3.8e−3 | 2.3e−3 | 1.4e−3 | 8.8e−4 |
    | half-open, averaged | 32 | t = 30 | 9.4e−3 | 5.0e−3 | 3.0e−3 | 1.9e−3 |
    | half-open, averaged | 64 | 5.4e−2 | 3.7e−3 | 2.3e−3 | 1.4e−3 | 8.7e−4 |
    | half-open, 4-point | 32 | t = 140 | 9.9 | 8.1e−2 | 1.1e−2 | 3.2e−3 |
    | half-open, 4-point | 64 | 1.5e2 | 6.4e−2 | 5.1e−3 | 2.1e−3 | 1.1e−3 |
    | overlap `o = 1` | 32 | t = 40 | t = 60 | t = 108 | t = 140 | 4.8e2 |
    | overlap `o = 1` | 64 | t = 30 | t = 62 | t = 136 | 2.0e1 | 9.2e−4 |
    | overlap `o = 2` | 32 | t = 20 | t = 44 | t = 62 | t = 123 | 3.9e−3 |
    | overlap `o = 2` | 64 | t = 16 | t = 34 | 1.3e2 | 2.4e−1 | 7.6e−3 |
    | overlap `o = 2`, 4-point | 32 | t = 22 | t = 54 | t = 81 | 3.5e2 | 2.7e−3 |
    | overlap `o = 2`, 4-point | 64 | t = 21 | t = 65 | 3.6 | 1.2e−2 | 2.1e−3 |

    At `ε = 0.1`, `o = 0` blew up by `t = 12` and `o = 3` by `t = 94`;
    copied ghosts blew up by `t = 29` at either `ε`. Restricting an
    overlap's donors to the core of the patch across, never its overlap
    points, changed neither its errors nor its stability (`o = 2` and
    `o = 3`, blow-up by `t = 100` and `t = 196` at `ε = 0.2`). *Controls:*
    without dissipation every coupling blows up, and so does the scheme
    on a smoothly curved torus with no kink at all
    (`x = σ + 0.2 sin πσ`, `y = ζ + 0.3 sin πσ`), by `t = 4`; at
    `ε = 0.1` that torus and a flat one are stable under both
    couplings. So `ε = 0` measures the scheme, not the coupling.

    *What it says.* Half-open ownership with lop-sided 6-point ghosts
    is the most stable coupling measured, from `ε = 0.05`, and averaging
    the right-hand sides on the face planes changes neither accuracy nor
    stability, so the symmetry it buys is free here. Overlap points are
    not more stable but less: every width needs about `ε = 0.4`, eight
    times as much, apparently because two independently evolved copies
    of a point have a difference mode that only dissipation damps. The
    measurement covers one 2D configuration of a linear scalar wave,
    with no patch corner, no refinement and no 3D; it is evidence, not
    proof.
  - *More tests: a harsher torus and the cubed sphere (2026-11-23).*
    Erik asked for more before choosing. *The torus, harder*: a second
    map, `x = 0.6η + 0.9η²`, `y = ζ + 0.6η(1 − η)`, whose spacing jumps
    from 1 to 0.6 and to 2.4; CFL 0.4; `n = 128`; and `t = 1000`.
    Half-open ownership converges at 3.96–4.02 on the harsh map, as
    overlap does, and stays stable in every case from `ε = 0.05`, except
    the harsh map at `n = 32`, which needs `ε = 0.1`. Overlap `o = 2`
    with 6-point ghosts blows up in every case below `ε = 0.2`, and on the
    harsh map at `ε = 0.2` too. With 4-point ghosts, `o = 2` blows up on
    the harsh map at `n = 32` even at `ε = 1` (by `t = 139`). Closed
    ownership, `o = 0`, is stable on both maps from `ε = 0.5` with 6-point
    ghosts and from `ε = 0.2` with 4-point ones.

    *The cubed sphere* (`bench/coupling/sphere.jl` and the
    `sphere_*.jl` that drive it): the surface of the unit sphere as six
    gnomonic patches, the shells' tangential structure in the seven-patch ball,
    with three patches at every corner and no outer boundary. The
    Laplace–Beltrami operator, in each patch
    `r²[(1+A²)u_AA + 2AB u_AB + (1+B²)u_BB + 2A u_A + 2B u_B]`, with the
    same stencils, dissipation (`ε` over the chart spacing, as
    TreeGeneralizedHarmonic scales it) and time stepping. The shells'
    orientations are those of one owner per edge, all three rings
    turning the same way: an enumeration finds 8, two per diagonal of
    unowned corners. Checks: the Laplacian of exact data converges at
    4, the interpolated ghosts at about 6.5, the face-plane copies are
    exact, and the corner extrapolation converges at about 8. Exact
    solution: a rotating harmonic of degree 3, `ω = √12`.

    | Coupling (6-point ghosts unless noted) | L2 at t = 2, n = 16, 32, 64 (ε = 0.5) | ε = 0.1 | 0.2 | 0.5 | 1.0 |
    |---|---|---|---|---|---|
    | half-open, unowned corners extrapolated along their edges (3 points) | 4.3e−2 5.3e−3 6.5e−4 | t = 2 | t = 4 | t = 62 | t = 29 |
    | half-open, every corner owned (hypothetical) | 1.5e−3 9.2e−5 5.6e−6 | t = 2 | t = 4 | 2.4e−3 | 1.5e−3 |
    | the same, 4-point ghosts | 1.6e−3 1.1e−4 1.2e−5 | t = 3 | t = 10 | 2.4e−3 | 1.5e−3 |
    | the same, averaged right-hand sides | 1.6e−3 9.2e−5 5.6e−6 | t = 2 | t = 5 | 2.4e−3 | 1.5e−3 |
    | overlap `o = 0` | 1.5e−3 9.1e−5 5.6e−6 | t = 2 | t = 5 | 2.4e−3 | 1.5e−3 |
    | overlap `o = 1` | 1.5e−3 9.2e−5 5.7e−6 | t = 7 | t = 8 | t = 18 | 1.4e−3 |
    | overlap `o = 2` | 1.5e−3 9.2e−5 5.7e−6 | t = 11 | t = 39 | 1.8e2 | 1.5e−3 |
    | overlap `o = 3` | 1.5e−3 9.1e−5 5.7e−6 | t = 7 | t = 10 | 1.2e2 | 4.8e−2 |
    | overlap `o = 2`, 4-point ghosts | 1.2e−3 6.7e−5 4.0e−6 | t = 83 | 7.2e−3 | 2.4e−3 | 1.5e−3 |

    The last four columns are random data at `n = 32` to `t = 100`,
    final `E/E₀` or the blow-up time. Extrapolating the two unowned
    corners is unstable at every order tried: 6, 4, 3 and 2 points, at
    every `ε` up to 1. With 6 points it blows up by `t = 1` whatever `ε`.
    The growth sits at the corner, whose value its own neighbours'
    stencils feed back through extrapolation weights as large as 20.
    Owning the corners, which TreeAMR's layout cannot (a hypothetical
    here), removes that; what remains is a slower instability at the
    owned corners, where three patches meet, which `ε = 0.5` damps and
    a smaller CFL does not (a spatial instability). At `n = 64` to
    `t = 50`, every coupling with owned corners is stable at `ε = 0.5`,
    and at `ε = 0.2` only `o = 2` with 4-point ghosts is. The
    asymmetry of data symmetric under inversion and under `x → −x`, at
    `n = 32`, `ε = 0.5`: inversion stays exact in every variant, as the
    ownership pattern predicts. The mirror asymmetry at `t = 50` is
    3e−5 for half-open with owned corners and grows with time, 4e−7
    with averaged right-hand sides, 1e−7 for `o = 0`, and 5e−6 for
    `o = 2` with 4-point ghosts. *(Corrected the same day: these compare
    a point with the owner of its image, and under closed ownership a
    face point's image may be the other copy, which differs by the
    scheme's error. Compared strictly inside the faces
    (`bench/coupling/sphere_symmetry.jl`, `t = 10`), `o = 0` is
    symmetric to 1.4e−15, while half-open ownership with owned corners
    stays at 6.0e−6, and 1.1e−7 with averaged right-hand sides. So
    closed ownership is mirror-symmetric to rounding, and no stencil
    choice at a node was to blame, as the design had guessed.)*

    *What it says.* Half-open ownership as TreeAMR's layout has it is
    ruled out for vertex-centered finite differences on a cubed sphere:
    the two unowned corner lines cannot be extrapolated stably. Some
    layout change is needed either way. Two couplings survive every
    test at `ε = 0.5`, within TreeGeneralizedHarmonic's range (it runs
    near holes at `ε ≈ 0.5`). One is closed ownership, `o = 0`, which is
    symmetric by construction. The other is half-open ownership with
    averaged right-hand sides plus an owner for the corner lines alone,
    which needs only `ε = 0.05` on the torus. Overlap of one or more
    planes, at either stencil width, fails at least one test. The
    corners, not the coupling, set the dissipation.
  - *Closed ownership (2026-11-23).* Erik chose closed ownership, every
    glued face point evolved by each patch holding it, over half-open
    ownership with averaged right-hand sides and owned corner lines. It
    replaces his earlier decision that each face point have one owner,
    which the unowned corner lines made impossible without a layout
    change anyway. With it go the shells' orientation rule, the rings'
    rotational sense, the averaging and the exchange back to an owner;
    the shells keep their radial axis outward, for the outer sphere.
  - *The remaining decisions (2026-11-23).* Asked whether the plan had
    every major decision, three were open, and Erik settled them. The
    planes closed ownership adds are an appendix to the state vector,
    after the `N^D` cores, rather than blocks of `N + 1` planes, so that
    `statearray` and every brick stay as they are; Erik took this for
    the way symmetry boundaries already work, which they do not quite:
    symmetric walls (AMR-8) keep the layout and have the fill write an
    owned plane, and no part of TreeAMR has a state appendix yet.
    Interpolated ghosts cross ranks by the sender computing, in the
    schedule's own point-to-point messages, since M19's routing is
    collective on every call. And refinement boundaries stay away from
    the glues for now, so that neither the ghosts nor the appendix meet
    a level difference.
  - *Aligned coordinates (2026-11-23).* Erik required that the
    interpolation between the thirteen-patch ball's outer shells, whose
    radial coordinate is the radius, be guaranteed two-dimensional, and
    asked whether a check within rounding, a check after the patch
    system is set up, or an explicit declaration should do it. He chose
    the declaration, verified: the atlas names the aligned
    coordinates per pair of patches (`chart_aligned`), the schedule
    build checks every ghost against it to a thousandth of a spacing,
    and the aligned coordinate is then taken exactly, so the stencil
    there has width one. Rounding to a nearby node alone would depend on
    the accuracy of the atlas's inverse map, and would also round ghosts
    that are near a node only by coincidence. The same declaration makes
    the interpolation across the middle sphere one-dimensional, since
    the inner and outer shells over one cube face share both angles.
  - *Step 4, the first slice (2026-11-23).* The keywords (`glue` on
    `FieldSet`, `glue` on `Operators`, `atlas` on `GhostSchedule`), the
    refusals at schedule build, the location with `chart_aligned`, and the
    interpolated stage, serially and on the CPU, under half-open
    ownership, in `src/glue.jl`. Two things changed from the design. The
    alignment declaration became one flag per dimension of `q`, "a node
    of `p` lands on a node of `q`", rather than the dimension of `p`
    whose coordinate equals `q`'s: the annulus's angle is shifted by a
    patch's length across each glue, not equal, and the flag form covers
    it, the thirteen-patch ball's radius and angles alike. And the
    accessor of the whole state became `statearray(u, fs; appendix =
    true)`, since `stateview` names a set's segment of a several-set
    state already. Implementing it showed that an atlas may give a ghost
    on a shared face to either patch, its own included, where under
    half-open ownership that plane is a ghost filled by the same stage;
    such a point is carried across the glue by the glue's own map, to
    the patch that owns the plane, until closed ownership owns it on
    both sides. Measured on the kinked torus (`test/glue_tests.jl`): the
    ghosts of a smooth function converge at 6 with 6-point stencils
    (0.19, 3.5e−3, 5.7e−5 at 1, 2 and 4 roots per patch side), a patch's
    polynomial of degree 5 is reproduced to rounding, and on the
    annulus, declared aligned, the interpolated ghosts are the copied
    ones bit for bit.
  - *Step 4, the appendix (2026-11-23).* Closed ownership: a block at a
    glued high face of its patch owns that face plane, which follows the
    cores in the state vector; `GroupKey` carries a per-dimension `top`
    flag, the mirror of symmetric walls' `low`, so that a block's own
    range and every copy across a tangential face run to `G+N+1` there,
    and the region beyond starts at `G+N+2`. With the plane owned the
    interpolation reads it, so the window includes every vertex-like
    high plane, and the half-open slice's carrying of a point across the
    glue (`owned_side`) and its refusal of a plane glued high to high
    went. The last cell below a glued high face is no longer
    extrapolated: on the kinked torus the ghosts of the smooth function
    now come out 1.0e−2, 1.3e−4, 2.2e−6 and 3.5e−8 at 1, 2, 4 and 8 roots
    per patch side, rates 6.3, 5.9 and 5.9, against 0.19, 3.5e−3 and
    5.7e−5 under half-open ownership.
  - *Step 4, folds and the regrid guard (2026-11-24).* Folds,
    reductions and norms visit the appendix and count each glued
    face point once, at the copy with the lowest patch and position.
    TreeMultiPatch's step 1 made it necessary sooner than planned: its
    balls glue the cube's three low faces to the low faces of their
    shells, where both cores hold the face points. The decision is one
    bit per piece of a block, its glued low plane, its appendix plane
    or neither along each dimension, since every point of a piece lies
    on the same glued faces; a self-glue that splits a piece, which no
    layout has, is refused. On the kinked torus a fold counts
    `2(nN)²` points, as many as the torus has, and patch 1 holds
    `(nN + 1) nN` of them; on two patches glued low to low it counts
    `nN` fewer than the cores hold, and high to high `nN` more. A norm's
    volume counts the same points, so a constant is its own norm. The
    `regrid!` guard drops the marks of every leaf on a glued face, after
    the buffer, and refuses what balance carries into one; a kept
    block's copy carries its appendix under the `top` flag, which the
    regrid test found missing at first (a kept block's appendix came
    back zero).
  - *Step 4, the balls (2026-11-24).* The seven- and thirteen-patch
    balls, TreeMultiPatch's layouts copied into `test/helpers/ball.jl`,
    in `test/glue_ball_tests.jl`. At two roots per cube side and `N = 8`
    (44 928 interpolated ghosts on the seven-patch ball, 94 824 on the
    thirteen-patch one) a patch's polynomial of degree 5 comes back to
    `2e-14` at every ghost; a fold counts the distinct nodes, each once;
    and the ghosts of data with the cube's symmetries keep them to
    `1.6e-14` against an interpolation error of `5.5e-4`. A window
    shifted one point off center leaves the polynomial exact and breaks
    the symmetry, which is why the test is there. At one root per side
    the build refuses: the cube's corner ghosts lie past the sphere, in
    no patch, which `CODE.md` now states as a bound on the cube's
    resolution, and which also corrected its claim that such a ghost is
    the hook's.
  - *Step 4, MPI (2026-11-24).* The sender computes, as designed, with
    one change: the target's rank builds and checks every stencil before
    the `alltoallv`, so that every refusal is agreed on before a rank
    could wait in it, and the owner rebuilds the stencils of what it
    receives with the same function. The glue round waits for its own
    sends rather than handing them to the fill's last wait. Writing it
    found that the phase-1 transfers a rank sends for another rank's
    block were searched without the appendix's `top` flag, so the two
    ends of a message disagreed on its layout as soon as a block owning
    a glued high face plane had a remote neighbor; serially nothing
    showed it. Over simulated ranks (2, 3 and 5) the kinked torus and
    the seven-patch ball fill bit for bit as serially, with no
    collective call in the fill; reverting the `top` fix fails the test,
    and so does swapping two variables' slots in a message. Through MPI
    at three ranks `test/mpi_workload.jl`'s `G2` matches the serial run
    line for line, 1299 ghosts received across ranks.
  - *Step 4, the device path (2026-11-24).* The glue plan's tables are
    uploaded at the build and its message buffers live on the device,
    staged through host mirrors as the stages' are; the appendix's
    layout is cached per field set on its backend; and an
    `AppendixArray` enters a kernel through `Adapt`, now a direct
    dependency (it was already loaded by KernelAbstractions). On Metal,
    Float32, `test/gpu_tests.jl` passes, the kinked torus and the
    seven-patch ball against the CPU, and `test/mpi_device_tests.jl`
    at 2 and 3 ranks with the glue's messages staged. The compile-time
    check against `main` (`--trace-compile-timing` of `main`'s
    `test/mpi_workload.jl`, Apple M3 Pro) found the branch at 69–72 s
    against 62–65 s; by commit, from 61.0 s at the design to 62.7 s
    after the first slice, 64.5 s after the appendix, 74.0 s after the
    folds and 70.2 s after MPI. Most of it was every set compiling the
    appendix's paths: `statearray` returned a union, so every kernel
    taking it compiled twice, and `scatter!`, `gather!`, the fold masks,
    the glue plan and `regrid!`'s guard were inferred for every set.
    Behind barriers it came to 65–68 s, about 5 % over `main`, which
    the `top` flag of `GroupKey` and laptop noise account for as far
    as this machine can tell; a quieter measurement belongs on Symmetry.
  - *Step 4, the review (2026-11-24).* A review of the design and the
    code by a separate agent (`multipatch-review.md`) confirmed every
    decision, Erik's and the implementer's, six of them with changes, and
    found bugs the tests had missed, each reproduced before it was
    fixed. `AppendixArray`'s accessors were not inlined and allocated on
    the CPU (a fold over a state vector 71 ns and 148 B an entry, now
    9 ns and none). `fill_by_coordinates!` left the appendix at zero, and
    `adapt_to_initial_data!` could not pass an atlas. The overhang rule
    did not count the high plane of a vertex-like dimension, so a stencil
    reaching it next to a coarser neighbor read a ghost that phase 2
    prolongates after the glue's stage, a fill behind (53 of 318 ghosts
    on a stretched pair); it also refused a finer neighbor, whose ghosts
    phase 1 restricts, so that `regrid!` could accept a mesh the schedule
    then refused. The rule now counts the plane, accepts the same level
    or finer, and `regrid!` keeps every leaf the stencils read. The
    fold's copies followed a glue that turns the axes onto a dimension
    of another centering, where the set has no point (496 of 512 counted
    for cell×vertex). And the kernel looped over all `K^D` taps: as
    nested loops over the widths, by owner on the CPU, it is 5.1× faster
    at full width (545 → 106 ns per ghost and variable) and 13× and 70×
    at 36 and 6 taps.
  - *Step 4, the derivatives across a glue (2026-11-24).* PLAN.md's
    criterion, measured in `test/glue_tests.jl` on the kinked pair (the
    torus's two patches glued at one face, the hook outside, since a set
    copying across the torus's glue meets its patch corners): the
    fourth-order centered first and second derivatives at every core
    point, along both dimensions, against the function's own. With
    interpolated ghosts (`k = 6`) both converge at 4, the points next to
    the glue included: the largest errors at 1, 2, 4 and 8 roots per side
    fall at rates 3.84, 3.94 and 3.97 (first) and 4.35, 3.99 and 3.98
    (second), to 4.0e−5 and 9.7e−5 at 8 roots. With copied ghosts the
    first derivative's largest error stays 0.46, 0.38, 0.37, 0.37 and its
    L2 error falls at 1/2, the kink's width; the second's largest error
    grows as 1/h (6.3, 13.6, 27.4, 55.1) and its L2 error as h^(−1/2).
  - *Step 4, the review's pre-release items (2026-11-24).* The stale
    lines (the section's "not implemented", the entry's "not designed",
    the state length) and an M20 rule in both rule lists; `isowned`,
    exported, which a right-hand side asks of the `AppendixArray` to skip
    the planes a block does not own (on a device too); the `appendix`
    keyword of the multi-set `statearray`; the docstring saying that
    `appendix = false` leaves `du`'s appendix as it was. Tests of every
    centering, cell, vertex and both mixed, at orders 2, 4 and 6. The
    plan's build: `hasmethod` asked once, the weights written in place,
    what a stencil reads beyond its source checked once per source and
    direction, and the location and the stencils threaded over chunks of
    regions: on the seven-patch ball (44 928 ghosts) 4.97 µs and 5.4 kB a
    ghost before, at any thread count, 3.83 µs and 2.8 kB at one thread
    and 1.28 µs at four after (Apple M3 Pro). Reusing located ghosts
    across regrids was left: at these costs a ball of 8 roots per side at
    `N = 32` (about 5 million ghosts) builds in about a second per
    schedule on Symmetry's 64 threads, if it scales. Of the review's
    suspicions, the largest order on a vertex set, `k = 2(G + 1)`, with
    ghosts landing on nodes at block boundaries, builds and fills (S4,
    not reproduced); an atlas hashing by identity and a fill without the
    hook are documented, in `GhostSchedule`'s and `fill_ghosts!`'s
    docstrings and the refusal's message (S1, S3).
  - *Step 4, two criteria restated (2026-11-24, Erik).* "A fold of a
    constant gives the domain's volume" on the seven-patch ball became
    "a fold counts each physical point once and sums a function of the
    position over exactly the distinct points", which the tests check:
    TreeAMR's fold sees chart positions, and a physical volume needs
    the atlas's Jacobian and weights that split each shared face point
    between its patches — a quadrature, the scheme's, so the volume moved
    to step 5, the energy on the ball. "`--trace-compile-timing` no worse
    than on `main`" became a cost measured and recorded: about 5 % on the
    laptop (65–68 s against 62–65 s for `main`'s workload), after the
    barriers of the device step, the rest attributed to `GroupKey`'s
    `top` flag on every set's build path and to noise; accepted, as the
    element sets' 2 % and the stage groups' cost were.
  - *Step 4, the checkpoint (2026-11-24).* TreeIOHDF5 saves the appendix
    as a dataset of its own in each part, beside the cores, with a
    checksum per block — Erik's choice over closed `(N+1)^D` blocks
    padded where a block does not own a plane, which would have reused
    TreeIOHDF5's per-block streaming at 9.7–42 % more storage for such
    sets in 3D ([M20: the appendix](#m20-the-appendix)). The
    companion interface gained `hasappendix`, `corelength` and
    `appendix_entries`, the last new, and the field `glue` of a
    `FieldSet`.
  - *Step 4, done (2026-11-24).* PLAN.md's criteria, as restated, and
    where each is met:
    - on the annulus, interpolated ghosts are the copied ones bit for
      bit (`glue_tests.jl`);
    - on the kinked pair, a smooth solution's fourth-order first and
      second derivatives converge at 4 with interpolated ghosts and do
      not with copied ones, the numbers above (`glue_tests.jl`);
    - on the seven-patch ball, a patch's polynomial of the
      interpolation's degree comes back to `2e-14` at every ghost,
      faces, cube edges and patch corners included (`glue_ball_tests.jl`);
    - on the seven-patch ball, the state holds each glued face point
      once for each patch holding it, round-trips through `scatter!` and
      `gather!`, a fold counts each physical point once and sums a
      function of the position over exactly the distinct points, the
      fill of symmetric data is symmetric to `1.6e-14`
      (`glue_ball_tests.jl`), and a checkpoint round-trips byte for byte
      (TreeIOHDF5's `checkpoint_tests.jl`, on its branch);
    - on the thirteen-patch ball, the stencils have width one along the
      shared coordinates, and a wrong declaration is refused
      (`glue_ball_tests.jl`);
    - on a brick nothing changed (the suite), and a refinement boundary
      at a glue is refused by `GhostSchedule` and by `regrid!`
      (`glue_tests.jl`);
    - `fill_ghosts!` makes no collective call and at 3 ranks the ghosts
      arrive in point-to-point messages from the sources' owners
      (`glue_exchange_tests.jl`, `mpi_workload.jl`'s `G2`, 1299 ghosts);
    - serially, at 1 and 3 ranks and on a device (Metal, `gpu_tests.jl`
      and `mpi_device_workload.jl`'s `G2`), with the compile-time cost
      measured and recorded, about 5 %.
  - *Step 3, the annulus (2026-11-24).* Step 2, TreeWaveOLDG on
    TreeMultiPatch, was set aside for the moment, since another session
    was changing TreeWaveOLDG; step 3 went first. Erik decided that
    TreeWave on patches is vertex-centred only: its cell-centred
    derivatives, kept on the flat box as a comparison, are not carried
    over. TreeWave (branch `eschnett-claude/m20-annulus`) writes the
    Laplacian in conservative form through TreeMultiPatch's metric,
    `(1/√g) ∂_a (A^{ab} ∂_b u)` with `A^{ab} = S[a] ⋅ S[b]/√g`, second
    order, the cross terms included, and fills the metric at every
    stored point from the maps rather than exchanging it, since the maps
    are defined past each box. With the registered TreeAMR 0.2.10 and
    copied ghosts, the rotating Bessel mode converges at second order on
    the annulus: L2 rates 2.04 (`m = 1`) and 1.95 (`m = 3, n = 2`), L∞
    1.99 and 1.94, over `N = 8, 16, 32`; the Laplacian alone converges at
    2.0 on the annulus and, with its cross terms, at 1.8–2.0 on the
    seven-patch ball. TreeWave's `CODE.md`, "Patches", has the scheme and
    the numbers.
  - *Step 5, the seven-patch ball (2026-11-24).* Also ahead of step 2,
    on the same TreeWave branch, with this checkout through `[sources]`.
    The ball's state is interpolated across every glue (`G = 2`, 4-point
    ghosts, `glue = 4`), its right-hand side covers the appendix through
    `map_blocks!(…; appendix = true)` and `isowned`, with fourth-order
    Kreiss–Oliger dissipation `ε/(16h) δ⁴`, and the plane wave
    `sin(k ⋅ x − |k|t + φ)` is its own Dirichlet data through a hook that
    follows the time. The criteria, measured (`Lc = 1`, `R1 = 3`, one
    root a patch, `cfl = 1/4`):
    - the L2 error and the L∞ error within two spacings of a glue
      converge at the operator's order, two: without dissipation L2
      rates 2.02 and 2.01 and near the glues 2.21 and 2.16 over
      `N = 8, 16, 32`; at `ε = 1/2` the errors fall by 5.2–6.0 a
      doubling to `N = 64`, the dissipation's `O(εh³)` above the
      scheme's error at these sizes;
    - the closed ball's energy (random data, `u = v = 0` beyond the
      sphere) falls at every sample to `t = 200`, about 33 crossings,
      at `ε = 1/2` and `N = 8, 16`; it does at `ε = 0.2` and `0.1` too
      (to `t = 100`), and grows by 1.3e27 by `t = 50` at `ε = 0`. So
      the second-order scheme needs less dissipation than the
      prototype's fourth-order one did;
    - the energy and the volume come from each patch's trapezoidal rule
      in its chart coordinates, a shared face point split between its
      patches: the volume converges at 2.00 (−6.0e−3 to −9.4e−5 relative
      over `N = 8 … 64`);
    - a solution and its image under point inversion evolve into each
      other's images to 6.0e−16 (`N = 16`, `t = 10`, values to 0.41);
    - the mirror `x₁ → −x₁`, measured: 7.4e−16, rounding too, which
      confirms the prototype's corrected finding that closed ownership
      is mirror-symmetric.
    TreeWave's `CODE.md`, "The seven-patch ball", has the scheme and the
    numbers.
  - *Step 6, the releases (2026-11-25; in progress).*
    - **TreeAMR 0.2.12**, registered (eschnett/TreeAMR.jl#47). `main`
      had moved to 0.2.11 (the public communicator verbs, TreeGRRMHD's
      AMR-13) and was merged into the M20 branch rather than rebased
      under it, since this file and the commit messages cite the
      branch's hashes (the downstream runs against `4fcba03`); one
      conflict, in `test/mpi_workload.jl`'s `main`, where both new cases
      run. Not an API break, so a patch release: everything M20 adds is
      opt-in through `glue = :interpolate`, the folds' masks and
      `regrid!`'s guard apply only to such a set, and the new export
      `isowned` is a name no downstream defines. The merge passed the
      full suite with both MPI jobs (169,005 tests) and the docs build.
    - **TreeIOHDF5 0.1.11**, registered (eschnett/TreeIOHDF5.jl#15),
      with `[compat] TreeAMR = "=0.2.12"` alone rather than appended to
      the list as step 6 had planned: it imports `hasappendix`,
      `corelength` and `appendix_entries`, which 0.2.12 added. 1141
      tests against the 0.2.12 tree.
    - **TreeMultiPatch** got its repository (Erik), CI in the two tiers
      of the Tree* repositories, TagBot and Dependabot, and its
      `[compat] TreeAMR` raised from `"0.2"` to `"0.2.12"`, Erik's
      decision: `"0.2"` admitted releases without the public `chart_*`
      functions (before 0.2.9) and without `chart_aligned` (before
      0.2.12), where its methods would sit on a function of its own that
      no glue schedule calls. Not registered yet.
    - **TreeWave** merged steps 3 and 5 (eschnett/TreeWave.jl#13), with
      TreeAMR from the registry at `"0.2.12"` and TreeMultiPatch from
      its GitHub `main` through `[sources]` until it is registered; 370
      tests. No release yet: General refuses a package whose dependency
      it does not have.

### M21 — Symmetries on patches

- **M21 — Symmetries on patches.** *(Asked for and planned with Erik on
  2026-11-25, designed that day and put on hold behind M22 the same day;
  resumed on closed blocks 2026-11-29; done 2026-11-30, steps 1–7,
  released in TreeAMR 0.3.1.)* The design is "Symmetries on patches" in
  [CODE.md](CODE.md#symmetries-on-patches).

  *The plan*, as PLAN.md had it at the release. The symmetries a brick
  has — mirror planes (bitant, quadrant, octant) and turns about an axis
  by 90° and 180° (M12, M14), alone or with a mirror plane across the
  axis — on forests of patches, so that a spinning black hole sits at
  the centre of a seven- or thirteen-patch ball computed in a half, a
  quarter or an eighth of it. What stood in the way: the face kinds
  were per `(dim, side)` for every patch at once, and a glued face could
  not be reflecting, so a mirror plane that is a different chart face
  on each patch could not be said; a forest of patches refused
  `rotating` and `halfturn`; a set that copies was refused at a patch
  corner, the corner at a turn's axis included; a set interpolated
  across a glue was refused beside reflecting and outflow faces; and
  under `glue = :interpolate` every leaf on a glued face kept its level,
  so a seam through the central box would have frozen the black hole's
  neighbourhood. It was to be built from `main` (0.3.0) as a pull
  request per step into an integration branch `m21`, as M22 was, each
  step's plan reviewed before its code, with #50's tests carried over
  where their oracle does not depend on ownership. The steps, and the
  test that said each was done:
  1. *The design*, approved by Erik.
  2. *Face kinds per patch face*, for sets that copy: on TreeAMR's own
     layouts, a forest of patches cut by a mirror plane fills, regrids
     and evolves as the brick it is cut from, bit for bit where the
     arithmetic is the same, in every centering, uniform and refined
     against the plane; an odd variable is zero on the plane; a reduced
     forest's `total_mass` is its share of the full one's.
  3. *Turns as glue entries*: a brick seam written as a glue entry fills,
     regrids and evolves bit for bit as the seam, quarter and half turn,
     beneath a mirror, cell and vertex, uniform and refined; its
     self-image points are the brick's `axis_points`; a turned entry
     between two patches and the cut brick's four-patch corner do as the
     brick; `balance!` keeps conformity at the turned face, and a leaf
     there regrids freely under `glue = :interpolate`; serially, over
     simulated ranks, under MPI and on a device.
  4. *A kinked glue beside a symmetry*, on the kinked strip: every stored
     point of the reduced strip agrees with the full one to rounding
     after a fill and three steps, vertex and cell, with each symmetry;
     `interpolate!` returns the full strip's values and derivatives past
     the planes, with an atlas that folds and one that does not;
     simulated ranks bit for bit; a device as the CPU.
  5. *TreeMultiPatch's symmetric layouts*: both balls under the bitant,
     quadrant and octant mirrors and the 90° and 180° turns about `z`,
     alone and with the `z` mirror; each forest builds and passes its
     check, its atlas folds every point of the full ball, its `√g`
     integrates to its share of the volume, `chart_aligned` declares the
     new pairs, and on the seven-patch ball the interpolated ghosts equal
     the full ball's to rounding.
  6. *TreeWave on the symmetric balls*: each reduced ball's run is the
     full ball's, restricted, to rounding, at `N = 8` over `t = 2`,
     refined about the origin, and the energy stays bounded.
  7. *The releases*: TreeAMR 0.3.x; TreeIOHDF5 with the format feature
     `patch_symmetry` and the new version appended to its `[compat]`;
     TreeMultiPatch; TreeWave.

  What M21 leaves out is listed under "Symmetries on patches" in
  [CODE.md](CODE.md#symmetries-on-patches) (*Not in M21*).

  - *The request (2026-11-25).* Erik asked what supporting a brick's
    symmetries — the bitant, quadrant and octant mirrors and the 90° and
    180° turns for a spinning black hole — would take on multi-patch
    systems. The answer listed what stood in the way: face kinds per
    `(dim, side)` for every patch at once, the refusal of `rotating` and
    `halfturn` on patches, and M20's rule that a leaf on a glued face
    keeps its level.
  - *Refinement (Erik's decisions, 2026-11-25).* No restriction on
    regridding in the central box. Asked whether prolongation across a
    seam face was possible: it is, the rotated prolongations and
    restrictions existing for a seam's edges and corners, but a
    coarse-fine seam face also needs an oriented interface restriction
    for conservative sets and an ownership rule for a vertex-like set's
    two copies of the seam plane at different levels. Erik's fallback,
    conformity at the seam, is what a brick seam has, and costs nothing
    for a refinement pattern centred on the axis. Decided: mirror planes
    restrict nothing; turn seams keep conformity; aligned symmetry glues
    are exempt from M20's keep-level rule; prolongation across a seam
    face is left for later.
  - *Step 1, the design (2026-11-25).* Written as a proposal and
    approved by Erik, with its four proposals as written:
    - the brick's seams stay out of the glue table, the open question
      M17 left (`RotationPair` across a glue and the brick form's other
      features would have to come first), the glue form tested against
      the brick seam bit for bit;
    - the layout declares a symmetry and the forest records its logic,
      the alternative, a forest keyword, being impossible without the
      maps;
    - the keyword shapes: per-patch `mirror` labels and `outflow`, a
      glue entry's fourth field `turn`, and the brick's `rotating` and
      `halfturn` naming labels on patches;
    - seam points counted once by a set with an appendix and per copy
      by one without, as over a brick's seam, rather than bringing the
      fold masks to every set.

    Two choices in the design were weighed and not put to Erik as
    questions. Folding an interpolated ghost in chart coordinates,
    through the forest's own faces from a `chart_locate` result past a
    symmetry face, was chosen over a new atlas method returning the
    symmetry that folds a point, which would have had TreeAMR trust the
    atlas's encoding of labels and turns. And folding at all was needed
    because a stencil evaluated at the unfolded point would reach `G +
    k/2` past the plane, beyond the stored ghosts, where at the folded
    point it reaches `k/2 ≤ G + c`.
  - *Step 2, a patch's own faces (2026-11-25).* `Patches` gained `kinds`
    and `labels` per patch face, the forest-wide keywords folded in; a
    patch takes `mirror` and `outflow` fields; parity is per mirror label
    on patches; the `GroupKey` gained `labels`, zero on a brick, whose
    keys are unchanged. The oracle departs from the plan's wording, the
    full forest on symmetric data: a brick with reflecting and outflow
    faces, laid out as two patches with swapped axes (2D) and cycled ones
    (3D), so that a mirror plane is a different chart face on each
    patch and the comparison is bit for bit where it can be, M10's tests
    holding the brick against the full domain. Measured: the fill in
    every centering, the element one included, equal to the brick bit
    for bit uniform and within 1e-14 refined against the mirror plane;
    cell and vertex sets through a `regrid!` on the plane and back within
    1e-13, and three Laplacian steps within 1e-12. With `factorcol`
    ignoring the labels, 36 of the file's assertions fail. Point
    interpolation was left to step 4, which the plan gives the fold:
    until then a point past a patch's own mirror face is outside. And the
    companion interface's `patch_keywords` now gives a patch's own faces,
    which TreeIOHDF5 must save or refuse before its next release (step
    7). The full suite passed, 169,215 tests at eight threads with both
    MPI jobs, but for one assertion on the old wording of a refusal,
    updated; the docs build passed.
  - *Step 3, turns as glue entries (2026-11-25).* A glue entry gained
    `turn`, the patches form `rotating` and `halfturn` naming the turn's
    plane by labels, a copy across a turned entry the set's map and sign
    (the key's orientation is the glue's turn, the axis map the entry's),
    and the neighbor search the composition of two glued faces that agree
    — the corner at a turn's axis, a brick seam's `r = 2`. A side effect:
    the point where four patches of a cut brick meet composes too, so
    `patch_tests.jl`'s cut no longer refuses its cell and vertex sets but
    fills them as the brick, bit for bit; a step through three glued faces
    stays refused. The half turn's shifted slab carried over as a
    brick's, for a reversed axis whose faces are unglued. Turned glues
    are exempt from M20's keep-level rule (`iskinked`); a forest with no
    kinked glue has no appendix and needs no atlas. A gap from step 2
    was closed on the way: the refusal of an interpolated set beside a
    wall read only the forest-wide kinds, and now reads every patch face.

    The oracle departs from the plan's wording in two ways. M12's and
    M14's own test files were not re-run on the glue form; instead every
    stored point of the glue form is compared with the brick seam's, bit
    for bit — 2D and 3D beneath a mirror, quarter and half turn, cell and
    vertex, half-open and symmetric walls, uniform and refined — through a
    regrid on the seam and three Laplacian steps, which those files hold
    the seams to. And the turned glue between two patches is compared with
    the brick seam on the same leaves, bit for bit, rather than with the
    full plane to rounding. The interpolated set's free regrid is tested
    serially; over MPI and on Metal the tests run a turned fill and
    regrid with a plain vertex set, which an interpolated set on a forest
    without a kinked glue is the same as, having no appendix and no glue
    plan. Deferred to step 4: the half turn's slab where the reversed
    axis' faces are glued, as on a half-turn ball's cube, whose
    ownership there is closed for an interpolated set and which no
    schedule can reach before the fold; it is refused, saying so.

    Measured: `symmetry_tests.jl` 330 assertions; the MPI workload's `T2`
    the same at one and three ranks, the glue forms equal to the seams;
    the device suite on Metal, 2,703; the full suite 169,349 at eight
    threads with both MPI jobs; the docs build.
  - *Step 4, the fold of interpolated ghosts (2026-11-25; `interpolate!`
    to follow).* A region beyond a kinked glue may also lie beyond a
    mirror face or a turned glue of the same patch, and is located
    rather than mirrored or copied across the kink; the atlas may return
    a point past a symmetry face, and TreeAMR folds it in chart
    coordinates through the forest's faces (`fold_patch_point`), each
    ghost carrying the folded symmetry's `rotvars` column and sign
    through the plan to the kernels and the sender. A stencil beside a
    symmetry plane has its window run on into the mirrored or turned
    ghosts, which phase 1 fills, so that it is centred as the full
    domain's is: with the window clamped to the patch, as M20 left it,
    the reduced strip differed from the full one by 1e-7, the
    interpolation's own error, rather than rounding. The half turn's
    slab where the reversed axis' faces are glued, deferred from step 3,
    follows the ownership there: at the bottom block the lower boundary
    stays, the top block's appendix plane being its image (a third shift
    state, the upper boundary moved alone). Mirrored transfers now carry
    the appendix flag, which M20 never needed, having refused walls
    beside a kinked glue: without it the mirror ghosts under a block's
    appendix plane were left unwritten. The oracle is a new layout, the
    kinked strip, three patches whose maps kink, symmetric under a
    mirror and a half turn, reduced and full: every stored point within
    1e-12, vertex- and cell-centered; bit for bit over simulated ranks;
    on Metal against the CPU. The full suite passed, 169,408 tests, and
    the docs build.
  - *Step 4, the fold in `interpolate!` (2026-11-25).* On a forest with
    a symmetry of its own patches a located point past its patch's box
    is folded through a per-patch table in the location kernel,
    evaluated in the patch it lands in with the symmetry's variable
    column and sign, and its physical derivatives taken by the chain
    rule there and carried back by the symmetry as a signed permutation
    of the physical axes, rather than flipped in chart coordinates: a
    transform in chart coordinates across a turned glue between two
    patches would have needed the derivatives' multi-indices permuted
    per point, where the brick seam's are a constant of the forest. A
    `PatchPoint` without an atlas keeps its value and has its
    derivatives at a folded point refused, there being no physical frame
    to carry them back in; a forest whose mirrors are all forest-wide
    keeps the old path. Found on the way: point interpolation on a
    forest of patches takes element sets only (M19 refused ghost-reading
    bases there, when ghosts across a glue were copies), so the tests
    interpolate element sets; a set interpolated across a glue (M20) has
    ghosts a Lagrange stencil could read, and whether to admit it there
    is left open. On the device two things needed care: the folded
    branch compiled on a brick, and the fold's loop reassigned a
    position its closures captured, which a device cannot box; and the
    chain rule's order-2 branch compiles for every run-time multi-index,
    so a lower order passes a zero Hessian. Measured: the kinked strip
    with its mirror forest-wide, patch by patch and its half turn,
    values and second derivatives within 1e-10 of the full strip; a
    quarter turn and a half turn against the full plane with symmetric
    data, within 1e-10; with the derivative transform the identity,
    three of those fail; over simulated ranks bit for bit (645
    assertions); on Metal, 2,718; the full suite 169,476 at eight
    threads with both MPI jobs; the docs build.
  - *The atlas contract widened (Erik's decision, 2026-11-25).* Starting
    step 5 showed that a reduced ball's points in the wedge of a removed
    shell lie past no kept patch's cut within reach of its map, so step
    1's design's fold in chart coordinates cannot reach them, and step 5's
    "folds every point of the full ball" could not hold. Offered: keep
    the design and leave such points outside, or let `chart_locate`
    return the image's position with the symmetry that carries it back —
    the alternative step 1 had set aside so that TreeAMR would not trust
    the atlas's encoding. Erik chose the second, for extraction spheres
    at large radius. TreeAMR composes the reported symmetry with its own
    fold; tested on the kinked strip with an atlas that folds every point
    past the plane itself, ghosts within 1e-12 and interpolation within
    1e-10 of the full strip.
  - *Step 5, TreeMultiPatch's symmetric layouts (2026-11-25).* On
    TreeMultiPatch's branch `eschnett-claude/m21-symmetric-layouts`
    (3d5361f, its `HISTORY.md` has the record): `SymmetricBall`, sub-boxes of
    the full ball's patches with the full maps, mirror faces at the
    mirror cuts and turned glue at the turns' seams, derived from the
    maps, and an atlas that folds every point physically and reports the
    symmetry. For all seven symmetries of both balls the forests build and
    pass their check, every point of the full ball folds and comes back
    to 1e-12, and on the seven-patch ball TreeAMR's interpolated ghosts
    equal the full ball's to 1e-12 — the whole of M21's TreeAMR side on a
    real layout, the corners at the turn's axis and the half turn's slab
    at a glued axis included.

  - *On hold (2026-11-25).* Step 5 brought half-open ownership up
    again: the half turn's slab had needed a third state where the
    reversed axis' faces are glued, a turn had to join a low face to a
    low face, and TreeMultiPatch had oriented its shells for the
    appendix. Erik put M21 on hold and asked for closed blocks
    ([M22](#m22--closed-blocks) has the request). Steps 2–5 stayed on
    eschnett/TreeAMR.jl#50 (head d0821bc), unmerged, and TreeMultiPatch's
    layouts on its branch `eschnett-claude/m21-symmetric-layouts`
    (3df44ac), on TreeAMR 0.2.12.
  - *Resumed on closed blocks (2026-11-29).* With 0.3.0 released, Erik
    asked what redoing M21 on the new infrastructure entails, and then
    for step 1 to be drafted again. None of #50's code was on `main`, and
    M22 had rewritten the schedule, the glue and the interpolation it
    touched, so the work restarts from `main` rather than rebasing:
    #50's decisions and test oracles carry over, its code is a reference.
    What closed blocks removed from #50's design: the low-to-low rule for
    a turn and the layout orienting every symmetry face low; the half
    turn's shifted slab, with its third state at a glued axis; the
    appendix flag on mirrored transfers and the derived wall row; and
    the counting rule that told sets with an appendix from sets without,
    which the trapezoid's weights and `primaries = true` replace. What
    closed blocks ask that half-open ownership did not, the points the
    redrafted design puts to Erik: the primary rule and stage 0 across a
    turned entry, also for an interpolated set, `acrossglue` becoming a
    property of the entry; points that are their own image found from
    the table rather than from `seam_plane`; the corner at an axis,
    where `check_patch_corners` (M22 step 8) refuses the corner line's
    points of a vertex-like set and the composition of two entries must
    reach them; stage A's members as classes of exact copies, since a
    patch beside a turn holds several images of one point of the full
    ball; and a ghost beyond an outflow face and a kinked glue located at
    its clamp, which #50 did not reach. The draft is "Symmetries on
    patches" in [CODE.md](CODE.md#symmetries-on-patches), proposed; the
    plan's steps were redrawn to match, a kinked glue's meeting with a symmetry gathered into
    step 4.
  - *Step 1 approved (2026-11-30).* Erik: "implement the new M21",
    taking the redrafted design with its five new points as written.
  - *Steps 2 and 3 on closed blocks (2026-11-30).* #50's step-2 code
    carried over nearly unchanged (`Patches.kinds` and `labels`,
    `facekind(forest, p, d, side)`, parity per label, `GroupKey.labels`),
    with one addition closed blocks ask for: stage P's projection on a
    patch's own mirror face takes the label's parity, and its key the
    label. #50's step-2 oracle passes as it did — the fill bit for bit
    uniform and within 1e-14 refined, the regrid within 1e-13, three
    Laplacian steps within 1e-12 — and with the labels ignored the same 36
    assertions fail; new, the odd variable is zero on the plane and
    `total_mass` is the brick's to 1e-14. Step 3 is smaller than #50's:
    no low-to-low rule and no shifted slab. A turned entry's copies and
    stage 0 take the brick seam's machinery through `crossing_turns` (the
    key's orientation the turn, `group_axes` decoding the entry's map on
    patches, `TransferGroup.turned` set by a turn too, for a turned glue
    whose axis map is the identity); `acrossglue` became a property of
    the entry (`iskinked`), and `interpolates` requires a kinked glue, so
    that an interpolated set over a forest of turned glues only is a
    copying one. The axis is found from the table (`patch_axis_points`):
    a piece with a copy on its own leaf, class and position under a
    nonzero turn. `Crossing` gained `glue2` for a step through two glued
    faces that compose, as in #50, which on closed blocks also gives
    `piece_copies` the corner line's copies, so `check_patch_corners`
    lets such a corner through for every centering, a set vertex-like
    along both dimensions included. One refusal is new: a face glued to
    itself reversed along an axis with an odd root count, whose middle
    is no root boundary. Measured: the brick's quarter and half turn as
    glue entries, 2D and 3D under a mirror, cell and vertex, uniform and
    refined, bit for bit with the seam through a fill, a regrid and three
    Laplacian steps, and `patch_axis_points` equal to `axis_points`; the
    half turn first left its axis unprojected, `turns_variables` reading
    the brick's `ishalfturn` only. A turned glue between two patches and
    the cut brick's four-patch corner fill as the brick bit for bit;
    2 and 3 simulated ranks bitwise; the MPI workload's `T2` equal at one
    and three ranks; `gpu_tests.jl` in the CPU's flat form, 1,888; the
    full suite at eight threads, all five groups, both MPI jobs.
  - *Step 4 on closed blocks (2026-11-30).* Stage A over classes:
    `glue_copies` labels each copy with the turn from the first and a
    class (a union-find over turned entries), `glue_members` takes one
    member a class, its within-class primary, and the mean kernel reads a
    member through its turn, a received one too, the sender packing it as
    stored. The fold of interpolated ghosts is #50's design without the
    appendix: `fold_patch_point` through mirror faces and turned entries,
    an atlas's reported symmetry composed (`reported_symmetry`), a column
    pair per ghost in the plan (`fold`, `sendfold`) applied in the
    kernels behind a `Val` flag, the window past a symmetry face, and
    `check_overhang` across mirrors and turned entries. New: a region
    across a kinked glue and a reflecting or outflow face is
    interpolated, located past the mirror or at its clamp onto the
    outflow face. The fold in `interpolate!` is #50's, three-way merged
    onto main's location code (the patch table's anchor fields, the
    `lows`/`bases` arguments). Measured on the kinked strip: every stored
    point of the strip reduced by a forest-wide mirror, a patch's own
    mirror and a half turn within 1e-12 of the full strip, vertex and
    cell; with the fold's symmetry dropped 8 assertions fail, with stage
    A's classes split 2; an atlas that folds every point itself the same;
    `interpolate!` values and second derivatives within 1e-10 of the full
    strip and of the full plane through a turned glue; element sets
    across a turned glue, faces-only, within 1e-12 of the full plane;
    simulated ranks bit for bit (`glue_exchange_tests.jl`,
    `interpolate_exchange_tests.jl`, 745); `gpu_tests.jl`, 1,898. The full
    suite at eight threads, all five groups and both MPI jobs, and the
    docs build passed on this step.
  - *Step 5, TreeMultiPatch (2026-11-30).* The branch of #50's step 5
    (`eschnett-claude/m21-symmetric-layouts`, on TreeAMR 0.2.12) merged
    onto TreeMultiPatch's 0.3 `main` with nothing changed but `[sources]`:
    its layouts already used the keyword shapes redone here (a patch's
    `mirror`, a glue entry's `turn`, `rotating = (1, 2)` by labels), and
    every cut is still a low face, which closed blocks no longer ask for.
    Its suite, 112,240 assertions, passes against this checkout, the
    reduced seven-patch ball's interpolated ghosts within 1e-12 of the
    full ball's under all seven symmetries. Positions agree to rounding,
    not bit for bit: a reduced patch's box starts at 0, as every
    TreeMultiPatch layout's does, so its cut is not at the full patch's
    zero.
  - *Step 6, TreeWave (2026-11-30).* TreeWave's step-6 branch, on hold
    since 2026-11-25 for the refined comparison, merged onto its 0.3 port.
    Uniform, the seven reductions agree with their full balls to rounding
    over `t = 2`, as on half-open blocks; refined about the origin at
    `roots = (4, 2)`, `refine = 1/2`, now to 2.2e-14 – 3.1e-14 of the scale
    (2.5e-5 – 8.4e-5 on half-open blocks); the reduced energies fall at
    every sample to `t = 40`. Two findings came back. The refined quarter
    turn stopped in stage A's build: its targets were every block on a
    glued face, turned faces included, and a point on the turned seams
    alone beside a coarser block along the axis was taken for a point on
    a kinked glue; stage A's targets, its mask and `regrid!`'s check of
    kept leaves now read kinked faces only, and `symmetry_tests.jl` has
    the strip extruded in 3D, refined at the axis, against the full
    strip. And the tie rule between two shells stopped mattering: on
    closed blocks stage A makes their copies of the shared face one
    number, so under either rule the full ball commutes with the quarter
    turn to 9e-16 (3e-2 under `:mirror` before).
  - *Step 7, the releases (2026-11-30).* Not through an integration
    branch: steps 2–6's TreeAMR side went in one pull request,
    eschnett/TreeAMR.jl#55, merged into `main` (50c6d32) with the version
    0.3.1, and #50 was closed with it. A patch release: everything M21
    adds is opt-in — a patch's `mirror` and `outflow`, a glue entry's
    `turn`, `rotating` and `halfturn` on patches — and what it lifts are
    refusals. Registered in General (JuliaRegistries/General#178343).
    TreeIOHDF5 0.2.1 (eschnett/TreeIOHDF5.jl#17), registered: the format
    feature `patch_symmetry` (a patch's mirror labels and outflow faces,
    a glue entry's turn, the forest's `rotating` or `halfturn`), with
    `[compat] TreeAMR = "=0.3.0, =0.3.1"`. TreeMultiPatch 0.1.1 (eschnett/TreeMultiPatch.jl#3,
    its layouts; #4, TreeAMR from General rather than `[sources]`), its
    first registration (JuliaRegistries/General#178332) waiting out
    General's three days for a new package. TreeWave 0.1.1
    (eschnett/TreeWave.jl#16), with TreeAMR `"0.3.1"` from General and
    TreeMultiPatch from its GitHub `main` through `[sources]` until
    TreeMultiPatch is registered; it is not registered either, for the
    same reason as at M20.
  - *The checks after the release (2026-11-30)*, which the steps had
    left out:
    - *Devices.* Steps 3 and 4 had run `gpu_tests.jl` in the CPU's flat
      form only. On the laptop's Metal, 3,854 pass (`Float32`); on an
      H200 on Symmetry (study `m21-checks`, job 621906), every group in
      `Float64` and `Float32`.
    - *Compile time.* `bench/firstcall.jl` in fresh processes, 0.3.0 as
      the baseline variant against 0.3.1, three rounds each on an AMD
      node (job 621907): 194 methods compiled by both; 11,649, 11,688
      and 11,744 ms of compilation for 0.3.0 against 11,749, 11,753 and
      11,667 ms, and 19.35–19.49 s against 19.39–19.51 s to the last
      step. No change beyond the noise.
    - *The downstreams* against the registered 0.3.1, each suite from
      its `main` in a scratch worktree; all pass ("Downstream checks"
      has the times).
  - *The full ball on a device (2026-12-12).* TreeGeneralizedHarmonic's
    solved head-on pair on the full thirteen-patch ball, no symmetry
    reduced, failed on Symmetry's H200s within its first `M`: every
    horizon find interpolates through the atlas, and the location kernel
    did not compile on CUDA (`InvalidIRError`, a call to
    `ijl_get_nth_field_checked` in `gpu_locate_kernel!` → `locate_one!`
    → `locate_folded!` → `patch_fold`). `locate_one!` chose the fold
    path by the geometry's run-time `patched` flag, so `patch_fold` was
    compiled for a table of five-element entries too, where its read of
    the folds, `entry[6]`, is out of bounds; on the CPU that branch
    never ran. The earlier ball study on a device had passed because its
    finds ran on the reduced octant ball, whose table has folds. In
    every release since 0.3.1, which added the folds. The fold path is now chosen by the table's
    type (`has_folds`) and `patch_fold` reads folds through
    `entry_fold`. With location fixed, the next kernel failed the same
    way on a forest without folds: `chain_point!`, M19's chain rule,
    passed `H = nothing` below order 2 to `physical_derivative`, whose
    second-order branch, compiled since the order is known at run time
    only, indexed it (`jl_f_throw_methoderror`), since M19; the folded chain rule
    already used a zero Hessian, and both now take it from
    `chain_factors`. On the laptop's Metal the thirteen-patch ball in
    `Float32` reproduced both failures, and with the fix located and
    interpolated (orders 0–2, with and without an atlas, with an
    `exclude` region) as the CPU did, bit for bit. The CPU's results are
    unchanged: a forest without folds never took the fold path, and the
    dead branches are the only code that changed. The guard is
    `interpolate_tests.jl`, in the quick tier: the LLVM code of the
    kernels' bodies on the CPU, for the full ball and a reduced one,
    holds no dynamic field access, allocation, `MethodError` or dynamic
    call, and without the fix it does.

### M22 — Closed blocks

- *Why (2026-11-25).* While symmetries were being put on patches (M21,
  eschnett/TreeAMR.jl#50), half-open ownership came up again:
  the half turn's shifted slab needed a third state where the reversed
  axis' faces are glued, a turn had to join a low face to a low face so
  that both seam planes were owned, and TreeMultiPatch had oriented its
  shells for the appendix. Erik put M21 on hold and asked for a clean
  resolution, in a breaking release if need be, with symmetric domains
  and refined regions the default, efficiency on devices kept, and
  duplicated points allowed if they are unified. An inventory of
  `src/` found about 120 lines for symmetric walls, 750–800 for the
  appendix, about 100 for the seam shifts with #50's, and three
  refusals citing ownership; every downstream sizes its state as
  `N^D`, and TreeGRRMHD carries a wall work-around of its own.
- *The design, and Erik's decisions (2026-11-25).* "Closed blocks" in
  [CODE.md](CODE.md#closed-blocks), proposed. Asked seven questions,
  Erik chose:
  - *The state is uniform and holds every copy*, `∏(N + c_d)` per
    block. Set aside: every point once, in a state of non-uniform
    blocks, which would make M20's appendix — index tables, an accessor
    type, a discarded write — the layout of every vertex-like set,
    bricks included; and the uniform state with a mask that lets the
    right-hand side skip the copies, which saves most of the `D/N` work
    for a branch or more launch groups on a device and leaves dead
    entries in the state.
  - *The fine block is the authority at a coarse-fine face*, over the
    coarse one. Unifying is then copies and injections only, and
    prolongation writes ghosts only; with the coarse block prolongation
    would write into closed boxes in phase 2 and a fine block at a
    refinement boundary would have slaved planes.
  - *Half-open ownership is removed*, not kept as an option beside the
    new partition.
  - *The copies across a kinked glue are averaged*, replacing M20's
    decision of 2026-11-23 to evolve them apart. Set aside: leaving
    them independent, and making the lowest-numbered patch the primary,
    which is not symmetric (6 × 10⁻⁶ in the prototype).
  - *An outer wall is evolved unless the hook says it prescribes it.*
    Set aside: always evolved, which would have every Dirichlet
    downstream write the wall itself, and always prescribed, which
    leaves no evolved wall for a radiative condition.
  - *Unifying is a stage of its own in the fill*, to be measured on
    Symmetry before it is settled, over merging it into phase 1 with
    target ranges that depend on who is primary around each block.
  - *`unify!` on a state vector is offered and optional*, over
    requiring it in every right-hand side and over not offering it.
- *After the first reading (2026-11-25).* Erik decided that
  `restrict_interfaces!` becomes `unify!` on a flux set, which the
  design had only proposed. He also pointed out that a reduction taking
  each point once and a right-hand side skipping the secondaries are
  the same query, and that the first cannot wait; the design had put
  the second off as an optimization. So the primary mask is one
  mechanism with both uses, built with the layout, and what is left to the
  measurement is only whether `map_blocks!` skips by itself, by launch
  range. Writing that out showed a gap in the prescribed wall: written
  on every copy after stage 0, a relative hook's coarse and fine copies
  of one wall point would have differed by the scheme's error. The hook
  now writes the wall's primaries before stage 0, which carries them to
  the other copies.
- *One position per point (2026-11-25).* The design had left open that
  the copies of a point see positions differing in the last bit, each
  block forming `origin + (I − 1)h` from its own corner, and had kept
  the cure out of M22 because it changes the last bit of every
  position in the package. Erik took it in: positions are formed from
  integer coordinates, `lo + k h`. Reading the downstreams for it
  showed that their kernels form positions themselves, from
  `block_origins` and `block_spacings`, so the rule reaches them only
  through a public `nodeposition` and two more per-block arrays.
- *The steps revised before any code (2026-11-25).* Asked whether the
  plan was enough for the implementation to start, the answer was that
  the design was and the steps were not, in three ways, and Erik had
  them revised. The first step bundled positions, the layout and the
  fill; positions are independent and became a step of their own, on
  `main`. Removing half-open ownership at once breaks every wall, seam,
  glue and coarse-fine test until its step, and the plan had not said
  how the suite stays green; it now has an integration branch, a
  refusal for what is not rebuilt yet, and testsets pending by step.
  And the measurement that settles the fill's partition came sixth,
  after everything built on it; it moved to the first point at which
  `bench/nested.jl`'s reflecting octant fills, after walls, with
  regridding, seams and glues behind it. Each step now starts with a
  written plan that settles what the design leaves to the implementer.
- *What made closed ownership acceptable now.* M8 rejected it because
  two copies at a coarse-fine face see different ghosts and drift, and
  repairing that needed an exchange of `du`. The fill unifying `u`
  before any read removes the feedback without one: the right-hand side
  sees the unified state only, so a copy's deviation is integrated
  along and never read ("Why copies cannot drift"). M8's other reason,
  that a norm would count shared points twice, goes with the
  trapezoid's weights.
- *Step 1, positions from integer coordinates (2026-11-25).* Implemented
  on `main` by itself, before any of the closed layout: `nodeposition(lo,
  h, B, I, c, nodes)` forms every position as `lo + k·h` or `lo + (k +
  ½)·h` from the integer `k = B + I − 1`, `block_origin` and
  `block_extent` by the same rule, and `block_lows` and `block_bases`
  reach the kernels beside `block_spacings` ("Positions" under
  [Centerings](CODE.md#centerings)). The plan against the code found
  three things the design had wrong or open:
  - *The high face is not the given extent to the last bit only.* One
    cell size serves every dimension and every patch, `root_spacing`
    from patch 1's first dimension, while the old `block_origin` used
    each dimension's own `(hi − lo)/roots`. The forest accepts extents
    whose root widths agree to `4096 eps` (`check_brick`), so the domain's
    high face `lo + K·h` differs from the given `hi` by rounding where
    the extents are bitwise isotropic and by up to that tolerance where
    they are not. Erik kept the one isotropic `h` and had the design
    corrected. A node on the high face then lay an ulp past the given
    box on a two-patch forest with non-dyadic extents (`Float64`: `ξ₂ =
    −0.09999999999999998` against `−0.1`; `Float32`: `0.70000005f0`
    against `0.7f0`), and the interpolator refused it as outside; the
    new testset found it, and the point geometry now locates in each
    patch's box widened to its high face, `(lo, max(hi, lo + K·h))`.
    Extents in root units, as TreeMultiPatch builds them, have `lo + K·h
    == hi` exactly for every `N` from 4 to 32, one to eight roots and
    levels 0 to 6 (checked by hand).
  - *An element's two face nodes do not share an integer part.* The
    design said the two nodes at one position have "the same integer
    part and the offsets `0` and `P + 1`"; their integer parts differ by
    `P + 1`, and where `T` cannot hold them exactly (`Float32` beyond
    `2²⁴`) the sums round apart. The last node is now formed as the
    next element's first; the 1D mesh refined to level 21 checks it.
  - *Fused multiply-add on a device.* The design formed a position as a
    multiplication and then an addition, never `muladd`, so that a
    device and the host would round alike. A backend that fused
    consistently would still give every copy one position, since
    scaling by two is exact inside a fused product too; what it would
    break is equality with the host. Measured on the laptop's Metal (M3
    Pro), in `Float32` on the refined 2D and 3D meshes of non-dyadic
    extents and the level-21 1D mesh, cell, vertex and element sets
    through `P = 3`: device and host positions are `===` at every owned
    point (62,976 in 3D) and every hook-written ghost. On CUDA (an H200
    on Symmetry, CUDA.jl 6.4, jobs 612315 and 612335, Julia
    1.14.0-beta1 and 1.13.4 alike) they are not: in `Float64` and
    `Float32` 30–57 % of the owned points and up to half of the
    hook-written ghosts differ, by up to 10–13 ulps, the most where
    `lo + k·h` is near zero, and every differing device value is
    exactly `fma(k, h, lo)` formed on the host. CUDA contracts the
    product and the sum of its own accord, so the rule could not be
    kept there. It was replaced by the one every backend can keep: an
    explicit `fma`, the position correctly rounded, the cell-like form
    as `fma(T(2k + 1), h/2, lo)`, which keeps the half one bit longer
    than `T(k) + ½` would; an element's interior node rounds its
    integer part plus its offset first. `MultiFloats`' types, which
    have no `fma`, keep the product and the sum (`position_fma`). The
    change found two positions formed outside `nodeposition`, both of
    the `exclude` test: `stencil_position` of an equally spaced stencil
    and of an `ElementStencil`; both call it now. A new testset checks
    that every stored position is the exact `lo + k·h` rounded once.
    One assertion changed with the rule: `element_tests.jl`'s statement of
    the expression, now the two `fma` forms. Verified with it (Julia
    1.13.4): on the laptop, the full suite at eight threads (175,952
    tests in five processes, 13m41), `position_tests.jl` (6,566),
    `gpu_tests.jl` on Metal (2,679), the Metal position check with no
    differing point, and the docs build; on an H200 at Julia 1.13 (jobs
    612445 and 612473), no differing point in `Float64` or `Float32`,
    and `gpu_tests.jl` with the same two failures at line 1197 as
    before the change and on step 1's parent (job 612364), a regridded
    state across a glue compared bit for bit with the host's. The fill
    of the positions on the H200, best of 20 over 64 blocks of `32³`,
    takes 174 µs in `Float64` against 175 µs before, and in `Float32`
    174 µs vertex-like and 193 µs cell-like against 174 and 175 µs; a
    first form that converted in each branch separately took 214 µs in
    both `Float32` cases (job 612445), and the stagger now picks the
    integer before its one conversion.
  The point interpolator keeps inverting a position relative to the
  block's corner; its `exclude` stencil positions follow the new rule,
  through M11's six-argument `stencil_hits`, whose shape
  TreeGeneralizedHarmonic's override depends on and which keeps it, its
  arguments reinterpreted as `nodeposition`'s pieces. `query_stencil`
  keeps its seven-argument form, which TreeWaveOLDG's extraction calls.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite passes
  at one thread and at eight with no tolerance changed (175,852 and
  175,904 tests in five processes, 7m33 and 8m00), the new `test/position_tests.jl`
  among them (6,518 tests); `gpu_tests.jl` passes on Metal in `Float32`
  (2,679 tests); the docs build and their doctests pass. The serial
  `test/mpi_workload.jl` prints exactly what it printed before, `#`
  lines aside, and compiles in 74.7, 74.6 and 77.9 s with 1746 roots
  against 74.6, 73.5 and 73.6 s with 1740 for 2f52936
  (`--trace-compile-timing`, three alternating rounds); the six new
  roots are the `block_low` closure and three `ntuple`s. One existing
  assertion changed with its meaning: the M11 test of
  `stencil_position`'s formula, whose arguments are now
  `nodeposition`'s pieces. Against this checkout, from scratch copies,
  TreeWave passes 349 tests in 1m38 and TreeIOHDF5 1088 in 2m36 (its
  pin widened to 0.2.12 in the copy).
- *Step 2, the layout, the uniform fill and outer faces (2026-11-25).*
  Implemented on `m22` in seven commits after a written plan reviewed
  by Claude, in the session that designed M22 with Erik, not by Erik
  himself: the refusals of what later steps rebuild and the pending
  tests; the half-open work-arounds deleted (symmetric walls' trim, the
  half turn's shifted slab, the appendix with `AppendixArray`,
  `isowned`, `corelength`, `hasappendix`, `appendix_entries` and
  `FoldMask`); the closed own range with stage 0 and the symmetric
  partition; the primary mask and the reductions; `unify!`; stage W and
  `CellBoundary(…; wall)`; the workloads and documents. The review's
  decisions on the plan, which Erik has not confirmed: the piece in the key rather than one flag, accepted; the
  primary's order by global leaf position, never a rank-local index,
  tested over simulated ranks; the self-neighbour case verified rather
  than assumed; `walls = :symmetric` refused for a vertex-like set rather
  than left inert; `wall = :evolved` the default, because the wall is in
  the state; `primaries` required and without a default for a vertex-like
  set; the removed keywords (`closed`, `appendix`) throwing with what
  replaced them; `N ≥ 2G + 2` kept until step 3. What the code showed
  against the design:
  - *One flag does not key a unify transfer.* Along a dimension with
    `δ_d = 0` the target may be any piece: a block's high face plane
    along `e` takes its value from the block beside it along `d`, at the
    same index. `GroupKey.piece` holds the target piece's class per
    dimension, `-1` for every other transfer.
  - *A ghost-free vertex-like dimension has no hook region.* Under
    half-open ownership a flux set's high wall plane was the hook's; on
    closed blocks the wall is its own, and its fill is stage 0 alone. The
    same takes away the patch-corner refusal of such a dimension, whose
    test is pending until step 8.
  - *`fill_by_coordinates!` agrees across copies at one position only.*
    Across a periodic wrap the copies of a point are a period apart, and
    a callback gets each its own position; the done-when item holds for
    the copies at one position, which every shared point inside a period
    is.
  - *The relative hook's lockstep helper* ran the boundary hook after the
    first stage; with stage 0 first it runs after phase 1.
  - *A cell-centered assertion changed with a deleted name*: the element
    set's `closedranges == interiorranges` is now `interiorranges` against
    a cell set's, and the glue test's appendix length is the state length.
  - *A doctest of what a later step rebuilds* — the rotating
    `RotationPair` of face-centered sets in `docs/src/index.md` — is a
    plain example until step 7.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite passes at
  eight threads and at one, in five processes, 157,109 tests and 934
  pending (Broken) in each, 4m35 and 4m22, both MPI jobs included;
  `test/closed_tests.jl` among them (3,465 tests), which checks every
  done-when item on the CPU, flat against shaped, and over simulated
  ranks, and the MPI workload's U2v, U2p, U3 and UU cases, which check
  them at two and three ranks against the serial run. The docs build and
  their doctests pass. `gpu_tests.jl` with `closed_tests.jl` on Metal
  (Float32) passes, 5,353 tests and 99 pending in 4m49. Compile time of
  `test/mpi_workload.jl` (`--trace-compile-timing`, three alternating
  rounds against `m22`'s head, 7d99187): 53.6, 53.0 and 52.4 s with 1384,
  1368 and 1368 roots against 71.2, 71.7 and 72.0 s with 1764; not a
  measure of the change, since the branch's workload has 22 cases pending
  and 4 new. The pending tests by step, as call sites: step 3, 26 whole
  testsets and 19 loops' vertex-like iterations, 4 workload cases; step 4,
  13 and 20, 8; step 6, 12 and 10, 12; step 7, 22 and 18, 11; step 8, 26
  and 8, 4.
  - *The primary by leaf order cost a launch per piece* (2026-11-25,
    after the step's commits, from the coordinator's measurement of
    `bench/copies.jl`). The first rule took the copy on the block first
    in the forest's leaf order, by global leaf position, the low plane
    where a block was its own neighbour. Its direction to a primary
    depended on where the blocks sat on the curve, so a secondary piece
    had, per vertex-like dimension, five combinations of class and
    direction, and stage 0 one group per piece: 98 groups for a vertex
    set on a uniform periodic mesh in 3D, `5³ − 3³`, beside phase 1's
    26, each a launch on a device. The rule became the greatest class
    tuple, the copy on the block lying lowest along the shared
    dimensions: local, so every rank decides alike without an index (the
    simulated-ranks test stays), and its direction to a primary is
    decided per dimension, `−1` exactly at a low plane with a block below.
    `GroupKey.piece` became `GroupKey.span`, a span of classes per
    dimension, and a target's secondaries with one source and direction
    merge into one box. A block that is its own neighbour now has its
    high plane primary, and the prescribed-wall test skips the copies on
    the low side of a periodic wrap rather than the high. Stage 0 / phase
    1 groups (`GhostSchedule`, `N = 8`, `G = 1`), before and after:

    | set | periodic, 8 roots | 2 roots | 1 root | 8 roots, outer |
    |---|---|---|---|---|
    | vertex, D = 1 | 2 → 1 / 2 | 2 → 1 / 2 | 1 → 1 / 2 | 1 → 1 / 2 |
    | vertex, D = 2 | 16 → 3 / 8 | 16 → 3 / 8 | 5 → 3 / 8 | 7 → 5 / 8 |
    | vertex, D = 3 | 98 → 7 / 26 | 98 → 7 / 26 | 19 → 7 / 26 | 37 → 19 / 26 |
    | face, D = 3 | 2 → 1 / 26 | 2 → 1 / 26 | 1 → 1 / 26 | 1 → 1 / 26 |
    | edge, D = 3 | 16 → 3 / 26 | 16 → 3 / 26 | 5 → 3 / 26 | 7 → 5 / 26 |

  - *Confirmed by Erik (2026-11-27)*, of the decisions above, the removed
    keywords (`closed`, `appendix`) throwing with what replaced them: on
    "Throughout", "all good". The rest stay the review's.
- *Step 3, coarse-fine faces (2026-11-26).* Implemented on `m22` in four
  commits after a written plan reviewed as step 2's was, by Claude and
  not by Erik: the primary across levels,
  by sub-piece, with the mask; stage 0's restrictions and the ghost
  stages on refined meshes, with `N ≥ 2G`; `UnifySchedule` and `unify!`
  in place of `InterfaceSchedule` and `restrict_interfaces!`; the
  workloads and documents. The review's decisions on the plan, which Erik
  has not confirmed: five sub-classes
  a vertex-like dimension, the primary rule unchanged and the mask one
  `UInt32` a block; the mid-plane to the lower fine block, in stage 0
  and in phase 1's halved ranges alike; restrictions merged only within
  one piece of the target, for now, with the whole policy in one
  function so that step 5's measurement can change it; `N ≥ 2G` in place
  of `N ≥ 2G + 2` along a stagger, tested at the bound; a removed name
  failing as a missing name. What the code showed against the design:
  - *A coarse face value along a cell-like dimension has no coincident
    fine point.* It is secondary all the same, the restriction of the
    fine cells about it; the mask's oracle and the count of distinct
    points take "a finer block's closed box contains the point", not "a
    finer copy coincides".
  - *A coarse block's copies need not fill a box.* Where some of its
    pieces face finer blocks, the rest, copied from a block of its own
    level, do not form one, and merging them into singletons gave 73
    copy groups on a periodic `4³` brick with one root refined; merging
    piece by piece where the whole set is not a box gave 37.
  - *A secondary's state entry drifts at a coarse-fine face.* The coarse
    copy's `du`, from the coarse stencil over unified values, differs
    from its fine primary's by the Laplacian's `O(1)` defect next to a
    prolongated ghost, and the wave study, which measured the state raw,
    saw it as a rate of 0.54 at order 2 and no convergence in `L∞`.
    Never read, as the design says; the study now unifies the final
    state before measuring it, as an application's output would.
  - *The vertex rates moved* (`L2`, `N = 8 … 32`, the half-open checkout
    7d99187 run the same day beside): `D = 1`, order 2: 0.99 → 0.97;
    order 4: 1.99 → 1.92; `D = 2`, order 2: 1.01 → 1.04; order 4: 1.99 →
    1.95. The review continued both checkouts (this one and the
    half-open 02bf9d1) to `N = 256` in `D = 1` and `N = 64` in `D = 2`,
    L2 error and local rate, closed against half-open:

    | `D`, order | `N = 8` | `N = 32` | finest | local rate at the finest |
    |---|---|---|---|---|
    | 1, 2 | 7.36e-2 / 5.43e-2 | 1.91e-2 / 1.37e-2 | 2.430e-3 / 1.724e-3 | 0.996 / 0.999 |
    | 1, 4 | 2.96e-3 / 3.35e-3 | 2.06e-4 / 2.12e-4 | 3.331e-6 / 3.343e-6 | 1.993 / 1.998 |
    | 2, 2 | 5.87e-2 / 3.86e-2 | 1.39e-2 / 9.46e-3 | 6.881e-3 / 4.720e-3 | 1.014 / 1.003 |
    | 2, 4 | 3.83e-3 / 4.15e-3 | 2.58e-4 / 2.63e-4 | 6.530e-5 / 6.592e-5 | 1.981 / 1.995 |

    So the order is the same and the error's size moved in opposite
    directions: at order 2 the L2 error is `√2` larger throughout (both
    faces of the refined region now carry the fine face's defect, where
    one did) with the L∞ error unchanged, and at order 4 it is smaller
    on coarse meshes and equal on fine ones, which is what lowers the
    fit over `N = 8 … 32`. The implementation's first reading, a larger
    constant at both orders, was wrong at order 4. Recorded in CODE.md
    as **(open)** until Erik has reviewed them. The Burgers
    interface-order table and its static drift rows came out the same
    to the last digit.
  - *A ghost-free vertex-like dimension has no hook region*, so the 1D
    vertex case of the all-variables hook test takes one ghost; tests
    gated in step 2 that sized a state as `N^D` a block (the IMEX
    partition, the wave's state length) and the exchange's partition
    test, which counted `N^D` own points, now count the own range.
  - *A flux set at a reflecting face is a closed set there*, refused
    until step 4: partition_tests builds its unify schedule over outer
    faces.
  - *Measured* (laptop M3 Pro, Julia 1.13.4, smoke): in 3D, `N = 16`,
    `G = 2`, order 4, stage 0 copies + restrictions / phase 1 / phase 2:
    a periodic `4³` brick with one root refined, cell 0 / 82 / 152,
    vertex 37 + 152 / 82 / 152, face 1 + 8, edge 7 + 40; the nested mesh
    of `bench/nested.jl` with outer faces, cell 0 / 63 / 273, vertex 19 +
    61 / 63 / 273. Schedule build, best of three: a uniform periodic
    `8³` vertex set (`N = 16`, `G = 2`) took 0.046 s at the step-2 head
    and 0.14 s after the sub-piece search (`5^v` sub-pieces a block); on
    the nested mesh a vertex set 0.082 s against a cell set's 0.008 s,
    which is unchanged.
  - *The build made cheap again* (2026-11-26, after the step's commits,
    at the review's request, since regridding rebuilds the schedule): each
    block looks up its neighbours across a direction once
    (`NeighbourTable`, at most `3^D − 1` searches) instead of once a
    sub-piece; a block without a finer neighbour decides each piece once;
    and `piece_copies` walks its steps by a binary count instead of a
    product of unequal tuples, which did not infer and was most of the
    cost. Every schedule came out the same: the groups, stencils,
    targets, sources, stage groups, boundary regions and message layouts
    of 1,572 `GhostSchedule`s and `UnifySchedule`s (the closed and
    refined test meshes and the nested mesh, `D = 1, 2, 3`, every closed
    centering, serially and at two and three simulated ranks), compared
    byte for byte, a rank's local groups as sorted lists — their order
    follows `hash(::GroupKey)`, which includes the type's object id and
    so moves with any change to the package's code. Build times, best of
    three, at one thread and at eight (laptop, smoke), before → after: a
    uniform periodic `8³` vertex set, `N = 8`, `G = 1`, 151 → 37 ms and 30
    → 9 ms; a periodic `4³` brick with one root refined, `N = 16`, `G =
    2`, cell 2.9 → 3.0 and 2.8 → 2.7 ms, vertex 21 → 6.9 and 6.4 → 3.0 ms;
    the nested mesh, cell 7.7 → 8.0 and 4.9 → 4.6 ms, vertex 84 → 23 and
    31 → 8.4 ms.
    The refined box's fill is mirror-symmetric to 6.7 × 10⁻¹⁶ in 2D and
    2.4 × 10⁻¹⁵ in 3D at a data scale of 2, against 4.7 × 10⁻⁵ under
    half-open ownership.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite passes
  at eight threads, 176,329 tests and 728 pending (Broken) in 5m20, and
  at one, 176,277 and 728 in 5m17, both MPI jobs included, W2v and B2
  among their cases again; `closed_tests.jl` checks every done-when item
  on the CPU, flat against shaped and over simulated ranks, and the MPI
  workload's W2v and B2 cases at two and three ranks against the serial
  run. `gpu_tests.jl` with `closed_tests.jl` on Metal (Float32) passes,
  20,275 tests and 39 pending in 5m43. The docs build and their doctests
  pass. The pending tests by step, as call sites (whole testsets, loops'
  vertex-like iterations, workload cases): step 4, 13, 20 and 8; step 6,
  12, 10 and 12; step 7, 22, 18 and 11; step 8, 26, 8 and 4; step 3,
  none.
  - *Confirmed by Erik (2026-11-27)*, of the decisions above, a removed name
    failing as a missing name: on "Throughout", "all good". The rest
    (five sub-classes, the mid-plane to the lower fine block, merging
    within one piece, `N ≥ 2G`) stay the review's.
- *Step 4, reflecting and outflow faces (2026-11-26).* Implemented on
  `m22` in four commits after a written plan reviewed as step 2's was,
  by Claude and not by Erik: the mirror
  and the clamp about the wall plane; stage P; `walls` removed; the
  workloads and documents. The review's decisions on the plan, which
  Erik has not confirmed (the stage order amends the design he approved):
  - *The stage order is A → W → P → 0*, not A → P → W → 0 as the design
    had it. At an edge where an outer face meets a reflecting one a value
    the hook prescribes lies on the mirror plane, and so does the point
    one plane in that a relative hook reads there; P after W projects
    both, where P before W would let a prescribed nonzero odd value
    stand. CODE.md's fill table and *Ghost filling* say so.
  - *A mirrored restriction at `N = 2G` reads its child's closed half.*
    The outermost ghost beyond a high wall mirrors onto the mid-plane,
    which the halved range of phase 1 gives the lower child while the
    wall-side source is the upper one; the upper child's low plane is a
    secondary, legal to read after stage 0, and the read is in the
    stencil, where `stage_groups` sees it (`mirror_restriction`).
  - *Stage P is a copy of a block's own wall pieces onto themselves*
    through the factor column of mirror state 2, which `parityfactors`
    already held as `(1 + σ)/2` for the derived wall row: the column
    stays, with a new use. No group for a piece whose variables are all
    even; `±0` for an odd variable is accepted; `scaled` is unchanged.
  - *`walls` is removed outright*, keyword and field, as
    `InterfaceSchedule` was. **Migration (for step 11's release notes):**
    drop `walls = :symmetric` or `walls = :half_open` from `FieldSet` and
    from `GhostSchedule`'s forest form; every wall is symmetric. A set
    that read the high wall plane of a vertex-like dimension as filled now
    evolves it, and an odd variable on a mirror plane is zero after every
    fill. Over a forest with reflecting faces a `GhostSchedule` or a
    `UnifySchedule` built from a field set now serves only sets with that
    set's parities, and refuses another with the reason; before step 4
    one schedule served every set of the same layout, so an application
    that shares one schedule between sets of different parities builds
    one per set (or a `GhostSchedule` from the forest form without
    `parity`, which builds stage P for every reflecting wall piece).
    TreeIOHDF5 reads `fs.walls` for its `symmetric_walls` feature
    (`hdf5.jl`), which goes in step 10.
  - *The done-when's bitant norm* was mis-stated: the volume-weighted
    norm is normalized, so the bitant's equals the full domain's, and its
    `total_mass` is half; exactly on dyadic data, to a few ulp otherwise,
    since the full domain's two halves sum their points in mirrored
    order. PLAN.md is corrected.
  What the code showed against the design:
  - *The schedule needs the variables' parities* to leave out stage P
    for even variables, so `GhostSchedule`'s forest form takes `parity`,
    and the field-set form passes the set's over a forest with reflecting
    faces; the fill refuses a set with other parities. Passed as a
    `Union` it cost the schedule its inferred type (element_tests'
    `@inferred` caught it); an empty vector, the forest form's default,
    stands for "unknown", and the field is concretely typed. The review
    found that `UnifySchedule` was built by the parities but did not check
    them, so a set with an odd variable kept its wall value under a
    schedule built for an even one; it stores and checks them now.
  - *A closure's local `parity` in the factor column reassigned the new
    keyword*, which Julia captures; renamed `signs`.
  - *The tests' lockstep fill had no stage P*, and the device's packing
    test diverged from the serial fill until it ran it.
  - *Oracles written for half-open ownership* counted `G+1 … G+N` as the
    owned range and clamped an outflow ghost onto `G+N`; they count the
    own range and the wall now, and the exchange tests expect stage 0 in
    front of phase 1. A flat-launch setup at a reflecting face, gated in
    step 2, comes back without the assertion that a copy at a high wall
    derives the wall plane.
  - *Three tests of the derived wall row are replaced*: reflect_tests'
    "The upper wall point of a vertex-like dimension is derived" by "The
    wall point of a vertex-like dimension is evolved, an odd variable
    zero"; bounded_tests' "A bounded derived wall point stays in its
    bracket" by the bounded cases of closed_tests' mirror-symmetry
    testset; gpu_tests' "symmetric walls are written on the device" by
    "stage P projects the mirror planes on the device". test/walls_tests.jl
    is deleted: its symmetry claims are closed_tests' "A closed box fills
    mirror-symmetrically under every face kind" and, through a regrid, a
    testset pending until step 6; its partition claim the reflect, outflow
    and centering partition testsets; its 4.7 × 10⁻⁵ is this record's.
  - *Measured* (laptop M3 Pro, Julia 1.13.4): a closed box fills
    point-symmetrically to 0 (bit for bit) uniform and to 2.2 × 10⁻¹⁶ (1D),
    1.3 × 10⁻¹⁵ (2D) and 4.0 × 10⁻¹⁵ (3D) refined, under outer,
    reflecting, outflow and mixed faces alike, at a data scale of about 3.
    The reflecting vertex wave (L2 / L∞ rate, `N = 8 … 32`), half-open
    7d99187 → closed: `D = 1` odd 1.91 / 1.95 → 1.92 / 1.95, even 2.02 /
    2.00 → 1.99 / 2.00; `D = 2` odd 1.96 / 2.05 → 1.95 / 2.05, even 1.99 /
    2.00 → 1.99 / 2.00 (CODE.md records none). Stage P groups on a
    reflecting `4³` box, 3D vertex set of three variables, `N = 16`, `G =
    2`: none for even variables, 56 for a vector; stage 0 as the outer
    box's, 19 + 0 uniform and 19 + 61 with a corner refined; the build 5.3
    and 7.2 ms against 5.3 and 6.9 ms.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite passes
  at eight threads, 180,434 tests and 456 pending (Broken) in 7m13, and
  at one, 180,382 and 456 in 6m00, both MPI jobs included with the step-4
  cases R2v, F2, F3, BP, RH, CS and N3 at two and three ranks; a first
  eight-thread run stalled for over twenty minutes in type inference
  (EscapeAnalysis on a top-level testset body) in the group holding
  element, position, outflow, glue-ball, bounded, staggered-conservative
  and GPU tests, which alone passed in 4m08, and was killed; the rerun
  passed. `gpu_tests.jl` with `closed_tests.jl` on Metal (Float32)
  passes, 21,633 tests and 21 pending in 6m16. The docs build and their
  doctests pass. The pending tests by step, as call sites: step 6, 12
  testsets, 10 loops and 12 workload cases; step 7, 22, 18 and 11; step
  8, 26, 8 and 4; steps 3 and 4, none.
  - *Confirmed by Erik (2026-11-27)*: the stage order A → W → P → 0,
    amending the design. On "I swapped them": "agreed". That a schedule
    is tied to its set's parities on a forest with reflecting faces stays
    the review's: Erik answered the stage order in that group, not it.
- *Step 5, the first measurement (2026-11-26).* Measured on clusters,
  each study a snapshot of the step-5 branch at 96c24f6 — closed blocks
  through step 4, with the merging prototype of 60421d6 — against the
  half-open baseline 02bf9d1 as a variant, run after run in one job.
  The scripts and specs are f99e866 (`bench/rhs.jl`,
  `bench/schedule_build.jl`, `bench/nested.jl`'s first calls and
  stages, `jobs/rhs*.toml`); step 9 brought them to `m22` without the
  prototype. The studies were submitted by the reviewing Claude session
  after Erik's go-ahead ("Yes, submit the step 5 studies on Symmetry";
  then, as the GPU study waited, "consider moving them to another
  system" and "submit the jobs to multiple clusters. cancel the others
  once one starts"). They predate steps 6–8, the ghost-plane amendment
  of step 6's review and step 9's schedule build; step 9 repeats them on
  the finished branch.
  - *Where, and the moves.* The CPU study ran on Symmetry's cn092, an
    EPYC 7532, job 613483 (`jobs/nested.toml`); the copy kernels on one
    H200, job 613493 (`jobs/copies.toml`); the suite on CUDA on one
    H200, job 613500 (`jobs/gpu.toml`); the right-hand sides on an AMD
    node and an H200, jobs 613511 and 613512 (`jobs/rhs.toml`,
    `jobs/rhs-gpu.toml`). The four-GPU study (`jobs/nested-gpu.toml`)
    first waited on Symmetry (613488, `QOSGrpGRES`, its start estimated
    a day later), was moved to Trillium's GPU cluster (1415645, whose
    estimate kept slipping), then was queued on Symmetry (613916),
    Trillium and Fir at once; Fir started within ten minutes, and the
    others were cancelled through `simlaunch cancel`. It ran on Fir's
    fc10113, an EPYC 9454 with four H100s, job 6364092, under a site
    profile of the session's own (`base = "fir"`, Erik's untouched): its
    `mpiabi` recipe the cluster's Open MPI 4.1.5 through
    mpi_abi_wrapper, started by the wrapper's `mpiexec` with
    `--bind-to none`, modules `StdEnv/2023` and `cuda/12.9`, the patched
    Julia the Alliance sites need, and `sbatch_args = ["--nodes=1"]`;
    SimLaunch refuses `srun` for a GPU job's ranks there. Both message
    paths, staged and direct, ran.
  - *Two spec defects.* `julia = "1.13"`, added to run at the project's
    floor rather than a site's newer default, cannot be combined with an
    Alliance site's MPI recipe, which names its own Julia: Trillium
    refused `jobs/nested-gpu.toml` until the line went (step 9 moved it
    into `[site.symmetry]`). And the `compile-base-` runs failed: the
    study's `test/mpi_workload.jl` uses `UnifySchedule`, which the
    half-open baseline lacks (step 9's `bench/firstcall.jl` replaces it
    there).
  - *The nested mesh on the CPU* (232 leaves, `N = 16`, 20 variables,
    `G = 3`, order 6; slowest rank, least over two rounds, ms):

    | ranks × threads | base | new | new/base | stage 0 | stage P |
    |---|---|---|---|---|---|
    | 1 × 1 | 787.8 | 793.0 | 1.007 | 58.3 | 14.6 |
    | 2 × 1 | 418.1 | 417.6 | 0.999 | 29.3 | 6.9 |
    | 4 × 1 | 256.8 | 254.7 | 0.992 | 15.3 | 2.7 |
    | 8 × 8 | 50.7 | 47.1 | 0.929 | 2.1 | 0.4 |

    Phase 1 is 0.935 of the baseline's and phase 2 0.879 at one rank;
    stage 0's packs and unpacks at two ranks 1.05 and 0.99 ms. The
    prototype merging stage 0's restrictions across pieces (80 groups to
    56) gave 1.006, 0.998, 0.997 and 1.003 of the default: nothing, so it
    was not kept. `bench/ghosts.jl`, the cell-centered control, moved by
    under 2 %.
  - *Schedule build* (best, ms, base → new, one thread and eight):
    uniform 512 leaves cell 7.24 → 6.83 and 1.32 → 1.35, vertex 7.15 →
    90.97 (12.7×) and 1.44 → 15.06 (10.5×); nested cell 37.59 → 36.00 and
    34.81 → 32.67, vertex 29.95 → 63.92 (2.13×) and 27.08 → 35.60
    (1.31×). Step 9 took this up.
  - *First calls* (least over three fresh processes, s, base → new):
    the schedule's compile 4.122 → 5.922 (1.44×), the fill's 4.772 →
    5.213 (1.09×), start to the first fill 22.546 → 27.308 (1.21×). The
    traced `test/mpi_workload.jl` of the new version: 154.6–158.5 s over
    1,446 methods, TreeAMR's 61.5–62.9 s over 758.
  - *The copy kernels on one H200* (`bench/copies.jl`, uniform, vertex,
    20 variables, `G = 3`; `fill_ghosts!`, base → new, 26 → 33 groups):
    512 blocks of `16³` 1.750 → 2.060 ms (+18 %), 512 of `32³` 5.050 →
    6.284 ms (+24 %), 8 of `128³` 1.024 → 1.316 ms (+29 %), the same
    ghost points written; `scatter!` and `gather!` unchanged per own
    point.
  - *The nested mesh on Fir's four H100s* (`N = 32`; ms, base → new;
    stage 0, stage P): one GPU 8.269 → 9.285 (1.123; 0.875, 0.159); two
    staged 8.567 → 9.226 (1.077; 1.199, 0.102), direct 10.675 → 11.526
    (1.080; 1.666, 0.101); four staged 16.674 → 16.008 (0.960; 1.709,
    0.069), direct 10.699 → 10.292 (0.962; 1.398, 0.070).
  - *The suite on CUDA* (one H200, Float64 and Float32): 182,062 passed,
    468 pending, none failed, in 21 minutes, the first CUDA run of steps
    2–4.
  - *A right-hand side three ways* (`bench/rhs.jl`, ns an own point; a
    at every own point, b behind `isprimary` then `unify!`, c over the
    primaries' boxes then `unify!`; all three agree bit for bit at every
    primary):

    | mesh, backend | a | b + unify | c + unify | unify |
    |---|---|---|---|---|
    | uniform 16, 1 thread | 539.6 | 484.5 | 478.0 | 33.7 |
    | uniform 32, 1 thread | 545.2 | 510.8 | 501.4 | 15.7 |
    | nested 16, 1 thread | 541.0 | 506.2 | 494.5 | 34.9 |
    | nested 32, 1 thread | 548.3 | 523.8 | 509.5 | 17.5 |
    | uniform 16, 8 threads | 70.9 | 64.7 | 64.9 | 7.4 |
    | uniform 32, 8 threads | 71.6 | 67.8 | 67.0 | 3.9 |
    | nested 16, 8 threads | 71.0 | 67.6 | 82.5 | 7.1 |
    | nested 32, 8 threads | 71.3 | 69.5 | 83.3 | 4.3 |
    | uniform 16, H200 | 0.541 | 0.623 | 0.614 | 0.132 |
    | uniform 32, H200 | 0.659 | 0.675 | 0.695 | 0.063 |
    | nested 16, H200 | 0.560 | 1.131 | 1.336 | 0.621 |
    | nested 32, H200 | 0.663 | 0.725 | 0.771 | 0.106 |

  - *The review's reading*, its recommendations to Erik: on the CPU the
    closed fill costs what the half-open one did; on a device it costs
    8–12 % more on the nested mesh at one or two GPUs and 18–29 % on a
    uniform mesh, which is stage 0's own launches; skipping
    secondaries in a right-hand side saves 3–10 % on the CPU and loses
    on the device in all four cases. It recommended keeping stage 0 a
    stage of its own and not skipping by default.
  - *Erik's decisions (2026-11-26)*, on these numbers: on stage 0 as its
    own stage, "yes, for now. revisit this later, after stage 9"; on
    whether `map_blocks!` skips secondaries, "no skipping by default".
    Both are the review's recommendations. Merging stage 0 into phase 1
    is step 9a of PLAN.md, after step 9's repeat; skipping stays the
    caller's choice through the mask, with no keyword of its own.
- *Step 6, regridding (2026-11-26).* Implemented on `m22` in four
  commits after a written plan reviewed as the earlier steps' were, by
  Claude and not by Erik: flagging over the closed box; the transfer with
  the kept blocks' copies over the created ones; the applications and
  workloads; the documents. *Built before step 5's cluster numbers*, an
  ordering departure from PLAN.md that is the review's decision: the
  plan showed nothing in step 6 depends on step 5's outcome (stage 0 its
  own stage or merged into phase 1, `map_blocks!` skipping secondaries).
  The review's decisions on the plan:
  - *`regrid!` runs neither stage P nor stage 0*; the first fill or
    `unify!` with the rebuilt schedule does, and the documents give the
    order and what a `gather!` before it holds.
  - *The kept-over-created pass is a second stage*, after the transfer
    and reading the same old storage, rather than a substitution of
    sources in `classify_regrid!`.
  - *A vertex-like flag box is the cells touching the firing nodes*,
    `max(1, lo − 1) … min(N, hi)`. Claude's plan had proposed clamping
    node `N + 1` to cell `N`; the review rejected it as the half-open
    bias again (with `buffer = 1` a firing node at `I = N` recruits the
    high neighbour and its mirror image at `I = 2` not the low one), and
    rejected changing `markbox` to accept `1:N+1` as well.
  - *The precondition of the pass* — an old storage unified — is to be
    stated and guaranteed: `regrid!` fills every set it moves before the
    transfer, so a set whose copies drifted is unified, never moved as
    it is.
  - *Test the pass's claim directly*, and that two created blocks of
    different parents agree on their plane without one; the mirror
    testset at `N = 2G` and through refine-then-coarsen.
  What the code showed against the plan:
  - *The transfer's targets were already the closed ranges*: step 3's
    `target_range` gives `regrid_stage`'s δ = 0 stencils the closed
    range, and its halved restriction the closed halves. What changed is
    the second stage, the refusal (now `check_closed_blocks`'), the
    flagging sweep and the comments. A regrid's restriction reads a
    child's own points only, so it never mirrors at a wall.
  - *Created beside created agree bit for bit*, bounded or not, periodic
    and at reflecting walls, D = 1–3, every vertex-like centering, on
    uniform forests. The review then found it false in general (see the
    follow-up below): at a concave corner the two parents read different
    ghosts along the plane, until the ghost stages were amended.
  - *Three pending testsets predate closed blocks*: the staggered
    conservative regrid took its old values from unfilled data, whose
    coarse copies on a coarse-fine face are not yet their fine primaries'
    restriction (it unifies first now); the several-set initial-data
    criterion took a maximum without `primaries` (it takes every copy
    now); and the staging testset's second fill differs from its first in
    the sign of zeros, which stage P writes as an odd value times 0 (step
    4's accepted `±0`), so it compares bit for bit but for that.
  - *The thread workload built its flag box by hand* from the own points,
    and reported node `N + 1`, which `markbox` refuses; it reports the
    touching cells now. An application that builds boxes by hand from
    `interiorview` must do the same; `touching_cells` is internal.
  - *Re-measured*, against the half-open baseline 02bf9d1: Burgers'
    regrid runs (cell-centered) are unchanged bit for bit, drift / scale
    3.33 × 10⁻¹⁶ and 5.55 × 10⁻¹⁶, the controls 3.83 × 10⁻⁵ and 5.13 ×
    10⁻⁵. The wave's tracked pulse (vertex-centered, 1D, 22 blocks,
    tracking 1.0) moved by more than rounding, as the closed flagging and
    fill change which nodes fire and what the coarse-fine faces hold: the
    adaptive run's worst error 0.023955 → 0.023510 against the uniformly
    fine 0.023268 (M8a's record had 0.0240 against 0.0233), with a buffer
    of 4 cells 0.024413 → 0.024518, unbuffered 0.025999 → 0.024649.
    Every assertion holds with its tolerance unchanged. The MPI
    workload's regrid count is 20 of the 24 before M22: the rotating
    cases' (Q2, QE2, H2) wait for step 7.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite passes
  after the transfer commit, 189,166 tests and 319 pending at eight
  threads, and after the last, 189,218 and 314 in 7m08 at eight threads
  and 189,166 and 314 in 6m21 at one, both MPI jobs included with TP,
  BR, A2, M and E2 at two and three ranks. `gpu_tests.jl` with
  `closed_tests.jl` on Metal (Float32) passes, 26,223 tests and 18
  pending in 7m01, and so does `mpi_device_tests.jl` on Metal at two and
  three ranks, 53 tests, with TP and M back and the stages with messages
  five. The docs build and their doctests pass. The pending tests by
  step, as call sites: step 6, none; step 7, 22 testsets, 18
  loops and 11 workload cases; step 8, 26, 8 and 4.
  - *Confirmed by Erik (2026-11-27)*: the decisions above. On "Step 6,
    regridding": "all good".
- *Step 6's review: a ghost on the extension of a face plane, and
  fix-ups (2026-11-26).* The review's finding, by Claude and not by Erik,
  with probes: step 3's ghost stages gave a direction's whole target,
  closed along the tangential vertex-like dimensions, to the neighbour
  across it, so where that neighbour is coarser and a block of the
  target's own level holds the rows on the extension of a face plane —
  at a concave edge or corner of a refined region — those rows held the
  coarse interpolant. Two blocks of one level stored two values for one
  point (8 points, 4e-5 to 2e-4, in a 2D probe); a stencil pass and
  `unify!` broke mirror symmetry by 1.6 × 10⁻⁴, the class rule picking
  the interpolated copy at one corner and the copied one at its image;
  and two created blocks of different parents disagreed on their plane
  before any fill (1 of 113 shared points in 2D vertex, 3 of 64
  face-centered; 17 of 3912 and 48 of 1280 in 3D), so step 6's claim
  held on uniform forests only. Implemented in three commits after a
  plan the review approved:
  - *The review's decision, amending the ghost stages* (Erik has not
    confirmed it, and its commit can be reverted alone): every stored
    copy of a point takes the value of the finest level holding it. A
    prolongated ghost's tangential face-plane pieces whose holder on the
    target's level is not the coarse neighbour become phase-1 copies
    from that holder; the prolongation keeps the rest as spans
    (`ghost_plane_parts`, `prolong_stencil_over`). Nothing splits where
    the block sits inside the coarse neighbour, and a finer holder is
    refused as a bug (2:1 balance forbids it). The plan had proposed a
    stage-0 marker field in `GroupKey`; `isunify` became "a span along
    every dimension" instead, which tells the keys apart without a new
    field, since a ghost key keeps `-1` along the dimensions its
    direction leaves by.
  - *Counts*, against a651a2c: the schedules of every test forest
    without a concave corner are the same byte for byte (the closed,
    refined, nested, reflecting and outer forests of the dump, D = 1–3,
    1–3 ranks), and on `bench/nested.jl`'s mesh and the step-4 boxes the
    group counts do not move (nested: stage 0 80/1599, P 7/187, phase 1
    124/4678, phase 2 381/1191; reflecting box uniform 19/279, 4/25,
    63/1267; with a corner refined 80/352, 4/30, 100/1376, 91/91; outer
    box 19/279, 26/936 and 80/352, 45/997, 61/61), so step 5's recorded
    counts stand. The "two corners" and "diagonal" forests gain phase-1
    groups, 18 → 22 serially in 2D vertex. The build: 28.1 → 29.8 ms on
    the nested mesh, 7.4 → 8.1 on the refined reflecting box (laptop).
  - *Probes*, old → new: same-level copies differing, 8 → 0; mirror
    error after a stencil pass and `unify!`, 1.6 × 10⁻⁴ → 1.8 × 10⁻¹⁵
    (after the fill alone 9.4 × 10⁻¹⁶ both); created blocks disagreeing
    at the concave corner, 1/113 → 0 and 3/64 → 0.
  - *The factor path writes `+0`* (the review's decision): `scaled` adds
    `+0` after the factor, so a fill is bitwise idempotent; the staging
    testset compares its second fill bit for bit again, and
    exchange_tests' packing testset, which asserted that a mirrored zero
    left a `−0`, asserts there is none. Step 7 inherits expectations
    that move: the rotating and half-turn exchange testsets
    (`nnegzero > 0`) and the MPI workload's Q2 and H2 `negzeros` count
    turned ghosts holding `−0`, which become `+0`. This commit came
    first, since the amendment's bitwise invariant at reflecting walls
    needs it.
  - *The kept-over-created pass made local*: it skips a created block
    without a kept neighbour on its level, and each rank classifies only
    its candidates (`kept_candidates`). Laptop, 3D vertex, `N = 16`, one
    thread, `kept_pairs` per regrid: before, 23 / 27 ms at 512 → 960
    leaves (a slab refined / moved) and 194 / 227 ms at 4096 → 7680;
    after the skip, 3.3 / 4.6 and 30 / 39 ms; the slowest rank's share
    with the candidates, 1.0 / 1.1 and 6.8 / 7.6 ms over 8 ranks, 0.2 and
    1.4 / 1.5 over 64. `regrid_sources` takes 0.1–1.5 ms on the same
    regrids. The serial and simulated-rank results are unchanged bit for
    bit; the lockstep helper checks that each rank's candidates keep
    what the whole classification keeps.
  - *Fix-ups*: the created-beside-created claim corrected in the code,
    the docstring, CODE.md and above; `firing_boxes`' broken paragraph
    joined; and the flag boxes documented as cell indices `1:N`, a box
    built by hand from a vertex-like dimension's nodes being the cells
    touching them.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite at
  eight threads after the amendment's commit, 189,711 tests and 314
  pending, and after the last, 189,711 and 314 in 7m02 at eight threads
  and 189,659 and 314 in 6m57 at one; `gpu_tests.jl` with
  `closed_tests.jl` on Metal, 26,714 and 18 pending in 7m30; the docs
  build and their doctests. `--trace-compile-timing` of the serial
  `test/mpi_workload.jl`, one run each against a651a2c: 90.0 → 84.3 s in
  all, TreeAMR's 32.1 → 36.6 s over 843 → 861 methods, the new ones the
  schedule build's (`ghost_plane_parts`, the span stencils), none on a
  launch path; its output differs only where a reflecting fill held a
  `−0` (R2v, F2, F3, BP, CS, N3, M2, E2, A2's second digest) and in TP's
  third cycle, whose regrids leave concave corners (its `l2` sum
  0.300772035 → 0.300772032). The fill on `bench/nested.jl`'s mesh,
  serially, 357 → 322 ms (laptop noise; no slower).
  - *Confirmed by Erik (2026-11-27)*: the ghosts on a face plane's
    extension taking the finest level's value, and a zero through a
    factor written `+0`. On "Step 6, regridding": "all good".
- *Step 7, rotating seams (2026-11-26).* Implemented on `m22`'s step-7
  branch in four commits after a written plan reviewed as the earlier
  steps' were, by Claude and not by Erik: the fill, `unify!` and the
  regrid across a seam; the step-7 testsets and workload cases back; the
  seam's own tests (`test/seam_tests.jl`); the documents. Glues (step 8)
  were not waited for: the review's decision. The review's decisions on
  the plan:
  - *The orbit's primary* is the copy at the lexicographically greatest
    real integer position at the finest level, then the class rule in the
    real frame (`piece_primary`). Any fixed choice would do: the members
    are computed from stencils that are each other's images, so the
    choice only moves rounding, which CODE.md says.
  - *The axis is projected by a dedicated kernel* in stage P, gathering
    into a buffer and writing back, since a variable there is written
    from several and an in-place transfer would race: behind a barrier,
    not launched for a set whose map turns nothing, writing primaries
    only, stage 0 carrying the result to the secondaries; CODE.md states
    it as the one exception to "one kernel for every transfer".
  - *No schedule is tied to the set's map*: the projection reads it at
    fill time, in all three forms of `unify!` as in the fill.
  - *Counting*: `primaries = true` counts each orbit once, and the norms
    and `total_mass` take the trapezoid's weights with no seam mask;
    CODE.md says both, with "a quarter of a `(2n+1)²` grid holds `n² + n
    + 1` orbits", and what a `RotationPair` member's mask and sum mean
    alone.
  What the code showed against the plan:
  - *`seam_shift` had already gone in step 2* (7136c4a, "Delete
    half-open ownership's work-arounds"), with `shifted_range` and
    `GroupKey.shift`; the step-2 record above did not say so, and
    PLAN.md's step 7 still listed the deletion. Step 7 only corrected the
    stale text about it in CODE.md (the half-turn slab's partition, "Two
    owned seam planes", "Two owned seam half-planes").
  - *The UnifySchedule's sign column ignored the orientation*: a turned
    stage-0 transfer of a flux pair took the plain column, and the rigid
    rotation's mass drifted by 2.6 until `factorcol` took the turn's
    column as the GhostSchedule's does.
  - *Summing the orbit in order left `−1.4 × 10⁻¹⁷`* of a negated
    component on the axis, and a second fill moved it; summed in pairs a
    half turn apart, `(t₀ + t₂) + (t₁ + t₃)`, the projection is exact and
    idempotent bit for bit.
  - *An asymmetric set over a quarter turn needs its partner wherever its
    seam plane is its own*: a flux normal to `d1`, even with `G = 0`, has
    its seam copies' primary possibly in the partner. So the fill,
    `unify!` and `regrid!` refuse such a set alone (`seam_partnered`,
    "Unify it as a `RotationPair`"), where before closed blocks a lone
    flux was unified without one; the advection helpers unify their plane
    fluxes as a pair.
  - *The kept-over-created pass reads the new arrays*, after every set
    has moved: across the seam a created copy's kept source may be the
    partner's, which moves in the same regrid, so the pass runs once all
    sets have their new storage, and `kept_candidates` takes the new
    range. The lockstep helper's count of passes crossing ranks takes a
    source's new owner accordingly.
  - *A 3D face set normal to `z`* has its seam copies equal to rounding,
    not bit for bit (≤ 16 ulp of the data): it is cell-like in the
    plane, and a turned restriction averages its window in the reversed
    order. A set vertex-like in the plane agrees bit for bit.
  - *`ghost_plane_parts`' holder may lie across the seam*: it carries the
    crossing, and the turned diagonal is copied through it; it refuses
    only a glue (step 8).
  - *Periodic positions are not wrapped* in `real_position`: a copy's own
    position and its neighbours' were compared in different periods and
    the closed periodic tests failed; without the wrap each copy's
    position is its own block's, so every block holding the point lists
    the same positions and decides alike, across a periodic face too.
  Assertions that changed, none on a cell or element set's values: a
  turned zero is `+0` (step 6's factor path), so the rotating and
  half-turn exchange testsets and `mpi_tests`' Q2 and H2 counts assert no
  `−0`; the seam partition counts the closed own range; a rotated level's
  stage groups have stage 0 in front; the interface-schedule testsets,
  which claimed nothing crosses the seam, become "a flux pair's `unify!`
  makes the seam's copies one number through the turn" and its half-turn
  counterpart, bit for bit, and their non-conforming-seam refusal goes,
  since stage 0 takes the finest copy through the turn; the seam waves
  measure their error after `unify!` of the state, as `wave.jl`'s does;
  the zero-weight testset asserts a vertex prolongation's coincident
  column only with a tangential dimension or a second ghost row (closed
  blocks, step 3); the device MPI test counts one pending case (G2) and
  seven stages with messages.
  *Measured*, the done-when items against the half-open baseline 02bf9d1
  (K = 1 / K = 2, 143 steps):
  - the half plane's seam halves 8.9 × 10⁻⁶ / 4.7 × 10⁻⁵ apart → 0 over
    79 pairs; the quadrant's seam planes 0 apart, as before;
  - every stored point of the vertex half plane against the full plane,
    7.8 × 10⁻⁵ / 2.1 × 10⁻⁴ → 7.6 × 10⁻¹⁴ / 3.1 × 10⁻¹³, the full
    plane's covariance 1.0 × 10⁻³ / 3.5 × 10⁻³ → 1.1 × 10⁻¹³ / 3.2 ×
    10⁻¹³; the vertex quadrant 1.9 × 10⁻⁴ / 3.2 × 10⁻⁴ → 1.6 × 10⁻¹³ /
    4.3 × 10⁻¹³, its covariance 2.0 × 10⁻³ / 3.7 × 10⁻³ → 2.6 × 10⁻¹³ /
    5.0 × 10⁻¹³; the cell sets unchanged (≤ 5.7 × 10⁻¹³);
  - a uniform quadrant's `total_mass` against the full plane's,
    0.29438 → 0.25000000000000006, and the normalized norm the full
    one's to 64 ulp.
  The wave's rates, `l2` / `linf`: the vertex quadrant 2.043 / 2.002 →
  2.104 / 2.022 (K = 1) and 2.018 / 1.996 → 2.100 / 1.986 (K = 2); the
  vertex half plane 2.011 / 1.923 → 2.095 / 2.022 and 2.020 / 1.981 →
  2.024 / 1.974; the cell rates and the rigid rotations' drifts (6.1 ×
  10⁻¹⁵ quarter, 8.1 × 10⁻¹⁵ half) unchanged. Schedules, vertex-centered,
  `N = 16`, `G = 1`, the seam tests' forests (groups / transfers, 02bf9d1
  → step 7): the 2D quadrant, 22 leaves, stage 0 none → 15 / 64, phase 1
  22 / 135 and phase 2 22 / 22 unchanged, turned groups 13 → 16; the 2D
  half plane, 44 leaves, stage 0 → 24 / 129, turned 9 → 13; the 3D
  quadrant, 123 leaves, stage 0 → 184 / 999, phase 1 125 / 2010 → 180 /
  2100, phase 2 268 / 706 → 303 / 713, turned 95 → 144; the 3D half
  plane, 246 leaves, stage 0 → 225 / 1971, phase 1 103 / 4020 → 183 /
  4200, phase 2 280 / 1412 → 372 / 1426, turned 53 → 109. The build,
  0.3 / 0.4 / 5.5 / 7.8 ms → 0.7 / 1.1 / 19.8 / 37.9 ms; the same leaves
  without a seam build in 0.6 / 1.1 / 19.1 / 36.9 ms, so the threefold
  rise is closed blocks' stage 0 and `ghost_plane_parts` (steps 2–6), the
  seam adding about 1 ms. `--trace-compile-timing` of the serial
  `test/mpi_workload.jl` against aa30c96: 75.2 → 80.9 s in all,
  TreeAMR's 29.4 → 31.5 s over 861 → 926 methods, with seven cases back
  (Q2v, Q2, QE2, H2v, H2 and the two refusals); the axis kernels compile
  once each, for the cases with an axis, `axis_project!` behind its
  barrier (70 ms), and `transfer_kernel!`'s specializations go 55 → 59,
  the cases' new set types.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite at eight
  threads after the first commit, 189,715 tests and 314 pending, and
  after the last, 198,351 and 98 pending in 16m10 at eight threads (the
  machine shared) and 198,299 and 98 in 11m19 at one, both MPI jobs
  included; `gpu_tests.jl` with `closed_tests.jl` on Metal (Float32),
  26,812 tests and 6 pending in 8m14; `mpi_device_tests.jl` on Metal at
  two and three ranks, 61 tests, with Q2v and QP2 back and the stages
  with messages seven; the docs build and their doctests.
  What step 8 inherits: the glue refusal in `check_closed_blocks` and
  `ghost_plane_parts`; its pending tests, 26 testsets, 8 loops and 4
  workload cases (PR2v, PR2 vertex and G2 twice), step 7 having none
  left; the orbit rule, which a glue's copies are to
  take too, "the count's lowest patch" deciding where positions do not;
  `seam_partnered`'s pairs, which a turn written as a glue entry (M21
  step 3) must keep; and step 5's cluster numbers, still to be taken.
  - *Confirmed by Erik (2026-11-27)*: the orbit's primary at the greatest
    position, the axis projected by its own kernel, and `RotationPair`
    required for a set asymmetric in the seam's plane and vertex-like
    along it. On "Step 7, seams": "all agreed".
- *Step 7's review: a pair's stage order in `unify!` (2026-11-26).* The
  review, by Claude and not by Erik, verified step 7 by its own probe (a
  fourfold-symmetric scalar on four quadrant forests, concave corners on
  the seam and at the axis: every ghost beyond the seam its image's own
  value bit for bit, the two seam faces 3.6 × 10⁻¹⁵ apart after a
  five-point stencil and 0 after `unify!`) and found one defect by
  reading the code: `unify!` of a `RotationPair`, in both forms, ran
  stages P and 0 of `a` and then of `b`, so where `a`'s seam copies lie
  on a reflecting wall plane they took `b`'s primaries before `b`'s
  stage P had projected them, and the result depended on which member
  was `a`. The paired fill already ran P of both before 0 of either.
  Fixed (`unify_stage_p!`, `unify_stage_0!`); `regrid!` fills a pair
  through the paired fill and the lockstep helper ran P of both first,
  so neither changed. The new testset, an edge-centered pair on a 3D
  quadrant with a reflecting low `z` wall and a variable odd in `z`,
  fails 5 of its 9 assertions on the old order: the wall plane not zero,
  the two orders differing, the state form and the paired fill
  disagreeing with `unify!`. CODE.md now states the order, and the
  rounding-only seam copies of a set cell-like in the plane as a
  limitation.
- *Step 8, glues (2026-11-26).* Implemented on `m22`'s step-8 branch in
  four commits after a written plan the review approved, by Claude and
  not by Erik: copying glues; stage A; the tests; the documents. The
  review's decisions on the plan:
  - *The primary across a copying glue* is the finest level's copy, then
    the lowest patch's, then step 7's rule within that patch. Named
    apart in the code and CODE.md: the **within-patch primary**, which
    stage A writes on a kinked glue, and the **primary** the mask marks,
    the lowest patch's.
  - *Group keys carry the glue's axis map, not its table slot*: the
    plan had proposed composed glue maps as extra table entries under
    the `Int8` slot; the review asked for the numbers and for the map
    alone where a copy or a restriction needs nothing else. Counted: the
    seven-patch ball's table has 36 entries and the thirteen-patch
    ball's 72, with 13 distinct maps each, and a signed permutation has
    at most 47 codes in 3D (`axes_code`); the neighbor search's
    `Crossing` keeps the slot, widened to `Int32`, with a pointed error
    for a code that would not fit (`D ≥ 4`). No composed map was needed:
    a copying set vertex-like along both dimensions of a patch corner is
    refused (below).
  - *Stage A in the axis's kernel, generalised* (`mean_gather_kernel!`),
    with two requirements: bitwise idempotence for every member count
    that occurs, met by `x₁ + Σ (x_m − x₁)/M`, and the axis keeping its
    bits, met by its paired sum selected by a flag, checked against
    fb54af7's fills and state `unify!` (2D and 3D, quarter and half
    turns) and asserted in `seam_tests.jl` against the paired sum formed
    in the test.
  - *Stage A's messages*: every holder receives the other members and
    sums them itself, one round; buffers kept with the plan, remade on a
    change of the variable count, freed with the schedule. The axis
    still makes its `nvars × n` buffer per call.
  - *Both refusals kept* (no refinement boundary at a kinked glue; patch
    corners for copying sets), as documented limitations for M21.
  - *The baseline for M20's numbers is 02bf9d1.*
  What the code showed against the plan:
  - *A patch corner refuses more than before*: a copying set
    vertex-like along both dimensions there holds points on the corner
    line, whose copy on the patch across the corner one glue at a time
    does not reach, so `check_patch_corners` refuses it whatever its
    ghost widths. M17 had refused it for its ghosts already; a set
    vertex-like along one of the two, with no ghosts along it, fills.
  - *Conformity rules out a concave corner on a glued plane in 2D*: a
    coarse-fine face may not cross a glue, so the refined region meets
    the glue alike on both sides. The tests use a strip across the glue
    in 2D, and in 3D an L whose concave edge crosses the glued plane,
    where `ghost_plane_parts` copies 4 face-plane rows across the glue.
  - *The phase-1 groups merge*: keying by the map put transfers across
    every glue with one map, and identity glues with the brick's own,
    into one group (counts below). The MPI workload therefore counts
    its glued messages by the patches of their ends, the annulus' glue
    being the identity.
  - *The overhang rule* treats a block's closed range as its own, so a
    glue stencil ending on its source block's high plane, refused under
    the appendix at `a = 0.22` in the test, is accepted; `a = 0.2` reads
    past it and is refused.
  - *`check_closed_blocks` went entirely*: nothing was left in it once
    kinked glues filled.
  Assertions that changed: the exactness tests' polynomials (torus,
  every centering and order, both balls) now agree on the glued faces,
  their patch-dependent terms vanishing there, since stage A averages
  copies that differ; the appendix testsets (layout, round trip,
  `map_blocks!(…; appendix = true)`, allocation-free reads, `isowned`)
  are replaced by the closed state's round trip and the refusal of
  `appendix`; the folds count with `primaries = true`, the folded
  pairs' totals `2(nN + 1)² − (nN + 1)` for both pairings where the
  appendix gave `2(nN)² ∓ nN`; the seven-patch ball's distinct nodes
  include the outer sphere, own to the outermost blocks, 15,679 →
  17,217; the vertex-like reversal and high-to-high refusals in
  `patch_tests.jl` became fills; the interface testset that expected a
  coarse-fine glue reported as a bug became "unify! across a glue is the
  brick's"; the exchange cases' data differ by patch, so that stage A's
  mean is exercised across ranks; `mpi_tests` counts no pending case.
  *Measured*, against 02bf9d1 (half-open, with the appendix):
  - derivatives across the kink (the kinked pair, `n = 2, 4, 8`): first
    9.64e-3, 6.26e-4, 3.98e-5, rates 3.94, 3.97; second 2.43e-2,
    1.53e-3, 9.68e-5, rates 3.99, 3.98; unchanged to three digits. The
    torus's interpolated ghosts: 1.0e-2, 1.26e-4, 2.16e-6, rates 6.31,
    5.87, unchanged;
  - the seven-patch ball's symmetry error 7.55e-15 → 8.88e-15 and its
    interpolation error 5.54e-4 → 6.92e-4, and every copy of each of its
    17,217 points one number after a fill. (The cause of the error's
    rise given here first, "the copies now averaged", was wrong; the
    review's correction is below.)
  - schedules (groups / transfers; stage 0 new): the 3D brick cut and
    refined beside the glue, phase 1 82/294 → 54/294, phase 2 104/140 →
    86/140, stage 0 108/198, build 6.7 → 6.8 ms; the annulus refined,
    phase 1 32/160 → 8/160, stage 0 9/64, 0.9 → 1.5 ms; the 3D layout
    cycled with two axes reversed, refused → stage 0 33/81, phase 1
    44/256, 4.4 ms; the kinked torus (`n = 4`), phase 1 12/168 → 8/168,
    glue 1368 both, stage A 256 targets, 15.8 → 4.8 ms; the seven-patch
    ball, phase 1 56/128 → 26/128, glue 44,928 → 46,872 ghosts, stage A
    6,344 targets, 542 → 208 ms
    (laptop; one build each of five, the minimum);
  - `--trace-compile-timing` of the serial `test/mpi_workload.jl`
    against fb54af7, one run each: 88.8 → 96.1 s, TreeAMR's 34.2 → 37.9 s
    over 926 → 1010 methods, with G2 back; `transfer_kernel!`'s
    specializations unchanged at 59, the mean kernel compiled twice (the
    axis and stage A), behind its barriers.
  Verified on the laptop (M3 Pro, Julia 1.13.4): the full suite at eight
  threads after the first commit, 198,716 tests and 37 pending, and
  after the third, 198,981 and none pending at eight threads and
  198,929 at one, both MPI jobs included with G2 back; `gpu_tests.jl`
  with `closed_tests.jl` on Metal (Float32), 26,851 tests, stage A on
  the device included; `mpi_device_tests.jl` on Metal at two and three
  ranks, 65 tests, with G2's interpolated ghosts crossing ranks; the
  docs build and their doctests.
  The last done-when item, the wave on the balls bounded at M20's
  dissipation, is TreeWave's: its ball right-hand side used
  `map_blocks!(…; appendix = true)` and `isowned`, and is measured when
  the downstream is ported to closed blocks.
  - *Confirmed by Erik (2026-11-27)*: the primary across a copying glue
    (finest level, then lowest patch), keys carrying the axis map, and
    both refusals kept with the patch-corner one widened. On "Step 8,
    glues": "agreed".
- *Step 8's review (2026-11-26).* The review, by Claude and not by Erik,
  asked for the cause of the balls' larger interpolation error, since a
  smooth function's copies at one point are equal and averaging them
  changes nothing, and for the layouts the wider patch-corner refusal
  changes. Measured against 02bf9d1 with the symmetry test's function,
  ghost by ghost:
  - every ghost of the old fill has the same error in the new one, bit
    for bit; the maximum rises only over the ghosts that are new, the
    face-plane rows at stored index `G + N + 1` that every glue ghost
    region's tangential range now includes (the closed range), 1,944 on
    the coarsest balls, the worst on a patch's edge with a lop-sided
    window:

    | ball | ghosts, old → new | max, common | max, new only |
    |---|---|---|---|
    | seven (2, 1) | 44,928 → 46,872 | 5.54e-4 | 6.92e-4 |
    | seven (4, 2) | 217,728 → 221,832 | 9.58e-6 | 8.79e-6 |
    | seven (8, 4) | 952,128 → 960,552 | 1.24e-7 | 1.13e-7 |
    | thirteen (2, 1, 1) | 94,824 → 96,768 | 9.01e-3 | 1.20e-2 |
    | thirteen (4, 2, 2) | 445,824 → 449,928 | 1.36e-4 | 1.57e-4 |

    The overall maximum converges at the same order: rates 5.85, 6.27 →
    6.17, 6.27 on the seven-patch ball, 6.05 → 6.26 on the
    thirteen-patch ball. The symmetry under the cube's symmetries at the
    coarsest size, over every ghost: seven 7.55e-15 → 8.88e-15,
    thirteen 1.28e-13 → 1.42e-13 (aligned atlas 7.11e-14 → 1.14e-13),
    rounding both;
  - the wider refusal, over two L-shaped forests of three patches and
    every 2D centering and ghost width: newly refused at a corner of two
    low faces, a set vertex-like along both with `G = (0, 0)`, `(0, 1)`
    or `(1, 0)`; newly filling at a corner of two high faces,
    `(:vertex, :cell)` with `G = (0, 1)` and `(:cell, :vertex)` with
    `G = (1, 0)`. No TreeAMR test, TreeMultiPatch or downstream builds a
    schedule for any of them: TreeMultiPatch's vertex sets interpolate
    across their glues, TreeWave's copying ball set builds none, and
    TreeWaveOLDG's are element sets.
- *Step 9, what was left in TreeAMR (2026-11-26).* Implemented on
  `m22`'s step-9 branch after a written plan the review approved, by
  Claude and not by Erik, in seven commits: step 8's record corrected;
  the schedule build; compile time and the axis buffer; step 5's scripts
  and specs; `interpolate!`'s windows tested; the documents; and
  PrecompileTools, alone and last, for Erik to take or drop. The
  review's decisions on the plan: a build target of at most 2× a cell
  set's on the uniform mesh and 1.3× on the nested one, with schedules
  byte-identical before and after and across thread counts and a memo
  key that is complete; `@nospecialize` and barriers on host-side
  builders, PrecompileTools as a separable commit; the axis buffer kept
  like stage A's; step 5's scripts without the prototype; the migration
  note in the docs.
  - *The schedule build.* A profile (laptop, uniform `8³`, 20
    variables, `G = 3`, order 6, one thread) put 97 % of a vertex set's
    build in stage 0's search, block by block over 125 sub-pieces, and
    within it a boxed closure in the sub-piece walk and products of
    tuples of unequal lengths that did not infer. Now: a block whose
    neighbourhood an earlier block had takes its transfers relabelled
    (`UnifyMemo`, keyed by `neighbourhood_signature`: per direction the
    neighbours' relative level, labels that tell repeated leaves apart,
    child offsets; a block with a neighbour across a seam or a copying
    glue is searched, never memoised); the ghost search hands its
    lookups to stage 0's (`remember!`); a piece without a finer copy is
    decided once for its sub-pieces; the search returns the mask's bits
    for stages W and P; `GroupKey` hashes through `keyorder`. Best of
    10–20 builds (`bench/schedule_build.jl`), against c58f07d:

    | mesh | threads | vertex, before → after | cell | after / cell |
    |---|---|---|---|---|
    | uniform `8³` | 1 | 39.6 → 6.4 ms | 3.1–3.3 ms | 1.95–2.08 |
    | uniform `8³` | 8 | 9.4 → 1.7 ms | 0.9 ms | 1.9 |
    | nested | 1 | 30.2 → 14.1 ms | 10.9–11.0 ms | 1.28–1.30 |
    | nested | 8 | 15.0 → 8.9 ms | 9.3–9.4 ms | 0.95 |

    The remaining time on the uniform mesh is the ghost search shared
    with a cell set and stage 0's lookups and signatures, a fifth of it;
    on the nested mesh, the stencils of the extra prolongation keys
    (`ghost_plane_parts`' spans) and the search of 155 distinct
    neighbourhoods among 232 blocks. The schedules are the same: a
    canonical dump of 1,826 schedules — the closed, refined, nested and
    reflecting forests, both seams and four forests of patches, 1 to 3
    simulated ranks, a `GhostSchedule` and a `UnifySchedule` each — is
    byte-identical before and after and at 1 and 8 threads
    (`closed_tests.jl` tests the memo).
  - *Compile time.* The builders that take the build's closures
    (`local_groups`, `state_unify_stages`, `selfimage_groups`,
    `build_stages`, `remote_stage`) take them `@nospecialize`.
    `bench/firstcall.jl`, the least of three fresh processes (laptop):
    start to end 19.7 s on `main` (d24d518), 24.4 s on c58f07d, 24.5 s
    after; the schedules' first calls 2.88, 4.76, 4.87 s; TreeAMR's
    compile time in the trace 15.1 s over 200 methods, 19.5 s over 268,
    19.4 s over 286. The closures' specializations were fewer than
    expected (one a dimension), so the gain is small; PrecompileTools is
    the larger lever (below).
  - *The axis buffer* is kept with its points (`MeanPoints.buffer`), as
    stage A's buffers are kept with their plan.
  - *Step 5's scripts and specs* came in without the prototype; the
    specs take `julia = "1.13"` on Symmetry only, gain `[site.fir]` and
    `[site.trillium-gpu]` sections where they can run there, and the
    `compile-` runs time `bench/firstcall.jl`, which every TreeAMR since
    0.2 runs.
  - *`interpolate!`'s windows* needed no change: a vertex-like stored
    array, `G | N + 1 | G`, is symmetric under reversal. A new testset
    checks that mirror-symmetric data interpolates to one value at a
    point and its image, to 16 ulp, D = 1–3; on `main` it fails in 2D
    and 3D by 4.4e-10. Left out: a point exactly on a coarse-fine face,
    which `locate_point`'s half-open rule reads from the fine block on
    one side and the coarse one at its image, and an odd number of
    points, whose window sits half a node low by design.
  - *The documents.* CODE.md's "Closed blocks" is in the present tense,
    its per-step blocks become *Stage 0, the mask and the hook* and
    *Across levels*, with step 5's numbers and Erik's two decisions; the
    migration note for downstream authors is `docs/src/migration.md`,
    linked from README.md and CODE.md; PLAN.md's step 5 is done, step 9a
    names the revisit of stage 0, and step 10 the ball wave of step 8.
  - *The repeat of step 5 on the finished branch*, for the review to
    submit (the baseline variant a checkout of 02bf9d1, as in step 5;
    `<base>` its path):

        simlaunch snapshot . --study m22-step9-nested --variant base=<base>
        simlaunch prepare m22-step9-nested --site symmetry --spec jobs/nested.toml
        simlaunch submit m22-step9-nested jobs/nested.toml --site symmetry
        simlaunch snapshot . --study m22-step9-nested-gpu --variant base=<base>
        simlaunch prepare m22-step9-nested-gpu --site fir --spec jobs/nested-gpu.toml
        simlaunch submit m22-step9-nested-gpu jobs/nested-gpu.toml --site fir
        simlaunch snapshot . --study m22-step9-copies --variant base=<base>
        simlaunch prepare m22-step9-copies --site symmetry --spec jobs/copies.toml
        simlaunch submit m22-step9-copies jobs/copies.toml --site symmetry
        simlaunch snapshot . --study m22-step9-gpu
        simlaunch prepare m22-step9-gpu --site symmetry --spec jobs/gpu.toml
        simlaunch submit m22-step9-gpu jobs/gpu.toml --site symmetry
        simlaunch snapshot . --study m22-step9-rhs
        simlaunch prepare m22-step9-rhs --site symmetry --spec jobs/rhs.toml
        simlaunch submit m22-step9-rhs jobs/rhs.toml --site symmetry
        simlaunch prepare m22-step9-rhs --site symmetry --spec jobs/rhs-gpu.toml
        simlaunch submit m22-step9-rhs jobs/rhs-gpu.toml --site symmetry
        simlaunch snapshot . --study m22-step9-mpi
        simlaunch prepare m22-step9-mpi --site trillium --spec jobs/mpi.toml
        simlaunch submit m22-step9-mpi jobs/mpi.toml --site trillium
        simlaunch snapshot . --study m22-step9-mpi-gpu
        simlaunch prepare m22-step9-mpi-gpu --site trillium-gpu --spec jobs/mpi-gpu.toml
        simlaunch submit m22-step9-mpi-gpu jobs/mpi-gpu.toml --site trillium-gpu

  - *Verified* on the laptop (M3 Pro, Julia 1.13.4): the full suite at
    eight threads after the schedule build's commit, 199,039 tests and
    none pending, and at the end, with PrecompileTools, 199,057 at eight
    threads in 13m29 and 199,005 at one in 12m29, both MPI jobs
    included; `gpu_tests.jl` with `closed_tests.jl` on Metal (Float32),
    26,909 tests; `mpi_device_tests.jl` on Metal at two and three ranks,
    65 tests; the docs build and their doctests.
  - *Still the review's, unconfirmed by Erik*: the amendments of steps
    4–8 (the ghost stages' finest-level rows, step 6's review; the
    orbit's primary and the axis kernel, step 7; map-coded keys, the
    mean of stage A and the wider patch-corner refusal, step 8; the
    memo, step 9); the vertex convergence table of step 3; and
    PrecompileTools as a hard dependency.
  - *Confirmed by Erik (2026-11-27)*: of the amendments listed as still
    the review's, those of steps 4 (the stage order), 6, 7 and 8, each
    with his words in its own record. The vertex convergence table of
    step 3 and step 9's own plan decisions stay the review's.
- *Step 9's repeat of step 5's measurements (2026-11-26).* Snapshots of
  88c9425 against the half-open baseline 02bf9d1, submitted by the
  review under Erik's standing permission; `CODE.md` takes its current
  numbers from these, and step 5's stay above.
  - *Nested mesh, CPU* (Symmetry, EPYC 7543, job 614101; step 5 had a
    7532): fill 602.6 → 608.1 ms at 1×1 (1.009), 336.0 → 333.6 at 2×1
    (0.993), 209.5 → 205.9 at 4×1 (0.983), 44.4 → 41.9 at 8×8 (0.944);
    stage 0 37.6, 19.1, 10.1, 1.8 ms, stage P 7.6, 3.3, 1.9, 0.33.
    Schedule build, base → new: uniform at one thread cell 4.91 → 3.61
    ms, vertex 4.94 → 8.28 (1.68×); nested cell 24.9 → 23.8, vertex
    19.7 → 25.1 (1.27×); at eight threads uniform vertex 1.18 → 2.33
    (1.98×), nested vertex 17.9 → 18.4 (1.03×) (step 5, before the
    memo: 12.7× and 2.13× at one thread). First calls, least of three:
    schedule compile 3.16 → 5.68 s (1.80×), fill compile 3.53 → 3.88
    (1.10×), start to first fill 17.2 → 23.1 (1.34×), without
    PrecompileTools (step 5: 1.44×, 1.09×, 1.21×).
  - *Nested mesh, four H100s* (Fir fc10203, job 6386979, `N = 32`):
    1 GPU 8.30 → 9.19 ms (1.107), stage 0 0.83; 2 staged 1.071, 2
    direct 1.085, 4 staged 0.988, 4 direct 0.957.
  - *Copy kernels, one H200* (job 614151), `fill_ghosts!`, 26 → 33
    groups: +17 % at 512 × 16³, +25 % at 512 × 32³, +29 % at 8 × 128³.
  - *Right-hand side three ways* (jobs 614145 and 614149): the numbers
    now in `CODE.md`, "`map_blocks!` computes at every own point".
  - *Weak scaling, Trillium* (four nodes, job 2939500, `bench/mpi.jl`,
    run with `--queue compute`, since SimLaunch chose `debug`, which
    allows four nodes 15 minutes): efficiency at 32 ranks of 8 threads
    against one rank, two-level mesh, `rhs` 0.67 at `N = 16` (3.06 →
    4.60 ms) and 0.76 at 32, `fill_ghosts` 0.59 and 0.63; uniform `rhs`
    0.75. M7's table on `main` (step 7, Symmetry under HPC-X) had 0.54
    and 0.68 for `rhs`, 0.45 and 0.62 for the fill: another machine, so
    not a comparison of the code, but the closed fill scales as the
    half-open one did, its loss again in the step from one rank to two.
  - *The suite on CUDA* (one H200, job 614153): every group passes but
    the device group's `D == 2 && @test rd == rh` in "ghosts across a
    glue and stage A run on the device", Float32, twice — the assertion
    that fails on `main` too (`gpu_tests.jl:1197` there). Not new;
    unexplained.
  - *`mpi_device_tests` on Fir*: Float64 at four ranks
    segfaulted once (job 6389475, node fc10207, staged in rank 0 and
    direct in rank 1; Float32 and two and three ranks pass). The
    half-open baseline passes on Fir, the same test and three
    harness-style launches pass on fc10209 and fc10508, and the CPU
    backend at four ranks under `--check-bounds=yes` is clean; both
    codes are queued pinned to fc10207 to tell the node from the code.
    *Closed (2026-11-27): the node, not the code.* Both jobs pinned to
    fc10207 ran, each `mpi_device_tests` in Float64, staged: the
    finished branch (study m22-step9-mpi-gpu, 88c9425; job 6421789) and
    the half-open baseline 02bf9d1 (study m22-step9-mpi-gpu-base; job
    6421807) alike segfaulted in the harness at ranks "2 3 4", at -n 3
    in rank 2 (signal 11); "4" alone passed (35 and 34 tests) and the
    workload by hand at four ranks completed (111 lines) for both. The
    baseline, which passes on every other node, fails on fc10207 as the
    new code does, and the failing rank count moves from run to run, so
    it is a fault of that node, a GPU or its memory. Float64
    `mpi_device_tests` at 2, 3 and 4 ranks on four H100s stands as
    passing on the finished branch (fc10508, job 6416795: 95 tests).
    Whether to report the node to the Alliance is Erik's.
- *The device regrid's bitwise claim (2026-11-26).* "Ghosts across a
  glue and stage A run on the device" asserted `rd == rh`, the 2D
  regrid on the device bit for bit the host's; on CUDA it failed for
  Float32, on `main` too (`gpu_tests.jl:1197` there), and showed in step
  9's CUDA suite because the testset was no longer pending. The review's
  experiment (Symmetry H200, job 614429, CUDA.jl 6.4.2) regridded in
  Float32 on both and in Float64 on the host: 951 of 9,072 entries
  differ, by at most 2 ulps (1.19e−7), and the device and the host are
  each at most 2.60 ulps from the Float64 regrid. Both round the same
  sums correctly; CUDA contracts the prolongation's multiply-adds and
  the CPU does not. The assertion asked for more than the code
  promises, and now compares within `gputol(T)` of the maximum, as the
  same testset compares the fill.
- *Steps 10e and 10f, the fallback taken out again (2026-11-27).* The
  review's probe found what step 10d's table hid: with the centre as
  anchor a position is `centre + k·h` in one rounding, so its error is an
  ulp of the centre, not of the point. `[0.1, 5.1]`'s low edge came out
  0.09999999999999953, 34 ulps of 0.1; `[1e-6, 100]`'s 9.99999993922529e-7,
  a relative 6e-9. 10d's own table was mixed besides: the half against
  the full box was worse than the low corner's for `c = 0.3` (11 of 25
  nodes apart against none). Erik, on the review's report: "julia has a
  function `range` (or `LinRange`?) which hits both interval boundaries
  exactly. i think the idea is to use essentially linear interpolation
  between two values (the boundary coordinates), with weights that are
  guaranteed to vanish and the respective boundary. can we use this?
  would this remain efficient? if so, use it. if not, let's go back to
  the low corner as you recommend." Measured by the review (`scratchpad/
  dd_positions.jl`, `lerp2.jl`; 3,000 random boxes per type, Float64 and
  Float32):
  - *`LinRange`'s lerp*, `(1 − j/n)·lo + (j/n)·hi`: both edges exact, but
    not antisymmetric on a centred box (2,935 of 3,000), a half unequal to
    its box (2,978), 35 % of off-zero points not the correctly rounded
    value (422,183 of 1,210,166 in Float64), a division a coordinate.
  - *Erik's symmetric weighted forms* (his proposal of 2026-11-27),
    `((n − j)/n)·lo + (j/n)·hi` and `(jmax − j)/n·lo + (j − jmin)/n·hi`,
    the same arithmetic: antisymmetric on a centred box and exact at
    both edges, as he said; but a half differs from its box in 2,956 of
    3,000 boxes (62 % of the half's points), 60 % of points are not the
    correctly rounded value, two divisions a coordinate, and contracted
    to an `fma` by a back end it loses antisymmetry in 2,973 of 3,000.
  - *The twice-precision step*, as `range` forms its elements: the
    spacing a pair `(h, δ)`, the reference at zero (10b's test) or the low
    corner, a TwoSum at the end. Both edges exact in every box,
    antisymmetric in every centred box, a half's step equal to its box's
    in every box, correctly rounded but for one point in 5 (Float64) and
    3 (Float32) centred boxes and 25 and 16 off-zero ones; about four
    operations a coordinate on zero and a dozen off it, no division.
    Step 10e began it on `eschnett-claude/m22-step-10e-range`: an
    `isbits` `PositionReference` in `block_lows`, so that no call to
    `nodeposition` changes (the review's choice among three options, the
    other two a seventh argument in every port or the low corner); it
    needed a change in TreeGRRMHD's typed `point_x` and a formula proof
    against `fma` contraction on a device (CUDA contracts). Parked there,
    unfinished and unmerged.
  Erik, on the weighted forms and the twice-precision design: "this is
  getting complicated. should we just get back to your original
  recommendation?"; the review's recommendation was yes, and on its
  summary of what that means — positions from zero where zero is on the
  grid, else from the low corner; step 10d's fallback removed; the
  twice-precision work parked unmerged; this record; CODE.md with twice
  precision under open questions and the centred box's edge limit stated
  — he answered "make it so". Step 10f does that: 10b's two cases, one
  `fma`, `block_lows` plain numbers, no port change. Its tests state
  what holds: on zero exact multiples of `h`, antisymmetry and the
  reduced domains equal to the box bit for bit; a centred box's edges
  exact negatives within an ulp of the extents (6.6 % and 6.0 % off, over
  10b's sweep); off zero the low edge exact, the high within two ulps,
  every node of `[1e-6, 100]` within two ulps of itself; no dependence on
  the face kinds, which TreeIOHDF5's reload test now states (1165
  tests). GH's acceptance is back: the quadrant against the box after
  16 steps at `h = 5/48`, `4.97e−14`, the bitant `4.62e−14`. Every port's
  suite passes with its 10b counts. The suite: 201,327 tests at eight
  threads and 201,275 at one; Metal `gpu_tests` 2718.
- *Step 10d, the anchor's fallback (2026-11-27).* Step 10b had left
  open where positions are anchored when zero is not on a patch's grid,
  the low corner as before, with Erik's own suggestion beside it. Erik
  chose: "centre and symmetry face, unless there are disadvantages you
  found that i haven't seen yet"; the review found none beyond its
  table. Built per patch and dimension: zero first, then a symmetry
  face (reflecting, or the seam's; the lower of two), then the centre,
  `(T(lo) + T(hi))/2`. Measured on `[c − 1, c + 1]`, 48 cells, against
  the low corner (old in brackets): mirror pairs about the centre that
  differ, 15 (22) of 24 for `c = 0.3`, 15 (22) for 1/3, 9 (24) for 0.1,
  12 (24) for 0.3 in `Float32`, at most an ulp; edges off their
  extents, `c = 0.1` and the `Float32` case one ulp at the low edge
  (old: one at the high edge), the others none; the half `[c, c + 1]`
  reflecting at `c` against the full box, 11 (0), 14 (20), 9 (20) and 9
  (25) of 25 nodes apart, at most 2 ulps. A reflecting high face only
  anchors at `hi` (21 of 24 pairs apart, edges 1, 0); both reflecting
  at `lo` (22, edges 0, 1). For `c = 0.3` the low corner had happened to
  agree with the half on every node, and the centre does not: the
  centre is `(T(c − 1) + T(c + 1))/2`, which is not `T(0.3)`. Where the
  centre is the face's number and the spacings agree (`c = 0.75`,
  `L = 5/2`) the half is the full box's upper half bit for bit. Of four
  centre expressions, `T(lo) + (T(hi) − T(lo))/2` recovers a decimal
  centre in 58 % of random boxes and `(T(lo) + T(hi))/2` in 48 %; the
  latter is kept for its symmetry in the extents. Edge sweep over
  55,200 boxes (five `c`, 368 `L`, the tests' roots and `N`): an edge
  one ulp off in 15.1 % (`Float64`) and 16.8 % (`Float32`), never more,
  against the low corner's high edge off in 24.5 % and 25.8 %, by up to
  two ulps. What moved in the suite: four testsets that formed positions
  or the domain's face from the low corner, and the node test's oracle
  (the commit lists them). TreeIOHDF5 stores the extents, the faces and
  the seam, and a reload derives the same anchor (a new testset there,
  1163 tests against 1143). Every port's suite passes against the step
  with its 10b counts: no port asserts bits or digests of an off-zero
  domain. The suite: 201,236 tests at eight threads, 201,184 at one;
  Metal `gpu_tests` 2718.
- *Step 10c, a point on a coarse-fine face (2026-11-27).* The review's
  finding: step 9's mirror test of `interpolate!` had left out the
  points on a coarse-fine face, because `locate_point`'s half-open rule
  read such a point from the fine block where the fine block lay above
  it and from the coarse one where it lay below, so a point and its
  image were read by interpolants of different levels. The review's
  decision, unconfirmed by Erik: location follows rule 1, a point on a
  face, edge or corner that leaves of two levels share is read from the
  finest leaf holding it in its closed box; among leaves of one level
  the half-open rule stays, since their copies are one number after a
  fill. No reason to keep the half-open rule at a coarse-fine face
  turned up: the fine copy is the primary and the coarse one its
  restriction, the choice is a property of the tree and so the same on
  every rank, and the extra work is at most `2^D − 1` binary searches
  for a point exactly on a face. Moved in the suite, at 8 threads and
  at 1 alike: the position test that a node on a face lands in the
  block above it (12 failures, on the nodes of coarse-fine faces),
  whose oracle now says the rule, and the element test that a query at
  a node reproduces it (`D = 2`, `P = 4`: a node on a lower face with a
  finer block below is now read there, 5.3 × 10⁻⁷ off against `8 eps`),
  which now leaves such nodes out as it left the upper face's; the
  Metal device suite passed unchanged (2718). The mirror test takes the points on `x₁ = 1` and `3`
  back, for vertex, face and cell sets in `D = 1–3`; the distributed
  interpolation tests, whose points include every leaf's lower corner
  on a refined mesh, agree with serial as before. The same step
  reordered `CODE.md`'s "Closed blocks" (model first, the three
  paragraphs on a state's copies merged into "Copies in a state") and
  dropped from its "Why" the present-tense ownership work-arounds: the
  `GroupKey` fields `low` (symmetric walls), `top` (the appendix of a
  set interpolated across a glue) and `shift` (the half turn's seam
  slab), and the measured asymmetries, 4.7 × 10⁻⁵ in
  `test/walls_tests.jl` and 1.1 × 10⁻² in TreeGRRMHD's refined closed
  box, which are recorded here. Of the ports only
  TreeGeneralizedHarmonic (its horizon finder) and TreeWaveOLDG call
  `interpolate!`; both suites pass against the step unchanged, 6349 and
  10410 (1 broken, as before), and GH's printed numbers differ from
  step 10b's in timings only.
  - *Confirmed by Erik (2026-11-27)*: a point on a coarse-fine face read
    from the finest leaf. On "Step 10c": "yes".
- *Step 10b, positions anchored at zero (2026-11-26).* TreeGeneralized-
  Harmonic's quadrant against its box drifted to `1e−8` at `h = 5/48`,
  the quadrant's corner (0) not the box's (−5/2) putting the same point
  an ulp apart. Erik asked whether the patch's centre, or a symmetry
  face, could be the anchor; the review answered that exactness exists
  only for an anchor at zero and proposed anchoring at zero where zero
  is on the patch's grid, else at the low corner; Erik: "yes, design and
  add this." The review's decisions on the plan, unconfirmed by Erik:
  the low corner as the fallback (his centre fallback is an open
  question in `CODE.md`, with its table), no anchor at a zero that is a
  cell centre only, `locate_leaf` following the anchor, and element
  nodes' antisymmetry a conditional claim, which holds (their offsets
  mirror exactly for `P = 1…8` in `Float64` and `Float32`). The edges
  of a zero anchor were swept: 724 of 11,040 `Float64` boxes and 666 in
  `Float32` have an edge one ulp off its extent, none more, all
  antisymmetric. No base is assumed non-negative anywhere: every use of
  `block_base(s)` and of the kernels' `bases` adds it to an index before
  `nodeposition`, and the one `÷` near it (the element stencil's
  `(first − G − 1) ÷ n`) does not involve the base.
- *PrecompileTools (2026-11-26).* Asked about "PrecompileTools as a
  dependency", Erik answered "yes, fine": step 9's last commit, the
  precompile workload, came onto the step-10 branch as it was, and
  PrecompileTools is a hard dependency.
- *Step 10, the downstreams (2026-11-26).* Every downstream ported on a
  branch of a scratch clone against this checkout (version 0.3.0, so
  that `[compat] "0.3"` resolves), each suite against its base commit on
  registered 0.2.12; the per-repository record is in each one's history
  and commit messages. What it found here:
  - *The stale secondaries.* TreeWave's sine wave, measured from the
    state RK4 returned, lost its order at `p = 2` (L2 rate 0.54, L∞ 1.57
    at every `N`). The review's probe located it: only the coarse
    secondary of a coarse-fine face point drifts, by π/2 in 1D and 2.7
    in 2D after a quarter period, independent of `N`, and at `t = 0` it
    is the fine primary's `du` that is off (−59.08 against −39.48
    exact, a second difference of `1.5 φ″` across a linear ghost). The
    drift is the difference of the two stencils at one point, integrated
    without feedback. Drift orders over `N = 8, 16, 32`, 1D/2D: 0.0/0.0
    at `p = 2` (1.568, 1.571, 1.571 in 1D), 2.0/2.0 at `p = 4`
    (0.0257, 0.00648, 0.00162), 2.0/2.0 at `p = 6` (0.0130, 0.00323,
    0.000808); the unified state's L2 rates 0.97, 1.92, 1.98 in 1D.
    Raw against unified on one adaptive case (the 2D sine wave, BS3,
    tolerances `1e-4` and `1e-6`, `dtmax = h/2`): 46 and 61 steps
    accepted, none rejected, raw or unified or kept unified. The price
    of never letting the copies part, one `unify!` against one
    right-hand side on the laptop (the sine wave's 28 blocks, `N = 16`,
    2D; a nested 3D mesh of 498 blocks, `N = 8`): 0.24 and 0.12 of a
    right-hand side at one thread, 0.18 and 0.11 at eight, so
    `unify!(du)` in every evaluation of RK4 costs 11–24 % and a
    per-step callback 3–6 % (with BS3 the callback also costs an
    evaluation a step, 246 against 186 in all); both keep the state
    unified to rounding at every step end (2.4e-16, and 0). The
    migration note and "Copies in a state" in `CODE.md` say what
    reads a raw state; which way to go is open, for Erik.
  - *Stage W wrote reflecting faces.* `CellBoundary(g; wall =
    :prescribed)` wrote the wall plane of a reflecting or outflow face
    as well as the outer ones (found by the TreeBSSN and TreeWaveGR
    ports, whose octants took the Dirichlet data on their mirror
    planes): `wall_regions!` asked only whether a block had a neighbour
    across. It now asks the face kind too, as `boundary_region` does.
  - *Dirichlet hooks.* A downstream hook that was Dirichlet must now say
    `wall = :prescribed`, or its wall plane is evolved: TreeWave's
    closed ball lost its condition on the sphere in the first port, and
    its energy rose once by 7 % between `t = 130` and 140; prescribed,
    its history to `t = 640` follows M20's (the same three rises of at
    most 0.1 %, at `t = 470`, 500, 530, from the same physical data).
    TreeBSSN keeps its walls evolved: prescribed, its Kerr–Schild rate
    fell from 3.70 to 3.52 against an asserted 3.7 (3.75 on 0.2.12), at
    smaller errors. TreeWaveGR too: its holes at `v = 0.6` converge at
    2.54 evolved and 2.44 prescribed against an asserted 2.5 (2.66 on
    0.2.12).
  - *Erik's decision on the stale copies (2026-11-27).* On "Callers
    unifying before they read is the most efficient": "make it so".
    TreeAMR never unifies a state by itself: a reader that reads a raw
    state unifies it first, and neither `unify!(du)` in every right-hand
    side nor a per-step callback is added. The three options' costs
    above are the reason; the migration note's "Settle a state before
    reading it" is the rule.
- *Step 11, the releases (2026-11-27 and 28).* `m22` merged into `main`
  (eschnett/TreeAMR.jl#54) and TreeAMR 0.3.0 registered on 2026-11-27
  (JuliaRegistries/General#178047), TreeIOHDF5 0.2.0
  (eschnett/TreeIOHDF5.jl#16) with it, an API break for every
  downstream. The ports merged on 2026-11-28: eschnett/TreeWave.jl#15,
  eschnett/TreeHydro.jl#16, eschnett/TreeGRRMHD.jl#22,
  eschnett/TreeGeneralizedHarmonic.jl#39, eschnett/TreeWaveGR.jl#3,
  eschnett/TreeWaveOLDG.jl#27 and eschnett/TreeMultiPatch.jl#2. M21
  resumed on 0.3.0 the next day. Two items stay open, marked in
  `CODE.md`: the vertex convergence table of step 3, which awaits Erik's
  review, and step 9a, whether stage 0 merges into phase 1.
- *Every stored state unified (2026-12-01).* Erik decided that every
  state an application stores is unified at all times, every copy of a
  shared point holding the value the fill would give it, which replaces
  his decision of 2026-11-27 above ("Callers unifying before they read is
  the most efficient") and the migration note's "Settle a state before
  reading it". The evidence came from TreeGeneralizedHarmonic the same
  day: its `evolve!` on the thirteen-patch ball recorded copies nobody had
  settled, a reader that forgot; and on a refined brick with a black hole
  the copies of `du` at a coarse-fine face differ by the size of `du`
  itself (2.9e3 in the damping layer, 1.4e-2 far from the hole), so every
  raw read of `u` — an L∞, a validity row, a limiter, a checkpoint — saw
  coarse copies drifted by the coarse grid's truncation error. The rule
  is kept by construction: every right-hand side ends with `unify!(du,
  …)` (at a prescribed wall after writing the hook's time derivative
  there), every other writer unifies after it writes, and a
  zero-tolerance check after every step in the tests. The earlier reason,
  the cost per step, does not hold against a real right-hand side: the
  11–24 % of step 10 was measured against TreeAMR's test Laplacian, a
  kernel cheaper than the fill, and TreeGeneralizedHarmonic measured
  `unify!(du)` against one fill and its kernel at four threads at 1.8 %
  (ball, `N = 8`: 1.2 against 68 ms), 3.3 % (ball, `N = 16`: 6.6 against
  201 ms) and 2.0 % (refined brick: 0.6 against 29.5 ms); and a
  convention that nothing enforces had failed. TreeAMR's own numbers,
  with `bench/stepping.jl`'s new `TREEAMR_BENCH_UNIFY` mode, are in
  `CODE.md` ("Copies in a state"): 2–10 % of the test Laplacian's
  right-hand side, the largest on a brick with 20 variables. What
  TreeAMR changed with it:
  - `isunified` and `unified_deviation`, the read-only check, which saves
    the face planes `unify!` writes into buffers kept with the set,
    unifies in place, compares and restores, so that a production run on
    a device can check every chunk without a second state vector. A
    comparing variant of every stage's kernels (A, P, the axis, 0 and
    their messages) was the alternative; the planes are everything
    `unify!` can write, so saving them gives `isequal`'s answer exactly
    at a fraction of the work.
  - `adapt_to_initial_data!` ends with a fill of the final mesh with the
    hook. `regrid!` does not unify: it holds no schedule of the new mesh,
    and building one inside it would double the most expensive part of a
    regrid, while a `UnifySchedule` alone would restrict along a
    cell-like dimension by the exact average rather than the operators'
    and could not write a prescribed wall; its recipe's fill does it.
    Measured on the way: a vertex-centered set refined on a periodic
    brick (1D–3D) is already unified straight after `regrid!`, the fill
    before the transfer and the kept-over-created pass making every copy
    one number.
  - The exactness argument holds where every copy of a point is one
    value. Writing the zero-tolerance test found the one place it does
    not: along a cell-like dimension at a coarse-fine face a coarse copy
    is the restriction of fine values, and `R(u + dt k)` rounds
    differently from `R(u) + dt R(k)`, so a face-centered set stays
    unified to rounding only (0.4–0.7 ulp of `u` over 40 RK4 steps).
  - Every right-hand side in `test/` and `bench/` ends with `unify!`,
    their initial data are unified after `gather!`, and the settling
    before reads is gone or a check; the workloads print `unified true`
    after their steps, serially, over threads and over two and three MPI
    ranks. Numbers that read the raw state changed where copies used to
    drift (the workloads' `state`, `l2` and `linf` lines of the cases
    with coarse-fine faces, walls or seams; the travelling pulse's worst
    error, now read from a unified state).
  - *Stage P at an interpolated glue.* TreeGeneralizedHarmonic found that
    `unify!` was not idempotent on a thirteen-patch ball reduced by a
    mirror (a set interpolated across its glues, odd components on the
    `z = 0` plane where it meets a glued face halved by every `unify!`:
    1.69e-23, 8.47e-24, 4.24e-24, …), which the zero-tolerance rule cannot
    live with. Across such a glue every patch keeps a primary of its own,
    but stage P took its primaries with `acrossglue = true` and projected
    only the lowest patch's copy; stage A then averaged that zero with the
    other patches' unprojected copies. A fill had the same flaw. Stage P
    now takes the primary bits stage 0's search decides with `acrossglue
    = !interpolated`. Reproduced on the kinked strip under a mirror, given
    as a reflecting face and patch by patch: before, random data kept 1.09
    after a second `unify!` and an odd variable 2.18 on the plane after a
    fill; after, both are idempotent and the odd variable zero.

### M23 — Lagrange on sets interpolated across a glue

- **M23 — Lagrange on sets interpolated across a glue.** *(Asked for on
  2026-11-30, from TreeGeneralizedHarmonic's work on black holes in the
  thirteen-patch ball's cube, and done that day in TreeAMR.)* Erik
  decided on 2026-11-29 that orbiting black holes go on the
  thirteen-patch ball, and TreeAMR 0.3.1 (M21) and TreeMultiPatch 0.1.1
  were released for it on 2026-11-30. On TreeGeneralizedHarmonic's
  branch `eschnett-claude/hole-in-cube` everything for a hole in the
  cube ran except its horizon finder, fitted targets and ADM provider,
  which call `interpolate(fs, pts, Lagrange(q + 2); derivs, exclude,
  atlas)` on a set built with `glue = :interpolate` and `G = q/2 + 1`,
  and which `check_interpolation` refused on any forest of patches. The
  record of the change:

  - *What changed.* The refusal (`copiesacrosskink`), now only for a set
    that copies across a kinked glue, with a message naming `glue =
    :interpolate`; nothing else. The located path, M21's fold in the
    location kernel (`patch_fold`) and the chain rule at the folded
    point, and the routed paths over ranks (`interpolate_routed!`, and
    `interpolate_distributed!` for plain positions on a brick) were
    already basis-agnostic and read the working array with the ghosts
    the fill left.
  - *The tests* (`test/glue_lagrange_tests.jl`, one testset in each of
    `symmetry_tests.jl` and `interpolate_exchange_tests.jl`), and the
    `chart_jacobian` the kinked torus and the test balls lacked. The
    rates are in [CODE.md](CODE.md#interpolation-on-element-sets-and-patches).
    One finding: on the kinked strip the reduced and the full layout
    first differed by `2 × 10⁻⁶` at one test point, `y = −0.75`, which
    lies on a stored node; an even-`n` stencil switches at a node, and the
    image of the full strip's stencil there is not the reduced strip's,
    so the derivatives along the plane's normal are each side's own. The
    test's points were moved off the nodes, and CODE.md says so.
  - *Not done:* the release (proposed as 0.3.2), TreeIOHDF5's
    `[compat]` list, and TreeGeneralizedHarmonic's use.

### M24 — Variables as tensor components

- **M24 — Variables as tensor components.** *(Proposed and implemented
  on 2026-12-04, on eschnett/TreeAMR.jl#66, as one step; how the design
  came about and Erik's decisions are under
  [Domain and boundaries](#domain-and-boundaries).)* The record:

  - *The internal form, refined while planning.* The design said every
    table would be built from the action of each map on a set's
    variables. Reading the table builders showed they compose the
    columns from the generators' actions — the mirror of each axis or
    label, the quarter turn, the half turn — and that stage P's
    projection of a wall plane, `(1 + σ)/2` per mirrored dimension,
    needs each mirror's sign by itself, which the action of a composed
    map does not give. So components compile into `parity`, `rotation`
    and `halfturn`, exactly as a keyword declaration gives them, and the
    builders and kernels did not change; `variable_action`, for any
    signed permutation, derives the generators' and is kept for a glue's
    transition (AMR-16). CODE.md says so.
  - *What changed.* `src/tensors.jl` (`SignedPerm`, `TensorField` and its
    components, `act`, `variable_action`, `multiindex_action`,
    `fold_map`, `derived_declarations`); `FieldSet`'s `components` and
    field of that name; `RotationPair`'s check of its partner's
    components; `actionhash` in the layout hashes of `GhostSchedule`,
    `UnifySchedule`, `regrid!` and both `interpolate` paths; and
    `interpolate!`'s derivative signs on a brick and the chain rule's
    permutation on patches, each now one action of the fold's map,
    `fold_axes` gone. Two comments that still described mirror state 2
    as M10's derived upper wall row now say stage P.
  - *An asymmetric set under a quarter turn* derives its rotation as
    `±v`, variable `v` of its partner, since its own components do not
    say which set the partner is; `RotationPair` then requires the
    partner's variable `v` to be the image. A partner in another order
    is refused rather than reordered, since the derived map is stored
    when the set is built.
  - *What a component-declared set stores that a keyword set often does
    not.* Its parity is derived for every axis, also on a forest without
    a mirror, where keyword sets usually give none, so its factor table
    differs from such a set's in columns no transfer reads; the tests
    compare against keyword declarations that give the parities too.
  - *The tests* (`test/tensor_tests.jl`, 1224 in 24 s on the laptop).
    The old brick signs and the old patch permutation, written out in
    the test, agree with `multiindex_action ∘ fold_map` for every mirror
    pattern, turn and multi-index up to order three in `D = 1, 2, 3`.
    Six declarations in the downstreams' shapes — TreeHydro's state and
    its fluxes `F^{ed}`, TreeGeneralizedHarmonic's `h_ab` and `Φ_iab`,
    TreeGRRMHD's `A_i` and `B_jk` — on seven symmetric forests have the
    tables of the keywords written as the downstreams write theirs, bit
    for bit. The planned "reduced ball" for the derivatives became the
    brick's mirrors and turns and one patch glued to itself by a turn,
    which run the same code at a fraction of the cost. The fifteen files
    the change touches pass unchanged (50799 tests, 13 min).
  - *What it costs to compile.* The serial `test/mpi_workload.jl`, with
    `--trace-compile-timing` in three alternating rounds on the laptop
    (Apple M3 Pro, Julia 1.13): 82.6, 82.8 and 83.0 s with 1737 roots
    against `main`, 86.9, 84.1 and 81.8 s with 1746 against M24, within
    the laptop's noise. The nine new roots are on the host — the
    `string` of the layouts the ranks now compare with the action in
    them, and `SignedPerm`'s constructor — and no kernel compiles
    anything new. The workload prints the same, but for the tag of the
    chart-point line, `logical` before the rename of
    [Domain and boundaries](#domain-and-boundaries). The docs build,
    doctests included, passes.
  - *The checks before the release*, on the merge of `main` (0.3.5) into
    the branch: the local run (436 s) and Metal's `gpu_tests` (1037
    tests, 373 s) on the laptop; the gate, its CPU half on Symmetry
    (bounds 400 s, threads 396 s, MPI 438 s) and its device half on
    Trillium's H100s, since Symmetry's H200s were taken (375, 389 and
    169 s); TreeWave's suite and TreeHydro's (12716 tests) on Symmetry;
    and TreeIOHDF5's on Trillium (1250 tests). TreeIOHDF5's suite run
    first on Symmetry, whose site Julia is 1.14.0-beta2, failed 4 tests
    for a reason of its own: 1.14 prints `MultiFloat{Float32, 2}` by
    its alias, `Float32x2`, and TreeIOHDF5 names a limb type in a file
    and matches it on load by the printed name; on Julia 1.13, the
    floor and CI's version, it passes.
  - *The release*: merged as eschnett/TreeAMR.jl#66 and released as
    0.3.6 on 2026-12-06; TreeIOHDF5 needs a compat-only release that
    accepts it.
  - *Left out, for later*: the chart basis, a field's components across
    sets beyond a `RotationPair`, and anything a glue does to components
    (TreeGRRMHD's AMR-16 and AMR-17); variable names in `show` and in
    checkpoints; porting the downstreams to `components`.

### M25 — Chart components across sets and glues

- **M25 — Chart components across sets and glues.** *(Proposed on
  2026-12-07, on eschnett/TreeAMR.jl#67; how the design came about and
  Erik's decisions are under [Domain and boundaries](#domain-and-boundaries).
  Built as one pull request in steps, from a plan of the pull request
  that Erik reviewed before any code.)* The record:

  - *The plan, revised for one table layout.* The plan first kept
    today's tables for Cartesian sets and put a chart set's tables in
    the schedule that fills it. Asked which design was cleaner, ignoring
    the code, Erik chose one layout for every set: the forest's
    catalogue of map pairs, tables owned by the set or the pair (later
    the group) that they describe, and schedules storing only a
    catalogue index. Its first step is a refactor of today's sets, bit
    for bit, before any chart set exists; the rest builds on it.
  - *Step 1, one table layout.* `src/maps.jl` (`MapPair`,
    `map_catalogue`, `MapTables`, `cartesian_column`); `keyword_tables`
    and `set_turns` in place of `parityfactors` and `seamtables`;
    `FieldSet`'s `factors` and `rotvars` became `tables`, a
    `RotationPair`'s four tables two `MapTables` with members numbered
    across the pair; `TransferGroup.factorcol` became `mapcol`, formed
    by `key_mappair`, so that the five copies of `mirror column + 3^D·r`
    (the schedule, `UnifySchedule`, the kept pass, the glue's fold,
    `interpolate!`'s fold) and the variable column `orientation + 1` are
    gone; the source of a turned transfer is the member its column names
    in a tuple of arrays, not `isodd(orientation) ? altsrc : src`; stage
    A's and the axis's members carry a column (`mc`, `Int32`) for the
    `Int8` turn; the glue's fold is one column; `interpolate!`'s fold
    looks its column up by mirrors and turns (`fold_tables`). A pack
    carries its column and runs unscaled, its unpack applies the factor,
    as before.
  - *Two rules found while building it.* A transfer multiplies by its
    column's factor only where the map changes the Cartesian axes or
    projects (`scaled`), as the old `factorcol` was nonzero only for a
    mirror or a turn: a glue's turn of the chart axes alone copies, and
    multiplying by one there would have turned `−0` into `+0`. And a
    Cartesian map is decomposed as turns after mirrors with no mirror in
    the turn's plane: three quarter turns are also one turn after the
    plane's two mirrors, which the first version took, and a vector on a
    quadrant diverged across the seam (rate −38) until it was excluded.
  - *What the catalogue holds.* One entry without symmetries, 64 for
    mirrors in three dimensions, 12 for a quarter turn with a mirror, 8
    for a half turn with one, 48 on the seven-patch ball, all of whose
    Cartesian parts are the identity. An asymmetric set alone across a
    seam has columns that name no member of its own, which the launch
    refuses; the fill refuses such a set earlier, and one test that
    launched every group of one directly now skips those groups.
  - *Tests.* The assertions on table sizes and columns
    (`rotate_tests`, `halfturn_tests`, `seam_tests`, `reflect_tests`,
    `patch_tests`, `tensor_tests`, the seam and exchange helpers) name a
    map through `test/helpers/tables.jl` rather than a column number;
    `tensor_tests` gained the catalogue's own test. At the gate tier on
    the laptop the seam, half-turn, mirror and symmetry files passed
    (3699 tests) and seventeen fill-related files (130683, and the two
    that errored, in the test above, once it skipped those groups), and
    the local run passed (the quick tier in 288 s), and so did the docs
    build, doctests included, and Metal's `gpu_tests` on the device only
    (1037 tests in Float32, 378 s, as before).
  - *What it costs to compile.* The serial `test/mpi_workload.jl` under
    `--trace-compile-timing`, three alternating rounds on the laptop:
    85.6, 86.5 and 94.0 s with 1751 roots against the branch, 90.4,
    100.0 and 83.6 s with 1748 against `main`, within the laptop's
    noise. The new roots are on the host — the column functions with the
    catalogue in their closures, `turn_and_mirrors`' tuples — and no
    kernel compiles anything new. The workload's output is `main`'s,
    every line, the sums included.
  - *Step 2, the chart basis.* `TensorField`'s `basis` holds one basis
    per index, `:cartesian` or `:chart`, from a symbol or a tuple, and an
    index symmetry across two bases is refused; `act` takes a map pair,
    its chart part on chart indices and its Cartesian part on the
    others. A set with a chart index is declared by components alone, its
    `parity`, `rotation` and `halfturn` `nothing`, and its tables come
    from the components (`component_tables`): each entry's action on
    them, the member that holds the images, and the projection's factor
    per wall. A `RotationPair` of chart sets is built the same way, with
    the pair as members. `actionhash` takes a chart set's components with
    their bases; `interpolate` of a chart set on a forest of patches is
    refused; a chart set's seam axis is always projected, which leaves a
    point the turn does not change as it is.
  - *The projection made exact, and the catalogue smaller.* A projection
    became one label per chart dimension, `proj`, in place of two masks,
    which could not say which label went with which dimension when two
    walls of a patch are projected at once. And the first comparison of
    a chart set's tables with the Cartesian set's on a brick differed in
    columns that both mirror and project one wall, which the two builders
    filled differently and no transfer applies, since a transfer either
    mirrors a wall or projects on it. The catalogue now leaves them out:
    27 entries for three mirrors, the `3^D` mirror states of the old
    table, 10 for a quarter turn with a mirror, 6 for a half turn with
    one.
  - *Tests* (`tensor_tests.jl`): a map pair's action on a chart one-form,
    a Cartesian vector and `FS_{ia}` across a glue that exchanges and
    reverses axes, a patch's mirror whose label is not its dimension, and
    a turned entry; the refusals; on every symmetric brick a chart set's
    tables are the Cartesian set's and its fill and `unify!` agree bit
    for bit; on a patch whose wall normal to `y` has label `x`, a chart
    one-form flips its `y` component and fills as the Cartesian vector
    on the brick with a wall normal to `y`, bit for bit; a `RotationPair`
    of chart face sets has the Cartesian pair's tables. Twenty
    fill-related files pass at the gate tier on the laptop (133570
    tests), and so do the local run (quick tier 272 s) and the docs
    build.
  - *Step 3, `SetGroup`.* The type, with its sets and the tables of
    each member over the members; the checks of what members share
    (forest, element type, backend, element order, `glue`), of the
    declaration (components, each held once), of closure
    (`check_group_closed`, over every catalogue column, which the
    catalogue's closure under composition makes the same as over the
    generators) and of the layouts (`check_group_layout`).
    `check_glue_layout` became one function over a group's members, a
    set alone being a group of one that reads itself, so that the rule
    is written once; its message for a set alone now names the group as
    the way. `GhostSchedule(group, ops)` builds one schedule per member,
    leaving the glue layout to the group and taking the group's
    `actionhash` with the member's number; a patch corner stays the
    member's own question. A `RotationPair` holds the group of its two
    sets, `a`, `b` and their tables read through it, its constructor and
    messages unchanged. The fill of a group is step 4.
  - *The direction of the axis map.* The layout check reads a glue's
    axis map in the direction of the tables' `index_action`, so that the
    member it names and the axis it compares agree. In two dimensions a
    glue's permutation is its own inverse and cannot tell the directions
    apart; a test on the three-dimensional cyclic layouts can, and its
    first form could not: edge sets staggered by a cyclic shift of the
    axes commute with a cyclic glue and are consistent either way. A
    transposition of the staggers is consistent only for a check read
    backwards (`τ c τ = c⁻¹`), and the identity only for one read the
    right way, so the test asserts both.
  - *Tests* (`test/group_tests.jl`, new, in the quick tier): across the
    swapped glue the x- and y-edge sets of a chart one-form read each
    other with a sign, the x-edge set alone has no member there and its
    schedule is refused naming the group, the group's schedules build,
    and a cell-centered one-form turns into itself alone; every refusal
    of the constructor with its reason; a `RotationPair` and the
    `SetGroup` of its two sets declared by components have the same
    tables, in two and three dimensions; the cyclic glues above.
    At the gate tier on the laptop the group, tensor, patch, symmetry,
    seam, half-turn, glue and unify files pass (9126 tests), and so do
    the local run (quick tier 244 s) and the docs build. No kernel or
    launch path changed.
  - *Step 4, the group fill.* `exchange_group!` is the pair's fill for
    any number of members, with what the pair skipped added (stage A,
    the axis, the glue stage), and the pair's fill and `unify!` run
    through it; `unify!`, `isunified` and `unified_deviation` take a
    group, and `UnifySchedule(group)` builds one schedule per member.
  - *Stage A had not read the chart map.* Step 2 made a chart set with
    `glue = :interpolate` possible, and stage A read its copy of `A_1`
    across a glue that exchanges axes as the patch across's `A_1`: its
    members' columns were the turn's Cartesian column alone. `glue_copies`
    now composes the glues' chart maps along its way, in the form a
    schedule's key holds, and a member is read through the column of
    the pair. With the chart map left out again, the tests of stage A
    fail on every layout of `PATCH_LAYOUTS`.
  - *Stage A joint over the members, in one plan.* A copy of a group
    member's point across a kinked glue may lie in another member, which
    `glue_copies` had dropped as no point of the set. It keeps every
    image now (for a set alone the layout check makes that change
    nothing), and the member holding one is the one the group's tables
    name. Run member by member, stage A would have exchanged its values
    in one round per member, whose messages between two ranks carry
    another member's copies, so the plan is the group's, built from all
    the members' layouts and kept with the group by forest generation,
    one round keyed by the target's member and the sender's; a member's
    schedule only marks that it has one. For one means buffer, the
    members of a group hold as many variables each, which closure gives
    wherever a map joins two members.
  - *Which image is a copy.* The first version kept every image, which
    changes nothing for a set alone whose schedule passed the layout
    check, but a fold over the primaries needs no schedule: over a set
    of mixed centering across a glue that exchanges axes, which no
    schedule accepts, it counted a copy the set does not have (`glue_tests`,
    528 against 544). An image is a copy now where the member its map
    names holds a point there (`copy_filter`), the set itself for a set
    alone, as before; and since the mask is a set's, a set records the
    group it was last made a member of (`FieldSet.group`), which its
    mask follows.
  - *No refusal of a read of the unwritten ghosts.* The plan had the
    schedule build refuse a transfer whose source reaches a chart set's
    ghosts beyond a kinked entry. None can: stage 0 and phase 1 copy
    nothing across a kinked entry of an interpolated set, and
    `check_glue_levels` keeps every block within reach of the glue at
    one level, so no prolongation's stencil reaches them. A chart set's
    schedule has no glue plan instead (`chart`, which `check_fill`
    compares), and so needs no atlas and no glue order.
  - *The direction confirmed.* Step 3 had left open whether a schedule
    reads a glue in the direction the tables assume. The fill against
    the brick answers it: expecting the inverse permutation fails on both
    cyclic layouts, and dropping the sign fails on every layout that
    reverses an axis.
  - *Tests* (`group_tests.jl`): an edge group and a face group `(Fρ_a,
    FS_{ia})`, copied, on the brick cut in two with every layout of
    `PATCH_LAYOUTS`, against the brick, bit for bit up to the sign,
    unrefined and to rounding refined beside the glue, and a second
    `unify!` changing no bit; a `RotationPair` and the `SetGroup` of its
    sets filled and unified alike; stage A of the two groups interpolated
    and of a chart one-form alone, perturbed on one patch, as `x₁ + (x₂
    − x₁)/2` in the brick's frame, with `isunified` before and after and
    the count over the primaries the brick's; a chart group's ghosts
    beyond the kink unwritten and every other point the brick's; and
    stage A over two and three simulated ranks.
  - *What a pair's first fill cost to compile.* `rotate_tests`, which
    fills pairs throughout, took 110 s at the gate tier against step 3's
    91 and 99 s. A pair's fill itself was as fast as before (57–118 µs
    against 57–58 µs on a refined quadrant), but its first call took
    2.0 s to compile against 0.67 s, after a set alone's fill had
    compiled what the two share; step 3's `exchange_pair!`, evaluated on
    the branch, took 0.27 s. Inference was clean, no `Any` in the body.
    SnoopCompile's profile put 1.22 s in `exchange_group!` itself, the
    member loops with everything inlined into one body, and 0.34 s in
    `grow_to!`, the comprehension that collected the stage tags over a
    tuple. Each member's step became a function of its own, not inlined,
    and the tags a plain loop: the first fill 0.69–0.71 s, step 3's 0.61–
    0.69 s; the first `unify!` 0.22–0.25 s against 0.10 s, the rest spread
    over the outer call and the two member steps, and left.
    With the machine otherwise idle, `rotate_tests` took 89 and 90 s
    against step 3's 93 and 86 s.
  - *Results.* At the gate tier on the laptop eighteen fill-related files
    pass (100607 tests, before the copy filter and the split above), and
    thirteen of them again after it (43375 tests); the local run passes
    (quick tier 251 s, `group_tests` 21 s of it with all but the first
    layout in the gate tier, which had taken it to 408 s); the docs
    build passes; Metal's `gpu_tests` pass on the device only (1037
    tests, 374 s, before the split, which changes the host's driver
    alone). The serial `mpi_workload` compiles in 79.8, 82.4 and 81.2 s
    with 1769 roots against 80.9, 80.8 and 79.6 s with 1748 for `main`,
    and prints what `main` prints, every line.
  - *Step 5, the kinked layouts.* `test/helpers/ball.jl` took a
    dimension, so that its construction gives the five-patch disk in two
    (a square and four shells glued by quarter turns of the chart axes),
    the seven- and thirteen-patch balls unchanged. The edge group of a
    chart one-form and the face group of `(Fρ_a, FS_{ia})`, interpolated
    across the kinked glues, with no ghosts and with one layer, on the
    disk and both balls. The oracle is the charts' own: two stored values
    are copies of one element where its midpoint maps to one physical
    point, with the sign of the two charts' tangents along their axes
    (`chart_jacobian`), which knows nothing of the tables or the glue's
    maps. No change to the package was needed: step 4's fill and stage A
    made every element one number up to that sign, on the lines where
    three patches meet (the cube's edges) and four (the thirteen-patch
    ball's, where two inner and two outer shells meet) too; a count over
    the primaries found every element once, on the disk also in closed
    form, `Σ a(b + 1) + (a + 1)b − 4nN − 4mN`; and a flux's divergence
    summed over the cells was its outward flux through the outer sphere
    to rounding. With the members looked for in the member itself, as
    before step 4, every one of these fails. The three mistakes the first
    runs found were the tests': a face lies on no line of three patches,
    a set without ghosts takes no fill, and the thirteen-patch ball's
    inner shells' outer faces are glued, not its boundary.
    At the gate tier on the laptop the group file and every file that
    builds a ball (glue, interpolation, tensor and the device file on the
    CPU) pass (4558 tests), and the local run passes (quick tier 270 s,
    `group_tests` 23 s of it with the disk alone in the quick tier).
  - *Step 6, symmetries on patches.* The disk and the seven-patch ball
    reduced to a half by a mirror through the plane `x_D = 0`, given as
    the cut patches' own mirror faces with label `D`, and to a quarter by
    the quarter turn about the axis, the cuts at `x_1 = 0` and `x_2 = 0`
    glued by turned entries as a seam on patches is (`reduced_ball`,
    `reduced_forest` in `test/helpers/ball.jl`): each patch a sub-box of a
    full one, whose chart it keeps, offset. The comparison with the full
    layout needs data that is symmetric bit for bit, which a smooth field
    evaluated at a point and at its image is not: each value is the
    canonical element's arbitrary value carried to the element by the
    symmetry's signed permutation — its axis's sign against a fixed
    direction, a flux's Cartesian index by the permutation's row —
    averaged over the elements of the group that fix it, so that a
    component the mirror negates is zero on its plane; and a perturbation
    by patch, carried alike, makes the copies of an element differ. Both
    groups, unified without ghosts and filled with one layer, hold at
    every stored point the full layout's value bit for bit (a `±0` pair
    and a pair of unwritten ghosts counting as equal), including the
    means of stage A, whose classes of exact copies across the turned
    entries are ordered by patch and position as the full layout's
    copies are. No change to the package was needed. With the mirror left
    out of the chart part of a transfer's map, the halves with ghosts
    fail; with the turned entries' chart map left out, both quarters; and
    with stage P's parity taken by the Cartesian label alone, the halves
    and the test that, from data with no symmetry, `unify!` zeroes `Fρ_D`
    and `FS_{iD}`, `i ≠ D`, on the plane and keeps `FS_{DD}` and the edges
    along it. The regrid of a group on these layouts is step 7's, with
    `regrid!` for groups.
    At the gate tier on the laptop the group and ball files pass (555
    tests), and the local run passes (quick tier 287 s, `group_tests` 29 s
    of it with the disk's half and quarter in the quick tier).
  - *Step 7, regridding, the state, ranks and devices.* `regrid!` takes
    `group => schedules` as it takes a pair, the pair's code paths
    becoming the group's (`members_of`, `regrid_steps`, the kept pass's
    tables); `adapt_to_initial_data!` takes a group, the pair's form
    calling the same cycle; a group or a pair inside a tuple of sets
    stands for its members in every tuple form of the state functions
    and of `unify!`, `isunified` and `unified_deviation`.
  - *A regrid beside a symmetry is the full layout's to rounding.* The
    blocks about the cube's centre refined in the halves and quarters of
    the disk and the ball and in the full layouts alike, both groups hold
    the full layout's own points after the regrid and a fill bit for bit,
    but the ghosts one layer beyond a cut, beside a created block, differ
    in the last bit: there the reduced layout holds the symmetry's image
    of the created block's own points, the full layout the points of the
    block across, created by the same prolongation in the mirrored or
    turned frame, whose sums run in another order. The test compares those
    to `1e-14`, as M21's refinement at a turn's axis does for a set
    alone.
  - *Over ranks, threads and a device.* `test/mpi_workload.jl`'s case
    `C2` fills the five-patch disk's edge group, unifies its state as a
    whole, regrids it about the square's centre and fills again, every
    digest the same serially and at two and three ranks; its first
    version digested the two members' state in one, which a rank holds
    member by member, so that the gathered order depended on the rank
    count, and now digests each member's segment. `test/thread_workload.jl`
    runs the same at one and four threads. `test/gpu_tests.jl` fills and
    unifies the edge group across a swapped glue, copied, and on the
    disk, interpolated, on the device against the CPU.
    `mpi_tests` asserts three levels in every case but those it names,
    and `C2` starts from a uniform disk, so it is named there.
  - *Results.* At the gate tier on the laptop the group, regrid, state,
    seam, half-turn, glue, patch, symmetry, tensor, device, thread and
    MPI files pass (19529 tests, `mpi_tests` again after its exemption
    of `C2`); the local run passes (quick tier 265 s, `group_tests` 31 s
    of it); the docs build passes; Metal's `gpu_tests` pass on the device
    only (1053 tests, 343 s). The serial `mpi_workload` without `C2`
    compiles in 85.5, 93.7 and 89.3 s with 1768 roots against 81.6, 88.1
    and 95.2 s with 1748 for `main`, and prints what `main` prints; with
    `C2` it has 1878 roots, the group's fill, unify and regrid compiled
    once.
  - *Step 8, documents and measurements.* `CODE.md`'s status, its
    passages on `variable_action` and on the basis, the refusal of `basis
    = :chart` restated as a rule for the release, and the stage groups'
    passage naming `SetGroup`; `docs/src/index.md`'s *Chart components
    and groups*, with a group's fill, unify and regrid. No launch path
    changed after step 7, whose compile timing against `main` stands.
  - *A field declared twice was two fields.* TreeGRRMHD's gate tier
    compares the components of the sets it builds with a list declared
    apart, and six of those comparisons failed, the two sides printing
    alike: step 2 made a field's basis a vector, one entry per index, and
    `==` still compared it by identity, so that every field, Cartesian
    ones too, equalled only the declaration it came from. TreeAMR's own
    tests had reused one declaration throughout. `==` compares the
    bases' values now, and `tensor_tests` declares each kind of field
    twice and compares the fields, their components, their hashes and a
    `Dict` lookup, which fails without the fix.
  - *The downstream spec.* `jobs/downstream.toml` had run each
    downstream's quick tier on a budget of three cores: TreeWave,
    TreeHydro and TreeGRRMHD have tiers of their own now, which the spec
    did not name. It sets each one's tier variable to `gate` and
    `TREE_TEST_CORES` to the node's 64, as TESTING.md asks; it pins Julia
    1.13, since Symmetry's juliaup default had become 1.14.0-beta2, which
    the first runs used; and its header copies a downstream from GitHub's
    `main`, since a local checkout of TreeHydro eight commits behind
    still took TreeAMR 0.2 and looked unable to run at all, and names
    this checkout by a relative path, which SimLaunch requires.
  - *Results.* The gate on Symmetry, on step 7's commit f60c242, before
    the fix (jobs 632041 and 632083): bounds 425 s, threads 406 s, MPI
    478 s, device `Float64` 451 s, `Float32` 495 s, device MPI 208 s.
    Against the branch with the fix, each downstream's gate tier at 8
    threads on Julia 1.13, on EPYC 7543 nodes: TreeWave 422 tests in
    1m43 (job 632186), TreeHydro 12,725 in 4m23 with the registered
    TreeIOHDF5 0.2.7 (632202), TreeGRRMHD 103,530, 30 of them marked
    broken by the suite, in 11m13 (632227). TreeGRRMHD's step 28, which
    the plan named, is TreeGRRMHD's own use of chart groups and does not
    exist yet; its suite, the prerequisite probe included, stands in for
    it. With the fix the local run passes (quick tier 269 s, `group_tests`
    33 s and `tensor_tests` 26 s of it).
  - *Step 9, TreeIOHDF5's side*, on its branch
    `eschnett-claude/m25-chart-basis`. A set declared by components saves
    them as plain arrays beside its other attributes: each distinct
    field's name, rank, and per index its basis and index group, then
    each variable's field and indices. A Cartesian set keeps its keyword
    declarations beside them and lists nothing new; a chart set, which
    has none, lists the feature `chart_basis`. The load passes the
    components to the constructor and checks the keywords they derive
    against those stored. Written by the branch, a Cartesian set's file
    loads in TreeIOHDF5 0.2.7 with TreeAMR 0.3.6 as the same set, declared
    by keywords, and a chart group's file is refused there by the feature.
    Its `components_tests.jl` round-trips a Cartesian set of every kind
    of index group and both chart groups on the half seven-patch ball,
    which form a `SetGroup` again and unify to the same bits, and refuses
    seven damaged files; losing the basis on the load, swapping the
    symmetric and antisymmetric groups, or leaving out the feature each
    fails it. The tests that compared `factors` and `rotvars` and counted
    by `factorcol` compare and count by the tables, through copies of
    `test/helpers/tables.jl` and `ball.jl`. TreeIOHDF5's local run passes
    against the branch (275 s).
  - *The merge of 0.3.8.* `main` had threaded stage A's target search
    (`glue_targets!`, over chunks of blocks, eschnett/TreeAMR.jl#76) where
    M25 had made it joint over a group's members; the merge searches
    member by member in threaded chunks, concatenated in member and chunk
    order, the order of the loop it replaces, and builds the map catalogue
    the search reads before the threads start, since it is built on first
    use. The local run passes on the merge (quick tier 259 s), and so does
    the gate on 77ff1f3, on Trillium: bounds 265 s, threads 265 s, MPI
    187 s, device `Float64` 392 s, `Float32` 416 s, device MPI 173 s.
  - *The checks before the release*: the gate on the head d05e7a6, on
    Trillium (bounds 269 s, threads 256 s, MPI 189 s, device `Float64`
    400 s, `Float32` 412 s, device MPI 170 s); TreeIOHDF5's gate on its
    branch against it, eschnett/TreeIOHDF5.jl#26 (bounds 120 s, threads
    105 s, MPI 79 s, device 90 s); and the downstream gate tiers of step
    8, TreeWave, TreeHydro and TreeGRRMHD, on step 7's code with the
    equality fix.
  - *The release*: merged as eschnett/TreeAMR.jl#67 and released as
    0.3.9 on 2026-12-10, the first release that accepts `basis =
    :chart`, which TreeGRRMHD's prerequisite probe takes to mean that
    AMR-16 has landed; no release before it accepted it, so that the
    probe could not report a half. TreeIOHDF5's side,
    eschnett/TreeIOHDF5.jl#26, is released after it, with 0.3.9 appended
    to its `[compat]`.
  - *Left out, for later*: ghosts of a chart group beyond a kinked entry
    (AMR-17); a group at a refinement boundary on a kinked glue;
    `interpolate` of a chart-basis set on a forest of patches; index
    variance and density weights, which only a Jacobian that is not a
    signed permutation needs (AMR-17); and a map composed with an
    internal symmetry.

### M26 — Checkpoints back in TreeAMR

Proposed on 2026-12-15 at Erik's request, revised and decided on
2026-12-19, built that day and released on 2026-12-21 and 22. Why the
checkpoints came back, and Erik's decisions, are under
[Code structure](#code-structure); the design is "Checkpoint and
restart" and "Checkpoints over MPI" in
[CODE.md](CODE.md#checkpoint-and-restart), and what an application
changes is in the [migration
note](docs/src/migration-checkpoints.md). Steps 1–7 were one pull
request, eschnett/TreeAMR.jl#98, copied from TreeIOHDF5's be81e82
(0.2.14); steps 2 and 4 copied their files verbatim in a commit of its
own first, so that the next commit is the adaptation.

- **Step 1 — the extension and the exports.** `src/checkpoint.jl` and
  `ext/TreeAMRHDF5Ext.jl`. Checked beside TreeIOHDF5 0.2.14 in one
  process: without HDF5 nothing loads it and each function says to; with
  it a wrong call is a `MethodError`; files written by either load in
  both. The step's comparison of compile times against `main` was not
  made, since no launch path changed.
- **Step 2 — the tests.** Seven files, `checkpoint_*`, and a workload of
  their own. TreeIOHDF5's six copied helpers were TreeAMR's but for a
  two-line header, and were dropped. Loading HDF5 costs a test process
  0.2–0.4 s, so `helpers/checkpoint.jl` joined `TEST_HELPERS`. The new
  fixture, written by TreeIOHDF5 0.2.14 with TreeAMR 0.4.1, saves again
  to the same file but for the provenance and the save id.
- **Step 3 — the documents**, by topic, and the end of "Companion
  interface".
- **Step 4 — the benchmarks and jobs**, `bench/checkpoint/` and
  `jobs/checkpoint-*`; the smoke job passed on the laptop.
- **Step 5 — the migration note and the version**, 0.4.2.
- **Step 6 — the local checks.** The local run, 412 s, not lengthened by
  the checkpoints; Metal; and files of TreeIOHDF5 0.1.11 and 0.2.14,
  saved serially and at two ranks, loaded serially and at two ranks.
- **Step 7 — the cluster checks.** The gate passed on 4aaaa1c (bounds
  696 s, threads 718 s, MPI 638 s), over its ten minutes because
  `group_tests`, weighted 20, took 245 s and `seam_stencil_tests`,
  weighted 228, took 365 s; with those weights and the checkpoint
  files' corrected it took 583, 613 and 641 s on 24777e8. The MPI
  checkpoint benchmark is under
  [Checkpoints over MPI](#checkpoints-over-mpi), the downstream suites
  under [Downstream checks](#downstream-checks). TreeWave's suite, which
  TESTING.md asks for when an exported name changes, was missing from
  the plan, which had named the packages that checkpoint only, and ran
  before the merge.
- **Step 8 — TreeIOHDF5 0.2.15**, eschnett/TreeIOHDF5.jl#33: TreeAMR's
  five functions re-exported as the same bindings, 18 tests. The step
  removed that repository's gate specs, though its `main` requires the
  status `gate`; for the merge its whole suite ran on Symmetry
  bounds-checked and on four threads (job 647086, 30 and 29 s), by a
  spec cut down from the old one, which Erik approved as its gate.
- **Step 9 — the releases.** TreeGeneralizedHarmonic's guard first
  (eschnett/TreeGeneralizedHarmonic.jl#57, merged on 2026-12-21), then
  TreeAMR 0.4.2 (2026-12-21,
  [JuliaRegistries/General#181673](https://github.com/JuliaRegistries/General/pull/181673))
  and TreeIOHDF5 0.2.15 (2026-12-22,
  [JuliaRegistries/General#181997](https://github.com/JuliaRegistries/General/pull/181997)).
  TreeHydro, TreeGeneralizedHarmonic, TreeGRRMHD and TreeWaveGR, from
  their `main` with their bounds unchanged, resolve to the pair.
- *Afterwards*, on 2026-12-22, each of the four replaced `using
  TreeIOHDF5` by `using HDF5`: eschnett/TreeHydro.jl#20,
  eschnett/TreeGeneralizedHarmonic.jl#58, eschnett/TreeGRRMHD.jl#40 and
  eschnett/TreeWaveGR.jl#7, each merged after its gate passed on Symmetry
  against the registered 0.4.2. No package depended on TreeIOHDF5 any
  more, and Erik archived its repository the same day. Its releases stay
  in the registry, for TreeAMR 0.4 only.

### M27 — Time subcycling

Erik planned M27 in eschnett/TreeAMR.jl#111 (2026-12-31). On the same day
he asked for a design for vertex-centered finite differences
([SUBCYCLING-FD.md](SUBCYCLING-FD.md)) and then for its milestones, which
Claude's agents built and Claude reviewed on 2026-12-31 and 2027-01-01.
The design as it stands is "Two clocks" in [CODE.md](CODE.md#two-clocks).

- **FD1 — the reference.** Both calculations on the whole mesh. The design
  expected rates of 3.8 to 3.9 in time on a fixed mesh; at steps small
  enough they are 3.89 to 4.06.
- **FD2 — the plan.** Counts on TreeGeneralizedHarmonic's meshes decided to
  go on: 0.65 to 0.70 of the evaluations with the finest level fast.
- **FD3 — partial stages.** Equal to the reference bit for bit. Built by
  owner first, one launch per box shape on a device; FD5 replaced both.
- **FD4 — the range.** Symmetry, study `treeamr-subcycle-range-fd4b`, jobs
  661216 and 661223. An earlier study with a wrong step limit for two levels
  on one clock was cancelled and not used.
- **FD5 — the cost.** Symmetry, final study `treeamr-fd5-subcycle`, jobs
  661402 (two EPYC 7532) and 661404 (H200).

- **FD6 — the applications** (2027-01-01), through exported names only, on
  branches `two-clocks` of clones of TreeWave (da26e32) and
  TreeGeneralizedHarmonic (ae9aab6), not pushed.
  - *TreeWave.* Global runs bit for bit as before. An adaptive pulse and a
    blast wave with regrids have global stepping's worst error within 1e-4 of
    it; a restart from a checkpoint is bit for bit. One thread of an EPYC
    node, job 662130: 1.57 to 1.59 on two nested cubes in 3D, 0.95 to 1.03 on
    one. It asked for `plan.tableau`, `Inf` as an empty clock's spacing, and
    `own_row`, without which a kernel in SIMD lanes left points out silently.
  - *TreeGeneralizedHarmonic, gauge wave*, `q = 4`, one refined block in 3D,
    Trillium job 3283801: order 3.97 and 4.06 (without and with dissipation)
    at `cfl` up to 3/4. Error over global stepping's at `N = 24`: 1.0005 at
    `cfl = 1/4`, 1.008 at 1/2, 1.04 at 3/4, 1.12 at 1. At equal error the
    speedup is divided by that. The 1.33 to 1.37 of FD1's 2D wave does not
    appear, probably because the spatial error is far the larger here. The
    stability limit on noise is global stepping's, between 1.1 and 1.15.
  - *Kerr–Schild hole* on the nested octant, `cfl = 1/2`, Trillium jobs
    3283526 and 3283671: constraints, error and `M_irr` equal to six digits
    at rest (24 M) and moving at `v = 1/5` at `h = 1/16` (8 M). At `h = 1/24`
    the moving run's L2 norms differ by up to 0.13 % and the largest `ℋ` by
    2 %: a jump of the core's target falls on a stage's time, and rounding
    decides. Started off the grid the runs agree to six digits again, to
    3 M (job 3283874).
  - *Speed*, two EPYC 7543, Symmetry job 662234, each stepping on its better
    pages: 1.54 at 8 threads, 1.39 and 1.41 at 32, 1.24 and 1.22 at 64 (`N =
    16`, 32). By first touch it loses at 64 threads and `N = 32` (0.92). On an
    H100, Trillium job 1746595, 1.33 and 1.36. The H200 job 662277 had not
    run.
  - *Not covered*: the ball, rotating seams and MPI, which a plan refuses;
    several holes; a mesh that regrids often.
  - *Where the step function lives.* Both ports, and Claude, recommended
    moving it into TreeAMR. Erik decided against it for now (2027-01-01): it
    is a temporary function, since in the end there may be deep hierarchies
    with eight or more step sizes.

- **Three couplings compared** (2027-01-01). Erik asked how the design
  relates to the literature's coarse mesh under the fine one, then for the
  comparison; the result is under "Three couplings compared" in
  [SUBCYCLING-FD.md](SUBCYCLING-FD.md#three-couplings-compared). The design
  had set a coarse layer aside without counting its cost, and said that it
  would not converge to the global scheme's semidiscrete solution: it does,
  at order one to two, with errors of 1e-9 and below. Code on a local branch
  `clock-variants` of the TreeGeneralizedHarmonic clone; Trillium studies
  `tgh-clock-variants` (job 3284479) and `tgh-clock-variants-2` (3284565,
  3284745, 3284790, 3284821).

*Set aside on 2026-12-31, proposed again on 2027-01-01 for many clocks:
rebuilding the fast stages from the slow step's derivatives*,
which saves the slow side of the overlap (0.66 of the evaluations for
0.70). With the fourth-order Laplacian the maximum error of `v` converged
at 3.1 in 1D and 3.2 in 2D, where the overlap keeps 4.0 (a prototype,
2026-12-31).

*Rejected ways to share a stage between threads*, job 661375, nested mesh,
Einstein stand-in, two EPYC 7543; speedup against global stepping on the
same pages, by first touch / interleaved:

| | `N = 16`, 64 threads | `N = 32`, 64 | `N = 16`, 32 | `N = 32`, 32 |
|---|---|---|---|---|
| by owner | 0.92 / 0.91 | 0.83 / 0.92 | 0.78 / 0.78 | 0.80 / 0.83 |
| even, fixed | 0.93 / 1.15 | 0.77 / 1.11 | 1.16 / 1.33 | 1.07 / 1.24 |
| taking over, pieces of 1/8 share, by row length | 0.98 / 1.27 | 0.94 / 1.37 | 1.13 / 1.47 | 1.26 / 1.53 |
| taking over, 1/8, by block | 1.01 / 1.27 | 0.91 / 1.41 | 1.23 / 1.50 | 1.16 / 1.52 |
| taking over, 1/3, by block (kept) | 0.99 / 1.23 | 1.01 / 1.37 | 1.21 / 1.46 | 1.19 / 1.50 |

Pieces of a third of a share were kept because they are close for the
Einstein stand-in and better for the wave at 64 threads and `N = 16` (1.35
against 1.12 by first touch). An ownership within each clock, with the
pages placed by it, gave 0.97 and 1.24 at `N = 16` and 32 against 1.00 and
1.34 (job 661367). The prototypes' code is in those studies' snapshots
only.

*Rejected on a device: one launch per box shape* (job 661345): the kernel
took 1.62 and 0.81 of global stepping's time at `N = 16` and 32, over a list
of points 0.57 and 0.59, and the step's speedup went from 1.02 and 1.27 to
1.32 and 1.41.

*Found in review*: pieces were first cut along the last dimension in 1D too,
where that is the row, so that a workgroup followed the thread count.

### M28 — Complex and vector-valued fields

*(Proposed and built on 2027-01-01. Erik asked which payload types
TreeAMR supports, and accepted the plan with its proposed answers to the
open questions.)*

- *What was found first*, by running each type through the operations
  beside its components stored as separate variables (2D, serial, the
  laptop's CPU). Real types and dual numbers did everything. `ComplexF64`
  and `QuaternionF64` were filled, unified, regridded, normed and
  checkpointed correctly, with complex weights; `total_mass` and
  `interpolate` failed, and so did the bounded operators, in the kernel's
  compilation. `SVector{3,Float64}` could be stored and checkpointed only.
  `check_floattype` asked for `T === Float64`, so a `ComplexF64` set
  passed it on a device without fp64.
- *Erik's decisions*, each as proposed: the norm of a static vector is its
  Euclidean length, not its components'; an `SVector` holds scalars, and a
  physical vector stays `D` variables with `components`; and the change
  goes into a `0.4.x` release, since nothing documented promised complex
  sets, whose callbacks now get real positions.
- *`floattype` rather than a new name.* A prototype called the real type
  `weighttype`, `float(real(T))`. As a method of `floattype` it is `T` for
  every real `T`, `Int` and `Rational` included, so that no real set
  changes in any way.
- *What the prototype missed*, found by the tests or while reading the
  code: the points of a distributed `interpolate`, built as tuples of `T`;
  `FoldPoint`, whose position shared the values' type parameter; the chain
  rule's factors through an atlas; and the stand-in for the factors in
  stage A, the means buffer, which an `SVector` set could not multiply by.
- *Steps 1–4* were built together: `src/` first, then `payload_tests.jl`.
  For real types the serial output of `test/mpi_workload.jl` is that of
  `main` in every line but the list of packages, which StaticArrays
  joined. At three ranks every line but the sums equals the serial one,
  the new cases of a complex and a vector-valued set included; the complex
  one was then dropped, since the two added 70 s to the gate's MPI run and
  a complex number crosses MPI as a native type. `gpu_tests.jl` passed on Metal
  (1079 tests). `main`'s workload under `--trace-compile-timing` compiles
  the same 220 kernels, with 2276 roots against 2274.
- *Step 5, the gate* on Symmetry, from the working tree, passed: bounds
  618 s, threads 670 s and MPI 714 s on an EPYC 7532 (job 662340), and on
  an H200 `gpu_tests.jl` and the rest in Float64 456 s and Float32 482 s,
  and the device MPI run 175 s (job 662361). `payload_tests.jl` takes
  215 s of the bounds-checked run. Its third type was then taken out of
  the walls, seams and glues, and the complex case out of the MPI
  workload, to win back some of the time.
- *`FoldPoint` is built with every parameter given.* With the position in a
  type of its own, a fold over no variables (`vars = 1:0`) has nothing to
  infer the values' type from, and the kernel did not compile;
  `fold_tests.jl` found it.

## Downstream checks

**TreeWave.** The `[sources]` pins to `main` went when 0.1.1 was
released, which is also what dropped its Julia floor to 1.10 (raised back
to 1.11 on 2026-09-25 with all the Tree* packages). TreeWave was ported to
M8 and green: 310 tests passing against the registered 0.1.1 (measured
2026-09-22). Checkpointing reached it with 0.1.4; against the M9a
checkout its suite was unchanged, 310 tests in 1m12 (2026-09-29). M7
reached it with 0.1.5 and changed nothing serially: 310 tests in 1m22
against the M7 checkout (2026-10-02); M12, released in 0.1.7, changed
nothing either, 310 tests in 1m17 against the M12 checkout (2026-10-03).
M16 changed nothing for it: 349 tests in 1m41 against the M16 checkout
(2026-10-31). Nor did M17: 349 tests in 3m19 against the M17 checkout
(777a3b4, 2026-11-03), on Symmetry (job 588617, cn080, EPYC 7532), where
the suite runs slower than on the laptop. Nor did M20's step 4, the
appendix and interpolated ghosts across a glue: 349 tests in 2m47 at 8
threads against the M20 checkout (4fcba03, 2026-11-24), on Symmetry (job
610628, cn110, EPYC 7543), the first run of `jobs/downstream.toml`.
Nor did M25: its gate tier, 422 tests in 1m43 at 8 threads against the
M25 branch with step 8's fix (2026-12-09, job 632186, cn108, EPYC 7543).

**TreeHydro.** It is **implemented, not a sketch**: sixteen files in
`src/`, fourteen test files, two viewers in `bin/`, its own CI and
Codecov, and milestones H0–H5 marked done in its `CODE.md` — the scheme,
coarse-fine faces, regridding, Sedov with the atmosphere reset,
Kelvin–Helmholtz with its viewers — with measured results recorded
through step 11; H6 (precision, threads, device) is next. Its two
"Upstream prerequisites" (`map_blocks!(…; stored = true)` and
`AllVariables`) are satisfied and released, so that section of its
`CODE.md` is history. Its `[sources]` entry for TreeAMR went when
TreeAMR 0.1.1 reached the General registry. Its suite is much longer
than TreeWave's — 11893 tests in 4m16 at one thread against the M9a
checkout (2026-09-29), against TreeWave's 310 in 1m12. Checkpointing
(M9a) is what its long runs were waiting for, and it reached TreeHydro
with 0.1.4, through `using HDF5`. The plan (2026-09-29) saves at the
start of a chunk, *after* the regrid and the atmosphere reset — its
observer fires before the regrid, so saving there would mean replaying
both — with the chunk index, the case recipe as Rationals, the `evolve!`
keywords and the run histories as plain data; its `src/checkpoint.jl`
(`run_state`, `rotate_checkpoints!`) has since implemented it. M7
changed nothing for it serially: 12447 tests in 5m00 against the M7
checkout, at one thread (2026-10-02); nor did M12 (0.1.7), 12447 tests in
5m08 against the M12 checkout (2026-10-03); nor did M16, 12679 tests in
5m28 against the M16 checkout (2026-10-31); nor did M17, 12679 tests in
13m42 against the M17 checkout (777a3b4, 2026-11-03) on Symmetry (job
588624, cn082, EPYC 7532), with TreeIOHDF5 taken from its M17 branch
(787c3a9), since no registered TreeIOHDF5 accepts TreeAMR 0.2.7; nor
did M20's step 4, 12713 tests in 11m28 at 8 threads against the M20
checkout (4fcba03, 2026-11-24) on Symmetry (job 610629, cn103, EPYC
7543, `jobs/downstream.toml`), with TreeIOHDF5 from its M20 branch
(1a36b15), which saves the appendix. Nor did M25: its gate tier, 12,725
tests in 4m23 at 8 threads against the M25 branch with step 8's fix
(2026-12-09, job 632202, cn098, EPYC 7543), with the registered
TreeIOHDF5 0.2.7. Its own MPI port
(2026-10-02) found the one TreeAMR bug so far on a rank without blocks —
the `AllVariables` boundary hook's length check, of which it is the only
caller — so it needs TreeAMR 0.1.6, which has the fix.

**TreeGeneralizedHarmonic.** It pinned TreeAMR to GitHub `main` through
`[sources]` until 2026-09-26, when it retired its stopgap interpolator for
M11's `interpolate`; since then it takes TreeAMR from General,
`TreeAMR = "0.1.4"` under `[compat]` since its checkpointing. That
includes M9a: checkpointing reached it with 0.1.4, through `using HDF5`,
together with TreeAMR's new `__init__` and the five new exports (none of
which clashes with a name of its own). Its production runs, estimated
at 38–149 h, are one of the reasons M9a went before M7. The stopgap's
`threaded_foreach` left with the stopgap. On 2026-09-25 it measured the
ownership policy from the outside, on Symmetry, and found the
integrator's own passes to be what is left (the last item of "Open
questions" in [CODE.md](CODE.md#open-questions)); Erik decided the same
day not to optimise the OrdinaryDiffEq path further, Polyester
included; what is left open there is where limiters go (Shu–Osher
against Butcher form). M7 changed nothing for it serially: its full
suite takes about 19 minutes, so M7 step 9 ran a subset, 1760 tests in
7m04 at one thread, all passing (2026-10-02); against the M12 checkout
(0.1.7) its `prerequisite_tests.jl` alone passes, 52 tests (2026-10-03).
Its production runs are the reason M7 was wanted. Of the step-9 audit's
findings for it, `indicator_flags` hands its local flags to the public
`buffered_flags`, which TreeAMR now refuses — under MPI the dilation has
to come from `regrid!`'s `buffer`, which it avoids on purpose so that
its level ceiling applies after the dilation.

**Against 0.3.1 (M21, 2026-11-30).** Every downstream from its `main`, in
a scratch worktree on the laptop, against the registered TreeAMR 0.3.1
and TreeIOHDF5 0.2.1, all passing: TreeHydro 12,713 tests in 18m28,
TreeGRRMHD 38,850 (7 broken, as on its `main`) in 37m22, TreeWaveGR
46,574 in 5m35 and TreeWaveOLDG 10,561 (1 broken) in 66m58, at 8
threads; TreeGeneralizedHarmonic 6,660 in 86m36 at 4 threads. For
TreeGeneralizedHarmonic the copy took TreeIOHDF5 from its tag `v0.2.1`
through `[sources]`: hours after the registration merged, the package
server's registry still ended at 0.2.0, which accepts only TreeAMR
0.3.0, while TreeMultiPatch from `main` asks for 0.3.1, so the resolver
found no version.

**Against AMR-22 (0.3.10, 2026-12-11).** TreeWave, TreeHydro and
TreeGRRMHD from their `main` (9a07272, 287a04c, 01d4da8), each a scratch
copy whose `[sources]` named the pull request's head a9d5da3, their gate
tiers at 8 threads on Symmetry (`jobs/downstream.toml`, EPYC 7532), all
passing: TreeWave 422 tests in 2m07 (job 635558), TreeHydro 12,725 in
5m28 (job 635562) and TreeGRRMHD 103,530 (30 broken) in 14m00 (job
635569). TreeHydro and TreeGRRMHD took TreeIOHDF5 from its `main`
(29f6554), its `[compat]` extended to 0.3.10 in the copy, since no
registered TreeIOHDF5 accepts it.

**Against AMR-23 (0.3.12, 2026-12-13).** TreeGRRMHD from a scratch copy
whose `[sources]` named the pull request's head f776218 (version 0.3.11
then), its gate tier at 8 threads on Symmetry (`jobs/downstream.toml`),
twice: from its `main` before its step 29 merged (942a29a), 103,580 tests
passing and 34 broken in 14m51 (job 638024); and from the `main` that
merged it (fb73b5c), 103,709 passing and 36 broken in 17m00 (job
638179), whose `prerequisite_tests.jl` logs "AMR-23 landed": the vector
potential's chart group adapts as an element of the several-set form on
the seven-patch ball, with the ball as its atlas. Both took TreeIOHDF5
from its `main` (b776b16, 0.2.11), since no registered TreeIOHDF5
accepts TreeAMR 0.3.11. TreeWave and TreeHydro were not run: both call
only the one-set form, which the change leaves as it was.

**Against `kept_blocks` (0.3.12, 2026-12-14).** TreeWave, TreeHydro and
TreeGRRMHD from their `main` (9a07272, 287a04c, fb73b5c), each a scratch
copy whose `[sources]` named the pull request's head 842897c, which holds
both of 0.3.12's changes, their gate tiers at 8 threads on Trillium (an
EPYC 9655 node, `jobs/downstream.toml` with a Trillium section in the
copy, since Symmetry's AMD queues were full), all passing: TreeWave 422
tests in 1m07 (job 3121460), TreeHydro 12,725 in 2m55 (job 3121472) and
TreeGRRMHD 103,709 (36 broken, as on its `main`) in 8m42 (job 3121491).
TreeHydro and TreeGRRMHD took TreeIOHDF5 0.2.12 from its release branch
(14ca083), before it was registered.

**Against M26 (0.4.2, 2026-12-19).** The four downstreams that
checkpoint, from their GitHub `main` (TreeHydro 95db56c,
TreeGeneralizedHarmonic 0f5abe8, TreeGRRMHD e7dc7c9, TreeWaveGR
b408491), each a scratch copy whose `[sources]` named eschnett/TreeAMR.jl#98
at 4aaaa1c and TreeIOHDF5's shim, 0.2.15 on its branch (e66923a), their
gate tiers at 8 threads on Symmetry's EPYC nodes with their `[compat]`
unchanged. TreeHydro passed in 354 s (job 644497) and TreeGRRMHD in
1239 s (job 644512). TreeGeneralizedHarmonic failed one test of 2432 in
its group (job 644503): its prerequisite test asserts that TreeAMR does
*not* define `save_checkpoint` and `load_checkpoint`, a guard against two
definitions of one name, while the check beside it, that the package's
names are TreeIOHDF5's bindings, passed. The package worked unchanged;
the guard now asks that a name TreeAMR defines be TreeIOHDF5's binding
(eschnett/TreeGeneralizedHarmonic.jl#57, merged before the releases,
its `prerequisite_tests` passing on the released pair's branches; its
whole suite was not run against them again). TreeWaveGR failed "The
right-hand side allocates nothing per point", 50,641,648 bytes at 8³ points against 912 at 16³ (job
644520, cn084; 644527, cn083), and failed it the same way with the
registered TreeAMR 0.4.1 and TreeIOHDF5 0.2.14 (job 644526, cn085,
50,559,648 against 912): older than M26 and not about checkpoints. The
bytes are KernelAbstractions 0.10's CPU backend compiling the unchecked
variant of a kernel at its second launch with a partial workgroup, which
the test's one warm-up call did not reach. TreeWave, which does not
checkpoint, passed from its `main` (af51bd8) against 24777e8 on
2026-12-21, in 133 s (job 645912). `jobs/downstream.toml` gained the
tier variables of TreeGeneralizedHarmonic (`TREEGH_TEST_TIER`) and
TreeWaveGR, without which their quick tiers would have run.

**Against AMR-18 (0.4.3, 2026-12-23).** Five downstreams from their GitHub
`main`, each a scratch copy whose `[sources]` named the head of
eschnett/TreeAMR.jl#102 (75ca579), their gate tiers on Symmetry
(`jobs/downstream.toml`), all passing: TreeWave (af51bd8) 422 tests in
136 s (job 650030), TreeHydro (adf32aa) 12,725 in 358 s (job 650029),
TreeGeneralizedHarmonic (36a3165) 8,614 (15 broken) in 921 s (job
650045), TreeGRRMHD (0587272) 103,843 (36 broken) in 1200 s (job 650042)
and TreeWaveGR (e3c3ee2) 46,606 in 147 s (job 650049). None of them
passes `glue_positive`, so what this checks is that the default is
unchanged; TreeGRRMHD's optical depth takes the keyword up after the
release.

**Against the whole-workgroup launches (0.4.4, 2026-12-29).** Five
downstreams from their GitHub `main`, each a scratch copy whose
`[sources]` named 1de616d, the merge of eschnett/TreeAMR.jl#106, at the
version 0.4.4, their gate tiers on Symmetry (`jobs/downstream.toml`), all
passing: TreeWave (2bacf8d) 422 tests in 108 s (job 657244), TreeHydro
(2beee3e) 12,725 in 277 s (job 657246), TreeGeneralizedHarmonic (a12a5da)
8,614 (15 broken) in 708 s (job 657249), TreeGRRMHD (f180eee) 103,982 (41
broken) in 1337 s (job 657263) and TreeWaveGR (f4fafb0) 46,606 in 159 s
(job 657250). No name of the API changed; they were run because the
release changes how each of their hooks, initial data and `map_blocks!`
kernels is launched.

**Against the slabs that never end in two rows (0.4.5, 2026-12-30).** The
same five from their GitHub `main`, each a scratch copy whose `[sources]`
named f4f9098, the head of eschnett/TreeAMR.jl#109, whose tree is the
merge's (6ced7a8), at the version 0.4.5, their gate tiers on Symmetry
(`jobs/downstream.toml`), all passing: TreeWave (da26e32) 422 tests in
131 s (job 659913), TreeHydro (700c9ef) 12,725 in 277 s (job 659905),
TreeGeneralizedHarmonic (697b973) 8,695 (15 broken) in 1026 s (job
659898), TreeGRRMHD (b60e02a) 103,982 (41 broken) in 1041 s (job 659895)
and TreeWaveGR (6d17a58) 46,606 in 148 s (job 659916). No name of the API
changed; they were run because the release changes the workgroups of
their kernels again. What hung is not in TreeGRRMHD's gate tier but in
its coupled suite ([M18](#m18--kernelabstractions-010) has its runs).

**Against the program compiled ahead of time (0.4.6, 2027-01-01).** TreeWave
and TreeHydro from their GitHub `main`, as before, against 873ede4, the
merge of eschnett/TreeAMR.jl#114, at the version 0.4.6, their gate tiers on
Symmetry (`jobs/downstream.toml`), both passing: TreeWave (da26e32) 422
tests in 133 s (job 662364) and TreeHydro (700c9ef) 12,725 in 353 s (job
662374). No name of the API changed; these two were run because the release
changes how a transfer is launched, which TreeHydro's conservation at
coarse-fine faces tests, and the other three were not.

**Against M28 (2027-01-01, before its pull request).** Three downstreams
from their GitHub `main`, each a scratch copy whose `[sources]` named the
working tree on d45aafe, their gate tiers on Symmetry
(`jobs/downstream.toml`), all passing: TreeWave (da26e32) in 134 s (job
662369), TreeHydro (700c9ef) in 350 s (job 662362) and
TreeGeneralizedHarmonic (0f6d6f2) in 734 s (job 662352). All their sets
are real, so what this checks is that nothing changed for them.

## Development environment and CI

**Julia floor.** The floor was 1.10 (the LTS) through 0.1.2 and was
raised to 1.11 for 0.1.3 (2026-09-25) across all the Tree* packages, so
that unregistered dependencies can be located with `[sources]` entries,
a 1.11 key. The procedure for checking a test on 1.11 in a copy without
manifests was worked out, and measured at 97744 tests in ~2m55 after M10,
on 1.10. Erik raised the floor to 1.13 for 0.2.3 (2026-10-16), again
across all the Tree* packages (TreeGRRMHD had gone there the day
before): supporting the older versions slowed development and was of no
use at the moment. CI went to 1.13 alone, on Linux and arm64 macOS, and
the 1.11 procedure left `CLAUDE.md`.

**Coverage.** `julia-actions/julia-runtest` defaults `coverage` to
`true`, so until the Codecov upload was added *every* CI cell was paying
for coverage and discarding it; CI.yml then tied coverage to
`threads == 1`, on both operating systems and on every pull request.

**Two CI tiers** (2026-11-05, Erik, for all eight Tree* repositories at
once). CI had become the slow part of every change: in the runs of
late October, TreeAMR's four cells took 22–53 min, the instrumented
ubuntu cell the slowest (0.2.7: 90 s of precompilation, then a 50m21
test summary, against about 11 min for the uninstrumented suite on the
laptop), and TreeGeneralizedHarmonic's 65–90 min. Three things were
paying for nothing. About two thirds of the commits on `main` touch only
Markdown or `docs/` (54 of TreeAMR's last 80, 52–61 of 80 in the larger
downstreams), and each ran the whole matrix. Every release ran it again
on the tag, for a commit `main` had already passed (52 min for 0.2.7).
And pull requests waited on macOS cells, which the account runs at most
five at once across all the repositories, while the author's own run
before the pull request is already a macOS one. So pull requests now run
the Linux cells only, uninstrumented; `main`, a weekly schedule and
manual dispatch run everything; Markdown and `docs/` changes and tags
run nothing. Coverage moved to the macOS one-thread cell alone, off pull
requests, which TreeGeneralizedHarmonic, TreeGRRMHD and TreeHydro had
already chosen because Linux runners miscompile under coverage and bounds
checks together. Considered and left for later: splitting the suite into
groups that run in parallel (worth it first in TreeGeneralizedHarmonic),
and running the full suite on Symmetry before a release.

**Parallel groups** (2026-11-05 and 06). With CI on pull requests reduced
to Linux, the local full suite became the gate, at 11m26 (686 s) at one
thread. A SLURM script on Symmetry that only called `Pkg.test` was
proposed and dropped: CI's Linux cells already are the x86-64 run, and
the H200 suite runs exist in `bench/`. What would shorten the gate is
running the suite's compilation in parallel, measured on the laptop at
one thread before any change:

| how the files ran | wall |
|---|---|
| one process (the suite then) | 686 s |
| one process per file, run one after another | 1889 s summed |
| one process per file, 4 / 6 at once | 630 / 501 s |
| the include list in 3 / 5 groups | 330 / 269 s |

One process per file loses because every process recompiles what the
files share. Groups keep most of the sharing, and they need no package:
the parent process only starts `runtests.jl` once per group.

At first the groups had to respect 13 files' calls into other test
files, and a file a group needed ran twice. Erik pointed out that the
test files are definitions followed by tests and can be split, so the
definitions of the ten files others call moved verbatim to
`test/helpers/`, by a script that split each file at its top-level
expressions. The inline M1 tests moved to `tree_tests.jl`. Every file
then ran alone, all 30 passing at the first try, and a group packing
became free of constraints.

Measured with `Pkg.test` after the change (M3 Pro, two rounds of one
run each, 157745 tests in every configuration; in the second round
FortiTray, WindowServer and Spotlight took 40–80 % of a core each):

| threads | serial | 3 groups | 4 groups | 5 groups |
|---|---|---|---|---|
| 1, first round | 640 s | 312 s | 345 s | 242 s |
| 1, second round | | 511 s | 364 s | 349 s |
| 8 | 724 s | | | 358 s |

At five groups the groups' own times were 195–231 s. A first 4-group run
took 1436 s because the laptop slept through 22 minutes of it, on
battery; it was discarded. A deliberately failing test in one group
failed `Pkg.test`, and a grouped `Pkg.test(coverage=true)` passed in
415 s with `.cov` files from every child.

**Suite timings after M12** (as CLAUDE.md recorded them): the
thread-independence test's two subprocesses running
`test/thread_workload.jl` take ~26 s each since M12's rotating cycles,
M10's `reflect_tests.jl` ~30 s, and, each run alone with its own
compilation, `exchange_tests.jl` ~49 s, M12's `rotate_tests.jl` ~60 s and
M9a's `checkpoint_tests.jl` ~77 s. The MPI test's two `mpiexec` jobs take
~65 s each (~55 s before M12), so `mpi_tests.jl` itself costs ~15 s where
they run beside the suite; on the one-after-the-other path the suite
took about 8 min after M7 (7m52 with `TREEAMR_TEST_MPI_CONCURRENT=0`,
CI's path; not re-measured after M12). The per-file times before and
after M7's trim are in M7 step 9, M12's in its steps. Pinned with first
touch, the thread-scaling benchmark measured 0.92 against 1.00 ns/cell
interleaved (2026-09-23).

**A heap-size hint for the MPI ranks** (2026-11-16). After M17 and M19
grew `mpi_workload.jl` (1340 → 1530 lines), the three-rank job missed
its 900 s deadline on CI's macOS runners (3 cores, 7 GB) three times on
`main`: the 4-thread cell of the schedule of 2026-11-09, the 1-thread
cell of #39's merge the same day, and the 1-thread cell of the schedule
of 2026-11-16 and its rerun. Ubuntu, with 16 GB, never did. On macOS the
MPI test, serial reference and both jobs, had grown from 6–16 min on
2026-10-31 to about 23 min where it passed, so the three-rank job sat at
its deadline, and whether it made it changed from run to run. One rank of the
workload, serially on an M3 Pro with `--check-bounds=yes`, peaked at
3.0 GB resident in 99 s, against the 2.0–2.4 GB measured in October, so
three ranks no longer fit beside the suite's process and swapped. A
heap-size hint brings the rank down without slowing it: 2.0 GB in 100 s
at `--heap-size-hint=1G`, 1.95 GB in 117 s at `512M`; what remains is
compiled code. `launch_workload` now passes `1G`. Splitting the workload
into two smaller jobs, or a longer deadline, were the fallbacks if the
hint is not enough.

**The three-rank job skipped below four CPU threads** (2026-11-16, Erik's
choice). The hint did not help: after its merge (9da8dde, run
43904521726) both macOS cells timed out as before, and memory had not
been the cause. Diagnostics added to `finish_workload` for the purpose
(each process's CPU, memory and age, each rank's backtrace through
SIGINFO, the machine's load, and each finished job's time) showed it on
the branch's dispatched runs. On the macOS 1-thread cell (runs
43922941371 and 43933523724) all three ranks were still compiling the
workload ahead of `main()` after 15 min, at 0.3–0.85 GB resident, with
about 7 min of CPU each: less than one core between the three, at a
load average of 7.5, with nothing else on the runner busy. The cells'
times in the second run:

| cell | `-n 3` | `-n 2` |
|---|---|---|
| Ubuntu, 1 thread (4 vCPUs) | 246 s | 187 s |
| Ubuntu, 4 threads | 228 s | 168 s |
| macOS, 4 threads (3 vCPUs) | 730 s | 222 s |
| macOS, 1 thread, coverage | over 900 s | not run |

One rank with the coverage cell's flags takes 87 s of wall clock and
86 s of CPU on an idle M3 Pro, so coverage alone does not stall it.
Three ranks filling every vCPU of the macOS VM collapse, which nothing
visible inside the VM explains; GitHub documents the runner only as "3
(M1)" CPUs in a VM. Of the two ways out, a longer deadline on small
machines, which keeps three ranks under coverage but adds 15 min or
more to the coverage cell with no bound known, and skipping the
three-rank job where the machine has no CPU thread beyond its ranks,
Erik chose the second: `three_ranks()`, `Sys.CPU_THREADS >= 4`, with
`TREEAMR_TEST_MPI_THREE=0/1` to decide by hand. The Linux cells keep
the three-rank comparison; the macOS cells compare two ranks only, so
the paths only three ranks reach (a rank without blocks in E2) are no
longer in the coverage report. The heap-size hint stays: it costs
nothing.

**Test tiers and budgets** (2026-12-02, Erik, for every Tree*
repository; the rules are [TESTING.md](TESTING.md)). Testing had become
the slow part of development again, in two places. On GitHub a pull
request waited for its slowest job: 39–70 min in TreeAMR over the week
before (51 on 2026-11-25, 70 on 2026-12-01, the suite having grown with
M21 and M22), 71–125 in TreeWaveOLDG, 20–54 and 18–45 in
TreeGeneralizedHarmonic and TreeGRRMHD although both already ran a
`quick` tier there, 16–24 in TreeHydro; only TreeMultiPatch, TreeWaveGR
and TreeBSSN were near ten minutes. Setup took about 25 s of a job and
precompilation a minute or two, so the time was the tests': in TreeAMR's
one-thread Linux cell of 2026-12-01, 53m11 of test summary, 12.4 min of
it the MPI test's three launches one after the other (186 s serial,
326 s at three ranks, 234 s at two). And on the laptop, where the rule
since 2026-11-05 had been the full suite before every pull request, a
plain `Pkg.test()` sized itself by the machine: five group processes
and the MPI test's reference, three ranks and two ranks at once, up to
eleven Julia processes of 2 to 3 GB, with several sessions free to do
so at the same time, and the downstream and companion suites on top.
`main` was also often not green: ten of TreeAMR's last 21 runs there,
and eleven of TreeGeneralizedHarmonic's 17, had failed or been
cancelled, in every case looked at in a macOS cell. Most of those cells
had never been assigned a runner (cancelled after 15 min with no step
run; a rerun cured each one Erik looked into); one ran into its
60-minute limit and one failed after four hours.

Erik's idea was five runs, each with a budget: GitHub on a pull request
in 5 minutes, or 10 where 5 is infeasible; a longer scheduled run of
about an hour; a standing rule that certain tests run on a cluster
before a merge, 5 to 10 minutes, CPU and GPU, threads and MPI; a
standing rule that certain tests run on the laptop, 5 minutes, at most
three cores and a limit on memory; and an extensive suite on a cluster
before a major feature. He settled the open points the same day: 8 GB
resident in total on the laptop, which is three test processes (macOS
enforces no limit, `ulimit -v` is refused, so the limit is kept by the
process count); the scheduled run daily when `main` changed and weekly
regardless; the full run before a milestone's merge and a breaking
release, and weekly, submitted by a scheduled session; a red scheduled
run blocks releases and not merges, since a macOS cell without a runner
turns it red; the cluster's result as a commit status, `gate`, which a
session may post on a pull request it opened and which `main` requires
through branch protection; the queue wait outside the budget, since it
is not his to control; no tier of its own for the laptop, as too
complicated; and the shared test code in TreeAMR, included by the
others through `pkgdir(TreeAMR)`. He also decided that a suite whose
test files depend on each other is split, so that every file runs on
its own. `TESTING.md` kept these decisions in a section of its own,
"Status of this draft", and marked everything else as proposed; Erik
accepted the whole of it on 2026-12-09, once every repository had
changed over, and the section left it.

What was built in TreeAMR. Three nested tiers (`quick`, `gate`, `full`)
chosen by `TREEAMR_TEST_TIER`, `quick` unless set, so that a bare
`Pkg.test()` is safe anywhere; a tier per test file in
`test/test_groups.jl` and `@tier` for a testset, a testset left out
staying in the summary as one skipped test, as
TreeGeneralizedHarmonic's `@full_tier` had it. A core budget,
`TREE_TEST_CORES`, three unless set, in place of every rule that had
looked at the machine (`test_group_count`'s and `concurrent_launches`'
eight threads and 24 GB, `three_ranks`' four CPU threads): the plain
files run in as many processes as the budget has cores, the two files
that start subprocesses in a process of their own after them, and the
process that starts them loads nothing and only waits. A machine-wide
lock, a directory under `~/.julia`, so that one test run is active at a
time across sessions and repositories; a CI runner and a Slurm job take
none. Quick cases of the two workloads (`quick` as their argument), so
that the thread-independence and MPI comparisons stay in the quick
tier. `jobs/gate.toml` and `jobs/gate-gpu.toml` for the gate, and
`ci/gate.sh` to submit them and post the status, after
TreeGeneralizedHarmonic's `ci/full-suite.sh`. CI.yml with the quick tier
in two jobs on a pull request and on `main`, and the gate tier on the
schedule, with coverage moved to a Linux cell without forced bounds
checks so that it no longer waits for a macOS runner.

Measured on Symmetry the same day (EPYC 7543, Julia 1.13.4). The whole
suite under `--check-bounds=yes` in sixteen processes of one thread took
452 s (job 623598) and 472 s (623640); `seam_tests.jl` alone is 442–470 s
of that, and the per-file seconds of the first run became the weights in
`test/test_groups.jl`. On four threads it took 941 s in four processes
and 451 s in twelve. `mpi_tests.jl` under HPC-X through the wrapper
first failed, since Open MPI counts one slot in a job of one task, and
with leave to oversubscribe passed in 414 and 437 s, its launches at
404–427 s against 240–270 s under MPICH_jll. A first choice of the quick
tier from the old weights, 21 files in the gate tier, came to about
1240 s of files on that node; `exchange_tests.jl` (195 s) and
`reflect_tests.jl` (127 s) moved to the gate tier, and the quick tier
then ran there as CI's two jobs would, bounds-checked on three cores,
in 305 s for the plain files and 133 s for the two with subprocesses.
On an H200, `gpu_tests.jl` in one process, both element types on the
device and the CPU backend beside them, took 1001 s (job 623611) at
3.1 GB resident, nearly all of it compilation, so the gate's GPU job
runs one process a type on the device only: 540 s for `Float64` and
579 s for `Float32`, with the device MPI test beside them on the same
H200 in 257 s (job 623695), once it too had leave to oversubscribe.

The pull request that brought the tiers (eschnett/TreeAMR.jl#59) was
their first run on GitHub, delayed by an outage of GitHub Actions that
afternoon: its two quick jobs took 8m17 and 5m22, of which 105 and
130 s were precompilation and 355 and 157 s the tests. Its gate ran on
Symmetry through `ci/gate.sh` (jobs 623743 and 623765: 473 s
bounds-checked, 497 s on threads, 436 s under the site's MPI, 549 and
570 s for the device tests, 257 s for the device MPI test) and posted
the first `gate` status, whose description GitHub cut off at 140
characters; the script now writes "passed" once and then each run's
time.

Tried and dropped on the way: GitHub's quick run at four threads, as
the pull-request cells had been (three processes of one thread finish a
compilation-bound suite sooner, and the gate runs it on threads before
the merge); the downstream suites as further runs of the gate's job (a
SimLaunch study holds one project, so they stay jobs of their own); and
sizing the tiers on the laptop, whose load average passed 200 from
another session's work while the measurement ran, which is what the
lock and the budget are for and why the numbers are Symmetry's.

TreeWave was the first other repository to change over
(eschnett/TreeWave.jl#18, merged 2026-12-03), on the shared module
unchanged. It had to copy what the module did not have: the layout of a
suite over processes, which was TreeAMR's `test/test_groups.jl` cut
down; `ci/gate.sh`, which differed in the study's name only; and a
marker of its own, `@tier_each`, for a tier per iteration of a `for`
testset, since `@tier` leaves a whole testset out and the quick tier
wants `D = 1` of a claim. All three moved into TreeAMR before the
module's names were frozen by a release (Erik, 2026-12-03):
`suite_plan`, `run_suite` and the functions over a list of `testfile`s
into `TreeTests`, taking the list and the cores of the spawning files
as arguments where TreeAMR's had read globals; `@tier_each` beside
`@tier`; and `ci/gate.sh` naming its study after the package of the
repository it is called in, so that another repository's script is a
two-line wrapper. TreeWave's copies shadow the module's names until it
drops them.

That change's gate (eschnett/TreeAMR.jl#60, job 625382) was the first on
one of Symmetry's EPYC 7532 nodes, and took 638 s bounds-checked, 610 s
on threads and 554 s under MPI, against 472, 451 and 437 s on a 7543:
every group about a third slower, `seam_tests.jl` alone 636 s. The same
day GitHub's `plain` job took 498 s of tests on one runner and 340–353 s
on another, for unchanged code. `seam_tests.jl` was split for it, by
testset times under bounds checks (each of its two 3D testsets was
about 127 s of 276 s on the laptop): the reduced domain against the
full one went to `seam_stencil_tests.jl`, the definitions to
`helpers/seam.jl`, where `exact_position` and `inside` became
`seam_position` and `seam_inside`, since `position_tests.jl` has an
`exact_position` of its own that a process running both files would
have used. On a 7543 node the gate then took 401 s bounds-checked, 368 s
on threads and 446 s under MPI (job 625500), the two files 266 and
228 s.

The first run on `main` after the split (run 47161837071, 2026-12-03)
took 11 min 38 in its `plain` job, over the budget of ten, for two
reasons at once. Its runner was a slow one, the slowest group 527 s
against 337 s on the pull request's run. And it rebuilt 125 of 163
packages in 131 s after a cache hit, as had three of the last four
`plain` runs (89, 104 and 131 s), the 38 that survived being the ones
shipped with Julia; the pull request's run, on the same cache as one of
them, rebuilt 25 in 44 s. That is what TreeWave's CI had on 2026-11-06:
GitHub's `ubuntu-latest` runners have different CPUs (EPYC 7763, 9V74
and 9V45 seen there), Julia builds precompiled code for the one it is on
unless told otherwise, and the cache key named no CPU. TreeAMR's
workflows had not been given TreeWave's remedy, and got it here (Erik,
2026-12-03, who preferred one generic target): `JULIA_CPU_TARGET` is
`x86-64-v3` on Linux, AVX2 and FMA without AVX-512, and `apple-m1` on
macOS, the cache key names the target, and each job prints its
runner's CPU, which TreeAMR's logs had not shown. TreeWave's runs with
that setting found their caches on an EPYC 7763 and on Xeon 6973P-C and
6975P-C runners alike (runs 46498191221 to 46797994413: nothing
rebuilt, or 30 of 133 packages in 48 to 63 s). The variable reaches
the processes that build precompiled code only: a running process
compiles for its own CPU as before (`Base.julia_cmd()` passes `-C
native` to the suite's processes whatever the variable says). An
`x86-64-v3` target has an FMA, so Base's `hypot` in a package image
chooses the algorithm it chooses natively, unlike the `generic` clone
that changed the located batch's hashes on a cluster ("Distributed
meshes").

That change's runs (eschnett/TreeAMR.jl#62) were the first to print
their runners. The pull request's three jobs ran on an EPYC 9V45, a Xeon
6975P-C and an EPYC 9V74, and the run on `main` after it (47189713787)
on a Xeon Platinum 8370C, an EPYC 9V74 and an EPYC 9V45: five CPU models
in two runs. The 8370C is a slow one, 473 s for the slowest group of the
`plain` job against 347 s on the 9V45, and that job took 10 min 22, of
which 116 s rebuilt the packages. Neither run had a cache under the new
key, a pull request's caches not being `main`'s, so both built all 125
packages (89 to 116 s); whether a cache built on one of these CPUs loads
on another is shown by TreeWave's runs only, until TreeAMR's next.

Its gate was the first off Symmetry (Erik, 2026-12-03), whose AMD
queues were full: the study's precompile job sat pending in `amddebugq`
(626139, cancelled once the gate had passed elsewhere), and Trillium's
compute nodes were all allocated or in maintenance. On Fir the CPU job
(8322291, a 192-core EPYC 9655 node) took 288 s bounds-checked, 282 s
on threads and 226 s under MPI, the files with subprocesses 220 and
196 s of the first two, and the GPU job (8348506, an H100 with 12 cores
of an EPYC 9454) 568 s and 577 s for `Float64` and `Float32` and 358 s
for the device MPI test, against 467, 494 and 198 s on an H200 for the
commit before (job 625519). `ci/gate.sh submit --site fir` prepared and
submitted the CPU spec as it is. The GPU half took two steps by hand:

- SimLaunch refused `jobs/gate-gpu.toml`, whose `device-mpi` run names
  the site's MPI: Fir's recipe starts its ranks with `srun`, which a GPU
  job's allocation there is not set up for. The job ran under a copy of
  the site profiles, named through `SIMLAUNCH_SITES`, whose
  `[mpi.mpiabi]` for Fir adds `launcher = "mpiexec"`, `launcher_args =
  ["--bind-to", "none"]` and `modules = ["StdEnv/2023", "cuda/12.9"]`,
  the recipe of M22's first measurement there (job 6364092);
  `simlaunch prepare`, `submit` and `wait` and `ci/gate.sh collect
  --site fir --post` ran with that variable set.
- The first precompile job on a GPU node (8330926) failed after three
  minutes with "Package CUDA is required but does not seem to be
  installed": the directories that the manifest names for CUDA,
  CUDACore and CUDATools 6.4.2 were not in the depot's packages, which
  are the site depot's, though the preparation on the login node had
  resolved them, and the job's own `Pkg.instantiate()` did not bring
  them. `Pkg.instantiate()` in the study's `envs/default-test+cuda` on
  the login node installed them, and the second precompile job
  (8344538) finished in 9 min 13. Why they were missing was not found.

The gate first ran on Rorqual (Erik, 2026-12-13) on the head of the pull
request that gave the specs their Rorqual tables (#88, d49cf5c), with
SimLaunch's Rorqual profile from eschnett/SimLaunch.jl#7, not yet
released, put on `PATH` for `ci/gate.sh` as a `simlaunch` that runs that
checkout. Both specs ran as they are, `ci/gate.sh submit --site rorqual
--post` doing it all, the precompile job on a GPU node (29314131)
included. The CPU job (29313964, a 192-core EPYC 9654 node) took 344 s
bounds-checked, 344 s on threads and 228 s under MPI; the GPU job
(29314507, three H100s, one a run, each with 16 cores of a Xeon 6448Y)
460 s and 492 s for `Float64` and `Float32` and 196 s for the device MPI
test. The first dry run had refused `jobs/gate-gpu.toml` on one GPU:
each run of a GPU job there takes its GPUs from an `srun` step of its
own, so three runs side by side need three, and one after the other they
would have taken about 25 minutes by Fir's times.

The other nine repositories changed over between 2026-12-03 and
2026-12-09, one pull request each, in the order `TESTING.md` planned:
those furthest over the quick budget first, then the rest, which mostly
needed the default tier, the core budget and a gate spec. Until a
repository had its tiers its old rules held, the full suite on the
laptop before a pull request among them. The plan's table of
pull-request runs on GitHub as of 2026-12-02 (slowest job, against the
budget of ten minutes), with what each changeover brought: the whole
time of each quick job on its pull request's run, and its gate, the CPU
half (bounds-checked, threads, MPI) on the site named and the device
half (`Float64`, `Float32`, and TreeAMR's device MPI test) on one GPU,
mostly one of Symmetry's H200s:

| Repository | Before | Tiers before | Its pull request | Quick jobs | Gate CPU (s) | Gate device (s) |
|---|---|---|---|---|---|---|
| TreeWaveOLDG | 71–125 min | none | #30, 12-08 | 6m07, 5m48, 2m34 | Fir: 488, 295, 174 | 362, 184 |
| TreeAMR | 39–70 min | none | #59, 12-02 | 8m17, 5m22 | Symmetry: 478, 450, 439 | 551, 569, 253 |
| TreeGeneralizedHarmonic | 20–54 min | `quick`, `full`, `mpi` | #47, 12-07 | 7m54, 6m41, 4m46 | Trillium: 465, 388, 373 | — |
| TreeGRRMHD | 18–45 min | `quick`, `threaded`, `full`, `mpi` | #33, 12-09 | 7m03, 6m55, 6m34 | Trillium: 337, 202, 220 | 343, 318 |
| TreeHydro | 16–24 min | none | #18, 12-06 | 6m24, 5m47 | Trillium: 185, 170, 73 | 172, 182 |
| TreeWave | 11–17 min | none | #18, 12-03 | 5m49, 4m05 | Trillium: 194, 68 | 153 |
| TreeIOHDF5 | 11–14 min | none | #21, 12-04 | 8m39, 5m42 | Trillium: 113, 100, 76 | 106 |
| TreeBSSN | 8–12 min | none | #3, 12-08 | 6m56, 3m49 | Trillium: 132, 125 | — |
| TreeWaveGR | 7 min | none | #5, 12-04 | 4m17, 4m13 | Trillium: 71, 66 | 148, 158 |
| TreeMultiPatch | 1–3 min | none | #7, 12-04 | 3m48 | Trillium: 65, 59 | 69 |

TreeGeneralizedHarmonic's and TreeGRRMHD's `quick` tiers had been
defined by what they left out, not by a budget, and their default had
been `full`; both now default to `quick`, and their `ci/full-suite.sh`,
which had posted a commit status from a cluster run and was the model
for `ci/gate.sh`, went with the change. TreeGeneralizedHarmonic's files
had been included in an order they depended on (runs written once in a
helper that later files built on), and so had TreeWaveOLDG's, so both
changeovers began by making each file run on its own, as TreeAMR's had
on 2026-11-06 ("Parallel groups"). TreeWaveOLDG's `main` had been red
since its binary case joined the MPI workload (eschnett/TreeWaveOLDG.jl#24),
which then took longer than its 1800 s deadline on macOS; its changeover
moved the binary to the full tier. The five repositories that changed
over last had no branch protection on `main`; on 2026-12-09 they got
the rule the first five had, the `gate` status required, not strict,
administrators exempt. The repositories without a GitHub remote
(TreeElectroDynamicsOLDG, TreeExcision, TreeWFCG) were not part of the
changeover.

A run killed at its time limit was reported as passed
(eschnett/TreeAMR.jl#68, 2026-12-09). In TreeGRRMHD's trial gate of
2026-12-08 (Trillium job 3055741) a test file hung in type inference;
Slurm killed the bounds-checked and the threaded run at 20 minutes, and
`ci/gate.sh` reported them as "passed in 409 s" and "passed in 351 s". A
suite's parent copies each group's output into the log as the group
ends, every group ended with its own `report_outcome` line, and the
`[after]` step takes the last line that starts with the package: with
the parent's line missing, that was a group's. The state was still
right, `failure`, since `simlaunch wait` saw the jobs unfinished, but
the description named no run that failed. The groups now print their
label in place of the package (`TREE_TEST_GROUP`, which
`start_test_process` sets), so a killed run has no such line and is
reported as unfinished; `runner_tests.jl` asserts that a suite's log
has one such line, its last. No spec changed: the other repositories
have the fix with the next TreeAMR release, TreeIOHDF5 once its
`[compat]` lists that version.

The local run's device half on Metal does not count against its five
minutes (Erik, 2026-12-09). With it, TreeWaveOLDG's local run took
about 6½ minutes against 4m35 for the CPU half, and TreeHydro's 294 s
against 226 s; the CPU half is what the five minutes bound.

**GitHub's caches** (2026-12-23). `CI.yml` kept a Julia cache for each
cell of its matrices and named PoCL's kernel caches by commit. Bringing
TreeGRRMHD's quick job back into its budget (eschnett/TreeGRRMHD.jl#41,
2026-12-22) had shown what is wrong with both, and TreeAMR's own logs
show the same:

- *The repository was full.* On 2026-12-23 it held 33 caches of 10.5 GB
  together, over GitHub's 10. A scheduled run saved three Linux Julia
  caches of 0.66 GB, two of them for cells that differ in threads only,
  and a push to `main` two of 0.57 GB. The quick job's on `main` were
  still there, last read on 2026-12-21, but among the next to go. In
  TreeGRRMHD, with 18 scheduled cells, they had gone. The precompile
  step of all four Linux cells with bounds checks prints the same
  configuration (runs 50899194441 and 51326808836), so they now share
  one cache; the coverage cell's differs in `--code-coverage` and
  `--check-bounds`, and macOS's in its CPU.
- *Kernels for the wrong CPU.* The `plain` job of run 50122887837
  (2026-12-17) ran on an EPYC 7763, which has no AVX-512, and restored
  the kernels that `main`'s run had saved on a Xeon 8573C, which has.
  It saved twice what it had restored (24.1 MB after 12.3) and took
  757 s of tests, 875 s in all, 25 s short of its timeout; the next run
  on `main`, on an EPYC 9V74 with the same cache, took 451 s and added
  next to nothing. `POCL_KERNELLIB_NAME=avx2` makes PoCL compile for the
  variant every runner has. On Symmetry, kernels cached on an EPYC 7532,
  which has AVX2 only, were all reused on an EPYC 8534P with AVX-512
  under that setting, and compiled again without it;
  `POCL_LLVM_CPU_NAME` changed nothing there (TreeGRRMHD's `HISTORY.md`,
  "The test suite").
- *A key made of the commit.* Two scheduled runs of one commit have the
  same key, and a cache is never overwritten. TreeAMR's of 2026-12-18
  and 2026-12-21 were both of 4b41ba4, with 44 packages to precompile
  anew in the second, and none of its three Linux cells could save its
  kernels ("Unable to reserve cache with key …"). In TreeGRRMHD, PoCL's
  and GPUCompiler's releases between two such runs had made the second
  compile every kernel again and lose them.

The keys changed with this, so the first run on a pull request and the
first on `main` start with both caches empty. `plain` with only the
kernels missing took 591 and 600 s on an EPYC 9V45 (2026-12-15); with
every package to precompile too, the first run may reach its timeout of
fifteen minutes. Not yet measured here: that run, and one that restores
the shared cache. In TreeGRRMHD, with the same keys, a quick job took 7
to 13 minutes with every cache empty and 4 to 7 with both restored from
`main`, kernels saved on a Xeon 8573C serving an EPYC 9V74 (its
`HISTORY.md`, "The test suite"). A release low in the dependency tree
still empties most of the Julia cache, as LLVM.jl 10.13 did there. The
other seven repositories still have a Julia cache per cell, and the four
of them that cache PoCL's kernels name them by commit.

A kernel cache that is still missing: macOS's. Its scheduled cell was
stopped at its 90 minutes on 2026-12-21 and 2026-12-23, and both times
the kernels could not be saved: the test processes outlive the cancelled
step and were still writing them while `tar` read ("file changed as we
read it"). So each run there starts cold and runs out of time again.
**(open)**

**Cluster jobs** (2026-11-16, Erik's request). The hand-written
`bench/symmetry_*.sh` jobs became SimLaunch specs in `jobs/`, following
SimLaunch's `CONVERTING.md`. Each script had set up its own environment
under scratch (`test/Project.toml` with the path made absolute, or
`Pkg.develop` plus a list of packages, CUDA added, MPIPreferences
written), and a baseline checkout through `TREEAMR_BASE` or
`TREEAMR_NESTED_VERSIONS`. All of that is now SimLaunch's `prepare`,
the environment kinds `test`, `cuda` and `mpi`, and a variant of the
study. Stages chosen by a variable became runs picked with
`submit --run`, the stages of `bench/simwatch.sh` a SimWatch file per run, and
the tables printed at the end an `[after]` command. Every spec passed
`--dry-run` for Symmetry. `jobs/fold.toml` ran on the laptop's Metal
(`--site local --run n16`), and all nine went to Symmetry the same day
(study `jobs1`, below).

| Script | Spec |
|---|---|
| `symmetry_copies.sh` | `copies.toml` |
| `symmetry_fold.sh` | `fold.toml`, with a `[site.local]` table for Metal |
| `symmetry_gpu.sh` | `gpu.toml` |
| `symmetry_interpolate.sh cpu`, `cuda` | `interpolate.toml`, `interpolate-cuda.toml` |
| `symmetry_nested.sh`, `symmetry_nested_gpu.sh` | `nested.toml`, `nested-gpu.toml`, tables in `bench/nested_tables.sh` |
| `symmetry_mpi.sh` | `mpi.toml` |
| `symmetry_mpi_gpu.sh` | `mpi-gpu.toml` |

What changed on the way, because nothing in a spec carries it:

- The nested benchmark's rounds with a rotating order are written out as
  runs, `base` before `new` in odd rounds and after it in even ones.
  The compile timing traces to stderr, so the trace is in the run's
  `output.log` and no `compile.trace` is left where the precompile check
  runs; the tables filter it out before comparing outputs. Its
  wall-clock column is gone: a run's own start and end are not recorded.
  The smoke stage is gone too: `prepare` and `--dry-run` check the setup.
- `symmetry_mpi_gpu.sh` decided at run time whether the direct path ran
  (`MPI.has_cuda()`). The spec runs both recipes in one job instead:
  staged under MPICH_jll, staged and direct under HPC-X. Its benchmark
  runs `bench/mpi.jl` as runs with `ranks` rather than through
  `bench/mpiscan.sh`. Four GPUs go to `h200q`: the profile allows
  `h200debugq` two.
- The GPU jobs get the profile's 8 host cores and 64 GB a GPU, so the
  host comparisons of `gpu.toml` and `interpolate-cuda.toml` run at 8
  threads where the scripts had 16. `gpu.toml` sets
  `TREEAMR_TEST_MPI_CONCURRENT=0` and `HYDRA_BOOTSTRAP=fork` for the
  suite, as the later copies and fold scripts had learned to.
- Every pinned run starts without an interactive thread (`-t N,0`): on
  Julia 1.13 `-t 64` starts 65 threads, which `JULIA_EXCLUSIVE` refuses
  on a 64-core node, and the scripts' `-t 64` pinned runs (the 64-thread
  point of `symmetry_interpolate.sh`, the pinned control of
  `symmetry_mpi.sh`) would abort today. `interpolate.toml` has
  `pin = true`; its interleaved and domain-0 runs set
  `JULIA_EXCLUSIVE=0` and bind with `numactl` inside the `srun` step,
  since `placement` is refused beside `pin`. Elsewhere a run passes
  `--threads=N,0`, which overrides SimLaunch's `-t N`. The stopgap
  interpolator (`TREEAMR_STOPGAP`) lives outside the project and is left
  out.
- In `mpi.toml` the controls and the replicated passes keep their
  `srun … numactl` prefix: `placement` would bind `srun`, not the task
  it starts. They run in the MPI environment without a launcher, so all
  runs use the same package versions.

`symmetry_numa.sh` and `symmetry_affinity.sh` have no spec. Both
reproduce measurements already recorded ("Parallelism"), and neither is
due to run. The affinity job starts its processes at a wall-clock time
computed when it launches, so that they time together, which a spec
cannot say without changing `bench/affinity.jl`. The NUMA job mixes
runs one after another with domain-bound copies side by side and reads
the kernel's NUMA counters between them; it would split into six specs
and lose the counters. The converted scripts, and `bench/simwatch.sh`,
stayed until each spec's first run agreed with the old script's
numbers, and were removed on 2026-11-18, after the fourth run below;
Erik counted the two GPU specs' Trillium runs as their check. Git
history has them, `bench/simwatch.sh` included; SimWatch's own
`writers/simwatch.sh` is the helper for a hand-written job.

The first Symmetry run (study `jobs1`, 825fd4f with these specs, the
`base` variant the same commit) reproduced the old scripts' numbers
where a job finished:

- `interpolate.toml` (job 601146, cn087, EPYC 7532, the node type of
  M11's table) in ns per point at 496 and 49600 points: 2105 and 2170
  at one thread (M11: 2083 and 2214), 211 and 135 at 16 (256, 135), 281
  and 43.4 at 64 (288, 42.1); eight threads in domain 0 276 (264),
  interleaved 64 threads 44.6 (49.7).
- `copies.toml` (job 601143, cn111) matches job 570290 in "The copy
  kernels on a device" to two digits: the scatter 0.181, 0.140 and
  0.116 ns per owned point, the fill 0.830, 0.301 and 0.060, the
  two-level fill 0.366 (0.362).
- `fold.toml` (job 601144) at `32³`: 0.267, 79.8, 34.2, 12.2 and 55.0 ms
  against M15's 0.27, 81, 35, 12 and 56.
- `gpu.toml` (job 601145): the triad 3853 GB/s (3842), the norm 0.43 ms
  and `firing_boxes` 0.98 ms (0.459 and 0.970 re-measured after M6);
  the RHS and the fill have halved since M6's table through later
  changes, and the host column runs at 8 threads, not 16.
- `interpolate-cuda.toml` (job 601147): 496 points in 0.32 and 0.30 ms
  (M11: 0.26 and 0.28), 496000 points at 9.5 and 6.2 ns per point
  (6.4 and 4.7). Slower than M11's measurement on the large batch; not
  looked into.

What it found:

- **`bench/mpi.jl` had been broken since the checkpoints moved to
  TreeIOHDF5** (2026-10-08): its `ForcedStaging` forwarded `librarycomm`, which
  left with them, and every run of `mpi.toml` (job 601152) stopped at
  load. It now forwards `commnodes` and `bcast`, the verbs added since.
  The script had last run on 2026-10-02, before the change.
- **The suite on CUDA fails one testset on cn111**, in all three jobs
  that run it: "A distributed run prints what a serial run prints"
  finds `L2 physical` and `L2 positions` (the located batch of M19, added
  2026-11-09, after the last H200 suite run) differing between the
  serial reference and both rank counts. The ranks agree with each
  other and with the laptop's serial run at 1 and 8 threads; the serial
  reference, in the test process on the Sapphire Rapids host, is the
  odd one. The cause was SimLaunch's: a study had one depot for all its
  nodes, and FastPower's cache, compiled on an AMD node for
  `generic;znver2,clone_all;znver4,clone_all`, loaded on the Intel H200
  node through its `generic` part. FastPower's precompile workload
  compiles `hypot`, so its cache carries a copy of `hypot` built without
  FMA, and that copy served the rest of the process. The test process
  loads FastPower (through OrdinaryDiffEq, for `imex_tests`) before
  `mpi_tests` builds the serial reference in the same process; the
  ranks never load it. A session reproduced cn111's digests exactly on
  Symmetry's Intel login node with every cache built for that target
  string, and the laptop's without `imex_tests`. SimLaunch now keeps
  one depot of compiled caches per kind of node, and the suite passes
  on an H200 node (`jobs3`, below). The test also builds its serial
  reference in a process of its own now, and checks that the workload
  loads no package the ranks do not, which catches a test process that
  loaded more than the ranks on any machine (Erik's choice, 2026-11-18;
  "The serial reference left the test process" under "Distributed
  meshes").
- **`nested.toml` (job 601149) ran out of its hour on cn112**, the EPYC
  8534P, which has fewer NUMA domains than the eight SimLaunch's
  Symmetry profile declares for every CPU node: the two-rank run's
  rank 1 asked `numactl` for domain 4 and exited, and rank 0 waited in
  MPI until the time limit, since `srun` does not end a step when one
  task fails. The compile and ghosts runs had finished: the compile
  time of `test/mpi_workload.jl` is 135–138 s in both variants, the
  outputs identical once `bench/nested_tables.sh` strips the colours
  Julia writes on the `# recompile` lines (it now does). The fixes are
  SimLaunch's: it counts a node's domains when a run starts and stops
  at once when there are too few, ends an `srun` step when a rank
  fails, and keeps jobs in the AMD queues off cn112, which is reached
  through `largememq` only.

The second run (study `jobs3`, the same commit, with SimLaunch's depot
per kind of node: Zen 2 code for the AMD nodes, native code for the
H200 nodes, each job seeing only its own) reproduced the rest:

- The suite on CUDA passes in all three jobs (601855–601857, cn113, a
  Xeon Platinum 8452Y), the located batch included.
- `nested.toml` (job 601852, cn107, EPYC 7543): the one-rank fill
  605 ms against the old script's 601 ms on cn099, the same node type;
  base and new within 1 % except at 8×8 (the locals 9 %, the fill
  5 %); the compile time of `test/mpi_workload.jl` 122.3–122.9 s and
  1546 methods for both versions (TreeAMR's share 46.5–47.0 s and 788),
  the outputs identical.
- `copies.toml` (601856) and `fold.toml` (601857) match `jobs1` and
  their milestones to two digits; `gpu.toml` (601855): the triad
  3838 GB/s, the norm 0.44 ms, `firing_boxes` 0.99 ms. Its host
  columns follow the node and whatever else shares it: the host triad
  was 88 GB/s on cn111 in `jobs1` and 47 on cn113 here, so the host
  column compares only within one job.
- `interpolate-cuda.toml` (601858): 9.5 and 6.2 ns per point on the
  large batch again, so its distance from M11's 6.4 and 4.7 is not the
  generic caches. **(open)**
- `mpi.toml` under MPICH_jll (job 601724, `jobs2`, cn107–cn110, EPYC
  7543) agrees with M7's table within one node (`N = 32`: the rhs 29.2,
  43.6, 46.0 and 57.8 ms at 1, 2, 4 and 8 ranks against 37.9, 47.7,
  49.4 and 58.2; the fill 15.4, 27.0, 27.0, 27.5 against 18.7, 29.2,
  28.6, 27.7), and at two nodes; at four, where MPICH_jll talks TCP
  over IPoIB and M7 had HPC-X, the fill is 42.7 ms against 30.1. The
  spec now takes SimLaunch's default recipe, HPC-X through
  mpi_abi_wrapper, as do the HPC-X runs of the other MPI specs.

The third run (study `jobs5`, the MPI specs under that default):

- `mpi.toml` (job 601936, cn091–cn094, EPYC 7532, M7's node type)
  reproduces M7's table at every rank count. `N = 32`, two-level, ms at
  1, 2, 4, 8, 16 and 32 ranks: the rhs 37.8, 50.1, 47.7, 50.7, 54.6,
  55.5 (M7: 37.9, 47.7, 49.4, 58.2, 55.0, 55.9), the fill 18.6, 27.5,
  28.3, 27.6, 32.0, 30.0 (18.7, 29.2, 28.6, 27.7, 29.8, 30.1); `N = 16`
  the fill 4.55 to 9.46 (4.37 to 9.64). The coarsening regrid is faster
  than M7's (`N = 32`: 111–152 ms against 134–225) through later
  changes. One number is worse: `interpolate!` of 1000 points a rank at
  32 ranks on 4 nodes takes 24–25 ms, against M7's 8–10 under HPC-X
  loaded directly and 3.5–4.1 under MPICH_jll (`jobs2`); at 2 nodes it
  is 0.9 ms in all three. Whether the wrapper costs the collectives at
  32 ranks what a ping-pong does not show was the question of the fifth
  run, below: it does not.
- `nested.toml` (job 601937, cn103, EPYC 7543): base and new agree
  within 1 % but for the 8×8 locals and unpacks (4 % and 8 %); the
  one-rank fill 608 ms. HPC-X's shared memory is faster than MPICH_jll's
  on one node: the fill at 2, 4 and 8×8 ranks 335, 211 and 44.5 ms,
  against 468, 237 and 64.5 under MPICH_jll (`jobs3`). The compile time
  122.1–124.2 s, 1546 methods, outputs identical.

The fourth run (study `jobs7`, 2026-11-18) took the two GPU specs to
Trillium's GPU cluster, four H100s of one node with an EPYC 9654 host,
under its one recipe, StdEnv/2023's Open MPI 4.1.5 with the UCX of
cuda/12.9 through mpi_abi_wrapper. Both specs now run under the default
recipe only: MPICH_jll is not CUDA-aware, and Trillium's GPU cluster
does not offer it. They were the last two of the old scripts without a
matching run. The H100 is not the H200 of M7 and M13, so these numbers
are a first baseline on new hardware, not a reproduction:

- `mpi-gpu.toml` (job 1356549, trig0009, 26 min):
  `test/mpi_device_tests.jl` passes staged and direct, in Float64 and
  in Float32, at 2, 3 and 4 ranks: 88 tests in each of the four runs,
  the direct runs with `deviceaware = true`. `bench/mpi.jl` (`N = 32`,
  `ROOTS = 4`, minimum ms at 1, 2 and 4 ranks, staged / direct, M7 step
  8's H200 in parentheses): the two-level rhs 2.05 / 2.05, 2.81 / 2.64,
  2.84 / 2.79 (2.07 / 2.06, 2.89 / 2.72, 2.92 / 2.76); its fill 1.79 /
  1.80, 2.55 / 2.39, 2.58 / 2.40 (1.71 / 1.70, 2.49 / 2.29, 2.52 /
  2.35); interpolate 0.11, 0.45 / 0.42, 0.50 / 0.52 (0.11, 0.55 / 0.55,
  0.47 / 0.50). **The staged regrid no longer costs what it did**: the
  two-level refinement 4.7, 9.3 / 6.8, 13.2 / 8.8 ms and the coarsening
  3.6, 9.2 / 7.7, 12.5 / 8.9, against step 8's 25.4 / 7.1 and 48.0 /
  8.7, and 26.1 / 7.3 and 52.6 / 8.2, measured before the buffer pool.
  This is the re-measurement the pool had been waiting for, on other
  GPUs; CODE.md's "Performance work left for later" has what is left.
- `nested-gpu.toml` (job 1356552, trig0054, 13 min): base and new
  agree within 2 % on every fill and within 6 % on every part. The
  fill, the slowest rank's minimum over two rounds, ms, base / new
  (M13 round 2's H200 `curve` in parentheses): 1 GPU 8.29 / 8.36
  (7.90); 2 GPUs staged 9.73 / 9.67 (7.39), direct 10.5 / 10.6 (9.92);
  4 GPUs staged 14.8 / 15.0 (14.9), direct 10.8 / 10.6 (9.07); phase 2
  grouped at 4 GPUs direct 5.69 (5.45).
- **SimWatch showed every queued run as lost.** It asks the Slurm of
  the host it reads from (`trillium`), which is the CPU cluster's, and
  the GPU cluster's jobs, submitted through `trig-login01`, are unknown
  there. The status files were right ("queued as job …"). SimLaunch
  (55fc0a2) now names the Slurm cluster in each status file, and
  SimWatch 1.6.0 asks that cluster.

The same SimLaunch release changed `placement = "numa"`: a rank now gets
its share of a node's domains, so 2 ranks on 8 got four domains each
rather than one. That would have given `mpi.toml`'s 1-rank baseline the
whole node's memory bandwidth for its 8 threads, and `nested.toml`'s
one-thread ranks room to wander from their pages. At Erik's request
SimLaunch gained `domains_per_rank` (d020f5e); both specs set it to 1,
which binds rank `i` of `R` to domain `⌊i · 8 / R⌋` alone, as the old
scripts did, so their earlier tables stand. The dry run's wrappers bound
0; 0, 4; 0, 2, 4, 6; and 0–7, and refused 8 ranks on a 6-domain node.

The fifth run (study `jobs8`, 2026-11-18, job 605548 on cn106–cn109,
EPYC 7543, at Erik's request) looked for the 24–25 ms of `interpolate!`
at 32 ranks. `bench/collectives.jl` times the collectives the call
makes, with its sizes, and `jobs/collectives.toml` runs it, one thread
and one NUMA domain a rank, under the default recipe as it is, without
HCOLL, without UCC and without either, under HPC-X loaded directly with
and without HCOLL, and under MPICH_jll, then `bench/mpi.jl` itself at
`N = 16`, 32 ranks of 8 threads, under three of them. **The slowness did
not come back, under any setting.** Median ms at 32 ranks on 4 nodes,
200 windows each:

| case | default | no HCOLL | no UCC | neither | HPC-X | HPC-X, no HCOLL | MPICH_jll |
|---|---|---|---|---|---|---|---|
| `allgather` 80 B | 0.011 | 0.011 | 0.012 | 0.019 | 0.011 | 0.014 | 0.29 |
| `alltoallv` 768 B a peer | 0.073 | 0.076 | 0.075 | 0.083 | 0.072 | 0.075 | 1.44 |
| `interpolate!`'s collectives | 0.154 | 0.155 | 0.157 | 0.169 | 0.153 | 0.152 | 2.94 |
| the same by `Isend`/`Irecv!` | 0.133 | 0.136 | 0.138 | 0.148 | 0.133 | 0.132 | 3.05 |

No window of the call's collectives took over 5 ms under Open MPI;
under MPICH_jll, 2 of 200. At 8 threads a rank the numbers are the same.
`bench/mpi.jl`'s `interpolate` took 0.81, 0.82 and 0.82 ms (two-level,
minimum; default, no HCOLL, no UCC), against 25.0 in `jobs5` for the
same run under the same recipe and commit; every other phase agreed
with `jobs5` within the usual spread, but for one refinement regrid
(44 ms against 25–27 in the other two runs). MPICH_jll's 2.9 ms of
collectives are most of the 3.5–4.1 ms `jobs2` measured for the whole
call: under MPICH_jll the call is collective-bound, over TCP.

So it is neither the wrapper nor HCOLL nor UCC. What the slow runs share
is their nodes: M7's 8–10 ms (job 567847) ran on cn092–cn095 and
`jobs5`'s 25 ms on cn091–cn094, while `jobs2` (cn107–cn110) and this run
(cn106–cn109) were fast.

**It is those nodes.** The same spec pinned to cn091–cn094 (job 605572,
EPYC 7532, the same study and code, Erik's request) ran out of its hour
after three of its runs and part of a fourth, because some windows took
seconds. What carries no payload stayed as fast as on cn106–cn109 under
every setting: the barrier 5–8 µs, the 8-byte allreduce 6–9 µs, the
80-byte allgather 12–20 µs, the 4-byte alltoall 10–21 µs. What carries
one did not. Median ms under the default recipe as it is, against
cn106–cn109 (without HCOLL, without UCC and without either the same in
kind: 10 ms at 64 B a peer, 1.4–2.8 ms at 768 B, 2147 ms at 8 KB):

| case | cn091–cn094 | cn106–cn109 |
|---|---|---|
| `alltoallv` 8 B a peer | 0.026 | 0.033 |
| `alltoallv` 64 B a peer | 10.2 | 0.030 |
| `alltoallv` 768 B a peer | 2.54 | 0.073 |
| `alltoallv` 8 KB a peer | 2147 | 0.30 |
| `alltoallv` 64 KB a peer | 2147 | 1.29 |
| pairwise 768 B a peer | 9.97 | 0.084 |
| `interpolate!`'s collectives | 2.95 | 0.154 |

The minimum of most cases was the fast nodes' time; the medians are
delays added to it. 2.147 s is `4.096 µs × 2¹⁹`, InfiniBand's local ACK
timeout at exponent 19, so the likeliest reading is a lost packet that
the reliable-connection transport resends only when that timeout runs
out, and the 10 ms medians of shorter steps of the same mechanism. That
is a fault of the fabric at these nodes — a port, a cable or their leaf
switch — not of Open MPI's collectives, HCOLL, UCC or the wrapper, all
of which behaved alike. It also explains M7's step-7 table, whose
32-rank `interpolate` (8–10 ms) ran on cn092–cn095. Which node or link
drops packets, and whether the 32-rank fill times on these nodes in
M7 and `jobs5` (about 30 ms) carry some of it, is **(open)**: a
node-pair ping-pong on cn091–cn095 and the ports' error counters
would say. Benchmarks on more than one node avoid these nodes until
then.

**The scheduled runs moved, and macOS split** (2026-12-28, Erik asked why
so many of the Tree* repositories' CI runs failed). Of the 99 jobs of
scheduled runs in the nine repositories that did not pass between
2026-12-08 and 2026-12-28, 74 were macOS cells that GitHub never
assigned a runner ("The job was not acquired by Runner of type hosted
even after multiple attempts"), and in 29 of the 47 runs that were not
green nothing else was wrong. How many of the account's own macOS jobs
ran at the time made no difference; the hour did: 70 of 131 macOS jobs
created between 10:00 and 19:00 UTC got no runner, against 4 of 42 at
other hours. The crons said 05:00 to 08:00 UTC, but GitHub starts a
scheduled run late, 5 to 11 hours from 2026-12-17 on and up to 20 before
that, which put them into those hours. They moved by twelve hours in
every repository, and the weekly run got a cron line of its own: the
check whether it was Monday had looked at the date on which the run
started. On the other days the runs had asked for a commit of the last 25
hours, which misses one when the delay grows by more than an hour from
one day to the next (it grew by 2.3 h from 2026-12-27 to 28); they now
compare `main` with the commit of the scheduled run before.

Five of the other failures were TreeAMR's macOS cell. It passed in
37 min on 2026-12-14 (1fbbcd1), and all five times it had a runner after
that (from 29fbce3 on) it ran into its limit of 90 min, with not a line
in the log between the start of the tests and the end. In between came
KernelAbstractions 0.10 (M18), with which the peak of a test process in
the one-thread Linux cell went from 1.7–2.3 GB to 3.2–4.3 GB, and a macOS
runner has 7 GB for two processes and what they start. Whether memory is
the cause or a test hangs there is not known **(open)**: the other
repositories' macOS cells pass on the same KernelAbstractions, with
peaks up to 4.5 GB. So the cell became four, three shares of the plain
files and the files with subprocesses, as TreeGeneralizedHarmonic had
it, and the shared runner now logs each file as it starts and ends.
`TESTING.md` had said "One macOS cell" since 2026-12-02, without a reason,
while three downstreams split theirs over three to five jobs; Erik had it
reworded to one macOS configuration, split only as needed.

**The quick tier back under its budget** (2026-12-29). GitHub's plain job
had taken 8.3 to 14.5 minutes on the runs it finished since 2026-12-17,
against a budget of ten, and 4 of its last 12 runs had been cut off at
fifteen, three of them after rebuilding some 165 packages (290 to 313 s).
Half of the excess was the layout: the files were weighted by the gate's
seconds in both tiers, and the three groups took 307, 309 and 533 s on an
EPYC 9V74. With weights of its own for the quick tier the laptop's plain
half went from 390 to 247 s, no test moved. The rest is instances: 16
claims made in `D = 1, 2, 3` left their `D = 3` to the gate, and the
interpolation's exactness its orders 5 and 6, which took the test files
from 664 to 575 s summed over the processes on the laptop. Two testsets of
16 and 18 s stayed: "Locating on patches compiles no read of a fold a
table lacks" and "A group regridded with its members' hooks holds the
brick's values" pay a compilation that the next of their kind would pay
instead. The local run then took 307 s on the CPU, against 484 s the day
before, and its Metal half 305 s.

**No macOS on GitHub** (2026-12-30, Erik). The first scheduled runs at the
new hour (2026-12-29) left 6 of 21 macOS jobs without a runner, against 74
of 172 before: better, and still a red run in five of nine repositories,
four of them for nothing else. TreeAMR's own four macOS jobs passed, in 21
to 30 minutes each, so what had held its one job to the time limit was
never found. Of the 23 macOS jobs since 2026-11-15 that ran and did not
pass, one had found a fault of macOS's, a stack overflow in
TreeGeneralizedHarmonic's fitted hole (2026-12-16); the others were time
limits, MPI comparisons too slow for three vCPUs, and cancelled runs. The
macOS jobs left the scheduled runs of every repository, and with them went
the rules that only they needed: that a job without a runner is rerun and
is not a failure, that it does not count against a release, and the limit
on how many jobs macOS may take. What is lost is the gate tier on macOS.
Weighed and dropped: the gate tier on the laptop before a release, too
long there (guessed at 30 minutes for TreeAMR); a weekly macOS workflow of
its own, a sixth run with rules of its own; and Intel macOS runners, which
GitHub means to end in August 2027 and which add to Linux's x86-64 and the
laptop's macOS only their combination. The crons stay where they are, and
`runtests.jl --shard=k/n` stays for a run that has to be split.

**A crash in `MPI.Init()` on Trillium** (2026-12-30). The gate of
eschnett/TreeAMR.jl#109 ran its GPU half on Trillium, and `device-mpi`
failed in 87 s (job 1722919, trig0020): rank 0 of 2 died of a
segmentation fault in `MPI.Init()` (`mpi_device_workload.jl:80`), before
any of TreeAMR's launches. The same commit passed there on the second run
(job 1723021, 159 s). It is the second such crash: the first, on
2026-12-14 on trig0049, passed on a rerun as well. The cause is not known
**(open)**. The same day the weekly full run counted as red for TreeAMR
because it had submitted TreeGRRMHD's `gate-gpu.toml` for it (Symmetry
job 659129, "device_tests is not a test file of this suite"), so no
device test had run; that gate's device runs, on newer code, stand in
for it.

### TreeIOHDF5's CI

*(TreeIOHDF5's, from 2026-10-08 to M26. The paths are its repository's;
its tests came to `test/` in M26 step 2, and its benchmarks and jobs to
`bench/checkpoint/` and `jobs/` in step 4.)*

On 2026-11-05 Erik moved all eight Tree* repositories to two CI tiers at
once; the paragraphs above have the
measurements. A pull request runs the Linux cells only, uninstrumented;
a push to `main`, a weekly schedule and manual dispatch add the macOS
cells and coverage; Markdown and `docs/` changes and tags run nothing.
Here the four cells had taken 9–14 min, so the gain is mostly the
skipped runs (14 of the last 15 commits on `main` touched only Markdown
or `docs/`) and the macOS slots, which the account shares across the
repositories. Coverage moved from both one-thread cells to the macOS
one alone, because Linux runners miscompile under coverage and bounds
checks together (TreeGeneralizedHarmonic's CI.yml has the probes).

On 2026-12-04, at Erik's request, the suite moved to the tiers and runs
of TreeAMR's `TESTING.md`, taking its layout, tiers and lock from
TreeAMR's shared test code (in TreeAMR from 0.3.4). Before, one process
ran every file, the MPI test's jobs starting beside it where the machine
had 8 threads and 24 GB: about 3 min on the laptop, and 11 min 44 s of
tests in the one-thread Linux cell of the last pull request on GitHub
(eschnett/TreeIOHDF5.jl#20), over the quick run's budget of ten minutes.
What changed:

- **`checkpoint_tests.jl` became three files.** On the laptop's budget of
  three cores it ran alone in one process for 151 s, and the MPI test,
  which a budget of three cannot run beside the other files, after it
  for 171 s: 332 s against the local run's 300. Split into the round
  trip and the refusals (`checkpoint_tests.jl`), the restarts
  (`restart_tests.jl`) and the forests beyond a brick
  (`geometry_tests.jl`), with what they share in `helpers/checkpoint.jl`,
  the three took 93, 59 and 96 s side by side, and the run 294 s. Each
  testset moved whole; the "unified state" testset went with the
  restarts, whose quadrant driver it uses, and the brick's file with the
  patches, whose `refine_first!` it uses.
- **The MPI jobs are sized by the core budget**, not the machine
  (`concurrent_launches`), and no longer start at the start of the
  suite: the MPI test runs in a process of its own, so starting them
  earlier saves nothing. `mpi_tests.jl` imports HDF5 through the helper,
  where it had relied on `checkpoint_tests.jl` running first.
- **CI** runs the quick tier on a pull request and on `main`, in two
  jobs, the plain files and the MPI test, and the gate tier on a daily
  schedule (when `main` changed, and every Monday) on Linux at one and
  four threads, macOS and a coverage cell on Linux without forced bounds
  checks. Precompiled code is built for a fixed CPU and the cache keyed
  by it, as in TreeAMR.
- **The gate**, `jobs/gate.toml` and `jobs/gate-gpu.toml`, submitted and
  collected by `ci/gate.sh`, which runs TreeAMR's script on this
  repository.

TreeAMR 0.3.7 (2026-12-09) fixed the shared runner's last line: every
process of a suite had ended with its own `TreeIOHDF5 tests, …` line,
so a run killed at its time limit before the suite's own line was
read as passed (eschnett/TreeAMR.jl#68). The processes now print their
group's label instead. 0.2.7 is the compat-only release that appends
`=0.3.7`. The gate tier ran against TreeAMR's release commit d6277cc
from a scratch copy whose `[sources]` named that checkout, on one of
Trillium's nodes (job 3064127): bounds-checked 113 s, on threads 100 s,
the MPI test 75 s, with one `TreeIOHDF5 tests, ` line in each log and
the groups under their labels.

TreeAMR 0.3.8 (2026-12-10) makes a schedule's build on a forest of
patches several times faster and builds the same schedule
(eschnett/TreeAMR.jl#76). The companion interface is unchanged, so
nothing changes here; 0.2.8 is the compat-only release that appends
`=0.3.8`. Its gate ran on the release's own commit with TreeAMR 0.3.8
resolved from General; the pull request has the jobs and their times.

TreeAMR 0.3.10 (2026-12-11) gives a group's and a pair's members their
own boundary hooks in `regrid!` (eschnett/TreeAMR.jl#81, TreeGRRMHD's
AMR-22). The companion interface is unchanged, so nothing changes here;
0.2.10 is the compat-only release that appends `=0.3.10`. Its gate ran
on the release's own commit with TreeAMR 0.3.10 resolved from General;
the pull request has the jobs and their times.

TreeAMR 0.3.11 (2026-12-12) compiles point location and the chain rule
through an atlas on a device for a forest of patches without folds, the
full thirteen-patch ball (eschnett/TreeAMR.jl#83). The companion
interface is unchanged, so nothing changes here; 0.2.11 is the
compat-only release that appends `=0.3.11`. Its gate ran on the
release's own commit with TreeAMR 0.3.11 resolved from General; the pull
request has the jobs and their times.

TreeAMR 0.3.12 (2026-12-14) takes a group or a pair as an element of
`adapt_to_initial_data!`'s several-set form (eschnett/TreeAMR.jl#89,
TreeGRRMHD's AMR-23), and adds `kept_blocks`, which blocks a regrid
keeps at their level beside a glue (eschnett/TreeAMR.jl#90). The
companion interface is unchanged, so nothing changes here; 0.2.12 is the
compat-only release that appends `=0.3.12`. Its gate ran on the
release's own commit with TreeAMR 0.3.12 resolved from General; the pull
request has the jobs and their times.

TreeAMR 0.4.0 (eschnett/TreeAMR.jl#92, M18) moves to
KernelAbstractions 0.10, whose CPU backend is PoCL: every function a
kernel calls is device code on the CPU too. The companion interface and
`src/` are unchanged; the tests were not. A first gate against TreeAMR's
branch, before any change here (2026-12-15, on Symmetry), failed four
testsets of `geometry_tests.jl`. Two were the copy of `ghost_oracles.jl`
and a closure in `rotating_checkpoint_sets` capturing `other` as a
`Symbol`, which no kernel takes ("passing non-bitstype argument");
TreeAMR's 0.4.0 copies of `ghost_oracles.jl` and `ball.jl` capture
`Val(other)` and allocate nothing, and the closure here does the same.
The other two were the `Float32x2` cases of the rotating and half-turn
checkpoints: a kernel compiles `outofplane_factor` for every `other`, its
periodic branch included, where `π * t` forms `π` in `Float32x2` through
`BigFloat` (`mpfr_const_pi`). That branch now converts the host's
`Float64(π)`, the same `Float64` value; TreeAMR's tests pass no
`Float32x2` there, and its copy took the line later, in
eschnett/TreeAMR.jl#94 (2026-12-16), which made the copy here verbatim
again. The suite's
own failure in that log, a process that did not succeed, was the process
that ran `geometry_tests.jl`. 0.2.13 appends `=0.4.0` and requires
KernelAbstractions 0.10. Until 0.4.0 was registered (2026-12-15),
`[sources]` in `Project.toml` and `test/Project.toml` named TreeAMR's
branch, since `Pkg.test` resolves the package's own environment first,
and the gate passed against it; its gate ran again on the release's own
commit with TreeAMR 0.4.0 resolved from General. The pull request has the
jobs and their times.

TreeAMR 0.4.1 (2026-12-17, eschnett/TreeAMR.jl#95) caps a CPU launch by
owner at 64 work-items a workgroup, which stops the PoCL crash
TreeGRRMHD met in its stage solve. The companion interface is unchanged,
so nothing changes here; 0.2.14 is the compat-only release that appends
`=0.4.1`. Before TreeAMR's merge its gate passed against TreeAMR's
branch (2026-12-16, Symmetry: threads 216 s, MPI 311 s, bounds-checked
203 s); its gate ran again on the release's own commit with TreeAMR
0.4.1 resolved from General. The pull request has the jobs and their
times.

### TreeIOHDF5's cluster jobs

*(TreeIOHDF5's, from 2026-10-08 to M26. The paths are its repository's;
its tests came to `test/` in M26 step 2, and its benchmarks and jobs to
`bench/checkpoint/` and `jobs/` in step 4.)*

On 2026-11-17 Erik asked for the Symmetry job scripts to become specs of
SimLaunch (`~/src/jl/SimLaunch`), following its `CONVERTING.md`: the
setup stage (a scratch environment that developed this checkout and
TreeAMR beside it, `MPIPreferences`, precompilation) became `simlaunch
prepare`, the `#SBATCH` lines the site profile's, the loops over ranks,
nodes, meshes and `io` the runs of a spec in Julia, the output files
each run's own job directory, and the summaries `[after]` commands
(`bench/stress_summary.sh` for the stress jobs). The ROMIO hint sets,
which the scripts wrote into the file directory, are files in
`bench/romio_hints/`. What did not carry over, each said in its spec's
header:

- **The filter packages.** `checkpoint-mpi.jl` measures the built-in
  settings only: SimLaunch's environments are the project, its test
  dependencies and the device or MPI packages, with no kind for H5Zzstd,
  H5Zlz4 and H5Zbitshuffle. A second project that needs further packages
  in a job is the reason to ask SimLaunch for a key.
- **Binding of fewer than eight ranks a node.** The script bound each
  rank to a block of 64 / ranks cores; SimLaunch binds a rank to one NUMA
  domain or leaves it unbound, so only the runs with eight ranks a node
  are bound, each to its domain.
- **Variables that name a file of the project, and launcher options.**
  `ROMIO_HINTS`, and in the HPC-X job `--mca io romio321` as the variable
  `OMPI_MCA_io`, are set by `env` in each run's `prefix`, text passed
  through as written.
- **Choices made at submission.** The cases of the stress jobs, the node
  count, `TREEAMR_MPI=system` and `STRESS_BASEDIR` are edits of the spec
  (or another recipe of the site's profile), not arguments.

On 2026-11-18 SimLaunch (its commit 6aff4b7) closed two of these, and
Erik asked for the specs to follow: `placement = "numa"` gives a rank
the D/R domains from i·D/R on, so every run of `checkpoint-mpi.jl` is
bound, its rank to the cores the script's `--cpu-bind=cores` gave it;
and a run's `vars` reach every rank under either launcher, so the
HPC-X job sets `OMPI_MCA_io` there. The same release writes `prefix`
and `vars` as they are, without expanding `$PROJECT`, so a run names
its ROMIO hint set by `STRESS_HINTS` and `bench/checkpoint_stress.jl`
points `ROMIO_HINTS` at the file before MPI starts.

The filter packages came back the same day, without a key: SimLaunch
(at 55fc0a2) keeps its environment kinds, and the benchmarks got a
project of their own, `bench/Project.toml`, which takes this checkout by
the path `..` and adds MPI, HDF5, TreeAMR and H5Zzstd, H5Zlz4 and
H5Zbitshuffle. The study is a snapshot of `bench/`: SimLaunch follows
the path source up, copies the whole checkout and makes `bench/` the
study's project, so the specs' commands lost their `bench/` and need no
`env = "test"`; the package's and the test environment's Project.toml
are unchanged, and so is CI. (The first reading, that without an
environment kind for it such a project would be ignored, was wrong: the
snapshot of a subdirectory is the way.) `checkpoint-mpi.jl` measures every filter
setting again, as the script did, and asks for 6 hours. Checked on the
laptop only (study `treeio-bench`): `snapshot`, `prepare` and the smoke
spec, whose two runs measured all seven settings.

Later that day SimLaunch (at d020f5e) moved Symmetry's profile out of
the package into the user's own, `~/.config/simlaunch/sites/symmetry.toml`,
unchanged, and added `domains_per_rank`, which binds a rank to a fixed
number of domains whatever the number of ranks. The specs keep a rank's
share: `checkpoint-mpi.jl` gives a rank the cores of a node divided by
its ranks, which one domain a rank could not hold, and the stress jobs
are not placed. The three generated scripts came out byte for byte as at
55fc0a2, so job 605468, then two hours into its run, went on.

The scripts stay until a run of each spec has been compared with theirs
(`PLAN.md`, "Cluster jobs through SimLaunch").
`bench/symmetry_checkpoint_mpi.sh` was deleted on 2026-11-18, after the
comparison with job 602671 and the spec's jobs 602743 and 605468.

The stress jobs' comparison the same day (`PLAN.md`, step 3) changed
two things. The HPC-X spec takes the profile's `mpiabi` recipe, HPC-X
behind mpi_abi_wrapper, instead of `hpcx`, HPC-X's `libmpi` loaded
directly: under the latter, HDF5_jll takes its Open MPI build, whose
OpenMPI_jll does not load beside HPC-X's PMIx, and `checkpoint_stress.jl`
loaded TreeIOHDF5 in every mode, so neither the spec nor the script could
run (the script since the package left TreeAMR, where HDF5 was an
extension that the modes below it never loaded). `checkpoint_stress.jl`
now loads TreeIOHDF5 with HDF5, only in the modes that save through it,
and removes its last save itself, since the `[after]` command that was to
do it runs when the job directory is already read-only.

Behind the wrapper, the ROMIO cases crashed with a smashed stack; without
it they ran, and showed that HPC-X's ROMIO loses data under data sieving
as MPICH's did (16 of 200 saves), and nothing with it off, which "The
hints" above left open for Open MPI; OMPIO lost nothing. The part files
that replaced the shared file need neither, since no file has two
writers. The crash was traced to
the wrapper: HPC-X's ROMIO plugin calls public `MPI_*` functions, and
behind the wrapper they bind to its ABI library, whose 32-byte status
overruns the wrapper's 24-byte Open MPI one (`PLAN.md`, step 3).
mpi_abi_wrapper 1.2.1, released and installed the same day, binds them to
Open MPI again; behind it the spec ran all seven cases, ROMIO included
(job 605722). The loss under data sieving did not recur there, nor in
600 saves each with and without the wrapper on the same nodes (job
605739): it comes and goes, as it did under MPICH. With that the two
stress scripts and `bench/simwatch.sh` were deleted the same day, the
last of the hand-written Symmetry scripts.

On 2026-11-19 SimLaunch (at db87490) named kinds of node in the site
profiles, spread an `mpiexec` run's ranks evenly over its nodes, and
stopped passing the caller's `JULIA_CPU_TARGET` to jobs. The specs
needed no change. They run on Symmetry's default kind, `amd`, in `amdq`
and without cn112, as before. Every run of the HPC-X job has eight
ranks on each of the four nodes, which the explicit `--host` list now
gives `mpiexec` but which it already got from Slurm. A job sets
`znver2`, the target its caches were compiled for, as before. Against
the scripts that jobs 605468, 605553 and 605722 ran, the generated
scripts differ only in those lines, in code for chains of jobs, which
these specs do not use, and in the `[after]` command that no longer
deletes the last saves.

**TreeAMR as a WebAssembly module** (2027-01-01,
[#86](https://github.com/eschnett/TreeAMR.jl/issues/86), which asked
whether TreeAMR can run in a browser without PoCL). Erik asked for the
better approach, a pure-Julia backend or one for WebAssembly. Nothing has
to be special to WebAssembly: the compilers that exist,
[Whisk](https://github.com/SimonDanisch/Whisk.jl) and
[WasmTarget](https://github.com/GroupTherapyOrg/WasmTarget.jl), compile
ordinary Julia loops, and have one thread. Whisk was taken, because
WasmTarget refuses a program with calls it cannot resolve, and TreeAMR
has such calls on purpose. PoCL, GPUCompiler and LLVM stay among the
dependencies and do no harm as long as nothing calls them. A browser demo
with TreeWave came first, and lives there by Erik's choice; it replaced
two functions of TreeAMR, and he asked for the fixes here, with a test in
a CI job of its own.

- *What had to change.* `launch_transfer!` passed on a plain `args...`.
  `check_fold` asked `Base.promote_op` about a function it was not
  specialized on; a type parameter alone did not help, since the check
  was inlined into `_block_fold`, which is not specialized either, so it
  is `@noinline`, which compiles one small method per callback where
  specializing the fold would compile the fold. `fold_tags` had the same
  fault and was changed with it. The test then found a third place:
  interpolation in three dimensions ended the module in Base's fold of
  a tuple (`afoldl`), for `maximum(m -> maximum(m), ms)` and for
  `maximum(Iterators.flatten(ms))` alike, and became a loop
  (`highest_derivative`).
- *The launch path's compile time* is the same: `bench/firstcall.jl`
  compiles 239 methods in 9.99–10.03 s against `main`'s 240 in
  10.13–10.14 (Symmetry, one thread, three alternating runs each, job
  662203; taken before `highest_derivative`, which it does not reach).
- *Left as it is:* `flag_blocks` returns a vector whose element type
  follows its values, which ended the demo on a mesh where every block was
  marked; the demo fills a vector of one type itself **(open)**.
- *The job's steps* ran on Symmetry's login node before they were put on
  GitHub (Julia 1.13.5, four threads): 93 s to precompile, 2 min 8 s for
  the test, a module of 10.2 MB.
- *Without PoCL on threads.* Erik asked whether the same launcher would
  run TreeAMR natively on threads, as a demonstration or its opposite. It
  does, and is slower than PoCL up to 32 threads and faster at 64
  (`jobs/julia-kernels.toml`, job 662213; [CODE.md](CODE.md#the-cpu-backend)
  has the numbers).

## Releases

TreeAMR was registered in General on 2026-09-21; 0.1.1 was the first
release the downstreams took from the registry. 0.1.2 is the release the
H200 run of 2026-09-23 measured. 0.1.3 (2026-09-25) raised the Julia
floor to 1.11. 0.1.4 carried checkpointing (M9a), 0.1.5 the distribution
over MPI (M7), and 0.1.6 the fix for the `AllVariables` boundary hook on
a rank without blocks. 0.1.7 (2026-10-04) carried the rotating symmetry
(M12), together with the interpolator's second derivatives from `main`,
and 0.1.8 (2026-10-06) the device copy kernels. 0.2.0 (2026-10-09)
moved the checkpoints out into the companion package TreeIOHDF5, an API
break. 0.2.1 (2026-10-14) carried TreeGRRMHD's mesh requests — the
multi-set state vector, `map_blocks!`'s `workgroupsize`, per-set
boundary hooks in `regrid!`, the multi-set `adapt_to_initial_data!`,
outflow faces and the bounded prolongation. 0.2.2 (2026-10-16) carried
TreeGRRMHD's AMR-7 to AMR-10 — bounded point values, conservative
staggered sets, symmetric walls and the relative boundary hook — and
0.2.3 (2026-10-16) raised the Julia floor to 1.13, 0.2.4 carries the
nested-mesh ghost fill (M13), 0.2.5 the half turn (M14), 0.2.6 the folds over points (M15), and 0.2.7 the element centering (M16). 0.2.11 (2026-11-24) made the communicator verbs public (TreeGRRMHD's AMR-13), and 0.2.12 (2026-11-25) carries the ghosts interpolated across a glue with closed ownership and the appendix (M20 step 4), opt-in and so a patch release. 0.3.0 (2026-11-27) carries the closed blocks (M22), an API break for every downstream, and 0.3.1 (2026-11-30) the symmetries on patches (M21), opt-in and so a patch release.
0.3.2 (2026-12-01) carries Lagrange interpolation on a forest of patches
for a set interpolated across its glues (M23), and 0.3.3 (2026-12-01)
the states kept unified by construction. 0.3.4 (2026-12-03) changes
nothing under `src/`: it is the first release that holds the shared
test code of every Tree* repository, `test/shared/TreeTests.jl` and
`ci/gate.sh`, which the other repositories read from the TreeAMR their
test environment has ([TESTING.md](TESTING.md#shared-test-code)); until
it, a repository that used them took TreeAMR from `main` through
`[sources]`. Their names are an interface from this release on. 0.3.5
(2026-12-03) refuses an edge or a face set across a glue that exchanges
its axes when it is interpolated across its glues or unified without a
ghost fill, as the ghost fill of a set that copies already did, and a
unify schedule for a set that copies onto a patch corner's line, as the
ghost fill already did ([Ghost filling](#ghost-filling)). 0.3.6
(2026-12-06) lets a field set declare its variables as components of
Cartesian tensors, from which its parities and turns follow (M24),
opt-in and so a patch release. 0.3.7 (2026-12-09) changes nothing under
`src/`: the processes of a suite report their outcome under their
group's label, so that a gate run killed at its time limit is no longer
read as passed (eschnett/TreeAMR.jl#68), and `TESTING.md`'s transition
moved to this file. 0.3.8 (2026-12-10) makes a schedule's build on a
forest of patches several times faster, with the same schedule: the
interpolated ghosts are located against tables formed once rather than
per ghost, the connectivity is read through its concrete type, and
stage A's search is threaded ([What the ghost fill
costs](#what-the-ghost-fill-costs)). 0.3.9 (2026-12-10) carries the
chart components across sets and glues (M25, TreeGRRMHD's AMR-16): a
component in a patch's chart basis, the `SetGroup` of the sets that hold
a field's components, and one table layout over the forest's catalogue
of maps for every set. It is opt-in, and a set declared as before fills
as before, so it is a patch release; the tables' layout is a change of
the companion interface, which TreeIOHDF5's next release follows.
0.3.10 (2026-12-11) gives a group's and a pair's members their own
boundary hooks in `regrid!`, `group => (schedules, hooks)` (TreeGRRMHD's
AMR-22), and refuses a tuple as the call's `boundary`, which no release
documented; it adds to the API, and so is a patch release.
0.3.11 (2026-12-12) compiles point location and the chain rule through
an atlas on a device for a forest of patches without folds, the full
thirteen-patch ball, which no release since 0.3.1 did; a fix, and so a
patch release.
0.3.12 (2026-12-14) takes a group or a pair as an element of
`adapt_to_initial_data!`'s several-set form (TreeGRRMHD's AMR-23), and
refuses a tuple as that form's `boundary`, as `regrid!` does since
0.3.10; it also adds `kept_blocks`, the blocks a regrid keeps at their
level beside a glue, for TreeGeneralizedHarmonic's reduced balls
([Regridding](#regridding)). It adds to the API, and so is a patch
release; its registration, first opened on the merge of the first
change, was moved to the merge of the second.
0.4.0 (2026-12-15) moves TreeAMR to KernelAbstractions 0.10 (M18), whose
CPU backend, PoCL, compiles every kernel as device code: every function an
application hands to a kernel must be device code on the CPU too, and the
device packages' floors rise to CUDA 6.5.1, AMDGPU 2.11 and Metal 1.12.1.
No name, argument or keyword changed, but code that ran on the CPU can
stop compiling, so it is a breaking release, with a migration note and
release notes in its registration
([JuliaRegistries/General#180668](https://github.com/JuliaRegistries/General/pull/180668)).
Erik kept it to the port alone. TreeIOHDF5, TreeMultiPatch, TreeWave and
TreeHydro were ported on branches of their own and tested against it
before the merge.
0.4.1 (2026-12-16) caps a CPU launch by owner at 64 work-items a
workgroup (`TREEAMR_CPU_WORKGROUP`), which stops the PoCL crash TreeGRRMHD
met with a heavy kernel ([M18](#m18--kernelabstractions-010));
a patch release.
0.4.2 (2026-12-21) brings the checkpoints back from TreeIOHDF5 as an
extension on HDF5 ([M26](#m26--checkpoints-back-in-treeamr)), with a
migration note; it adds five exports and changes none, and so is a patch
release. TreeIOHDF5 0.2.15 (2026-12-22), its last, re-exports them.
0.4.3 (2026-12-24) carries `glue_positive`, interpolation across a glue
without negative weights (TreeGRRMHD's AMR-18, [Operators](#operators)),
opt-in and so a patch release.
0.4.4 (2026-12-29) launches every function of an application in whole
workgroups that follow from the block's shape, so that a boundary hook, an
initial condition or a `map_blocks!` kernel that calls `cos` or `exp`
gives the same bits from its first launch on and at every thread count
([M18](#m18--kernelabstractions-010)); a fix of what 0.4.0 to 0.4.3 got
wrong on Linux, and so a patch release.
0.4.5 (2026-12-30) launches no application's kernel in a workgroup two
rows deep, in which PoCL did not finish compiling TreeGRRMHD's tabulated
initial state (AMR-25, [M18](#m18--kernelabstractions-010)); a fix of what
0.4.4 brought on, and so a patch release.
0.4.6 (2027-01-01) lets a program that uses TreeAMR be compiled ahead of
time, to WebAssembly for one
([Development environment and CI](#development-environment-and-ci),
*TreeAMR as a WebAssembly module*), and keeps the bounded conservative
prolongation finite for ForwardDiff's dual numbers on flat data
(eschnett/TreeAMR.jl#84); no name and no floating-point result changes,
and so a patch release. The repository keeps no
changelog; the release commit says what changed.
