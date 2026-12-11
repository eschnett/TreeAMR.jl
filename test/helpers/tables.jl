# A field set's tables by the maps they hold (M25), for the tests that
# assert on the tables themselves: the catalogue's column of `r` quarter
# turns after the mirrors of the labels in `mask` (bits), and that column
# of a set's or a pair member's factors, variables and member. The tables
# are indexed by the forest's catalogue ("Variables and their symmetries"
# in CODE.md), so a test names a map rather than a column number.

turncolumn(forest, mask, r) = TreeAMR.cartesian_column(forest, mask, r)
factorcolumn(t::TreeAMR.MapTables, forest, mask, r) =
    Array(t.factors)[:, turncolumn(forest, mask, r)]
varcolumn(t::TreeAMR.MapTables, forest, mask, r) =
    Array(t.vars)[:, turncolumn(forest, mask, r)]
membercolumn(t::TreeAMR.MapTables, forest, mask, r) = t.member[turncolumn(forest, mask, r)]
factorcolumn(fs::FieldSet, mask, r) = factorcolumn(fs.tables, fs.forest, mask, r)
varcolumn(fs::FieldSet, mask, r) = varcolumn(fs.tables, fs.forest, mask, r)
membercolumn(fs::FieldSet, mask, r) = membercolumn(fs.tables, fs.forest, mask, r)

# Whether every map of the catalogue carries each variable of `fs` onto
# itself, unscaled: a forest of patches whose glues turn only the chart
# axes, as a Cartesian set sees them.
identity_tables(fs::FieldSet) =
    fs.tables === nothing ||
    (all(c -> Array(fs.tables.vars)[:, c] == 1:fs.nvars, axes(fs.tables.vars, 2)) &&
     !any(fs.tables.scaled))

# Two sets' tables equal, entry for entry, or both absent.
same_tables(a, b) =
    (a === nothing && b === nothing) ||
    (a !== nothing && b !== nothing && isequal(Array(a.factors), Array(b.factors)) &&
     Array(a.vars) == Array(b.vars) && a.member == b.member && a.scaled == b.scaled)

# Whether a group of a schedule over `forest` multiplies by a factor: its
# map turns or mirrors the Cartesian axes, or projects (M25), which a
# glue's turn of the chart axes alone does not.
function scales(forest, g)
    m = TreeAMR.map_catalogue(forest).maps[g.mapcol]
    return !(TreeAMR.isidentity(m.cart) && !TreeAMR.isprojected(m))
end

# The quarter turns of a stage-A or axis member's column.
member_turn(forest, col) =
    TreeAMR.turn_and_mirrors(forest, TreeAMR.map_catalogue(forest).maps[col].cart)[1]
