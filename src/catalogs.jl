# Catalogs as files: Parquet, flat columns of numbers, booleans and strings, with the catalog's values in the file's
# key-value metadata, also in the forms astropy (`table_meta_yaml`) and pandas (`PANDAS_ATTRS`) read on their own.
# Declared here; the methods are CrowdPhot's Parquet2 extension (ext/CrowdPhotParquet2Ext.jl).

"""
    write_catalog(path, columns; units = Dict(), meta = Dict(), row_groups = nothing, statistics = String[])

Write the catalog `columns` (pairs `name => vector`, in order, or a NamedTuple) to the Parquet file `path`.
`units` gives columns' units (astropy's names, such as `"pix"`, `"deg"`, `"nJy"`); `meta` the catalog's values, as
strings.  The file's key-value metadata holds `meta`, `table_meta_yaml` and `PANDAS_ATTRS`, and astropy's
`table::len::<column>` (each string column's width).  `row_groups` splits the rows into Parquet row groups, as
consecutive ranges covering them all, in order (one group without it); `statistics` names the columns whose
minimum and maximum each row group records.

Needs Parquet2.jl loaded (`using Parquet2`), which provides the method (CrowdPhot's Parquet2 extension).
"""
function write_catalog end

"""
    read_catalog(path; ranges = nothing, columns = nothing) -> (columns, meta)

A catalog written by [`write_catalog`](@ref): its columns as a NamedTuple of vectors, and its key-value metadata.
`columns` (names) returns only those of them the file has; without `ranges`, only those are read.
`ranges = column => [(a, b), ...]` reads only the row groups that can hold a row with `column` in one of the ranges
`[a, b)`, by each group's minimum and maximum of `column` (`write_catalog`'s `statistics`); a group without them is
read.  Every row of a group read is returned, so rows outside the ranges may be among them.

Needs Parquet2.jl loaded (`using Parquet2`), which provides the method (CrowdPhot's Parquet2 extension).
"""
function read_catalog end

"""
    _read_catalog_bytes(load!, n; ranges, columns) -> NamedTuple

The `columns` of a Parquet file of `n` bytes read in pieces, of the row groups [`read_catalog`](@ref)'s `ranges` would
read: `load!(buf, spans)` puts the bytes `a:b` of each `(a, b)` in `spans` at their places in `buf`, a vector of the
whole file's size whose other bytes are never set or read.
"""
function _read_catalog_bytes end
