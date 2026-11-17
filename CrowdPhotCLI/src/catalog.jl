# Catalogs (docs/src/cli/index.md, "Formats"; photometry_image.md, "The catalog's metadata"): Parquet files of flat
# columns of numbers, booleans and strings, behind one write/read pair.  The file's key-value metadata holds the
# catalog's values as strings, and the same values and each column's unit in the forms astropy (`table_meta_yaml`)
# and pandas (`PANDAS_ATTRS`) read on their own.

_datatype(::Type{Float64}) = "float64"
_datatype(::Type{Float32}) = "float32"
_datatype(::Type{Int64}) = "int64"
_datatype(::Type{Int32}) = "int32"
_datatype(::Type{Int16}) = "int16"
_datatype(::Type{Int8}) = "int8"
_datatype(::Type{UInt8}) = "uint8"
_datatype(::Type{Bool}) = "bool"
_datatype(::Type{<:AbstractString}) = "string"
_datatype(T::Type) = cli_error("a catalog column can't hold $T values")

# YAML's single-quoted scalar, which needs only its quote doubled.
_yaml(s::AbstractString) = "'" * replace(s, "'" => "''") * "'"

# A JSON string.
function _json(s::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in s
        if c == '"' || c == '\\'
            print(io, '\\', c)
        elseif c < ' '
            print(io, "\\u", string(UInt16(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return String(take!(io))
end

"astropy's `table_meta_yaml`: each column's name, unit and datatype, then the values as the table's `meta`."
function astropy_meta(names, types, units::AbstractDict, meta::AbstractDict)
    lines = ["datatype:"]
    for (n, T) in zip(names, types)
        u = get(units, n, "")
        push!(lines, "- {name: $(_yaml(n)), " * (isempty(u) ? "" : "unit: $(_yaml(u)), ") * "datatype: $(_datatype(T))}")
    end
    if !isempty(meta)
        push!(lines, "meta: !!omap")
        append!(lines, "- {$(_yaml(k)): $(_yaml(meta[k]))}" for k in sort!(collect(keys(meta))))
    end
    return join(lines, '\n')
end

"pandas' `PANDAS_ATTRS`: the values as a JSON object, read as `DataFrame.attrs`."
pandas_attrs(meta::AbstractDict) = "{" * join(("$(_json(k)): $(_json(meta[k]))" for k in sort!(collect(keys(meta)))), ", ") * "}"

"""
    write_catalog(path, columns; units = Dict(), meta = Dict(), row_groups = nothing, statistics = String[])

Write the catalog `columns` (pairs `name => vector`, in order, or a NamedTuple) to the Parquet file `path`.
`units` gives columns' units (astropy's names, such as `"pix"`, `"deg"`, `"nJy"`); `meta` the catalog's values, as
strings.  The file's key-value metadata holds `meta`, `table_meta_yaml` and `PANDAS_ATTRS`, and astropy's
`table::len::<column>` (each string column's width).  `row_groups` splits the rows into Parquet row groups, as
consecutive ranges covering them all, in order (one group without it); `statistics` names the columns whose
minimum and maximum each row group records.
"""
function write_catalog(path::AbstractString, columns; units::AbstractDict = Dict{String, String}(), meta::AbstractDict = Dict{String, String}(),
                       row_groups::Union{Nothing, AbstractVector{<:UnitRange}} = nothing, statistics::AbstractVector{<:AbstractString} = String[])
    cols = columns isa NamedTuple ? [String(k) => v for (k, v) in pairs(columns)] : [String(first(p)) => last(p) for p in columns]
    names = first.(cols)
    allunique(names) || cli_error("catalog $path: column names repeat")
    n = length(last(cols[1]))
    all(c -> length(last(c)) == n, cols) || cli_error("catalog $path: columns of different lengths")
    for (k, v) in meta
        (k isa String && v isa String) || cli_error("catalog $path: metadata must be strings (Parquet's are), got $k => $(repr(v))")
        (k in ("table_meta_yaml", "PANDAS_ATTRS") || startswith(k, "table::len::")) && cli_error("catalog $path: $k is written from the other metadata")
    end
    for k in keys(units)
        k in names || cli_error("catalog $path: a unit for $(repr(k)), which is not a column")
    end
    types = [eltype(last(c)) for c in cols]
    kv = Dict{String, Any}(meta)
    kv["table_meta_yaml"] = astropy_meta(names, types, units, meta)
    kv["PANDAS_ATTRS"] = pandas_attrs(meta)
    # astropy reads a string column at the width its writer records here (characters), and warns without it
    for (n, T, c) in zip(names, types, last.(cols))
        T <: AbstractString && (kv["table::len::$n"] = string(max(1, maximum(length, c; init = 0))))
    end
    for c in statistics
        c in names || cli_error("catalog $path: statistics for $(repr(c)), which is not a column")
    end
    table = NamedTuple{Tuple(Symbol.(names))}(Tuple(last.(cols)))
    data = table
    if row_groups !== nothing && !isempty(row_groups)
        (first(first(row_groups)) == 1 && last(last(row_groups)) == n && all(i -> last(row_groups[i]) + 1 == first(row_groups[i + 1]), 1:(length(row_groups) - 1)) &&
         all(!isempty, row_groups)) || cli_error("catalog $path: the row groups must be consecutive ranges covering rows 1 to $n")
        data = Tables.partitioner(r -> map(c -> view(c, r), table), row_groups)
    end
    # an empty column has no minimum or maximum (Parquet2 would fail computing them)
    Parquet2.writefile(path, data; metadata = kv, (isempty(statistics) || n == 0 ? (;) : (; compute_statistics = collect(String, statistics)))...)
    return path
end

"""
    read_catalog(path) -> (columns, meta)

A catalog written by [`write_catalog`](@ref): its columns as a NamedTuple of vectors, and its key-value metadata.
"""
function read_catalog(path::AbstractString)
    ds = Parquet2.Dataset(path)
    cols = map(collect, Tables.columntable(ds))
    return cols, Dict{String, String}(String(k) => String(v) for (k, v) in Parquet2.metadata(ds))
end
