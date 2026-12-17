# CrowdPhot's catalogs as Parquet files (`CrowdPhot.write_catalog`, `CrowdPhot.read_catalog`): flat columns of numbers,
# booleans and strings behind one write/read pair.  The file's key-value metadata holds the catalog's values as
# strings, and the same values and each column's unit in the forms astropy (`table_meta_yaml`) and pandas
# (`PANDAS_ATTRS`) read on their own.
module CrowdPhotParquet2Ext

import CrowdPhot
import Parquet2
import Tables

_datatype(::Type{Float64}) = "float64"
_datatype(::Type{Float32}) = "float32"
_datatype(::Type{Int64}) = "int64"
_datatype(::Type{Int32}) = "int32"
_datatype(::Type{Int16}) = "int16"
_datatype(::Type{Int8}) = "int8"
_datatype(::Type{UInt8}) = "uint8"
_datatype(::Type{Bool}) = "bool"
_datatype(::Type{<:AbstractString}) = "string"
_datatype(T::Type) = throw(ArgumentError("a catalog column can't hold $T values"))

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

function CrowdPhot.write_catalog(path::AbstractString, columns; units::AbstractDict = Dict{String, String}(), meta::AbstractDict = Dict{String, String}(),
                       row_groups::Union{Nothing, AbstractVector{<:UnitRange}} = nothing, statistics::AbstractVector{<:AbstractString} = String[])
    cols = columns isa NamedTuple ? [String(k) => v for (k, v) in pairs(columns)] : [String(first(p)) => last(p) for p in columns]
    names = first.(cols)
    allunique(names) || throw(ArgumentError("catalog $path: column names repeat"))
    n = length(last(cols[1]))
    all(c -> length(last(c)) == n, cols) || throw(ArgumentError("catalog $path: columns of different lengths"))
    for (k, v) in meta
        (k isa String && v isa String) || throw(ArgumentError("catalog $path: metadata must be strings (Parquet's are), got $k => $(repr(v))"))
        (k in ("table_meta_yaml", "PANDAS_ATTRS") || startswith(k, "table::len::")) && throw(ArgumentError("catalog $path: $k is written from the other metadata"))
    end
    for k in keys(units)
        k in names || throw(ArgumentError("catalog $path: a unit for $(repr(k)), which is not a column"))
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
        c in names || throw(ArgumentError("catalog $path: statistics for $(repr(c)), which is not a column"))
    end
    table = NamedTuple{Tuple(Symbol.(names))}(Tuple(last.(cols)))
    data = table
    if row_groups !== nothing && !isempty(row_groups)
        (first(first(row_groups)) == 1 && last(last(row_groups)) == n && all(i -> last(row_groups[i]) + 1 == first(row_groups[i + 1]), 1:(length(row_groups) - 1)) &&
         all(!isempty, row_groups)) || throw(ArgumentError("catalog $path: the row groups must be consecutive ranges covering rows 1 to $n"))
        data = Tables.partitioner(r -> map(c -> view(c, r), table), row_groups)
    end
    # an empty column has no minimum or maximum (Parquet2 would fail computing them)
    Parquet2.writefile(path, data; metadata = kv, (isempty(statistics) || n == 0 ? (;) : (; compute_statistics = collect(String, statistics)))...)
    return path
end

function CrowdPhot.read_catalog(path::AbstractString; ranges::Union{Nothing, Pair{<:AbstractString}} = nothing, columns = nothing)
    ds = Parquet2.Dataset(path)
    meta = Dict{String, String}(String(k) => String(v) for (k, v) in Parquet2.metadata(ds))
    have = Set(Symbol.(names(ds)))
    keep = columns === nothing ? nothing : Tuple(Symbol(c) for c in columns if Symbol(c) in have)
    pick(t) = keep === nothing ? t : NamedTuple{keep}(Tuple(getproperty(t, k) for k in keep))
    if ranges === nothing
        keep === nothing && return map(collect, Tables.columntable(ds)), meta
        return NamedTuple{keep}(Tuple(collect(Tables.getcolumn(ds, k)) for k in keep)), meta    # only these columns are read
    end
    column, rs = ranges
    # the columns, empty, from the file's schema, without reading its data
    none() = (s = Tables.schema(ds); NamedTuple{s.names}(Tuple(Vector{T}(undef, 0) for T in s.types)))
    rs = [(a, b) for (a, b) in rs if a < b]            # [a, a) holds nothing
    isempty(rs) && return pick(none()), meta
    groups = _groups(ds, column, rs)
    isempty(groups) && return pick(none()), meta
    parts = [map(collect, Tables.columntable(g)) for g in groups]
    return pick(map((cs...) -> reduce(vcat, collect(cs)), parts...)), meta
end

# The row groups that can hold a row with `column` in one of the ranges [a, b) of `rs`.
function _groups(ds, column, rs)
    # a group can hold a row in [a, b) unless its statistics say otherwise; a group without them (or with NaN bounds,
    # which compare false with everything) is read
    unknown(v) = v === nothing || (v isa AbstractFloat && isnan(v))
    function wanted(g)
        s = Parquet2.ColumnStatistics(Parquet2.Column(g, column))
        (unknown(s.min) || unknown(s.max)) && return true
        return any(((a, b),) -> s.min < b && s.max >= a, rs)
    end
    return filter(wanted, collect(Parquet2.rowgroups(ds)))
end

function CrowdPhot._read_catalog_bytes(load!, n::Integer; ranges::Pair{<:AbstractString}, columns)
    buf = Vector{UInt8}(undef, n)                       # memory only where it is written
    buf[1:4] .= codeunits("PAR1")                       # the file's first bytes, which Parquet2 checks
    load!(buf, [(n - 7, n)])                            # the footer's length and the closing PAR1
    buf[(n - 3):n] == codeunits("PAR1") || throw(ArgumentError("not a Parquet file"))
    len = Int(ltoh(only(reinterpret(UInt32, buf[(n - 7):(n - 4)]))))
    load!(buf, [(n - 7 - len, n)])
    ds = Parquet2.Dataset(buf)
    groups = _groups(ds, first(ranges), last(ranges))
    load!(buf, [(Parquet2.startindex(c), Parquet2.endindex(c)) for g in groups for c in (Parquet2.Column(g, name) for name in columns)])
    column(name, T) = reduce(vcat, [collect(Parquet2.load(g, name)) for g in groups]; init = T[])
    types = Dict(zip(Tables.schema(ds).names, Tables.schema(ds).types))
    return NamedTuple{Tuple(Symbol.(columns))}(Tuple(column(c, types[Symbol(c)]) for c in columns))
end

end # module
