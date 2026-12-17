# A client of TAP services (IVOA Table Access Protocol): synchronous ADQL queries over HTTP, answered with a VOTable.

"""
A TAP query that failed: `transient` when trying again may work (a timeout, a server error, a lost connection),
not when the query itself is wrong.
"""
struct TAPError <: Exception
    msg::String
    transient::Bool
end
Base.showerror(io::IO, e::TAPError) = print(io, "TAP query failed: ", e.msg)

# The characters a form value keeps as they are (RFC 3986's unreserved); every other byte is percent-encoded.
_unreserved(c::UInt8) = UInt8('A') <= c <= UInt8('Z') || UInt8('a') <= c <= UInt8('z') || UInt8('0') <= c <= UInt8('9') || c in codeunits("-._~")
_form_escape(s::AbstractString) = join(_unreserved(c) ? Char(c) : "%" * uppercase(string(c; base = 16, pad = 2)) for c in codeunits(s))

"""
    tap_request(url, adql; timeout = Inf) -> String

Run `adql` as a synchronous query of the TAP service at `url` (its base: the query goes to `url/sync`) and return
the response, a VOTable.  A failure to connect, a timeout, and the server errors (HTTP 5xx, and 429) throw a
transient [`TAPError`](@ref); any other HTTP error a TAPError that is not.  The query is a GET, whose parameters are
in the URL: a POST's body can't be sent again when a reused connection turns out closed, which made every query
after a pause fail once (MAST, 2026-11-17).  With `CROWDPHOT_OFFLINE` set, it is an error, not a request.

`timeout` limits the whole request, in seconds.  There is no limit by default, since a full response of Gaia DR3 is
about 60 MB and takes many minutes on a slow connection.  Downloads.jl still gives up on a connection not made within
30 s, and on a transfer slower than 1 byte/s for 20 s.
"""
function tap_request(url::AbstractString, adql::AbstractString; timeout::Real = Inf)
    _offline() && throw(ArgumentError("a query of the TAP service at $url needs the network, and CROWDPHOT_OFFLINE forbids it"))
    query = "REQUEST=doQuery&LANG=ADQL&QUERY=" * _form_escape(adql)
    out = IOBuffer()
    r = Downloads.request(rstrip(url, '/') * "/sync?" * query; output = out, timeout, throw = false)
    r isa Downloads.RequestError && throw(TAPError("$url: $(r.message)", true))
    text = String(take!(out))
    r.status == 200 && return text
    transient = r.status >= 500 || r.status == 429
    # the service's own explanation, when it gave one
    msg = try
        read_votable(text)
        ""
    catch err
        err isa TAPError ? err.msg : ""
    end
    throw(TAPError("$url: HTTP $(r.status)" * (isempty(msg) ? "" : ": $msg"), transient))
end

function _child(node, name)
    for c in eachelement(node)
        tag(c) == name && return c
    end
    return nothing
end

# A VOTable datatype as a column's element type, and a cell's value: a null (an empty cell) is NaN, and is an error
# in an integer column, which has no NaN.
const _VOTABLE_TYPES = Dict("double" => Float64, "float" => Float32, "long" => Int64, "int" => Int64, "short" => Int64,
                            "unsignedByte" => Int64, "boolean" => Bool, "char" => String, "unicodeChar" => String)
_cell(::Type{T}, s, name) where {T <: AbstractFloat} = isempty(s) ? T(NaN) : parse(T, s)
_cell(::Type{Int64}, s, name) = isempty(s) ? throw(TAPError("column $name: a null in an integer column", false)) : parse(Int64, s)
_cell(::Type{Bool}, s, name) = s in ("T", "t", "true", "1")
_cell(::Type{String}, s, name) = String(s)

"""
    read_votable(text) -> (; names, units, columns)

The first table of a VOTable in `TABLEDATA` form: its column names, their units (`""` without one), and the columns,
typed by their datatypes (`double` → `Float64`, `float` → `Float32`, `long` and smaller integers → `Int64`, `char`
→ `String`), with nulls (empty cells) as `NaN`.  A response whose `QUERY_STATUS` is `ERROR` throws a
[`TAPError`](@ref) with the service's message, transient when the message is of a timeout.  A response that is not
well-formed XML (one cut short, say) throws a transient TAPError, since a table missing its end would read as fewer
rows.  Other statuses are ignored: some services mark complete results
`OVERFLOW`.
"""
function read_votable(text::AbstractString)
    # FlatNode checks that the document is well-formed: a response cut short would otherwise read as fewer rows
    doc = try
        parse(text, FlatNode)
    catch err
        err isa InterruptException && rethrow()
        throw(TAPError("the response is not well-formed XML (cut short?): $(first(text, 200))", true))
    end
    vot = _child(doc, "VOTABLE")
    vot === nothing && throw(TAPError("the response is not a VOTable: $(first(text, 200))", false))
    res = _child(vot, "RESOURCE")
    res === nothing && throw(TAPError("the VOTable has no RESOURCE", false))
    for info in eachelement(res)
        if tag(info) == "INFO" && get(info, "name", "") == "QUERY_STATUS" && get(info, "value", "") == "ERROR"
            msg = strip(string_value(info))
            # a service's own timeout is worth trying again; an error of the query is not
            throw(TAPError(msg, occursin(r"time\s*out|timed\s*out|timeout expired"i, msg)))
        end
    end
    table = _child(res, "TABLE")
    table === nothing && throw(TAPError("the VOTable has no TABLE", false))
    fields = [f for f in eachelement(table) if tag(f) == "FIELD"]
    names = [String(f["name"]) for f in fields]
    units = [String(get(f, "unit", "")) for f in fields]
    types = map(fields) do f
        dt = get(f, "datatype", "")
        haskey(_VOTABLE_TYPES, dt) || throw(TAPError("column $(f["name"]): datatype $(repr(dt)) is not read", false))
        get(f, "arraysize", "") != "" && dt != "char" && dt != "unicodeChar" && throw(TAPError("column $(f["name"]): arrays are not read", false))
        _VOTABLE_TYPES[dt]
    end
    columns = Any[T[] for T in types]
    data = _child(table, "DATA")
    td = data === nothing ? nothing : _child(data, "TABLEDATA")
    data !== nothing && td === nothing && throw(TAPError("the VOTable's data is not TABLEDATA", false))
    if td !== nothing
        for tr in eachelement(td)
            tag(tr) == "TR" || continue
            k = 0
            for cell in eachelement(tr)
                tag(cell) == "TD" || continue
                k += 1
                k <= length(names) || throw(TAPError("a row has more cells than the table has columns", false))
                push!(columns[k], _cell(types[k], string_value(cell), names[k]))
            end
            k == length(names) || throw(TAPError("a row has $k cells, not $(length(names))", false))
        end
    end
    return (; names, units, columns)
end
