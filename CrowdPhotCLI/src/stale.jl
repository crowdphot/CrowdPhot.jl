# Stale units (docs/src/cli/index.md, "Stale units"): a finished unit is stale when its recorded options or inputs
# differ from what the stage would use now.  Options are compared as they read back from a record (through TOML),
# so a value and its recorded form never differ.

"`d` as it reads back from a TOML file."
as_recorded(d::AbstractDict) = TOML.parse(sprint(io -> TOML.print(io, d; sorted = true)))

# A table's keys as dotted paths, nested tables flattened, an empty table kept as a value.
function _flatten!(out, d::AbstractDict, prefix)
    for (k, v) in d
        p = isempty(prefix) ? k : "$prefix.$k"
        v isa AbstractDict && !isempty(v) ? _flatten!(out, v, p) : (out[p] = v)
    end
    return out
end

_show(::Missing) = "(not set)"
_show(v::AbstractString) = repr(v)
_show(v::AbstractVector) = "[" * join(_show.(v), ", ") * "]"
_show(v::AbstractDict) = isempty(v) ? "{}" : "{" * join(("$k = $(_show(x))" for (k, x) in sort!(collect(v); by = first)), ", ") * "}"
_show(v) = string(v)

"""
    option_changes(old, new) -> Vector{String}

What differs between two option tables of tables (recorded, and current), one line each: `[loop].max_iter: 20 → 30`.
A table's entry that is not a table is compared as one value.
"""
function option_changes(old::AbstractDict, new::AbstractDict)
    changes = String[]
    for t in sort!(collect(union(keys(old), keys(new))))
        a, b = get(old, t, missing), get(new, t, missing)
        if a isa AbstractDict && b isa AbstractDict
            fa, fb = _flatten!(Dict{String, Any}(), a, ""), _flatten!(Dict{String, Any}(), b, "")
            for k in sort!(collect(union(keys(fa), keys(fb))))
                x, y = get(fa, k, missing), get(fb, k, missing)
                isequal(x, y) || push!(changes, "$(keyname(t, k)): $(_show(x)) → $(_show(y))")
            end
        elseif !isequal(a, b)
            push!(changes, "$t: $(_show(a)) → $(_show(b))")
        end
    end
    return changes
end

"What differs between the content hashes of a unit's inputs as recorded and as they are now, one line each."
function input_changes(old::AbstractDict, new::AbstractDict)
    changes = String[]
    for k in sort!(collect(union(keys(old), keys(new))))
        haskey(old, k) || (push!(changes, "input $k: new"); continue)
        haskey(new, k) || (push!(changes, "input $k: no longer read"); continue)
        old[k] == new[k] || push!(changes, "input $k: changed")
    end
    return changes
end

"Everything that makes a finished unit with record `rec` stale against the current `options` and `inputs` (none if fresh)."
unit_changes(rec::AbstractDict, options::AbstractDict, inputs::AbstractDict) =
    vcat(option_changes(get(rec, "options", Dict{String, Any}()), as_recorded(options)),
         input_changes(get(rec, "inputs", Dict{String, Any}()), as_recorded(inputs)))
