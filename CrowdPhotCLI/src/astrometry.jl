# The run's astrometry (docs/src/cli/astrometry.md): the `[astrometry]` table, which `photometry image` and `register`
# both read.

const REFERENCE_KINDS = ("gaia_dr3", "catalog", "mean", "image")

"""
    astrometry_reference(cfg) -> Union{Nothing, Tuple{String, Dict}}

The run's astrometric reference, `(kind, table)` from `[astrometry.reference.<kind>]`, or `nothing` without one
(every image's file WCS is then used as it is).  More than one reference is an error.  The table's keys are the
reference's to check.
"""
function astrometry_reference(cfg::Config)
    r = subtable(cfg, "astrometry.reference")
    r === nothing && return nothing
    bad = sort!([k for k in keys(r) if k ∉ REFERENCE_KINDS])
    isempty(bad) || cli_error("unknown reference $(join("[astrometry.reference." .* bad .* "]", ", ")); valid: $(join(REFERENCE_KINDS, ", "))")
    for k in keys(r)
        r[k] isa AbstractDict || cli_error("[astrometry.reference.$k] must be a table, not $(repr(r[k]))")
    end
    length(r) > 1 && cli_error("$(join("[astrometry.reference." .* sort!(collect(keys(r))) .* "]", " and ")) are each a reference: set one of them")
    isempty(r) && return nothing
    k = only(keys(r))
    return (k, r[k])
end
