module CrowdPhotCLI

using CrowdPhot
import KernelAbstractions
using PrecompileTools: @compile_workload
const KA = KernelAbstractions

include("backend.jl")

KA.@kernel function axpy_kernel!(y, a, @Const(x))
    i = KA.@index(Global)
    @inbounds y[i] += a * x[i]
end

# Probe: resolve the backend, then run one kernel on it, timing each step.
function probe_backend(args)
    precision = "float32"
    names = String[]
    for a in args
        startswith(a, "--precision=") ? (precision = String(split(a, "="; limit = 2)[2])) : push!(names, a)
    end
    isempty(names) && (names = ["gpu", "cpu"])
    t = @elapsed d = resolve_backend(length(names) == 1 ? only(names) : names, precision)
    println("backend: $(d.kind) ($(d.name)), $(Base.format_bytes(d.total_memory)) total, $(Base.format_bytes(d.free_memory)) free; resolved in $(round(t; digits = 2)) s")
    T = PRECISIONS[precision]
    t = @elapsed s = Base.invokelatest(run_axpy, d.backend, T, 2^20)
    println("axpy of 2^20 $(T) on $(d.kind): sum $(s), $(round(t; digits = 2)) s with compilation")
    return 0
end

function run_axpy(be, T, n)
    x = KA.allocate(be, T, n); y = KA.allocate(be, T, n)
    fill!(x, one(T)); fill!(y, one(T))
    axpy_kernel!(be)(y, T(2), x; ndrange = n); KA.synchronize(be)
    return sum(Array(y))
end

const USAGE = """
usage: crowdphot <command> [args]

commands:
  probe-backend [names...] [--precision=float32|float64]   resolve a backend and run one kernel on it
"""

"The dispatcher: `crowdphot`'s arguments in, an exit code out. The tests call it directly."
function main(args::Vector{String})
    (isempty(args) || args[1] in ("-h", "--help")) && (print(USAGE); return 0)
    cmd, rest = args[1], args[2:end]
    cmd == "probe-backend" && return probe_backend(rest)
    println(stderr, "crowdphot: unknown command $(repr(cmd))\n", USAGE)
    return 2
end

(@main)(args) = main(args)

@compile_workload begin
    run_axpy(KA.CPU(), Float32, 16); run_axpy(KA.CPU(), Float64, 16)
end

end
