# Backend resolution (docs/src/cli/index.md, "Backend and precision"): `backend` is a name or an ordered list of
# names; a single name is strict, a list falls back to the next name with a warning.

const GPU_PACKAGES = (cuda = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"),
                      amdgpu = Base.PkgId(Base.UUID("21141c5a-9bdb-4563-92ae-f87d6854732e"), "AMDGPU"),
                      metal = Base.PkgId(Base.UUID("dde4c033-4e86-420c-a63e-0dd931031962"), "Metal"))
const BACKEND_NAMES = ("cpu", "gpu", "cuda", "amdgpu", "metal")
const PRECISIONS = Dict("float32" => Float32, "float64" => Float64)

"A resolved backend: the KernelAbstractions backend, its kind, the device's name, and its memory in bytes."
struct Device
    kind::Symbol        # :cpu, :cuda, :amdgpu or :metal
    name::String
    backend::Any        # KernelAbstractions backend; its type comes from a package loaded at run time
    total_memory::Int
    free_memory::Int
end

# Whether the operating system shows the vendor's hardware, without loading its package (device files from
# GPUEnv.jl, MIT License); `nothing` where it can't tell (Windows), and the package is loaded and asked instead.
function has_hardware(kind::Symbol)
    kind === :metal && return Sys.isapple() && Sys.ARCH === :aarch64
    Sys.isapple() && return false       # CUDA.jl and AMDGPU.jl don't run on macOS
    Sys.islinux() || return nothing
    kind === :cuda && return ispath("/dev/nvidiactl") || ispath("/dev/nvidia0") || ispath("/usr/lib/wsl/lib/libcuda.so.1")  # the last under WSL2
    kind === :amdgpu && return ispath("/dev/kfd")
    return false
end

# Called through `invokelatest`: the package was loaded after the caller was compiled.
function query_device(kind::Symbol, m::Module)
    kind === :cuda && return Device(kind, m.name(m.device()), m.CUDABackend(), m.total_memory(), m.free_memory())
    kind === :amdgpu && ((free, total) = m.info(); return Device(kind, m.HIP.name(m.device()), m.ROCBackend(), total, free))
    kind === :metal && return Device(kind, String(m.device().name), m.MetalBackend(), m.total_memory(), m.free_memory())
    error("unknown GPU kind $kind")
end

cpu_device() = Device(:cpu, Sys.cpu_info()[1].model, KernelAbstractions.CPU(), Sys.total_memory(), Sys.free_memory())

"Load the vendor package of `kind` and return its device, or the reason it is unusable."
function gpu_device(kind::Symbol, T::Type)
    has_hardware(kind) === false && return "no $(kind) hardware found"
    kind === :metal && T === Float64 && return "Metal has no Float64"
    m = Base.require(GPU_PACKAGES[kind])
    Base.invokelatest(m.functional) || return "$(GPU_PACKAGES[kind].name).jl is not functional on this machine"
    return Base.invokelatest(query_device, kind, m)
end

# "gpu": the vendor whose device has the most memory, among those present and working (a node rarely has two).
function any_gpu_device(T::Type)
    tried = [gpu_device(k, T) for k in keys(GPU_PACKAGES)]
    found = filter(d -> d isa Device, tried)
    isempty(found) && return "no usable GPU: " * join(tried, "; ")
    return found[argmax([d.total_memory for d in found])]
end

device_for(name::String, T::Type) = name == "cpu" ? cpu_device() : name == "gpu" ? any_gpu_device(T) : gpu_device(Symbol(name), T)

"""
    resolve_backend(backend, precision) -> Device

The first backend of `backend` (a name or a vector of names) that works here, in `precision` (`"float32"` or
`"float64"`). A single name is strict: an error if it doesn't work. A list warns for each name it passes over and
errors only if none works.
"""
function resolve_backend(backend::Union{String, AbstractVector}, precision::String)
    names = backend isa String ? [backend] : backend
    isempty(names) && error("`backend` is an empty list")
    for n in names
        n isa String && n in BACKEND_NAMES || error("unknown backend $(repr(n)): expected one of $(join(repr.(BACKEND_NAMES), ", "))")
    end
    T = get(PRECISIONS, precision, nothing)
    T === nothing && error("unknown precision $(repr(precision)): expected \"float32\" or \"float64\"")
    "metal" in names && T === Float64 && error("`backend` names \"metal\" with precision \"float64\": Metal has no Float64")
    for (i, n) in enumerate(names)
        d = device_for(n, T)
        d isa Device && return d
        length(names) == 1 && error("backend \"$n\" is not available: $d")
        i == length(names) && error("none of the backends $(join(repr.(names), ", ")) is available; \"$n\": $d")
        @warn "backend \"$n\" is not available ($d); trying \"$(names[i + 1])\""
    end
end
