# Where the fits run (docs/src/cli/index.md, "Backend and precision"): `backend` is a name or an ordered list of
# names; a single name is strict, a list falls back to the next name with a warning.  `crowdphot backends` and every
# stage use these same functions.

const GPU_PACKAGES = (cuda = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"),
                      amdgpu = Base.PkgId(Base.UUID("21141c5a-9bdb-4563-92ae-f87d6854732e"), "AMDGPU"),
                      metal = Base.PkgId(Base.UUID("dde4c033-4e86-420c-a63e-0dd931031962"), "Metal"))
const BACKEND_NAMES = ("cpu", "gpu", "cuda", "amdgpu", "metal")
const PRECISIONS = Dict("float32" => Float32, "float64" => Float64)

"A resolved backend: its kind, the device's name, the KernelAbstractions backend, and the device's memory in bytes."
struct Device
    kind::Symbol        # :cpu, :cuda, :amdgpu or :metal
    name::String
    backend::Any        # its type comes from a package loaded at run time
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

# Called through `invokelatest`: the vendor's package was loaded after the caller was compiled.
function query_device(kind::Symbol, m::Module)
    kind === :cuda && return Device(kind, m.name(m.device()), m.CUDABackend(), m.total_memory(), m.free_memory())
    kind === :amdgpu && ((free, total) = m.info(); return Device(kind, m.HIP.name(m.device()), m.ROCBackend(), total, free))
    kind === :metal && return Device(kind, String(m.device().name), m.MetalBackend(), m.total_memory(), m.free_memory())
    error("unknown GPU kind $kind")
end

cpu_device() = Device(:cpu, Sys.cpu_info()[1].model, KernelAbstractions.CPU(), Sys.total_memory(), Sys.free_memory())

"""
    gpu_device(kind, T) -> Union{Device, String}

The device of GPU vendor `kind` (`:cuda`, `:amdgpu`, `:metal`) for precision `T`, loading the vendor's package only
when its hardware may be present, or the reason it can't be used.
"""
function gpu_device(kind::Symbol, T::Type)
    has_hardware(kind) === false && return "no $(kind) hardware found"
    kind === :metal && T === Float64 && return "Metal has no Float64"
    m = try
        Base.require(GPU_PACKAGES[kind])
    catch err
        return "$(GPU_PACKAGES[kind].name).jl failed to load: $(sprint(showerror, err))"
    end
    Base.invokelatest(m.functional) || return "$(GPU_PACKAGES[kind].name).jl is not functional on this machine"
    return Base.invokelatest(query_device, kind, m)
end

# "gpu": among the vendors present whose package works, the device with the most memory.  A machine with GPUs of
# two vendors most often pairs integrated graphics with a dedicated GPU, and the larger memory picks the latter.
function any_gpu_device(T::Type)
    tried = [gpu_device(k, T) for k in keys(GPU_PACKAGES)]
    found = filter(d -> d isa Device, tried)
    isempty(found) && return "no usable GPU: " * join(tried, "; ")
    return found[argmax([d.total_memory for d in found])]
end

device_for(name::String, T::Type) = name == "cpu" ? cpu_device() : name == "gpu" ? any_gpu_device(T) : gpu_device(Symbol(name), T)

"""
    check_backend(backend, precision) -> (names, T)

Check a `backend` setting (a name or an array of names) and a `precision` without looking at the machine: the
names, and the floating-point type.
"""
function check_backend(backend::Union{String, AbstractVector}, precision::String)
    names, T = backend_names(backend), precision_of(precision)
    "metal" in names && T === Float64 && cli_error("backend names \"metal\" with precision \"float64\": Metal has no Float64")
    return names, T
end

"The names of a `backend` setting, checked."
function backend_names(backend::Union{String, AbstractVector})
    names = backend isa String ? [backend] : String.(backend)
    isempty(names) && cli_error("backend is an empty list")
    for n in names
        n in BACKEND_NAMES || cli_error("unknown backend $(repr(n)): expected one of $(join(repr.(BACKEND_NAMES), ", "))")
    end
    return names
end

"The floating-point type of a `precision` setting, checked."
function precision_of(precision::String)
    T = get(PRECISIONS, precision, nothing)
    T === nothing && cli_error("unknown precision $(repr(precision)): expected \"float32\" or \"float64\"")
    return T
end

"""
    resolve_backend(backend, precision) -> Device

The first backend of `backend` (a name or an array of names) that works on this machine, in `precision`
(`"float32"` or `"float64"`).  A single name is strict: an error if it doesn't work.  A list warns for each name it
passes over, and errors only if none works.
"""
function resolve_backend(backend::Union{String, AbstractVector}, precision::String)
    names, T = check_backend(backend, precision)
    for (i, n) in enumerate(names)
        d = device_for(n, T)
        d isa Device && return d
        length(names) == 1 && cli_error("backend \"$n\" is not available: $d")
        i == length(names) && cli_error("none of the backends $(join(repr.(names), ", ")) is available; \"$n\": $d")
        @warn "backend \"$n\" is not available ($d); trying \"$(names[i + 1])\""
    end
end

"""
    use_run_cache!(run_dir)

Point PoCL's kernel cache (the CPU backend's compiled kernels) into the run, `<run_dir>/.cache/pocl`, unless the user
has set `POCL_CACHE_DIR`: PoCL never prunes its cache, and the run's jobs share their entries there.  Must run before
the first kernel launch, when PoCL reads it.
"""
function use_run_cache!(run_dir::AbstractString)
    haskey(ENV, "POCL_CACHE_DIR") && return ENV["POCL_CACHE_DIR"]
    dir = joinpath(run_dir, ".cache", "pocl")
    mkpath(dir)
    return ENV["POCL_CACHE_DIR"] = dir
end

"The backend a unit ran on, as its record states it."
device_record(d::Device) = Dict{String, Any}("kind" => string(d.kind), "device" => d.name)
