# What the user sees: errors as one line, warnings without source locations, and every warning a unit gives kept
# for its record.

"An error in what the user gave (the configuration, the inputs): printed as one line, exit code 1."
struct CLIError <: Exception
    msg::String
end
Base.showerror(io::IO, e::CLIError) = print(io, e.msg)

"A mistake in the command line itself: printed with the usage, exit code 2."
struct UsageError <: Exception
    msg::String
end
Base.showerror(io::IO, e::UsageError) = print(io, e.msg)

cli_error(msg::AbstractString) = throw(CLIError(msg))

# Info and warnings without the `@ Module file:line` suffix, which means nothing to a user; errors and debug
# messages keep it.
function _metafmt(level, _module, group, id, file, line)
    color, prefix, suffix = Logging.default_metafmt(level, _module, group, id, file, line)
    return color, prefix, level < Logging.Error && level >= Logging.Info ? "" : suffix
end
console_logger(io::IO = stderr) = ConsoleLogger(io, Logging.Info; meta_formatter = _metafmt)

"A logger that passes everything to `parent` and keeps each warning's message, for a unit's record."
struct RecordingLogger <: AbstractLogger
    parent::AbstractLogger
    warnings::Vector{String}
    lock::ReentrantLock
end
RecordingLogger(parent::AbstractLogger) = RecordingLogger(parent, String[], ReentrantLock())
Logging.min_enabled_level(l::RecordingLogger) = min(Logging.Warn, Logging.min_enabled_level(l.parent))
Logging.shouldlog(::RecordingLogger, args...) = true
Logging.catch_exceptions(l::RecordingLogger) = Logging.catch_exceptions(l.parent)
function Logging.handle_message(l::RecordingLogger, level, message, _module, group, id, file, line; kwargs...)
    level >= Logging.Warn && lock(() -> push!(l.warnings, string(message)), l.lock)
    if level >= Logging.min_enabled_level(l.parent) && Logging.shouldlog(l.parent, level, _module, group, id)
        Logging.handle_message(l.parent, level, message, _module, group, id, file, line; kwargs...)
    end
    return nothing
end
