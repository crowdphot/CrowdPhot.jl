using CrowdPhotCLI: resolve_backend, has_hardware, main
using Test

@testset "resolve_backend" begin
    @test resolve_backend("cpu", "float64").kind === :cpu
    @test_throws "unknown backend \"tpu\"" resolve_backend("tpu", "float32")
    @test_throws "unknown precision \"float16\"" resolve_backend("cpu", "float16")
    @test_throws "Metal has no Float64" resolve_backend(["metal", "cpu"], "float64")
    @test_throws "empty list" resolve_backend(String[], "float32")
    # A vendor without hardware: strict alone, a warning in a list.
    absent = first(k for k in ("cuda", "amdgpu", "metal") if has_hardware(Symbol(k)) === false)
    @test_throws "backend \"$absent\" is not available: no $absent hardware found" resolve_backend(absent, "float32")
    @test (@test_logs (:warn, r"not available") resolve_backend([absent, "cpu"], "float32")).kind === :cpu
end

@testset "dispatcher" begin
    @test main(["--help"]) == 0
    @test redirect_stderr(devnull) do; main(["nope"]); end == 2
end
