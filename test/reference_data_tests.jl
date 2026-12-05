using Test
using CrowdPhot.ReferenceData: REGISTRY, REFERENCE_SETS, DataFile, DataValues, ReferenceSet, check_registry

@testset "the registry" begin
    # every set names existing entries, and is named after its loader
    @test check_registry() === nothing
    @test all(e -> e isa DataFile ? length(e.sha256) == 64 : e isa DataValues, values(REGISTRY))
    # a WFC3/IR set: a PSF per filter (each an STDPSF file), the encircled energies, the zeropoints
    s = REFERENCE_SETS["wfc3ir_v1"]
    @test s.loader === :wfc3ir && all(n -> REGISTRY[n] isa DataFile, values(s.entries.psf))
    z = REGISTRY[s.entries.zeropoints]
    @test z.columns == ["ABMAG", "VEGAMAG", "STMAG"] && z.rows["F160W"] == [25.941, 24.667, 28.182]
    # its problems, each named
    bad = Dict("x_v1" => ReferenceSet(loader = :wfc3ir, entries = (; psf = Dict("F160W" => "NOPE"))))
    @test_throws "set \"x_v1\" is not named wfc3ir_v<n>" check_registry(REGISTRY, bad)
    @test_throws "set \"x_v1\", psf: no registry entry \"NOPE\"" check_registry(REGISTRY, bad)
    @test_throws "entry \"a/b\" is not a valid file name" check_registry(Dict("a/b" => REGISTRY["WFC3IR_EE"]), Dict{String, ReferenceSet}())
    # an entry's own checks
    @test_throws "sha256 must be 64 lowercase hexadecimal digits" DataFile(url = "u", sha256 = "ABC", filename = "f.fits", bytes = 1, description = "", credit = "")
    @test_throws "filename must be a file's name" DataFile(url = "u", sha256 = "0"^64, filename = "a/f.fits", bytes = 1, description = "", credit = "")
    row = [1.0]; v = DataValues(columns = ["A"], rows = Dict("F" => row), source = "", description = "", credit = "")
    row[1] = 2.0
    @test v.rows["F"] == [1.0]          # its own copy
    @test_throws "every row must have a value per column" DataValues(columns = ["A", "B"], rows = Dict("F" => [1.0]), source = "", description = "", credit = "")
end

using CrowdPhot.ReferenceData: reference_file, reference_set, cache_dirs
using SHA: sha256
import CrowdPhot

@testset "reference sets and the cache" begin
    # the newest set by its number (v10 after v2), or one by name
    @test reference_set(:wfc3ir) == ("wfc3ir_v1", REFERENCE_SETS["wfc3ir_v1"])
    @test_throws "\"wfc3ir_v0\" is not a reference set of the wfc3ir loader; its sets: wfc3ir_v1" reference_set(:wfc3ir, "wfc3ir_v0")
    @test_throws "the loader nope has no reference sets" reference_set(:nope)
    mktempdir() do dir
        src, w, ro1, ro2 = (mkpath(joinpath(dir, d)) for d in ("source", "writable", "ro1", "ro2"))
        content = "a reference file\n"
        write(joinpath(src, "upstream.txt"), content)
        sha = bytes2hex(sha256(content))
        entry(; s = sha) = DataFile(url = "file://" * joinpath(src, "upstream.txt"), sha256 = s, filename = "upstream.txt", bytes = sizeof(content),
                                    description = "", credit = "")
        reg = Dict{String, Union{DataFile, DataValues}}("TEST_FILE" => entry(), "BAD_SHA" => entry(s = "0"^64), "TABLE" => REGISTRY["WFC3IR_ZEROPOINTS_2024"])
        withenv("CROWDPHOT_CACHE_WRITABLE" => w, "CROWDPHOT_CACHE_READONLY" => join((ro1, ro2), Sys.iswindows() ? ';' : ':')) do
            @test cache_dirs() == (; writable = w, readonly = [ro1, ro2])
            # not cached: an error offline, else downloaded into the loader's folder under the entry's name
            @test_throws "the reference file TEST_FILE (upstream.txt) is not in CrowdPhot's cache, and CROWDPHOT_OFFLINE forbids downloading it" reference_file("TEST_FILE"; loader = :test, offline = true, registry = reg)
            @test_throws "CROWDPHOT_OFFLINE forbids downloading it" withenv(() -> reference_file("TEST_FILE"; loader = :test, registry = reg), "CROWDPHOT_OFFLINE" => "yes")
            p = reference_file("TEST_FILE"; loader = :test, registry = reg)
            @test p == joinpath(w, "test", "TEST_FILE.txt") && read(p, String) == content
            # cached: found without a download (the source is gone), offline too
            mv(joinpath(src, "upstream.txt"), joinpath(src, "moved.txt"))
            @test reference_file("TEST_FILE"; loader = :test, offline = true, registry = reg) == p
            # a read-only copy is used when the writable cache lacks one; a copy whose checksum differs is not
            rm(p)
            q = joinpath(mkpath(joinpath(ro2, "test")), "TEST_FILE.txt"); write(q, content)
            write(joinpath(mkpath(joinpath(ro1, "test")), "TEST_FILE.txt"), "changed\n")
            @test reference_file("TEST_FILE"; loader = :test, offline = true, registry = reg) == q
            # a download that is not the registry's file is an error, and leaves nothing behind
            mv(joinpath(src, "moved.txt"), joinpath(src, "upstream.txt"))
            @test_throws "is not the registry's file: its SHA-256 is $sha" reference_file("BAD_SHA"; loader = :test, registry = reg)
            @test readdir(joinpath(w, "test")) == []
            @test_throws "\"TABLE\" is not a file of the reference registry" reference_file("TABLE"; loader = :test, registry = reg)
        end
    end
end

@testset "CROWDPHOT_OFFLINE" begin
    for (v, off) in (("1", true), ("TRUE", true), ("on", true), ("", false), ("0", false), ("off", false))
        @test withenv(CrowdPhot._offline, "CROWDPHOT_OFFLINE" => v) == off
    end
    @test withenv(CrowdPhot._offline, "CROWDPHOT_OFFLINE" => nothing) == false
    @test_throws "CROWDPHOT_OFFLINE must be 1, true, yes or on (or 0, false, no, off, or unset), not \"ture\"" withenv(CrowdPhot._offline, "CROWDPHOT_OFFLINE" => "ture")
    # a TAP query is refused before any request
    @test_throws "a query of the TAP service at https://example.invalid/tap needs the network, and CROWDPHOT_OFFLINE forbids it" withenv(
        () -> CrowdPhot.Sky.tap_request("https://example.invalid/tap", "SELECT 1"), "CROWDPHOT_OFFLINE" => "1")
end
