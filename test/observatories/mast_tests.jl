# Streaming Roman files from MAST (roman/mast.jl), against a local server that plays MAST's locator and S3.  No network.
import CrowdPhot
using CrowdPhot.Roman: is_mast, mast_identity, load_image, load_metadata, provenance, _mast_fetch, _mast_tree, MAST_LOCATOR, MAST_PINNED, MAST_URLS, MAST_SIGNED
using ASDF
using Dates
import GWCS
import MD5
using OrderedCollections: OrderedDict
using Sockets
using Test

# A synthetic L2 file's bytes, with the three values that say how it was made.
function synthetic_l2(dir; cal = "1.2.0", sdf = "2026.4.2", context = "roman_0104.pmap", ny = 30, nx = 40, with_wcs = true)
    nd(a, T) = ASDF.NDArray(ASDF.LazyBlockHeaders(), nothing, a, reverse(collect(size(a))), T, nothing)
    h = Dict{String, Any}("NAXIS" => 2, "NAXIS1" => nx, "NAXIS2" => ny, "CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => 20.5,
                          "CRPIX2" => 15.0, "CRVAL1" => 250.4, "CRVAL2" => 36.46, "CD1_1" => -3e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3e-5)
    GWCS.write_asdf(joinpath(dir, "wcs.asdf"), GWCS.parse_fits_wcs(h))
    wcs = ASDF.load(joinpath(dir, "wcs.asdf"); extensions = true)["wcs"]
    data = Float32[(i + 2j) % 17 for i in 1:nx, j in 1:ny]
    meta = OrderedDict("exposure" => OrderedDict("effective_exposure_time" => 100.0), "instrument" => OrderedDict("optical_element" => "F213"),
                       (with_wcs ? ("wcs" => wcs,) : ())..., "calibration_software_version" => cal, "sdf_software_version" => sdf,
                       "ref_file" => OrderedDict("crds" => OrderedDict("context" => context, "version" => "14.0.6")))
    tree = OrderedDict("roman" => OrderedDict("meta" => meta, "data" => nd(data, "float32"), "err" => nd(fill(0.5f0, nx, ny), "float32"),
                                              "var_poisson" => nd(fill(0.1f0, nx, ny), "float32"), "dq" => nd(zeros(UInt32, nx, ny), "uint32")))
    path = joinpath(dir, "l2_$(cal)_$(nx)_$(with_wcs).asdf")
    ASDF.save(path, tree)
    return path
end

# The server: `files` by name, with the MD5 the archive gives for each; `gets` counts S3's requests and `asks` the
# locator's, which refuses the next `busy` as too many.  With `signed`, the locator gives presigned URLs, as for a file
# not yet in MAST's public bucket, expiring at `expires`, each numbered by the ask that gave it; S3 refuses those before
# number `valid_from`.
Base.@kwdef mutable struct FakeMAST
    files::Dict{String, Vector{UInt8}} = Dict()
    md5::Dict{String, String} = Dict()
    gets::Int = 0
    asks::Int = 0
    busy::Int = 0
    signed::Bool = false
    expires::String = ""
    valid_from::Int = 0
end

function serve(f::FakeMAST)
    port, server = listenany(ip"127.0.0.1", 18000)
    @async while isopen(server)
        sock = try
            accept(server)
        catch
            break
        end
        @async try
            lines = collect(Iterators.takewhile(!isempty, eachline(sock)))
            target = split(lines[1])[2]
            reply(status, hs, body) = (write(sock, "HTTP/1.1 $status X\r\n" * join(("$k: $v\r\n" for (k, v) in hs)) * "Content-Length: $(length(body))\r\nConnection: close\r\n\r\n"); write(sock, body))
            if startswith(target, "/locate?product_name=") && f.busy > 0
                f.busy -= 1
                reply(429, [], "Too Many Requests")
            elseif startswith(target, "/locate?product_name=")
                f.asks += 1
                url = "http://127.0.0.1:$port/s3/$(split(target, '=')[2])"
                reply(200, [], f.signed ? "{\"url\": \"$url?n=$(f.asks)\", \"type\": \"presigned\", \"expires_at\": \"$(f.expires)\"}" :
                                         "{\"url\": \"$url\", \"type\": \"public\", \"expires_at\": null}")
            else
                f.gets += 1
                name = basename(first(split(target, '?')))
                n = match(r"\?n=(\d+)", target)
                if haskey(f.files, name) && (n === nothing || parse(Int, n[1]) >= f.valid_from)
                    b = f.files[name]
                    m = match(r"bytes=(\d+)-(\d+)", only(filter(l -> startswith(lowercase(l), "range:"), lines)))
                    a, e = parse(Int, m[1]), min(parse(Int, m[2]), length(b) - 1)
                    reply(206, ["Content-Range" => "bytes $a-$e/$(length(b))", "x-amz-meta-content-md5" => uppercase(f.md5[name])], b[(a + 1):(e + 1)])
                else
                    reply(403, [], "AccessDenied")
                end
            end
        finally
            close(sock)
        end
    end
    return port, server
end

@testset "Streaming from MAST" begin
    locator = MAST_LOCATOR[]
    dir = mktempdir()
    f = FakeMAST()
    port, server = serve(f)
    MAST_LOCATOR[] = "http://127.0.0.1:$port/locate?product_name="
    try
        name = "r0000101001001001001_0001_wfi01_f213_cal.asdf"
        p = "mast:" * name
        # the file on MAST, as a new process sees it
        put!(b) = (f.files[name] = b; f.md5[name] = bytes2hex(MD5.md5(b)); empty!(MAST_PINNED))
        local_path = synthetic_l2(dir)
        put!(read(local_path))

        @test is_mast(p) && !is_mast(local_path)
        @test CrowdPhot.image_name(p) == "r0000101001001001001_0001_wfi01_f213_cal"
        @test CrowdPhot.image_loader(p) === :roman
        @test_throws ArgumentError CrowdPhot.load_metadata(p; loader = :generic_fits)
        @test_throws ArgumentError mast_identity("mast:a/b.asdf")
        @test_throws "S3 answered 403" mast_identity("mast:missing.asdf")
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test_throws "CROWDPHOT_OFFLINE" mast_identity(p)
        end

        # the identity, kept: no request the second time
        id = mast_identity(p)
        @test id == (; name, size = filesize(local_path), md5 = f.md5[name], sdf_software_version = "2026.4.2",
                     calibration_software_version = "1.2.0", crds_context = "roman_0104.pmap")
        g = f.gets
        @test mast_identity(p) === id && f.gets == g
        @test provenance(p) == provenance(local_path)

        # the S3 URL, kept: the locator is asked once
        a = f.asks
        load_metadata(p); load_image(p; area = nothing)
        @test f.asks == a

        # too many requests: asked again
        empty!(MAST_PINNED); empty!(MAST_URLS); f.busy = 1
        @test mast_identity(p) == id && f.busy == 0 && f.asks == a + 1

        # metadata and pixels as the local file's
        md, ml = load_metadata(p), load_metadata(local_path)
        @test (md.ny, md.nx, md.band) == (ml.ny, ml.nx, ml.band) && md.to_sky(3.0, 4.0) == ml.to_sky(3.0, 4.0)
        im, il = load_image(p; area = nothing), load_image(local_path; area = nothing)
        @test all(isequal(getfield(im, k), getfield(il, k)) for k in (:data, :err, :weight, :dq, :var_poisson))
        # one whose metadata needs no block (here, without a GWCS; a Roman L2 file's GWCS is in its tree) takes the head alone
        put!(read(synthetic_l2(dir; with_wcs = false)))
        g = f.gets
        @test load_metadata(p).to_sky === nothing && f.gets == g + 1

        # a file larger than the head, in ranges written in place
        big = read(synthetic_l2(dir; ny = 600, nx = 700))
        put!(big)
        @test _mast_fetch(p) == big

        # bytes that are not the archive's
        f.md5[name] = "0"^32; empty!(MAST_PINNED)
        @test_throws "the bytes read have MD5" _mast_fetch(p)

        # a file replaced on MAST while the process uses it: an error, never a mix
        put!(read(local_path))
        mast_identity(p)
        kept = copy(MAST_PINNED)
        put!(read(synthetic_l2(dir; cal = "1.3.0")))
        merge!(MAST_PINNED, kept)
        @test_throws "calibration_software_version \"1.2.0\" → \"1.3.0\"" load_metadata(p)
        @test_throws Exception load_image(p; area = nothing)
        empty!(MAST_PINNED)                                      # a new process sees the new file
        @test mast_identity(p).calibration_software_version == "1.3.0"

        # a file not yet in MAST's public bucket: presigned URLs, which expire, so kept only in the process and only
        # until shortly before they do
        put!(read(local_path)); empty!(MAST_URLS)
        utc(t) = string(Dates.now(Dates.UTC) + t) * "+00:00"
        f.signed = true; f.expires = utc(Hour(1))
        a = f.asks
        load_metadata(p); load_image(p; area = nothing)
        @test f.asks == a + 1 && !haskey(MAST_URLS, p) && haskey(MAST_SIGNED, p)
        # one about to expire is asked for again at each read (here of the file's head), once for the read's ranges
        f.expires = utc(Second(30)); empty!(MAST_SIGNED)
        a = f.asks
        _mast_tree(p); _mast_tree(p)
        @test f.asks == a + 2
        a = f.asks; _mast_fetch(p)
        @test f.asks == a + 1
        # one that S3 refuses before then (expired early, or the file moved to the public bucket): asked for again, once
        f.expires = utc(Hour(1)); load_metadata(p)
        f.valid_from = f.asks + 1; a = f.asks
        @test load_metadata(p).ny == ml.ny && f.asks == a + 1
        # all the ranges of a whole-file read refused together: one new URL for them all
        f.valid_from = f.asks + 1; a = f.asks
        @test _mast_fetch(p) == read(local_path) && f.asks == a + 1
        # refused also at the URL just given: MAST doesn't give the file
        @test_throws "also at the URL MAST's locator gave just now" mast_identity("mast:missing.asdf")
        # the locator's times, in UTC
        @test CrowdPhot.Roman._utc("2026-12-17T00:01:23.039060+00:00") == DateTime(2026, 12, 17, 0, 1, 23)
        @test CrowdPhot.Roman._utc("2026-12-17T00:01:23+01:30") == DateTime(2026, 12, 16, 22, 31, 23)
        @test CrowdPhot.Roman._utc("2026-12-17T00:01:23Z") == DateTime(2026, 12, 17, 0, 1, 23)
        @test CrowdPhot.Roman._utc(nothing) === nothing && CrowdPhot.Roman._utc("soon") === nothing
    finally
        MAST_LOCATOR[] = locator
        empty!(MAST_PINNED); empty!(MAST_URLS); empty!(MAST_SIGNED)
        close(server)
    end
end
