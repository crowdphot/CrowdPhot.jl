# Streaming Roman files from MAST (roman/mast.jl), against a local server that plays MAST's locator and S3: presigned
# URLs that expire, ranged GETs, the archive's MD5, and a file replaced while a process uses it.  No network.
import CrowdPhot
using CrowdPhot.Roman: is_mast, mast_identity, mast_fetch, mast_head, mast_url, load_image, load_metadata, MAST_LOCATOR, MAST_PINNED
using ASDF
using Dates: Dates, DateTime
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

# The server's state: the files it serves by name, the URL lifetime the locator signs, the URLs S3 refuses, and counts.
Base.@kwdef mutable struct FakeMAST
    files::Dict{String, Vector{UInt8}} = Dict()
    md5::Dict{String, String} = Dict()          # the archive's MD5 header, by name (absent: none)
    life::Int = 300                             # X-Amz-Expires of the URLs the locator signs
    stale::Int = 0                              # how many locator answers to come give a URL that expired a minute ago
    static::Bool = false                        # whether the locator gives static URLs, as for the open data bucket
    refused::Set{String} = Set()                # signatures S3 answers 403 to
    locates::Int = 0
    gets::Int = 0
    n::Int = 0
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
            line = readline(sock)
            headers = Dict{String, String}()
            while true
                l = readline(sock)
                isempty(strip(l)) && break
                k, v = split(l, ':'; limit = 2)
                headers[lowercase(strip(k))] = strip(v)
            end
            target = split(line)[2]
            reply(status, hs, body) = (write(sock, "HTTP/1.1 $status X\r\n" * join(("$k: $v\r\n" for (k, v) in hs)) * "Content-Length: $(length(body))\r\nConnection: close\r\n\r\n"); write(sock, body))
            if startswith(target, "/locate?product_name=")
                f.locates += 1
                name = split(target, '=')[2]
                f.n += 1
                t = Dates.now(Dates.UTC) - (f.stale > 0 ? Dates.Second(f.life + 60) : Dates.Second(0))
                f.stale > 0 && (f.stale -= 1)
                d = Dates.format(t, Dates.dateformat"yyyymmdd\THHMMSS") * "Z"
                url = "http://127.0.0.1:$port/s3/$name?X-Amz-Date=$d&X-Amz-Expires=$(f.life)&X-Amz-Signature=s$(f.n)"
                f.static ? reply(200, [], "{\"url\": \"http://127.0.0.1:$port/s3/$name\", \"type\": \"public\", \"expires_at\": null}") :
                reply(200, [], "{\"url\": \"$url\", \"type\": \"presigned\", \"expires_at\": \"$(t + Dates.Second(f.life))+00:00\"}")
            elseif startswith(target, "/s3/")
                f.gets += 1
                name = split(split(target, '?')[1], '/')[3]
                signed = occursin("X-Amz-Signature=", target)
                sig = signed ? match(r"X-Amz-Signature=(\w+)", target)[1] : "static"
                expired = signed && Dates.now(Dates.UTC) > DateTime(match(r"X-Amz-Date=(\w+)Z", target)[1], Dates.dateformat"yyyymmdd\THHMMSS") +
                                                           Dates.Second(parse(Int, match(r"X-Amz-Expires=(\d+)", target)[1]))
                if sig in f.refused || expired || !haskey(f.files, name)
                    reply(403, [], "AccessDenied")
                else
                    b = f.files[name]
                    m = match(r"bytes=(\d+)-(\d+)", headers["range"])
                    a, e = parse(Int, m[1]), min(parse(Int, m[2]), length(b) - 1)
                    hs = ["Content-Range" => "bytes $a-$e/$(length(b))", "ETag" => "\"$(bytes2hex(MD5.md5(b)))-1\""]
                    haskey(f.md5, name) && push!(hs, "x-amz-meta-content-md5" => uppercase(f.md5[name]))
                    reply(206, hs, b[(a + 1):(e + 1)])
                end
            else
                reply(404, [], "not found")
            end
        catch err
            err isa Base.IOError || @error "fake MAST" exception = err
        finally
            close(sock)
        end
    end
    return port, server
end

@testset "Streaming from MAST" begin
    # the real locator, ranges and pins again afterwards, whatever happens: a session running these tests and then
    # reading MAST (a long-lived REPL) would otherwise ask this test's server
    saved = (MAST_LOCATOR[], CrowdPhot.Roman.MAST_PARTS[])
    try
    mktempdir() do dir
        f = FakeMAST()
        port, server = serve(f)
        MAST_LOCATOR[] = "http://127.0.0.1:$port/locate?product_name="
        name = "r0000101001001001001_0001_wfi01_f213_cal.asdf"
        p = "mast:" * name
        local_path = synthetic_l2(dir)
        put!(b; md5 = true) = (f.files[name] = b; md5 ? (f.md5[name] = bytes2hex(MD5.md5(b))) : delete!(f.md5, name))
        put!(read(local_path))

        @test is_mast(p) && !is_mast(local_path)
        @test CrowdPhot.image_name(p) == "r0000101001001001001_0001_wfi01_f213_cal"
        @test CrowdPhot.image_loader(p) === :roman
        @test_throws ArgumentError CrowdPhot.load_metadata(p; loader = :generic_fits)
        @test_throws ArgumentError mast_identity("mast:a/b.asdf")
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test_throws ArgumentError mast_url(p)
        end

        # the head: the file is smaller than the first range asked for, which S3 clips
        h = mast_head(p)
        @test h.size == filesize(local_path) && h.md5 == bytes2hex(MD5.md5(read(local_path))) && String(h.bytes[end-3:end]) == "...\n"

        # the identity: the three values, pinned
        empty!(MAST_PINNED)
        id = mast_identity(p)
        @test (id.calibration_software_version, id.sdf_software_version, id.crds_context) == ("1.2.0", "2026.4.2", "roman_0104.pmap")
        @test id.size == filesize(local_path) && id.md5 == f.md5[name]
        n = f.locates
        @test mast_identity(p) === id && f.locates == n          # kept: no request

        # metadata from the head alone, pixels from the whole file: as the local file's
        md, ml = load_metadata(p), load_metadata(local_path)
        @test (md.ny, md.nx, md.band) == (ml.ny, ml.nx, ml.band) && md.to_sky(3.0, 4.0) == ml.to_sky(3.0, 4.0)
        @test md.name == "r0000101001001001001_0001_wfi01_f213_cal"
        # this GWCS (ASDF.jl's) has its arrays in blocks, so its metadata took the whole file; one without a GWCS (or a
        # Roman L2 file, whose GWCS's arrays are in its tree) takes the head alone
        nowcs = synthetic_l2(dir; with_wcs = false)
        put!(read(nowcs)); empty!(MAST_PINNED)
        mast_identity(p)
        g = f.gets
        @test load_metadata(p).to_sky === nothing && f.gets - g == 1
        put!(read(local_path)); empty!(MAST_PINNED)
        im, il = load_image(p; area = nothing), load_image(local_path; area = nothing)
        @test all(isequal(getfield(im, k), getfield(il, k)) for k in (:data, :err, :weight, :dq, :var_poisson))

        # in several ranges at once, written in place
        CrowdPhot.Roman.MAST_PARTS[] = 3
        big = synthetic_l2(dir; ny = 600, nx = 700)              # > 1 MB: three ranges
        put!(read(big)); empty!(MAST_PINNED)
        g = f.gets
        r = mast_fetch(p)
        @test r.bytes == read(big) && f.gets - g == 4             # the head, then three ranges
        put!(read(local_path)); empty!(MAST_PINNED)

        # a URL S3 refuses (expired) is replaced; a URL the locator gives already expired is waited out
        f.stale = 1
        @test (@test_logs (:info, r"has -6\d s left; waiting for a new one") match_mode = :any mast_identity(p)).size == filesize(local_path)
        push!(f.refused, "s$(f.n + 1)"); empty!(MAST_PINNED)       # the next URL: S3 refuses it, and a new one is asked for
        n = f.locates
        @test mast_identity(p).size == filesize(local_path) && f.locates == n + 2
        f.life = 12                                              # S3 checks a URL when a request starts: seconds are enough
        @test (@elapsed mast_url(p)) < 3
        f.life = 2                                               # under 30 s to live, every time: none comes within the wait
        @test_throws ArgumentError mast_url(p; min_life = 30, wait = 3)
        f.life = 300

        # a static URL (the open data bucket's) is used as it is; S3 refusing it is an error at once, with no wait for another
        f.static = true; empty!(MAST_PINNED)
        @test mast_url(p) == "http://127.0.0.1:$port/s3/$(split(p, ':')[2])"
        @test mast_identity(p).size == filesize(local_path)
        push!(f.refused, "static"); empty!(MAST_PINNED)
        t = @elapsed @test_throws "doesn't expire" mast_identity(p)
        @test t < 5
        f.static = false; delete!(f.refused, "static"); empty!(MAST_PINNED)

        # without the archive's MD5: the ETag stands for it, and the bytes' MD5 is computed
        put!(read(local_path); md5 = false); empty!(MAST_PINNED)
        id0 = mast_identity(p)
        @test id0.md5 == "" && !isempty(id0.etag)
        @test mast_fetch(p).identity.md5 == bytes2hex(MD5.md5(read(local_path)))
        @test MAST_PINNED[p] === id0                             # the identity kept doesn't change: its hash stays the same

        # bytes that are not the archive's
        f.files[name] = read(local_path); f.md5[name] = "0"^32; empty!(MAST_PINNED)
        @test_throws ArgumentError mast_fetch(p)
        put!(read(local_path))

        # a file replaced on MAST while the process uses it: an error naming what changed, never a mix
        empty!(MAST_PINNED)
        mast_identity(p)
        put!(read(synthetic_l2(dir; cal = "1.3.0")))
        err = try
            load_metadata(p); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("calibration_software_version \"1.2.0\" → \"1.3.0\"", sprint(showerror, err))
        @test_throws ArgumentError load_image(p; area = nothing)
        empty!(MAST_PINNED)                                      # a new process sees the new file
        @test mast_identity(p).calibration_software_version == "1.3.0"

        close(server)
    end
    finally
        MAST_LOCATOR[], CrowdPhot.Roman.MAST_PARTS[] = saved
        empty!(MAST_PINNED)
    end
end
