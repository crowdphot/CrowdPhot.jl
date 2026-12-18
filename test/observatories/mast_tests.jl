# Streaming files from MAST (observatories/mast.jl, and the Roman and WFC3/IR loaders' parts), against a local server
# that plays MAST's locators and S3.  No network.
import CrowdPhot
using CrowdPhot: mast_identity
using CrowdPhot.Roman: load_image, load_metadata, provenance, _mast_fetch, _mast_tree
using CrowdPhot.MAST: is_mast, LOCATOR, PINNED, URLS, SIGNED
import CrowdPhot.WFC3IR
import FITSIO
using CrowdPhot.ReferenceData: REGISTRY, DataFile
using SHA: sha256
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

# The server: `files` by name, with the MD5 the archive gives for each (in the header MAST's public bucket gives it for
# HST's FITS files, else Roman's); `gets` counts S3's requests and `asks` the locators', which refuse the next `busy` as
# too many, and `missions` the missions they were asked for.  With `signed`, the locator gives presigned URLs, as for a file
# not yet in MAST's public bucket, expiring at `expires` (then at `renew`, if given, as MAST's renews a URL once it has
# expired, and `holds` has passed too), each numbered by the ask that gave it, or by `cached` while it is set and not
# renewed, as MAST's locator gives the same URL until it expires, or longer; S3 refuses those before number `valid_from`.
Base.@kwdef mutable struct FakeMAST
    files::Dict{String, Vector{UInt8}} = Dict()
    md5::Dict{String, String} = Dict()
    gets::Int = 0
    asks::Int = 0
    busy::Int = 0
    signed::Bool = false
    expires::String = ""
    renew::String = ""
    cached::Int = 0
    holds::String = ""
    valid_from::Int = 0
    missions::Vector{String} = String[]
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
            locate = occursin("/api/v0.1/get_product_dl_info?product_name=", target)
            if locate && f.busy > 0
                f.busy -= 1
                reply(429, [], "Too Many Requests")
            elseif locate
                f.asks += 1
                push!(f.missions, split(target, '/')[2])
                url = "http://127.0.0.1:$port/s3/$(split(target, '=')[2])"
                held = !isempty(f.holds) && CrowdPhot.MAST._utc(f.holds) > Dates.now(Dates.UTC)
                isempty(f.renew) || held || CrowdPhot.MAST._utc(f.expires) > Dates.now(Dates.UTC) || (f.expires = f.renew; f.cached = 0)
                reply(200, [], f.signed ? "{\"url\": \"$url?n=$(f.cached > 0 ? f.cached : f.asks)\", \"type\": \"presigned\", \"expires_at\": \"$(f.expires)\"}" :
                                         "{\"url\": \"$url\", \"type\": \"public\", \"expires_at\": null}")
            else
                f.gets += 1
                name = basename(first(split(target, '?')))
                n = match(r"\?n=(\d+)", target)
                if haskey(f.files, name) && (n === nothing || parse(Int, n[1]) >= f.valid_from)
                    b = f.files[name]
                    m = match(r"bytes=(\d+)-(\d+)", only(filter(l -> startswith(lowercase(l), "range:"), lines)))
                    a, e = parse(Int, m[1]), min(parse(Int, m[2]), length(b) - 1)
                    md5 = endswith(name, ".fits") ? "x-amz-meta-x-amz-meta-content-md5" : "x-amz-meta-content-md5"
                    reply(206, ["Content-Range" => "bytes $a-$e/$(length(b))", md5 => uppercase(f.md5[name])], b[(a + 1):(e + 1)])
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
    locator = LOCATOR[]
    dir = mktempdir()
    f = FakeMAST()
    port, server = serve(f)
    LOCATOR[] = "http://127.0.0.1:$port/"
    try
        name = "r0000101001001001001_0001_wfi01_f213_cal.asdf"
        p = "mast:" * name
        # the file on MAST, as a new process sees it
        put!(b) = (f.files[name] = b; f.md5[name] = bytes2hex(MD5.md5(b)); empty!(PINNED))
        local_path = synthetic_l2(dir)
        put!(read(local_path))

        @test is_mast(p) && !is_mast(local_path)
        @test CrowdPhot.image_name(p) == "r0000101001001001001_0001_wfi01_f213_cal"
        @test CrowdPhot.image_loader(p) === :roman && CrowdPhot.mast_loader(p) === :roman
        @test_throws ArgumentError CrowdPhot.load_metadata(p; loader = :generic_fits)
        @test_throws ArgumentError mast_identity("mast:a/b.asdf")
        missing_file = "mast:r0000101001001001001_0002_wfi01_f213_cal.asdf"
        @test_throws "S3 answered 403" mast_identity(missing_file)
        @test_throws "no loader streams this file from MAST" mast_identity("mast:missing.asdf")
        @test all(==("roman_wfi"), f.missions)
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
        empty!(PINNED); empty!(URLS); f.busy = 1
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
        f.md5[name] = "0"^32; empty!(PINNED)
        @test_throws "the bytes read have MD5" _mast_fetch(p)

        # a file replaced on MAST while the process uses it: an error, never a mix
        put!(read(local_path))
        mast_identity(p)
        kept = copy(PINNED)
        put!(read(synthetic_l2(dir; cal = "1.3.0")))
        merge!(PINNED, kept)
        @test_throws "calibration_software_version \"1.2.0\" → \"1.3.0\"" load_metadata(p)
        @test_throws Exception load_image(p; area = nothing)
        empty!(PINNED)                                      # a new process sees the new file
        @test mast_identity(p).calibration_software_version == "1.3.0"

        # a file not yet in MAST's public bucket: presigned URLs, which expire, so kept only in the process and only
        # until shortly before they do
        put!(read(local_path)); empty!(URLS)
        utc(t) = string(Dates.now(Dates.UTC) + t) * "+00:00"
        f.signed = true; f.expires = utc(Hour(1))
        a = f.asks
        load_metadata(p); load_image(p; area = nothing)
        @test f.asks == a + 1 && !haskey(URLS, p) && haskey(SIGNED, p)
        # the locator gives one with less than SIGNED_MARGIN left: its successor is waited for, and then kept
        f.expires = utc(Second(2)); f.renew = utc(Hour(1)); empty!(SIGNED)
        a = f.asks
        t = @elapsed (_mast_tree(p); _mast_tree(p))
        @test f.asks == a + 2 && t >= 2 && SIGNED[p][2] > Dates.now(Dates.UTC) + Minute(30)
        # S3 refuses a URL before it expires (MAST's temporary credentials expired), and the locator gives it again: its
        # successor is waited for
        margin = CrowdPhot.MAST.SIGNED_MARGIN[]; CrowdPhot.MAST.SIGNED_MARGIN[] = Second(1)
        f.expires = utc(Second(3)); f.renew = utc(Hour(1)); empty!(SIGNED); load_metadata(p)
        f.cached = f.asks; f.valid_from = f.asks + 1; a = f.asks
        t = @elapsed (@test load_metadata(p).ny == ml.ny)
        @test f.asks >= a + 2 && t >= 2
        # the locator gives a URL that has expired, and keeps giving it after S3 refused it: asked again until it doesn't
        poll = CrowdPhot.MAST.SIGNED_POLL[]; CrowdPhot.MAST.SIGNED_POLL[] = Millisecond(500)
        f.expires = utc(Second(-10)); f.holds = utc(Second(3)); f.renew = utc(Hour(1)); f.cached = f.asks; f.valid_from = f.asks + 1
        empty!(SIGNED); a = f.asks
        t = @elapsed (@test load_metadata(p).ny == ml.ny)
        @test f.asks >= a + 3 && t >= 2.5
        # the locator gives that one for longer than SIGNED_PATIENCE: an error, and the file's other reads give up with it
        patience = CrowdPhot.MAST.SIGNED_PATIENCE[]; CrowdPhot.MAST.SIGNED_PATIENCE[] = Second(2)
        f.expires = utc(Second(-10)); f.holds = utc(Hour(1)); f.cached = f.asks; f.valid_from = f.asks + 1; empty!(SIGNED)
        @test_throws "gave only a URL that had expired or that S3 refused" load_metadata(p)
        a = f.asks
        @test_throws "another read of it gave up" CrowdPhot.MAST.read_range!(zeros(UInt8, 10), p, CrowdPhot.Roman.MAST_MISSION, "http://127.0.0.1:$port/s3/x?n=0", 0, 9)
        @test f.asks == a
        CrowdPhot.MAST.SIGNED_PATIENCE[] = patience; empty!(CrowdPhot.MAST.REFRESH_FAILED); f.cached = 0; f.valid_from = 0
        CrowdPhot.MAST.SIGNED_POLL[] = poll; CrowdPhot.MAST.SIGNED_MARGIN[] = margin; f.renew = ""; f.holds = ""
        # one that S3 refuses before then (expired early, or the file moved to the public bucket): asked for again, once
        f.expires = utc(Hour(1)); load_metadata(p)
        f.valid_from = f.asks + 1; a = f.asks
        @test load_metadata(p).ny == ml.ny && f.asks == a + 1
        # all the ranges of a whole-file read refused together: one new URL for them all
        f.valid_from = f.asks + 1; a = f.asks
        @test _mast_fetch(p) == read(local_path) && f.asks == a + 1
        # refused when the URL another range got meanwhile has expired too: a new one, not that one
        f.valid_from = f.asks + 1; a = f.asks
        stale = SIGNED[p][1]; SIGNED[p] = (replace(stale, r"n=\d+$" => "n=0"), Dates.now(Dates.UTC) + Minute(1))
        @test CrowdPhot.MAST.read_range!(zeros(UInt8, 10), p, CrowdPhot.Roman.MAST_MISSION, stale, 0, 9).size == filesize(local_path) && f.asks == a + 1
        # refused also at the URL just given: MAST doesn't give the file
        @test_throws "also at the URL MAST's locator gave just now" mast_identity(missing_file)
        # the locator's times, in UTC
        @test CrowdPhot.MAST._utc("2026-12-17T00:01:23.039060+00:00") == DateTime(2026, 12, 17, 0, 1, 23)
        @test CrowdPhot.MAST._utc("2026-12-17T00:01:23+01:30") == DateTime(2026, 12, 16, 22, 31, 23)
        @test CrowdPhot.MAST._utc("2026-12-17T00:01:23Z") == DateTime(2026, 12, 17, 0, 1, 23)
        @test CrowdPhot.MAST._utc(nothing) === nothing && CrowdPhot.MAST._utc("soon") === nothing
    finally
        LOCATOR[] = locator
        empty!(PINNED); empty!(URLS); empty!(SIGNED)
        close(server)
    end
end

# A calwf3 _flt file's layout (as test/observatories/wfc3ir_tests.jl writes one), with the values that say how it was made.
const ny, nx = 30, 40
fhdr(d) = FITSIO.FITSHeader(collect(keys(d)), collect(values(d)), fill("", length(d)))
const PRIMARY = Dict{String, Any}("TELESCOP" => "HST", "INSTRUME" => "WFC3", "DETECTOR" => "IR", "FILTER" => "F160W", "EXPSTART" => 58369.47823705,
                                  "EXPTIME" => 142.94, "PHOTFNU" => 1.5346605e-07, "PHOTFLAM" => 1.9477444e-20,
                                  "CAL_VER" => "3.7.3 (Jan-07-2026)", "CRDS_CTX" => "hst_1339.pmap", "OPUS_VER" => "HSTDP 2026_1")
const SCI = Dict{String, Any}("CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => 287.9,
                              "CRVAL2" => -59.9, "CD1_1" => -3.4e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3.6e-5, "BUNIT" => "ELECTRONS/S", "INHERIT" => true)
function write_flt(path; primary = PRIMARY)
    FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, 1); header = fhdr(primary))
        data = Float32[(i + 2j) % 7 + 1 for i in 1:ny, j in 1:nx]
        for (name, a) in zip(("SCI", "ERR", "DQ", "SAMP"), (data, fill(0.1f0, ny, nx), zeros(Int16, ny, nx), fill(Int16(16), ny, nx)))
            write(f, permutedims(a); header = name == "SCI" ? fhdr(SCI) : fhdr(Dict{String, Any}("INHERIT" => true)), name)
        end
    end
    return path
end

# `f` run with a flat pixel area map in place of STScI's (a registry entry and a cache of its own), as wfc3ir_tests.jl does.
function with_pam(f)
    dir = mktempdir()
    src = joinpath(dir, "pam.fits")
    FITSIO.FITS(g -> (write(g, zeros(Float32, 1)); write(g, ones(Float32, nx, ny))), src, "w")
    cp(src, joinpath(mkpath(joinpath(dir, "cache", "wfc3ir")), "WFC3IR_PAM.fits"))
    real = REGISTRY["WFC3IR_PAM"]
    REGISTRY["WFC3IR_PAM"] = DataFile(url = "file://" * src, sha256 = bytes2hex(open(sha256, src)), filename = "ir_wfc3_map.fits", bytes = filesize(src),
                                      description = "", credit = "")
    try
        withenv(f, "CROWDPHOT_CACHE_WRITABLE" => joinpath(dir, "cache"), "CROWDPHOT_CACHE_READONLY" => nothing)
    finally
        REGISTRY["WFC3IR_PAM"] = real
    end
end

@testset "Streaming WFC3/IR from MAST" begin
    locator = LOCATOR[]
    dir = mktempdir()
    f = FakeMAST()
    port, server = serve(f)
    LOCATOR[] = "http://127.0.0.1:$port/"
    try
        name = "idho07guq_flt.fits"
        p = "mast:" * name
        flt = write_flt(joinpath(dir, name))
        put!(n, b) = (f.files[n] = b; f.md5[n] = bytes2hex(MD5.md5(b)); empty!(PINNED))
        put!(name, read(flt))
        # its loader by its name, without asking MAST; its locator HST's, its MD5 in HST's header
        @test CrowdPhot.image_loader(p) === :wfc3ir && f.asks == 0
        @test WFC3IR.recognizes(p) && f.missions == ["hst"]
        md, ml = WFC3IR.load_metadata(p), WFC3IR.load_metadata(flt)
        @test (md.name, md.band, md.ny, md.nx, md.epoch, md.instrument, md.detector) == (ml.name, ml.band, ml.ny, ml.nx, ml.epoch, ml.instrument, ml.detector) &&
              md.to_sky(3.0, 4.0) == ml.to_sky(3.0, 4.0) && md.name == "idho07guq_flt"
        # how it was made, from its primary header, locally and streamed alike; its identity, kept
        prov = (; cal_ver = "3.7.3 (Jan-07-2026)", crds_ctx = "hst_1339.pmap", opus_ver = "HSTDP 2026_1")
        @test WFC3IR.provenance(flt) == prov && CrowdPhot.provenance(p) == prov && CrowdPhot.provenance(flt) == prov
        @test mast_identity(p) == (; name, size = filesize(flt), md5 = f.md5[name], prov...) && CrowdPhot.provenance_keys(:wfc3ir) == keys(prov)
        @test CrowdPhot.provenance(joinpath(dir, "x.fits"); loader = :generic_fits) == (;)          # a loader that records none
        # its pixels as the local file's
        with_pam() do
            im, il = WFC3IR.load_image(p), WFC3IR.load_image(flt)
            @test im.data == il.data && im.weight == il.weight && im.zeropoint == il.zeropoint
        end
        # a file replaced on MAST while the process uses it (its identity pinned from the old one): an error
        old = mast_identity(p)
        put!(name, read(write_flt(joinpath(mkpath(joinpath(dir, "new")), name); primary = merge(PRIMARY, Dict{String, Any}("CAL_VER" => "3.7.4")))))
        PINNED[p] = old
        @test_throws "changed on MAST" WFC3IR.load_metadata(p)
        # a WFC3/UVIS exposure's name matches too, and its header refuses it
        uvis = "iabc12345_flt.fits"
        put!(uvis, read(write_flt(joinpath(dir, uvis); primary = merge(PRIMARY, Dict{String, Any}("DETECTOR" => "UVIS")))))
        @test CrowdPhot.image_loader("mast:" * uvis) === :wfc3ir && !WFC3IR.recognizes("mast:" * uvis)
        @test_throws "is not a WFC3/IR exposure (its header says INSTRUME = \"WFC3\", DETECTOR = \"UVIS\")" WFC3IR.load_metadata("mast:" * uvis)
        # a file not yet in the public bucket, whose kept presigned URL S3 refuses on the first, one-byte read of its size
        # (S3's refusal is longer than the byte): the locator is asked again, once, and the read goes on
        f.signed = true; f.expires = string(Dates.now(Dates.UTC) + Hour(1)) * "+00:00"
        empty!(PINNED); empty!(URLS); empty!(SIGNED); put!(name, read(flt))
        WFC3IR.load_metadata(p)
        empty!(PINNED); f.valid_from = f.asks + 1; a = f.asks
        @test WFC3IR.load_metadata(p).band == "F160W" && f.asks == a + 1
        f.signed = false
        # a loader that doesn't stream refuses a MAST file
        @test_throws "which the :generic_fits loader doesn't read" CrowdPhot.load_metadata(p; loader = :generic_fits)
    finally
        LOCATOR[] = locator
        empty!(PINNED); empty!(URLS); empty!(SIGNED)
        close(server)
    end
end
