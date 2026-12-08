using Test
import CrowdPhot
using CrowdPhot.GenericFITS: load_image, load_metadata, has_hdu, write_image
import FITSIO
using StableRNGs: StableRNG
using Statistics: median

const ny, nx = 40, 50
tan(; ra = 268.5, dec = -28.6) = Dict{String, Any}("CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2,
                                                   "CRVAL1" => ra, "CRVAL2" => dec, "CD1_1" => -3e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3e-5)
fhdr(d) = FITSIO.FITSHeader(collect(keys(d)), collect(values(d)), fill("", length(d)))
# Write the HDUs `hdus` (name => (y, x) array, header Dict) after an empty primary HDU; FITS stores (x, y).  FITSIO's
# `write` drops the reserved BLANK, BSCALE and BZERO from a header, so they are written after the data, as stored.
const RESERVED = ("BLANK", "BSCALE", "BZERO")
function write_fits(path, hdus...)
    FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, 1))
        for (name, a, h) in hdus
            write(f, permutedims(a); header = fhdr(filter(kv -> !(first(kv) in RESERVED), h)), name)
            for k in RESERVED
                haskey(h, k) && FITSIO.write_key(f[length(f)], k, h[k])
            end
        end
    end
    return path
end
meas(gain = "GAIN") = (; source = :measured, gain_key = gain)

@testset "generic FITS: metadata" begin
    mktempdir() do dir
        img = fill(100.0f0, ny, nx)
        p = write_fits(joinpath(dir, "img.fits"), ("SCI", img, merge(tan(), Dict{String, Any}("FILTER" => "F606W", "BUNIT" => "e-/s", "GAIN" => 2.0,
                                                                                               "MJD-AVG" => 61000.5, "TIMESYS" => "TT"))))
        m = load_metadata(p)
        @test m.name == "img" && (m.ny, m.nx) == (ny, nx) && m.band == "F606W" && m.observer === nothing
        @test all(m.to_sky((ny + 1) / 2, (nx + 1) / 2) .≈ (268.5, -28.6))
        @test abs(m.epoch - CrowdPhot._utc_mjd(61000.5, "TT")) * 86400 < 1e-5          # MJD-AVG in TIMESYS's scale
        @test m.pixel_origin == 1                                   # a FITS WCS's
        @test m.meta["FILTER"] == "F606W" && load_metadata(p; band_key = "BUNIT").band == "e-/s" && load_metadata(p; band_key = nothing).band === nothing
        # the epoch's keywords: DATE-AVG; DATE-OBS plus half of EXPTIME; the caller's
        q(h) = write_fits(joinpath(dir, "t.fits"), ("SCI", img, merge(tan(), Dict{String, Any}("FILTER" => "R", "GAIN" => 1.0), h)))
        mid = CrowdPhot._utc_mjd(CrowdPhot._calendar_mjd(CrowdPhot._iso_time("2024-03-01T10:00:00").date, 36000.0, "utc"), "utc")
        @test abs(load_metadata(q(Dict("DATE-AVG" => "2024-03-01T10:00:00"))).epoch - mid) * 86400 < 1e-5
        @test abs(load_metadata(q(Dict("DATE-OBS" => "2024-03-01T09:59:00", "EXPTIME" => 120.0))).epoch - mid) * 86400 < 1e-5
        @test abs(load_metadata(q(Dict("MYMID" => "2024-03-01T10:00:00")); time_key = "MYMID").epoch - mid) * 86400 < 1e-5
        t = q(Dict("T0" => "2024-03-01T09:59:30", "LEN" => 60.0))
        @test abs(load_metadata(t; start_time_key = "T0", exposure_time_key = "LEN").epoch - mid) * 86400 < 1e-5
        @test_throws "give time_key (the middle of the exposure) or start_time_key and exposure_time_key, not both" load_metadata(t; time_key = "T0", exposure_time_key = "LEN")
        @test isnan(load_metadata(q(Dict{String, Any}())).epoch)                    # no times: NaN, not an error
        # a standard keyword that cannot be read is passed over; one the caller named is NaN here and an error in load_image
        @test isnan(load_metadata(q(Dict("DATE-OBS" => "2024-03-01", "EXPTIME" => 60.0))).epoch)
        @test load_image(q(Dict("DATE-OBS" => "2024-03-01", "EXPTIME" => 60.0)); errors = meas()).band == "R"
        u = q(Dict("MYMID" => "yesterday"))
        @test isnan(load_metadata(u; time_key = "MYMID").epoch)
        @test_throws "the header's MYMID = \"yesterday\" is not a time" load_image(u; time_key = "MYMID", errors = meas())
        # without a WCS: load_metadata reads it, load_image does not
        nw = write_fits(joinpath(dir, "nowcs.fits"), ("SCI", img, Dict{String, Any}("FILTER" => "R", "GAIN" => 1.0)))
        @test load_metadata(nw).to_sky === nothing
        @test_throws "has no WCS in its science HDU's header, which every fit needs" load_image(nw; errors = meas())
        # without a band: an error in load_image, unless band_key = nothing (a caller who supplies it)
        @test_throws "has no band: its header has no BAND (band_key)" load_image(p; band_key = "BAND", errors = meas())
        @test load_image(p; band_key = nothing, errors = meas()).band === nothing
        # one set of options serves both functions; the dispatcher passes them on
        o = (; band_key = "FILTER", errors = meas(), zeropoint = 25.0)
        @test load_metadata(p; o...).band == "F606W"
        im = CrowdPhot.load_image(p; generic_fits = o)
        @test im.flux_unit == "e-/s" && im.mag_system == "instrumental" && im.zeropoint == 25.0 && im.flux_scale == 1.0
        @test CrowdPhot.load_metadata(p; generic_fits = o).epoch == im.epoch
        # INHERIT = T, as HST's files: the band, times and gain in the primary header, the extension's own cards first,
        # the primary's structure not inherited; without INHERIT, the extension's header alone
        function mef(path, inherit)
            FITSIO.FITS(path, "w") do f
                write(f, zeros(Float32, 1); header = fhdr(Dict{String, Any}("FILTER" => "F160W", "EXPSTART" => 58369.5, "EXPTIME" => 120.0,
                                                                          "GAIN" => 2.5, "BUNIT" => "COUNTS", "LONPOLE" => 0.0)))
                write(f, permutedims(img); header = fhdr(merge(tan(), Dict{String, Any}("INHERIT" => inherit, "BUNIT" => "ELECTRONS/S"))), name = "SCI")
            end
            return path
        end
        h = load_metadata(mef(joinpath(dir, "mef.fits"), true); science = "SCI", start_time_key = "EXPSTART", exposure_time_key = "EXPTIME")
        @test h.band == "F160W" && h.meta["BUNIT"] == "ELECTRONS/S" && h.meta["NAXIS1"] == nx && h.meta["GAIN"] == 2.5 && !haskey(h.meta, "LONPOLE")
        @test abs(h.epoch - CrowdPhot._utc_mjd(58369.5 + 60 / 86400, "utc")) * 86400 < 1e-5 && all(h.to_sky((ny + 1) / 2, (nx + 1) / 2) .≈ (268.5, -28.6))
        hi = load_image(joinpath(dir, "mef.fits"); science = "SCI", errors = meas())
        @test hi.gain == 2.5 && hi.flux_unit == "ELECTRONS/S" && hi.flux_unit isa String && hi.band isa String
        n = load_metadata(mef(joinpath(dir, "mef_no.fits"), false); science = "SCI")
        @test n.band === nothing && !haskey(n.meta, "EXPTIME")
        @test has_hdu(joinpath(dir, "mef.fits"), "sci") && !has_hdu(joinpath(dir, "mef.fits"), "ERR") && has_hdu(joinpath(dir, "mef.fits"), 2) && !has_hdu(joinpath(dir, "mef.fits"), 3)
        # an array written with an image's WCS (a SIP distortion's among it) lines up with the image; the other cards
        # are the caller's, and the image's other keywords are not copied
        sip = merge(tan(), Dict{String, Any}("CTYPE1" => "RA---TAN-SIP", "CTYPE2" => "DEC--TAN-SIP", "A_ORDER" => 2, "B_ORDER" => 2, "A_2_0" => 1e-5,
                                             "B_0_2" => -2e-5, "FILTER" => "R"))
        w = write_fits(joinpath(dir, "sip.fits"), ("SCI", img, sip))
        mw = load_metadata(w)
        r = write_image(joinpath(dir, "product.fits"), fill(1.0, ny, nx); header = mw.meta, meta = Dict{String, Any}("PRODUCT" => "model", "PIXORIG" => 1))
        mr = load_metadata(r)
        @test (mr.ny, mr.nx) == (ny, nx) && all(mr.to_sky(y, x) == mw.to_sky(y, x) for (y, x) in ((1.0, 1.0), (ny, nx), (12.3, 40.7)))
        @test mr.meta["PRODUCT"] == "model" && mr.meta["PIXORIG"] == 1 && mr.band === nothing
        @test mr.meta["ORIGIN"] == "CrowdPhot" && mr.meta["CRPHTVER"] == string(pkgversion(CrowdPhot))
    end
end

@testset "generic FITS: errors" begin
    rng = StableRNG(7)
    σ0, B0, g = 5.0, 100.0, 2.0
    sky = B0 .+ σ0 .* randn(rng, ny, nx)
    star = zeros(ny, nx); star[20, 25] = 2000.0; star[19:21, 24:26] .+= 400.0
    d = Float32.(sky .+ star)
    h = merge(tan(), Dict{String, Any}("FILTER" => "R", "GAIN" => g, "EXPTIME" => 4.0, "RDNOISE" => 3.0, "ZERO" => 0.0, "NEG" => -1.0))
    mktempdir() do dir
        rms = fill(Float32(σ0), ny, nx)
        p = write_fits(joinpath(dir, "e.fits"), ("SCI", d, h), ("RMS", rms, Dict{String, Any}()), ("VAR", rms .^ 2, Dict{String, Any}()),
                       ("IVAR", 1 ./ rms .^ 2, Dict{String, Any}()))
        bk = (; bkg_box_size = 10)
        # map: rms, variance and inverse variance agree; an HDU by name or number, or a file
        a = load_image(p; errors = (; source = :map, map = "RMS", type = :rms))
        @test a.err == rms && a.weight ≈ 1 ./ rms .^ 2 && isnan(a.gain)
        @test load_image(p; errors = (; source = "map", map = "var", type = "variance")).err ≈ rms       # strings, any case
        @test load_image(p; errors = (; source = :map, map = 5, type = :inverse_variance)).err ≈ rms
        write_fits(joinpath(dir, "e_rms_R.fits"), ("ERR", rms, Dict{String, Any}()))
        @test load_image(p; errors = (; source = :map, map = joinpath(dir, "{name}_rms_{band}.fits"), type = :rms)).err == rms
        @test_throws "errors.map \"NOPE\" is neither an HDU of" load_image(p; errors = (; source = :map, map = "NOPE", type = :rms))
        @test_throws "errors.type must be :rms, :variance or :inverse_variance" load_image(p; errors = (; source = :map, map = "RMS", type = :sigma))
        @test_throws "needs `map`" load_image(p; errors = (; source = :map))
        # measured (SExtractor's): the background noise from the image, plus the sources' Poisson noise above it
        m = load_image(p; errors = (; source = :measured, gain_key = "GAIN"), background = bk)
        far = trues(ny, nx); far[15:25, 20:30] .= false
        @test abs(median(m.err[far]) / σ0 - 1) < 0.15 && m.gain == g
        @test m.err[20, 25]^2 ≈ m.err[1, 1]^2 + (d[20, 25] - B0) / g rtol = 0.1           # the source's Poisson term
        @test load_image(p; errors = (; source = :measured, gain_key = ["GAIN", "EXPTIME"]), background = bk).gain == 8.0   # a product of keywords
        mb = load_image(p; errors = (; source = :measured, poisson = false), background = bk)    # no Poisson term, no gain needed
        @test mb.err[20, 25] < m.err[20, 25] && isnan(mb.gain)
        @test_throws "the errors need `gain_key`" load_image(p; errors = (; source = :measured))
        @test_throws "has no gain: its header has no GAINX" load_image(p; errors = meas("GAINX"))
        @test_throws "the header's ZERO = 0.0; a gain must be positive" load_image(p; errors = meas("ZERO"))
        @test_throws "the header's NEG = -1.0; a gain must be positive" load_image(p; errors = meas(["GAIN", "NEG"]))
        # detector (DOLPHOT's): from the pixel's counts and the read noise; on a noiseless flat sky, exactly
        flat = Float32.(B0 .+ star)
        pf = write_fits(joinpath(dir, "flat.fits"), ("SCI", flat, h))
        dd = load_image(pf; errors = (; source = :detector, gain_key = "GAIN", read_noise_key = "RDNOISE"), background = bk)
        @test dd.err ≈ Float32.(sqrt.(max.(flat, B0) ./ g .+ 3.0^2 / g^2)) rtol = 1e-5
        @test_throws "needs `read_noise_key`" load_image(pf; errors = (; source = :detector, gain_key = "GAIN"))
        @test_throws "errors.source must be :map, :measured or :detector" load_image(p; errors = (; source = :guess))
        @test_throws "load_image needs `errors`" load_image(p)
        @test_throws "unsupported background keyword(s) box" load_image(p; errors = meas(), background = (; box = 10))
    end
end

@testset "generic FITS: masks, compression" begin
    mktempdir() do dir
        d = fill(100.0f0, ny, nx); d[2, 3] = NaN32; d[5, 6] = 60000
        bpm = zeros(Int16, ny, nx); bpm[7, 8] = 1
        h = merge(tan(), Dict{String, Any}("FILTER" => "R", "GAIN" => 1.0, "SATURATE" => 50000.0))
        rms = fill(5.0f0, ny, nx); rms[9, 10] = 0; rms[11, 12] = Inf32
        p = write_fits(joinpath(dir, "m.fits"), ("SCI", d, h), ("MSK", bpm, Dict{String, Any}()), ("RMS", rms, Dict{String, Any}()))
        o = (; errors = (; source = :map, map = "RMS", type = :rms))
        a = load_image(p; o...)
        @test count(iszero, a.weight) == 3 && a.weight[2, 3] == 0 && a.weight[9, 10] == 0 && a.weight[11, 12] == 0      # NaN datum, zero or infinite error
        @test a.data[2, 3] == 0 && a.weight[5, 6] > 0 && isnan(a.saturation)
        s = load_image(p; saturate_key = "SATURATE", bad_pixels = "MSK", o...)
        @test s.weight[5, 6] == 0 && s.weight[7, 8] == 0 && s.data[5, 6] == 0 && s.saturation == 50000.0 && count(iszero, s.weight) == 5
        @test load_image(p; saturate_key = "NOSAT", o...).weight[5, 6] > 0                      # no such keyword: no level
        @test load_image(p; bad_pixels = 3, o...).weight[7, 8] == 0                             # by number
        write_fits(joinpath(dir, "R_mask.fits"), ("BPM", bpm, Dict{String, Any}()))
        @test load_image(p; bad_pixels = joinpath(dir, "{band}_mask.fits"), o...).weight[7, 8] == 0
        write_fits(joinpath(dir, "small.fits"), ("BPM", zeros(Int16, 3, 3), Dict{String, Any}()))
        @test_throws DimensionMismatch load_image(p; bad_pixels = joinpath(dir, "small.fits"), o...)
        @test_throws "needs the image's band" load_image(p; band_key = nothing, bad_pixels = joinpath(dir, "{band}_mask.fits"), o...)
        # an integer image's BLANK pixels are undefined (NaN), in the science HDU and in an error map; BSCALE and BZERO apply
        di = fill(Int16(50), ny, nx); di[3, 4] = typemin(Int16)
        ri = fill(Int16(2), ny, nx); ri[6, 7] = -1
        hi = merge(h, Dict{String, Any}("BLANK" => Int(typemin(Int16)), "BSCALE" => 2.0, "BZERO" => 0.0))
        pi = write_fits(joinpath(dir, "int.fits"), ("SCI", di, hi), ("RMS", ri, Dict{String, Any}("BLANK" => -1)))
        b = load_image(pi; errors = (; source = :map, map = "RMS", type = :rms))
        @test b.data[1, 1] == 100 && b.weight[3, 4] == 0 && b.data[3, 4] == 0 && b.weight[6, 7] == 0 && isnan(b.err[6, 7])
        @test count(iszero, b.weight) == 2
        # a card without a value is absent: no band "nothing"
        pn = write_fits(joinpath(dir, "nofilter.fits"), ("SCI", d, merge(h, Dict{String, Any}("FILTER" => nothing))))
        @test load_metadata(pn).band === nothing
        @test_throws "has no band: its header has no FILTER" load_image(pn; o...)
        # the background's own keywords only: a mask there would replace the loader's
        @test_throws "unsupported background keyword(s) mask" load_image(p; errors = meas(), background = (; mask = falses(ny, nx)))
        # compressed files, written by CFITSIO: gzip, and tile compression (whose HDUs are found by their own names)
        gz = joinpath(dir, "m.fits.gz")
        FITSIO.FITS(gz, "w") do f
            write(f, permutedims(d); header = fhdr(h)); write(f, permutedims(rms); name = "RMS")
        end
        @test CrowdPhot.image_loader(gz) === :generic_fits && CrowdPhot.load_image(gz; generic_fits = o).name == "m"
        FITSIO.FITS(joinpath(dir, "c.fits[compress]"), "w") do f
            write(f, zeros(Float32, 1)); write(f, permutedims(d); header = fhdr(h), name = "SCI"); write(f, permutedims(rms); name = "RMS")
        end
        c = load_image(joinpath(dir, "c.fits"); science = "SCI", o...)
        @test c.weight[2, 3] == 0 && c.data[1, 1] ≈ 100 && c.err[1, 1] ≈ 5
        @test c.meta["NAXIS1"] == nx && c.meta["NAXIS2"] == ny && c.meta["BITPIX"] == -32 && c.meta["EXTNAME"] == "SCI"   # the image's header
        @test !any(k -> startswith(k, "ZTILE") || k in ("ZIMAGE", "ZCMPTYPE", "TFIELDS", "ZBLANK", "ZSCALE", "ZZERO"), keys(c.meta)) && c.meta["FILTER"] == "R"
        @test c.meta["XTENSION"] == "IMAGE" && c.meta["PCOUNT"] == 0 && c.meta["GCOUNT"] == 1 && !haskey(c.meta, "BLANK")   # a float image
    end
end
