using Base64: base64encode
using CrowdPhot
using CrowdPhot.Sky
using CrowdPhot.Sky: healpix_center, healpix_pixel, healpix_max_radius, healpix_npix, healpix_ranges, sky_vector, sky_distance,
                     TAPError, read_votable, GAIA_DR3_COLUMNS, gaia_source_range, gaia_source_ranges, gaia_pixel,
                     GAIA_DR4_COLUMNS, gaia_dr4_region, gaia_dr4_index, gaia_dr4_files
import ASDF
import FITSIO
import GWCS
import Healpix
import Parquet2
using OrderedCollections: OrderedDict
using Sockets: @ip_str, accept, listenany
using StableRNGs: StableRNG
using Test

_pixel(level, ra, dec) = (x = sky_vector(ra, dec); healpix_pixel(level, x[3], atan(x[2], x[1])))

@testset "HEALPix, against Healpix.jl" begin
    rng = StableRNG(1)
    for level in (0, 1, 3, 8, 10, 12, 29)
        res = Healpix.Resolution(1 << level)
        @test healpix_npix(level) == Healpix.nside2npix(1 << level)
        @test healpix_max_radius(level) ≈ Healpix.max_pixrad(res) rtol = 1e-12
        for _ in 1:2000
            z, phi = 2rand(rng) - 1, 2π * rand(rng)
            @test healpix_pixel(level, z, phi) == Healpix.ang2pixNest(res, acos(z), phi) - 1
            p = rand(rng, 0:(healpix_npix(level) - 1))
            zc, pc = healpix_center(level, p)
            θ, ϕ = Healpix.pix2angNest(res, p + 1)
            @test zc ≈ cos(θ) atol = 1e-12
            @test cos(pc - ϕ) ≈ 1 atol = 1e-12
            # a pixel's center is in it, and its children's centers are in their own pixels
            @test healpix_pixel(level, zc, pc) == p
        end
    end
    @test healpix_ranges([7, 3, 4, 5, 9, 4]) == [3:5, 7:7, 9:9]
    @test isempty(healpix_ranges(Int[]))
    @test_throws "HEALPix level is 0 to 29" healpix_center(30, 0)
    @test_throws "not a level-1 HEALPix pixel" healpix_center(1, 48)
    @test_throws "not the sine of a declination" healpix_pixel(2, 1.5, 0.0)
    # Gaia's source_id: 2^35 times the level-12 pixel, so a level-N pixel is a range of identifiers
    @test gaia_source_range(12, 5) == (5 * 2^35, 6 * 2^35)
    @test gaia_source_range(10, 5) == (5 * 2^39, 6 * 2^39)
    @test gaia_pixel(5 * 2^35 + 17, 12) == 5 && gaia_pixel(5 * 2^35 + 17, 11) == 1
    # pixels as source_id ranges: consecutive pixels in one range, in any order and with repeats
    @test gaia_source_ranges([9, 5, 6, 5], 10) == [(5 * 2^39, 7 * 2^39), (9 * 2^39, 10 * 2^39)]
end

@testset "areas" begin
    c = SkyCone(10.0, 20.0, 1.0)
    @test sky_distance(c, sky_vector(10.0, 20.5)) == 0
    @test rad2deg(sky_distance(c, sky_vector(10.0, 22.0))) ≈ 1.0
    sq = SkyPolygon([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])
    @test sky_distance(sq, sky_vector(0.5, 0.5)) == 0
    @test rad2deg(sky_distance(sq, sky_vector(0.5, -0.25))) ≈ 0.25 rtol = 1e-6       # below an edge
    @test rad2deg(sky_distance(sq, sky_vector(-0.3, -0.4))) ≈ 0.5 rtol = 1e-3        # beyond a corner
    @test rad2deg(sky_distance(sq, sky_vector(180.0, 0.0))) ≈ acosd(cosd(1) * cosd(179)) rtol = 1e-9   # the far side: corner (1, 1) is nearest
    # the vertices' order either way round; an area across ra = 0; a margin
    @test sky_distance(SkyPolygon(reverse(sq.ra), reverse(sq.dec)), sky_vector(0.5, 0.5)) == 0
    a = SkyArea(SkyPolygon([359.5, 0.5, 0.5, 359.5], [-1.0, -1.0, 1.0, 1.0]); margin = 0.1)
    @test (0.0, 0.0) in a && (359.6, 0.9) in a && (0.55, 0.0) in a && !((0.65, 0.0) in a) && !((180.0, 0.0) in a)
    # a non-convex polygon: an L
    L = SkyPolygon([0.0, 2.0, 2.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    @test (0.5, 1.5) in SkyArea(L) && (1.5, 0.5) in SkyArea(L) && !((1.5, 1.5) in SkyArea(L))
    @test_throws "at least 3 vertices" SkyPolygon([0.0, 1.0], [0.0, 1.0])
    @test_throws "smaller than a hemisphere" SkyPolygon([0.0, 90.0, 180.0], [0.0, 0.0, 0.0])
    @test SkyPolygon([0.0, 120.0, 240.0], [-10.0, -10.0, -10.0]).radius < π / 2     # a cap around the pole
    @test_throws "declination is -90 to 90" SkyPolygon([0.0, 1.0, 1.0], [0.0, 91.0, 1.0])
    @test_throws "radius must be above 0" SkyCone(0.0, 0.0, 0.0)
    @test_throws "at least one shape" SkyArea(SkyPolygon[])
end

@testset "HEALPix cover" begin
    rng = StableRNG(2)
    areas = [("tilted detectors", SkyArea([SkyPolygon(268.5 + i * 0.13 .+ [0, 0.12, 0.13, 0.01], -28.5 - j * 0.12 .+ [0, 0.01, -0.11, -0.12])
                                           for i in 0:1 for j in 0:1]; margin = 1 / 60), 10, (268.6, -28.6), 0.6),
             ("a cone at the pole", SkyArea(SkyCone(10.0, 89.9, 0.3)), 9, (10.0, 89.9), 0.5),
             ("a polygon across ra = 0", SkyArea(SkyPolygon([359.5, 0.5, 0.5, 359.5], [-1.0, -1.0, 1.0, 1.0])), 8, (0.0, 0.0), 1.5)]
    for (what, area, level, (ra0, dec0), half) in areas
        cover = healpix_cover(area, level)
        n_in = missed = 0
        for _ in 1:20_000
            dec = clamp(dec0 + (2rand(rng) - 1) * half, -90, 90)
            ra = ra0 + (2rand(rng) - 1) * half / max(cosd(dec), 0.01)
            (ra, dec) in area || continue
            n_in += 1
            haskey(cover, _pixel(level, ra, dec)) || (missed += 1)
        end
        @test n_in > 500
        @test missed == 0
        # each pixel's shapes are the ones near it; every pixel touches the area
        @test all(!isempty, values(cover))
        @test all(p -> healpix_max_radius(level) + deg2rad(area.margin) >= minimum(sky_distance(area.shapes[i], CrowdPhot.Sky._zphi_vector(healpix_center(level, p)...)) for i in cover[p]),
                  collect(keys(cover)))
    end
end

# A FITS header with a TAN WCS, ny x nx, centered on (ra, dec).
tan_header(ny, nx, ra, dec; scale = 3e-5) = Dict{String, Any}("NAXIS" => 2, "NAXIS1" => nx, "NAXIS2" => ny, "CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN",
                                                             "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => ra, "CRVAL2" => dec,
                                                             "CD1_1" => -scale, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => scale)

@testset "footprints" begin
    h = tan_header(30, 40, 268.5, -28.6)
    mktempdir() do dir
        # FITS: the science HDU by default (the first with an image), by number, by name
        path = joinpath(dir, "image.fits")
        FITSIO.FITS(path, "w") do f
            write(f, zeros(Float32, 3))          # the primary HDU: not a 2-dimensional image
            write(f, zeros(Float32, 40, 30); header = FITSIO.FITSHeader(collect(keys(h)), collect(values(h)), fill("", length(h))), name = "SCI")
        end
        for science in (nothing, 2, "SCI")
            fp = CrowdPhot.GenericFITS.load_metadata(path; science)
            @test (fp.ny, fp.nx) == (30, 40)
            @test all(fp.to_sky(15.5, 20.5) .≈ (268.5, -28.6))     # CRPIX, 1-based (y, x), is CRVAL
        end
        @test_throws "no HDU named" CrowdPhot.GenericFITS.load_metadata(path; science = "ERR")
        @test_throws "holds no 2-dimensional image" CrowdPhot.GenericFITS.load_metadata(path; science = 1)
        # any celestial system GWCS converts, to ICRS: astropy 8.0.1's ICRS positions at the reference pixel and a corner
        # (FK4 with DATE-OBS from FK4(obstime = DATE-OBS) explicitly: astropy's WCS reader leaves DATE-OBS out of FK4's obstime)
        fk5 = [(15.5, 20.5, 268.4999921822784, -28.60000545971401), (1.0, 1.0, 268.5006584849804, -28.600440458116758)]
        fk4 = Dict{String, Any}("CRVAL1" => 267.7, "CRVAL2" => -28.55, "EQUINOX" => 1950.0)
        obs = Dict{String, Any}("DATE-OBS" => "1990-06-15T00:00:00")
        cases = (("icrs", h, [(15.5, 20.5, 268.5, -28.6)]),
                 ("swapped", merge(h, Dict("CTYPE1" => "DEC--TAN", "CTYPE2" => "RA---TAN", "CRVAL1" => -28.6, "CRVAL2" => 268.5, "CD1_1" => 0.0, "CD1_2" => 3e-5,
                                           "CD2_1" => -3e-5, "CD2_2" => 0.0)), [(15.5, 20.5, 268.5, -28.6)]),
                 ("fk5", merge(h, Dict("RADESYS" => "FK5", "EQUINOX" => 2000.0)), fk5),          # the FK5-ICRS frame bias, ~20 mas
                 ("fk5_default_equinox", merge(h, Dict("RADESYS" => "FK5")), fk5),
                 ("equinox_only", merge(h, Dict("EQUINOX" => 2000.0)), fk5),
                 ("radecsys", merge(h, Dict("RADECSYS" => "FK5", "EQUINOX" => 2000.0)), fk5),
                 # FK5 at another equinox: precessed by IAU 1976 (ERFA's pmat76), the FK5 catalog's model, as GWCS does,
                 # then astropy's FK5 J2000 to ICRS (astropy's own FK5 precession, IAU 2006, differs by 75 mas here)
                 ("fk5_1975", merge(h, Dict("RADESYS" => "FK5", "EQUINOX" => 1975.0)),
                  [(15.5, 20.5, 268.8961534577427, -28.60316813311962), (1.0, 1.0, 268.8968211485955, -28.60360151152404)]),
                 ("fk4_dateobs", merge(h, fk4, obs, Dict("RADESYS" => "FK4")),
                  [(15.5, 20.5, 268.4921889923095, -28.559256142431344), (1.0, 1.0, 268.4928577652053, -28.559687899985658)]),
                 ("fk4_no_dateobs", merge(h, fk4, Dict("RADESYS" => "FK4")),                     # obstime its equinox, B1950
                  [(15.5, 20.5, 268.49218885914814, -28.559258106704792), (1.0, 1.0, 268.492857632534, -28.559689863688387)]),
                 ("fk4_no_e", merge(h, fk4, obs, Dict("RADESYS" => "FK4-NO-E")),
                  [(15.5, 20.5, 268.4920838512889, -28.55925310007314), (1.0, 1.0, 268.4927526234642, -28.559684857968517)]),
                 ("galactic", merge(h, Dict("CTYPE1" => "GLON-TAN", "CTYPE2" => "GLAT-TAN", "CRVAL1" => 1.5, "CRVAL2" => -2.0)),
                  [(15.5, 20.5, 269.24144340452744, -28.668842944861773), (1.0, 1.0, 269.2422064769821, -28.668554527267176)]))
        mas((a, d), (ra, dec)) = hypot((a - ra) * cosd(dec), d - dec) * 3.6e6
        fits_at(name, hdr) = (q = joinpath(dir, "$name.fits");
                              FITSIO.FITS(f -> write(f, zeros(Float32, 40, 30); header = FITSIO.FITSHeader(collect(keys(hdr)), collect(values(hdr)), fill("", length(hdr)))), q, "w"); q)
        for (name, hdr, ref) in cases
            to_sky = CrowdPhot.GenericFITS.load_metadata(fits_at(name, hdr)).to_sky
            @test all(mas(to_sky(y, x), (ra, dec)) < 0.1 for (y, x, ra, dec) in ref)
        end
        # an ICRS WCS evaluates exactly as GWCS evaluates it
        w = GWCS.parse_fits_wcs(h)
        @test all(CrowdPhot.Sky.sky_map(w, "x")(y, x) == Tuple(GWCS.pixel_to_world(w, x - 1, y - 1; with_bounding_box = false)) for (y, x) in ((1.0, 1.0), (15.5, 20.5), (30.0, 40.0)))
        # a FITS ecliptic is converted, and an ICRS one with GWCS's warning
        ecl = merge(h, Dict("CTYPE1" => "ELON-TAN", "CTYPE2" => "ELAT-TAN", "CRVAL1" => 268.0, "CRVAL2" => -5.0))
        @test all(isfinite, CrowdPhot.GenericFITS.load_metadata(fits_at("ecl_fk5", merge(ecl, Dict("RADESYS" => "FK5")))).to_sky(15.5, 20.5))
        @test_logs (:warn, r"ICRS defines no ecliptic") match_mode = :any CrowdPhot.GenericFITS.load_metadata(fits_at("ecl_icrs", merge(ecl, Dict("RADESYS" => "ICRS"))))
        # systems GWCS cannot convert, and a WCS without celestial axes, are errors naming the file
        @test_throws r"gappt\.fits: .*cannot be converted" CrowdPhot.GenericFITS.load_metadata(fits_at("gappt", merge(h, Dict("RADESYS" => "GAPPT"))))
        @test_throws r"helio\.fits: .*cannot be converted" CrowdPhot.GenericFITS.load_metadata(fits_at("helio", merge(h, Dict("CTYPE1" => "HLON-TAN", "CTYPE2" => "HLAT-TAN"))))
        @test_throws r"linear\.fits: the WCS has no celestial axes" CrowdPhot.GenericFITS.load_metadata(fits_at("linear", merge(h, Dict("CTYPE1" => "LINEAR", "CTYPE2" => "LINEAR"))))
        cube = merge(h, Dict("NAXIS" => 3, "NAXIS3" => 5, "WCSAXES" => 3, "CTYPE3" => "FREQ", "CRVAL3" => 1e9, "CRPIX3" => 1.0, "CDELT3" => 1e6))
        @test_throws "cube: the WCS has 3 world axes" CrowdPhot.Sky.sky_map(GWCS.parse_fits_wcs(cube), "cube")
        # the result is in degrees whatever the celestial axes' unit: a converted WCS keeps its units (here radians)
        gw = GWCS.parse_fits_wcs(merge(h, Dict("CTYPE1" => "GLON-TAN", "CTYPE2" => "GLAT-TAN", "CRVAL1" => 1.5, "CRVAL2" => -2.0)))
        gf = GWCS.celestial_frame(gw)
        in_units(u, s) = GWCS.append_frame(gw, GWCS.parallel(GWCS.Scale(s), GWCS.Scale(s)),
                                           GWCS.CelestialFrame{2}(; name = "scaled", gf.axes_names, gf.axes_order, gf.axis_physical_types, unit = (u, u), gf.reference_frame))
        @test mas(CrowdPhot.Sky.sky_map(in_units("rad", deg2rad(1.0)), "x")(15.5, 20.5), (269.24144340452744, -28.668842944861773)) < 0.1
        @test mas(CrowdPhot.Sky.sky_map(in_units("arcmin", 60.0), "x")(15.5, 20.5), (269.24144340452744, -28.668842944861773)) < 0.1
        @test_throws r"m\.asdf: .*angle unit" CrowdPhot.Sky.sky_map(in_units("m", 1.0), "m.asdf")          # GWCS's check, converting
        iw = GWCS.parse_fits_wcs(h); jf = GWCS.celestial_frame(iw)                                        # ours, for an ICRS WCS
        im = GWCS.append_frame(iw, GWCS.parallel(GWCS.Scale(1.0), GWCS.Scale(1.0)),
                               GWCS.CelestialFrame{2}(; name = "m", jf.axes_names, jf.axes_order, jf.axis_physical_types, unit = ("m", "m"), jf.reference_frame))
        @test_throws "i.asdf: the WCS's celestial axes are in m and m, not in angle units" CrowdPhot.Sky.sky_map(im, "i.asdf")
        # Roman: the GWCS in the file's tree, here the same TAN written by GWCS.jl
        GWCS.write_asdf(joinpath(dir, "wcs.asdf"), GWCS.parse_fits_wcs(h))
        node = ASDF.load(joinpath(dir, "wcs.asdf"); extensions = true)["wcs"]
        nd(x, T) = ASDF.NDArray(ASDF.LazyBlockHeaders(), nothing, x, reverse(collect(size(x))), T, nothing)
        ASDF.save(joinpath(dir, "l2.asdf"), OrderedDict("roman" => OrderedDict("meta" => OrderedDict("wcs" => node), "data" => nd(zeros(Float32, 40, 30), "float32"))))
        fr = CrowdPhot.Roman.load_metadata(joinpath(dir, "l2.asdf"))
        ff = CrowdPhot.GenericFITS.load_metadata(path)
        @test (fr.ny, fr.nx) == (30, 40)
        @test all(fr.to_sky(1.0, 1.0) .≈ ff.to_sky(1.0, 1.0)) && all(fr.to_sky(30.5, 40.5) .≈ ff.to_sky(30.5, 40.5))
        # choosing the loader by the file's content
        l2 = joinpath(dir, "l2.asdf")
        @test CrowdPhot.Roman.recognizes(l2) && !CrowdPhot.GenericFITS.recognizes(l2)
        @test CrowdPhot.GenericFITS.recognizes(path) && !CrowdPhot.Roman.recognizes(path)
        @test !CrowdPhot.Roman.recognizes(joinpath(dir, "wcs.asdf"))           # an ASDF file without a roman tree
        hdr(body) = (q = joinpath(dir, "h.asdf"); write(q, "#ASDF 1.0.0\n%YAML 1.1\n--- !core/asdf-1.1.0\n" * body); q)
        @test CrowdPhot.Roman.recognizes(hdr("'roman': {}\n...\n")) && CrowdPhot.Roman.recognizes(hdr("\"roman\": {}\n...\n"))
        @test !CrowdPhot.Roman.recognizes(hdr("other: 1\n... # the end\nroman: in a block\n"))   # nothing past the tree's end
        @test !CrowdPhot.Roman.recognizes(hdr("other: 1\n...  \nroman: in a block\n"))
        @test !CrowdPhot.Roman.recognizes(hdr("romance: 1\n...\n"))
        big = joinpath(dir, "big.fits"); write(big, "SIMPLE  =" * "0"^1_000_000)       # a FITS file's 1 MB, without a newline
        CrowdPhot.Roman.recognizes(big)
        @test (@allocated CrowdPhot.Roman.recognizes(big)) < 100_000           # only its first bytes are read
        @test CrowdPhot.image_loader(l2) === :roman && CrowdPhot.image_loader(path) === :generic_fits
        gz(name, bytes) = (q = joinpath(dir, name); write(q, bytes); q)       # gzip's signature, as cfitsio reads it
        @test CrowdPhot.GenericFITS.recognizes(gz("c.fits.gz", UInt8[0x1f, 0x8b, 0x08, 0x00]))
        @test CrowdPhot.GenericFITS.recognizes(gz("c.FIT.GZ", UInt8[0x1f, 0x8b, 0x08, 0x00]))
        @test !CrowdPhot.GenericFITS.recognizes(gz("c.tar.gz", UInt8[0x1f, 0x8b, 0x08, 0x00]))   # not a FITS name
        @test !CrowdPhot.GenericFITS.recognizes(gz("d.fits.gz", "not gzip"))
        @test CrowdPhot.load_metadata(l2).to_sky(1.0, 1.0) == fr.to_sky(1.0, 1.0)
        @test CrowdPhot.load_metadata(path).to_sky(1.0, 1.0) == ff.to_sky(1.0, 1.0)
        @test_throws "no HDU named" CrowdPhot.load_metadata(path; generic_fits = (; science = "ERR"))   # the loader's options reach it
        write(joinpath(dir, "notes.txt"), "not an image\n")
        @test_throws "no loader recognizes it" CrowdPhot.image_loader(joinpath(dir, "notes.txt"))
        @test_throws "wcs.asdf: no loader recognizes it" CrowdPhot.load_metadata(joinpath(dir, "wcs.asdf"))
        @test_throws "no such file" CrowdPhot.image_loader(joinpath(dir, "missing.fits"))
        @test_throws "load_image needs `errors`" CrowdPhot.load_image(path)                # the generic FITS loader's, which needs the errors' source
        @test_throws "loader must be :auto or one of :roman, :wfc3ir, :generic_fits" CrowdPhot.load_metadata(path; loader = :hst)
        @test_throws "image.fits is not an ASDF file; is this a Roman file?" CrowdPhot.load_metadata(path; loader = :roman)   # a forced loader
        # the outline: n points per edge, the corners at the pixels' outer edges
        poly = footprint_polygon(ff; n = 3)
        @test length(poly.ra) == 8
        @test (poly.ra[1], poly.dec[1]) == ff.to_sky(0.5, 0.5)
        @test all((poly.ra[5], poly.dec[5]) .≈ ff.to_sky(30.5, 40.5))
        a = SkyArea(poly)
        @test ff.to_sky(1.0, 1.0) in a && ff.to_sky(30.0, 40.0) in a && !(ff.to_sky(-5.0, 20.0) in a)
    end
end

# A VOTable as MAST writes one.
function votable(names, types, columns; units = Dict{String, String}())
    io = IOBuffer()
    print(io, """<?xml version="1.0" encoding="utf-8"?>\n<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">\n<RESOURCE type="results">\n""",
          """<INFO name="QUERY_STATUS" value="OK"/>\n<TABLE>\n""")
    for (n, t) in zip(names, types)
        u = get(units, n, "")
        println(io, """<FIELD name="$n" datatype="$t"$(isempty(u) ? "" : " unit=\"$u\"")>\n<DESCRIPTION>$n</DESCRIPTION></FIELD>""")
    end
    print(io, "<DATA>\n<TABLEDATA>\n")
    for i in eachindex(columns[1])
        print(io, "<TR>", join(("<TD>" * (x isa AbstractFloat && isnan(x) ? "" : string(x)) * "</TD>" for x in getindex.(columns, i))), "</TR>\n")
    end
    print(io, "</TABLEDATA>\n</DATA>\n</TABLE>\n<INFO name=\"QUERY_STATUS\" value=\"OVERFLOW\"/>\n</RESOURCE>\n</VOTABLE>\n")
    return String(take!(io))
end
votable_error(msg) = """<?xml version="1.0" encoding="UTF-8"?>\n<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">\n<RESOURCE type="results">\n""" *
                     """<INFO name="QUERY_STATUS" value="ERROR">\n  $msg\n</INFO>\n</RESOURCE>\n</VOTABLE>\n"""

@testset "VOTables" begin
    t = read_votable(votable(["source_id", "ra", "ruwe", "n"], ["long", "double", "float", "int"], Any[[7, 8], [1.5, NaN], [1.25, NaN], [3, 4]]; units = Dict("ra" => "deg")))
    @test t.names == ["source_id", "ra", "ruwe", "n"] && t.units == ["", "deg", "", ""]
    @test t.columns[1] == [7, 8] && t.columns[1] isa Vector{Int64}
    @test t.columns[2][1] == 1.5 && isnan(t.columns[2][2]) && t.columns[3] isa Vector{Float32}
    @test isempty(read_votable(votable(["a"], ["double"], [Float64[]])).columns[1])
    @test_throws "Unknown column" read_votable(votable_error("Exception translating ADQL: Unknown column \"bogus\" !"))
    @test_throws "a null in an integer column" read_votable(votable(["n"], ["long"], Any[[NaN]]))
    @test_throws "not a VOTable" read_votable("<html><body>Gateway Timeout</body></html>")
    @test_throws "not well-formed XML" read_votable("Gateway Timeout")
    # a response cut short is not read as fewer rows, and is worth trying again; so is a service's own timeout
    full = votable(["a"], ["double"], [[1.0, 2.0]])
    for cut in (findfirst("<DATA>", full)[1] - 1, findfirst("</TR>", full)[end], length(full) - 12)
        e = try read_votable(full[1:cut]) catch err; err end
        @test e isa TAPError && e.transient && occursin("not well-formed", e.msg)
    end
    e = try read_votable(votable_error("Execution Timeout Expired.  The timeout period elapsed")) catch err; err end
    @test e isa TAPError && e.transient
    e = try read_votable(votable_error("x")) catch err; err end
    @test e isa TAPError && !e.transient
end

# A synthetic Gaia catalog and a TAP service answering the queries `query_gaia_dr3` makes, from it.
function synthetic_gaia(rng; n = 3000, ra0 = 268.6, dec0 = -28.6, half = 0.4)
    ra = ra0 .+ (2 .* rand(rng, n) .- 1) .* half ./ cosd(dec0)
    dec = dec0 .+ (2 .* rand(rng, n) .- 1) .* half
    # a dense clump, so that small row limits split pixels
    append!(ra, ra0 .+ 0.03 .* randn(rng, 400)); append!(dec, dec0 .+ 0.03 .* randn(rng, 400))
    ids = [Int64(_pixel(12, r, d)) << 35 + k for (k, (r, d)) in enumerate(zip(ra, dec))]
    cols = Dict{String, Vector}("source_id" => ids, "ra" => ra, "dec" => dec)
    for c in GAIA_DR3_COLUMNS[4:end]
        cols[c] = c in ("parallax", "pmra", "pmdec") ? [rand(rng) < 0.2 ? NaN : randn(rng) for _ in ids] : Float32.(15 .+ 5rand(rng, length(ids)))
    end
    return cols
end
const GAIA_TYPES = Dict(c => c == "source_id" ? "long" : c in ("ra", "dec", "parallax", "pmra", "pmdec") ? "double" : "float" for c in GAIA_DR3_COLUMNS)

"""A fake TAP service: `request(url, adql)`, with `faults` to inject (`:drop` a row of a fetch, `:stray` a row from
outside the range, `n` transient failures first) and every query asked kept in `log`."""
function fake_tap(cat; drop = false, stray = false, transient = 0, log = String[])
    failures = Ref(transient)
    function request(url, adql)
        push!(log, adql)
        failures[] > 0 && (failures[] -= 1; throw(TAPError("HTTP 504", true)))
        ids = cat["source_id"]
        sel = trues(length(ids))
        m = match(r"source_id >= (\d+) AND source_id < (\d+)", adql)
        m === nothing || (sel .&= parse(Int64, m[1]) .<= ids .< parse(Int64, m[2]))
        w = match(r"AND \(phot_g_mean_mag < ([\d.]+)\)", adql)
        w === nothing || (sel .&= cat["phot_g_mean_mag"] .< parse(Float64, w[1]))
        startswith(adql, "SELECT TOP 0") && (sel .= false)
        g = match(r"^SELECT FLOOR\(source_id / (\d+)\) AS pixel, COUNT\(\*\) AS n", adql)
        if g !== nothing
            pix = ids[sel] .÷ parse(Int64, g[1])
            u = unique(pix)
            return votable(["pixel", "n"], ["double", "int"], Any[Float64.(u), [count(==(p), pix) for p in u]])
        end
        idx = findall(sel)
        drop && !isempty(idx) && pop!(idx)
        stray && !isempty(idx) && (idx[end] = findfirst(!, sel))     # as many rows as counted, one from elsewhere
        return votable(GAIA_DR3_COLUMNS, [GAIA_TYPES[c] for c in GAIA_DR3_COLUMNS], [cat[c][idx] for c in GAIA_DR3_COLUMNS];
                       units = Dict("ra" => "deg", "dec" => "deg", "parallax" => "mas", "pmra" => "mas/yr"))
    end
    return request
end

@testset "Gaia DR3 by source_id ranges" begin
    cat = synthetic_gaia(StableRNG(3))
    area = SkyArea([SkyPolygon(268.55 .+ [0, 0.12, 0.12, 0], -28.65 .+ [0, 0, 0.12, 0.12]), SkyCone(268.75, -28.5, 0.05)]; margin = 1 / 60)
    inside = [(r, d) in area for (r, d) in zip(cat["ra"], cat["dec"])]
    expected = sort(cat["source_id"][inside])
    log = String[]
    r = query_gaia_dr3(area; request = fake_tap(cat; log), concurrency = 2)
    @test r.columns.source_id == expected && r.rows == length(expected)
    @test keys(r.columns) == Tuple(Symbol.(GAIA_DR3_COLUMNS))
    i = findfirst(==(expected[1]), cat["source_id"])
    @test r.columns.ra[1] == cat["ra"][i] && isequal(r.columns.parallax[1], cat["parallax"][i]) && r.columns.ruwe isa Vector{Float32}
    @test r.units["ra"] == "deg" && r.units["pmra"] == "mas/yr" && !haskey(r.units, "ruwe")
    @test all(x -> x[1] < x[2], r.ranges) && issorted(r.ranges) && all(i -> r.ranges[i][2] <= r.ranges[i + 1][1], 1:(length(r.ranges) - 1))
    @test occursin("{first}", r.adql.count) && occursin("{shift}", r.adql.count) && occursin("{stop}", r.adql.fetch)
    @test count(startswith("SELECT FLOOR"), log) == length(healpix_ranges(collect(keys(healpix_cover(area, 10; pad = 1 / 60)))))
    # a small row limit: dense pixels counted at finer levels, more ranges, the same result
    log = String[]
    r50 = query_gaia_dr3(area; request = fake_tap(cat; log), limit = 40)
    @test r50.columns.source_id == expected
    @test all(x -> x[3] <= 40, r50.ranges) && length(r50.ranges) > length(r.ranges)
    @test any(q -> occursin("FLOOR(source_id / $(2^35))", q), log)          # counted down to level 12
    # where: applied to the counts and the fetches
    rg = query_gaia_dr3(area; request = fake_tap(cat), where = "phot_g_mean_mag < 17")
    @test rg.columns.source_id == sort(cat["source_id"][inside .& (cat["phot_g_mean_mag"] .< 17)])
    @test occursin("AND (phot_g_mean_mag < 17)", rg.adql.count) && occursin("AND (phot_g_mean_mag < 17)", rg.adql.fetch)
    # transient failures are tried again; the result is the same
    r2 = @test_logs (:warn, r"trying again") (:warn, r"trying again") match_mode = :any query_gaia_dr3(area; request = fake_tap(cat; transient = 2), wait = 0.0, concurrency = 1)
    @test r2.columns.source_id == expected
    @test_throws "HTTP 504" query_gaia_dr3(area; request = fake_tap(cat; transient = 10), wait = 0.0, attempts = 2)
    # the checks: a fetch short of its count, a source from outside its range
    @test_throws "the result is incomplete" query_gaia_dr3(area; request = fake_tap(cat; drop = true))
    @test_throws "outside the range" query_gaia_dr3(area; request = fake_tap(cat; stray = true))
    # a count cut short is tried again, and nothing is lost
    cut = Ref(true)
    fake = fake_tap(cat)
    flaky(u, q) = (s = fake(u, q); startswith(q, "SELECT FLOOR") && cut[] ? (cut[] = false; s[1:(findfirst("<DATA>", s)[1] - 1)]) : s)
    r3 = @test_logs (:warn, r"not well-formed") match_mode = :any query_gaia_dr3(area; request = flaky, wait = 0.0)
    @test r3.columns.source_id == expected
    # an error of the query itself is not tried again
    calls = Ref(0)
    @test_throws "Unknown column" query_gaia_dr3(area; request = (u, q) -> (calls[] += 1; votable_error("Unknown column")), wait = 0.0, concurrency = 1)
    @test calls[] == 1       # and no query starts after one failed
    # nowhere near a source: no rows, with the service's types
    r0 = query_gaia_dr3(SkyArea(SkyCone(10.0, 10.0, 0.01)); request = fake_tap(cat))
    @test r0.rows == 0 && r0.columns.source_id isa Vector{Int64} && r0.columns.ruwe isa Vector{Float32} && isempty(r0.ranges)
    @test_throws "level must be 0 to 12" query_gaia_dr3(area; level = 13, request = fake_tap(cat))
end

@testset "Gaia DR4 regions and index" begin
    @test gaia_dr4_region("2103") == (3, 2 * 64 + 1 * 16 + 0 * 4 + 3)
    @test gaia_dr4_region("B") == (0, 11) && gaia_dr4_region("000") == (2, 0)
    @test_throws "not a Gaia DR4 region name" gaia_dr4_region("2104")
    @test_throws "base pixels 0 to 11" gaia_dr4_region("C0")
    idx = gaia_dr4_index("""
        41168b74b704f5ad05cd3a170dab787c  ./data/region=000/sector_001/GaiaSource_000_001_001.parquet
        aaaa  ./data/region=001/sector_001/GaiaSource_001_001_001.parquet
        bbbb  ./data/region=001/sector_002/GaiaSource_001_002_001.parquet
        cccc  ./README.txt
        """)
    @test length(idx) == 3 && idx[1].md5 == "41168b74b704f5ad05cd3a170dab787c" && idx[1].path == "data/region=000/sector_001/GaiaSource_000_001_001.parquet"
    @test (idx[2].level, idx[2].pixel) == (2, 1)
    # a level-10 pixel in level-2 pixel 1 needs both of its sectors; one in pixel 0, the one file
    @test [f.md5 for f in gaia_dr4_files(idx, [1 << 16, (1 << 16) + 5], 10)] == ["aaaa", "bbbb"]
    @test [f.md5 for f in gaia_dr4_files(idx, [3], 10)] == ["41168b74b704f5ad05cd3a170dab787c"]
    @test_throws "in no region" gaia_dr4_files(idx, [2 << 16], 10)
    @test_throws "not `<md5>  <path>`" gaia_dr4_index("x y z")
end

# A fake mirror of DR4's bulk download: the synthetic catalog split into one file per level-4 pixel of the level-3
# pixels holding it (the regions of a real mirror are as deep as level 6, and of different depths), with its index.
function fake_dr4_mirror(dir, cat)
    ids = cat["source_id"]
    lines = String[]
    for c in sort!(unique(vcat([(4p):(4p + 3) for p in unique(gaia_pixel.(ids, 3))]...)))
        name = string(c >> 8; base = 16) * join(string((c >> (2k)) & 3) for k in 3:-1:0)
        @assert gaia_dr4_region(name) == (4, c)
        path = "data/region=$name/sector_001/GaiaSource_$(name)_001_001.parquet"
        sel = gaia_pixel.(ids, 4) .== c
        mkpath(dirname(joinpath(dir, path)))
        CrowdPhot.write_catalog(joinpath(dir, path), [col => cat[col][sel] for col in [GAIA_DR4_COLUMNS; "astrometric_params"]])
        push!(lines, "$(CrowdPhot.Sky._md5(joinpath(dir, path)))  ./$path")
    end
    write(joinpath(dir, "_MD5SUM.txt"), join(lines, "\n") * "\n")
    return dir
end

# A fake S3 copy of DR3: a HATS catalog of the synthetic one, a file per level-4 pixel in groups of 300 rows sorted by
# `_healpix_29`, uploaded in parts of `part` bytes.  Sources `thrice` are held three times.
function fake_gaia_s3(dir, cat; part = 5000, thrice = Int[])
    p29 = [(x = sky_vector(r, d); healpix_pixel(29, x[3], atan(x[2], x[1]))) for (r, d) in zip(cat["ra"], cat["dec"])]
    rows = sort!([eachindex(p29); thrice; thrice]; by = k -> p29[k])
    pixels = sort!(unique(p29 .>> 50))
    for p in pixels
        k = filter(k -> p29[k] >> 50 == p, rows)
        path = joinpath(dir, "dataset/Norder=4/Dir=0/Npix=$p.parquet"); mkpath(dirname(path))
        CrowdPhot.write_catalog(path, ["_healpix_29" => p29[k]; "unused" => rand(length(k)); [c => cat[c][k] for c in reverse(GAIA_DR3_COLUMNS)]];
                                row_groups = [i:min(i + 299, length(k)) for i in 1:300:length(k)], statistics = ["_healpix_29"])
    end
    write(joinpath(dir, "partition_info.csv"), "Norder,Npix\n" * join("4,$p\n" for p in 0:3071))       # the whole sky, as the real one's
    requests = Tuple{String, String}[]
    function request(url; method = "GET", headers = [])
        h = Dict(headers)
        push!(requests, (basename(url), get(h, "Range", method)))
        body = read(joinpath(dir, replace(first(split(url, '?')), r"^https://s3.example/" => "")))
        n = length(body)
        method == "HEAD" && return (; headers = Dict("etag" => "\"v1-9\"", "content-length" => string(min(part, n)), "content-range" => "bytes 0-$(min(part, n) - 1)/$n"), body = UInt8[])
        haskey(h, "Range") || return (; headers = Dict{String, String}(), body)
        a, b = parse.(Int, match(r"^bytes=(\d+)-(\d+)$", h["Range"]).captures)
        @assert a % part == 0 && (b - a + 1 == part || b == n - 1) && h["If-Match"] == "\"v1-9\""       # S3 gives a sum only for a whole part
        piece = body[(a + 1):(b + 1)]
        return (; headers = Dict("x-amz-checksum-crc32" => base64encode(hex2bytes(CrowdPhot.Sky._crc32(piece)))), body = piece)
    end
    return request, requests
end

@testset "Gaia DR3 from S3" begin
    @test CrowdPhot.Sky._crc32(Vector{UInt8}("123456789")) == "cbf43926"           # the CRC-32's check value
    cat = synthetic_gaia(StableRNG(4))
    cat["ruwe"][1:5] .= NaN
    area = SkyArea([SkyPolygon(268.55 .+ [0, 0.12, 0.12, 0], -28.65 .+ [0, 0, 0.12, 0.12]), SkyCone(268.75, -28.5, 0.05)]; margin = 1 / 60)
    inside = findall([(r, d) in area for (r, d) in zip(cat["ra"], cat["dec"])])
    bucket = (url = "https://s3.example", index = "partition_info.csv")
    mktempdir() do dir
        src, cache = joinpath(dir, "s3"), joinpath(dir, "cache")
        request, requests = fake_gaia_s3(src, cat; thrice = inside[1:3])
        r = query_gaia_dr3_s3(area; cache, bucket, request)
        order = inside[sortperm(cat["source_id"][inside])]
        @test r.rows == length(inside) && keys(r.columns) == Tuple(Symbol.(GAIA_DR3_COLUMNS))
        @test all(c -> isequal(r.columns[Symbol(c)], cat[c][order]) && eltype(r.columns[Symbol(c)]) == eltype(cat[c]), GAIA_DR3_COLUMNS)
        @test r.units["pmra"] == "mas/yr" && all(f -> f.etag == "\"v1-9\"", r.files)
        # only the parts needed, each once, and none of the groups beyond the area
        ranged = filter(q -> startswith(q[2], "bytes") && endswith(q[1], ".parquet"), requests)
        total = sum(f -> filesize(joinpath(src, f.path)), r.files)
        @test allunique(ranged) && 0 < length(ranged) < total ÷ 5000 && sum(f -> f.rows, r.files) < length(cat["ra"])
        # the cache: only the layouts of the index and the files are asked for again, and offline nothing is
        again() = query_gaia_dr3_s3(area; cache, bucket, request, wait = 0.0)
        empty!(requests)
        @test isequal(again().columns, r.columns) && !any(q -> startswith(q[2], "bytes"), requests)
        empty!(requests)
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test isequal(again().columns, r.columns) && isempty(requests)
        end
        # a cached part that was damaged is downloaded again, it alone
        parts = [joinpath(d, f) for (d, _, fs) in walkdir(cache) for f in fs if startswith(f, "part")]
        write(parts[1], "damaged")
        empty!(requests)
        again_r = @test_logs (:warn, r"does not match its checksum") match_mode = :any again()
        @test isequal(again_r.columns, r.columns) && count(q -> startswith(q[2], "bytes"), requests) == 1 && sort!(readdir(dirname(parts[1]))) == sort!(basename.(filter(p -> dirname(p) == dirname(parts[1]), parts)))
        # a part that arrives damaged is tried again, and is an error in the end, with nothing kept
        broken = Ref(1)
        bad(url; kws...) = (x = request(url; kws...); haskey(x.headers, "x-amz-checksum-crc32") && (broken[] -= 1) >= 0 && (x.body[1] ⊻= 0x01); x)
        r1 = @test_logs (:warn, r"trying again") match_mode = :any query_gaia_dr3_s3(area; cache = joinpath(dir, "c2"), bucket, request = bad, wait = 0.0)
        @test isequal(r1.columns, r.columns)
        broken[] = typemax(Int)
        @test_throws "with the CRC-32" query_gaia_dr3_s3(area; cache = joinpath(dir, "c3"), bucket, request = bad, wait = 0.0, attempts = 2)
        @test !any(startswith("part1."), f for (_, _, fs) in walkdir(joinpath(dir, "c3")) for f in fs)
        # an answer without a checksum is not used
        nosum(url; kws...) = (x = request(url; kws...); delete!(x.headers, "x-amz-checksum-crc32"); x)
        @test_throws "gave no checksum" query_gaia_dr3_s3(area; cache = joinpath(dir, "c4"), bucket, request = nosum)
        # an area with no source in it gives every column, empty
        x = healpix_center(4, gaia_pixel(cat["source_id"][1], 4))
        none = query_gaia_dr3_s3(SkyArea(SkyCone(rad2deg(x[2]), asind(x[1]), 1e-4)); cache, bucket, request)
        @test none.rows == 0 && map(eltype, none.columns) == map(eltype, r.columns)
        # an index with a file missing, also with another twice in its place, is an error, not a catalog with fewer sources
        index = joinpath(src, "partition_info.csv")
        lines = readlines(index)
        k = findfirst(==("4,$(gaia_pixel(r.columns.source_id[1], 4))"), lines)
        for (i, bad_lines) in enumerate((lines[1:(end - 1)], deleteat!(copy(lines), k), [lines[1:(k - 1)]; lines[k + 1]; lines[(k + 1):end]]))
            write(index, join(bad_lines, "\n"))
            @test_throws "do not cover the whole sky once" query_gaia_dr3_s3(area; cache = joinpath(dir, "bad$i"), bucket, request)
        end
        write(index, join(lines, "\n") * "\n")
        # a cached index that was damaged is downloaded again, and offline is an error
        kept = joinpath(cache, "partition_info.csv", "v1-9"); file = joinpath(kept, first(readdir(kept)))
        write(file, read(file)[1:(end - 10)])
        @test isequal((@test_logs (:warn, r"does not match its checksum") match_mode = :any again()).columns, r.columns)
        write(file, read(file)[1:(end - 10)])
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test_throws "CROWDPHOT_OFFLINE forbids it" query_gaia_dr3_s3(area; cache, bucket)
        end
    end
    # copies of a source that differ are not dropped quietly
    mktempdir() do dir
        twice = Dict(c => [v; v[inside[1:1]]] for (c, v) in cat)
        twice["parallax"][end] = -99.0
        request, _ = fake_gaia_s3(joinpath(dir, "s3"), twice)
        @test_throws "different values of parallax" query_gaia_dr3_s3(area; cache = joinpath(dir, "c"), bucket, request)
    end
end

@testset "Gaia DR4 from a mirror's files" begin
    cat = synthetic_gaia(StableRNG(4))
    cat["unreliable_astrometry"] = [isodd(k) for k in eachindex(cat["source_id"])]
    cat["astrometric_params"] = fill(Int16(31), length(cat["source_id"]))
    mktempdir() do dir
        mirror = (url = "https://mirror.example/dr4", index = "_MD5SUM.txt")
        src = fake_dr4_mirror(joinpath(dir, "mirror"), cat)
        fetched = String[]
        fails = Ref(0)
        function download(url, path)
            push!(fetched, url)
            fails[] > 0 && (fails[] -= 1; throw(TAPError("$url: HTTP 503", true)))
            mkpath(dirname(path)); cp(joinpath(src, replace(url, mirror.url * "/" => "")), path; force = true)
        end
        area = SkyArea([SkyPolygon(268.55 .+ [0, 0.12, 0.12, 0], -28.65 .+ [0, 0, 0.12, 0.12]), SkyCone(268.75, -28.5, 0.05)]; margin = 1 / 60)
        inside = [(r, d) in area for (r, d) in zip(cat["ra"], cat["dec"])]
        cache = joinpath(dir, "cache")
        r = query_gaia_dr4(area; cache, mirror, download)
        @test r.columns.source_id == sort(cat["source_id"][inside]) && r.rows == count(inside)
        @test keys(r.columns) == Tuple(Symbol.(GAIA_DR4_COLUMNS))
        i = findfirst(==(r.columns.source_id[1]), cat["source_id"])
        @test r.columns.ra[1] == cat["ra"][i] && isequal(r.columns.parallax[1], cat["parallax"][i]) && r.columns.ruwe isa Vector{Float64}
        @test r.columns.unreliable_astrometry[1] == cat["unreliable_astrometry"][i] && r.columns.unreliable_astrometry isa Vector{Bool}
        @test r.units["pmra"] == "mas / yr" && all(f -> f.md5 == CrowdPhot.Sky._md5(joinpath(cache, f.path)), r.files)
        @test fetched[1] == "https://mirror.example/dr4/_MD5SUM.txt" && length(fetched) == 1 + length(r.files)
        @test !isempty(r.files) && sum(f -> f.rows, r.files) >= r.rows
        # the cache: only the index is downloaded again, and offline nothing is
        index_url = mirror.url * "/" * mirror.index
        empty!(fetched)
        @test query_gaia_dr4(area; cache, mirror, download).columns.source_id == r.columns.source_id && fetched == [index_url]
        empty!(fetched)
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test query_gaia_dr4(area; cache, mirror, download).columns.source_id == r.columns.source_id && isempty(fetched)
        end
        # the files hold more than the area's sources, and several files give one sorted catalog
        @test length(r.files) > 1 && sum(f -> f.rows, r.files) > r.rows && issorted(r.columns.source_id)
        # a cached file that does not match its MD5 sum is downloaded again
        write(joinpath(cache, r.files[1].path), "not the file")
        empty!(fetched)
        r1 = @test_logs (:warn, r"does not match its MD5 sum") match_mode = :any query_gaia_dr4(area; cache, mirror, download)
        @test r1.columns.source_id == r.columns.source_id && fetched == [index_url, "https://mirror.example/dr4/" * r.files[1].path]
        # a download that does not match is tried again, and is an error when it never does
        bad = Ref(0)
        corrupt(url, path) = (download(url, path); bad[] > 0 && endswith(url, ".parquet") && (bad[] -= 1; write(path, "truncated")); path)
        bad[] = 1
        r1 = @test_logs (:warn, r"MD5 sum is .* trying again") match_mode = :any query_gaia_dr4(area; cache = joinpath(dir, "cache3"), mirror, download = corrupt, wait = 0.0)
        @test r1.columns.source_id == r.columns.source_id
        bad[] = 100
        @test_throws "not the index's" query_gaia_dr4(area; cache = joinpath(dir, "cache4"), mirror, download = corrupt, wait = 0.0, attempts = 2)
        @test !any(f -> isfile(joinpath(dir, "cache4", f.path)), r.files)
        # transient failures are tried again
        fails[] = 2
        r2 = @test_logs (:warn, r"trying again") (:warn, r"trying again") match_mode = :any query_gaia_dr4(area; cache = joinpath(dir, "cache2"), mirror, download, wait = 0.0)
        @test r2.columns.source_id == r.columns.source_id
        # an area outside the mirror's regions
        @test_throws "in no region" query_gaia_dr4(SkyArea(SkyCone(10.0, 10.0, 0.01)); cache, mirror, download)
        @test_throws "level must be 6 to 12" query_gaia_dr4(area; cache, mirror, download, level = 5)
    end
    # a connection cut partway through the file (its headers said 200), HTTP 429 and 5xx are worth trying again, a 404 is not;
    # none leaves a file
    reply = Ref("")
    port, server = listenany(ip"127.0.0.1", 18080)
    @async while isopen(server)
        s = try accept(server) catch; break end
        @async (while !isempty(readline(s)) end; write(s, reply[]); close(s))
    end
    mktempdir() do dir
        url = "http://127.0.0.1:$port/f"; path = joinpath(dir, "f")
        for (r, transient) in (("200 OK\r\nContent-Length: 1000\r\n\r\npart", true), ("429 Too Many Requests\r\nContent-Length: 0\r\n\r\n", true),
                               ("503 Busy\r\nContent-Length: 0\r\n\r\n", true), ("404 Not Found\r\nContent-Length: 0\r\n\r\n", false))
            reply[] = "HTTP/1.1 " * r
            e = try CrowdPhot.Sky.download_file(url, path) catch err; err end
            @test e isa TAPError && e.transient == transient && !isfile(path)
        end
        reply[] = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nfile"
        new = joinpath(dir, "new", "folder", "f")
        @test read(CrowdPhot.Sky.download_file(url, new), String) == "file"
        reply[] = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"          # a failure leaves the file there was
        @test_throws TAPError CrowdPhot.Sky.download_file(url, new)
        @test read(new, String) == "file" && readdir(dirname(new)) == ["f"]
    end
    close(server)
    # two makers of one file at once: both succeed, and nothing else is left; one that fails its check leaves the old file
    mktempdir() do dir
        dest = joinpath(dir, "d", "f")
        asyncmap(1:2) do k
            CrowdPhot.Random.seed!(1)                  # as two processes that seed alike: their temporary files still differ
            CrowdPhot._put_in_place(tmp -> (write(tmp, "made"); sleep(0.05k)), dest)
        end
        @test read(dest, String) == "made" && readdir(dirname(dest)) == ["f"]
        @test_throws "bad" CrowdPhot._put_in_place(tmp -> (write(tmp, "x"); error("bad")), dest)
        @test read(dest, String) == "made" && readdir(dirname(dest)) == ["f"]
    end
    # nulls: floats NaN, the flag false
    @test isequal(CrowdPhot.Sky._dr4_column("ruwe", Union{Missing, Float32}[1.5f0, missing]), [1.5, NaN])
    @test CrowdPhot.Sky._dr4_column("unreliable_astrometry", Union{Missing, Bool}[true, missing, false]) == [true, false, false]
    @test_throws "null source_id" CrowdPhot.Sky._dr4_column("source_id", Union{Missing, Int64}[1, missing])
end

if get(ENV, "CROWDPHOT_TEST_MAST", "") in ("1", "true")
    @testset "Gaia DR3 from MAST (live)" begin
        # 3' around a bright, sparse field, at a fine level so that little more is fetched
        r = query_gaia_dr3(SkyArea(SkyCone(150.0, 2.2, 0.05)); level = 12)
        @test r.rows > 10 && issorted(r.columns.source_id) && r.units["ra"] == "deg" && r.units["pmra"] == "mas/yr"
        @test all(((ra, dec),) -> (ra, dec) in SkyArea(SkyCone(150.0, 2.2, 0.05)), zip(r.columns.ra, r.columns.dec))
        @test all(i -> gaia_source_range(12, gaia_pixel(r.columns.source_id[i], 12))[1] <= r.columns.source_id[i], eachindex(r.columns.source_id))
    end
end

@testset "sky errors through any map" begin
    J = CrowdPhot.Joint
    sky_errors = CrowdPhot.Sky.sky_errors
    to_world = J.grid_to_world          # the maps call it, not J.grid_to_world: a closure over the module looks it up per call
    # against the closed form on a TanGrid (the joint catalog's): mid-sky, near the pole, across RA = 0
    for (g, pts) in ((J.TanGrid(10.0, -30.0, 0.11, 4088, 4088), ((1.0, 1.0), (2044.5, 2044.5), (4088.0, 17.0))),
                     (J.TanGrid(45.0, 89.9, 0.11, 4088, 4088), ((1.0, 4088.0), (500.0, 900.0))),
                     (J.TanGrid(0.0001, 12.0, 0.11, 4088, 4088), ((2044.5, 2044.5), (2044.5, 2100.0))))
        to_sky = (r, c) -> to_world(g, r, c)
        for (r, c) in pts, (σu, σv, cuv) in ((0.01, 0.02, 0.0), (0.03, 0.01, 2e-4))
            e = sky_errors(to_sky, r, c, σu, σv, cuv)
            t = J._sky_errors(g, r, c, σu, σv, cuv)
            @test all(isapprox.(e[1:2], t[1:2]; rtol = 1e-6)) && isapprox(e[3], t[3]; rtol = 1e-5, atol = 1e-6 * t[1] * t[2])
        end
    end
    # NaN in, NaN out; no allocation; any map (an anisotropic linear one, in degrees per pixel)
    g = J.TanGrid(10.0, -30.0, 0.11, 100, 100); to_sky = (r, c) -> to_world(g, r, c)
    @test all(isnan, sky_errors(to_sky, 50.0, 50.0, NaN, 0.01, 0.0))
    allocs(f, m::M) where {M} = (f(m, 50.0, 50.0, 0.01, 0.01, 0.0); @allocated f(m, 50.0, 50.0, 0.01, 0.01, 0.0))   # M: specialize on the map
    @test allocs(sky_errors, to_sky) == 0
    lin = (y, x) -> (100.0 + 2e-5 * x / cosd(20.0), 20.0 + 3e-5 * y)        # 2e-5 deg/px in α cos δ, 3e-5 in δ
    e = sky_errors(lin, 0.0, 10.0, 0.1, 0.2, 0.0)                              # at δ = 20 exactly
    @test isapprox(e[1], 2e-5 * 0.2; rtol = 1e-6) && isapprox(e[2], 3e-5 * 0.1; rtol = 1e-6) && abs(e[3]) < 1e-18
end
