using Test
using CrowdPhot: image_name, _utc_mjd, _tai_mjd, _tai_to_utc, _iso_time, _calendar_mjd, _datetime
using Dates: Date, DateTime

@testset "image names" begin
    @test image_name("/data/r0102/image.asdf") == "image"
    @test image_name("a/x.fits.gz") == "x" && image_name("x.fits.FZ") == "x" && image_name("w.v2.fits") == "w.v2"
    @test image_name("noext") == "noext"
end

@testset "time scales to UTC" begin
    # astropy 8.0.1: Time(mjd, format = "mjd", scale = s).utc.mjd; 2026 (TAI - UTC = 37 s), 2017 January 1 12h (just
    # after a leap second), 1995 (29 s)
    ref = [(61312.83, (tai = 61312.82957175926, tt = 61312.829199259264, tdb = 61312.82919927809, tcg = 61312.82918659688, tcb = 61312.82891756604)),
           (57754.5, (tai = 57754.49957175926, tt = 57754.49919925926, tdb = 57754.49919925966, tcg = 57754.49918907678, tcb = 57754.49897272022)),
           (50000.25, (tai = 50000.24966435185, tt = 50000.249291851855, tdb = 50000.249291871354, tcg = 50000.24928707353, tcb = 50000.24918556309))]
    s(a, b) = abs(a - b) * 86400        # seconds
    for (m, r) in ref
        @test _utc_mjd(m, "UTC") == m && _utc_mjd(m, "utc") == m
        @test s(_utc_mjd(m, "TAI"), r.tai) < 1e-5 && s(_utc_mjd(m, "IAT"), r.tai) < 1e-5
        @test s(_utc_mjd(m, "TT"), r.tt) < 1e-5 && s(_utc_mjd(m, "TDT"), r.tt) < 1e-5
        @test s(_utc_mjd(m, "TCG"), r.tcg) < 1e-5
        @test s(_utc_mjd(m, "TDB"), r.tdb) < 2e-3 && s(_utc_mjd(m, "TCB"), r.tcb) < 2e-3     # TDB taken as TT
        @test s(_utc_mjd(m, "GPS"), r.tai + 19 / 86400) < 1e-5
    end
    @test_throws "the time scale \"UT1\" is not one CrowdPhot converts to UTC" _utc_mjd(61000.0, "UT1")
    @test_throws "the time scale \"UT1\"" _tai_mjd(61000.0, "UT1")
    @test_throws "the time scale \"LOCAL\"" _utc_mjd(61000.0, "LOCAL")
end

@testset "leap seconds, as ERFA and astropy" begin
    s(a, b) = abs(a - b) * 86400        # seconds
    # astropy 8.0.1: Time(iso, scale = "utc").mjd (ERFA's quasi-Julian date: 2016 December 31 has 86401 s) and .tai.mjd
    for (iso, utc, tai) in (("2016-12-31T12:00:00", 57753.49999421303, 57753.50041666667), ("2016-12-31T23:59:59.5", 57753.99998263909, 57754.00041087963),
                            ("2016-12-31T23:59:60.5", 57753.99999421303, 57754.000422453704), ("2017-01-01T00:00:00.5", 57754.000005787035, 57754.00043402778),
                            ("1968-05-23T06:00:00", 39999.25, 39999.25007496104))
        t = _iso_time(iso)
        m = _calendar_mjd(t.date, t.secs, "utc")
        @test s(m, utc) < 1e-5 && s(_tai_mjd(m, "UTC"), tai) < 1e-5 && s(_tai_to_utc(tai), utc) < 1e-5
    end
    # Time(mjd, format = "mjd", scale = "tai").utc.mjd, on and around the leap second, and before 1972 (UTC drifting)
    for (tai, utc) in ((57753.5, 57753.499577551185), (57753.99999, 57753.99956176433), (57754.0004, 57753.999971759586),
                       (57754.00043, 57754.00000175926), (40000.25, 40000.24992500896))
        @test s(_utc_mjd(tai, "TAI"), utc) < 1e-5
    end
    # an exposure spanning the leap second, averaged in TAI: 2016-12-31T23:59:30 to 2017-01-01T00:00:30 is 23:59:60.5
    a, b = (_iso_time(x) for x in ("2016-12-31T23:59:30", "2017-01-01T00:00:30"))
    mid = _tai_to_utc((_tai_mjd(_calendar_mjd(a.date, a.secs, "utc"), "utc") + _tai_mjd(_calendar_mjd(b.date, b.secs, "utc"), "utc")) / 2)
    @test s(mid, 57753.99999421303) < 1e-5
    # parsing: the leap second itself parses, and its DateTime is the last millisecond of the day
    t = _iso_time("2016-12-31T23:59:60.5")
    @test t.secs == 86400.5 && _datetime(t) == DateTime(2016, 12, 31, 23, 59, 59, 999)
    @test _datetime(_iso_time("2026-09-29 19:58:33.129456")) == DateTime(2026, 9, 29, 19, 58, 33, 129)
    @test _iso_time("2026-02-30T00:00:00") === nothing && _iso_time("2026-09-29T24:00:00") === nothing
    @test _iso_time("2026-09-29T19:58:33Z") === nothing && _iso_time("2026-09-29T19:58:61") === nothing
    @test _iso_time("2016-12-31T12:30:60") === nothing                       # a leap second is only ever 23:59:60
    # 23:59:60 only on a UTC day that ends with a leap second
    lp, nolp = _iso_time("2016-12-31T23:59:60.5"), _iso_time("2026-09-29T23:59:60.5")
    @test _calendar_mjd(nolp.date, nolp.secs, "utc") === nothing && _calendar_mjd(lp.date, lp.secs, "TAI") === nothing
    @test _calendar_mjd(lp.date, lp.secs, "UTC") !== nothing
    # a day in another scale has 86400 s
    @test _calendar_mjd(Date(2016, 12, 31), 43200.0, "TAI") == 57753.5
end
