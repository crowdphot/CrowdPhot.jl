using CrowdPhotCLI
using CrowdPhotCLI: CLIError, UsageError, Config, load_config, resolve_path, subtable, setting, stage_setting, check_keys, check_conflicts,
                    name_list, fitting_options, astrometry_reference, images_settings, read_images, find_image, ImageEntry,
                    check_backend, resolve_backend, has_hardware, use_run_cache!, temp_dir, is_temp_dir, write_record, finished_record,
                    read_output, input_hash, install!, recover_swap!, file_hash, option_changes, input_changes, try_claim, release!, judge_claim,
                    claim_file, read_claim, Claim, ClaimSeen, Stage, Unit, register_stage!, stage_dir,
                    run_stage, check, backends, precision_type, RECORD_VERSION
import CrowdPhot
using CrowdPhot: write_catalog, read_catalog
using CrowdPhot.Joint: JointLoopOptions
using CrowdPhot.Sky: SkyArea, SkyPolygon, SkyCone, footprint_polygon, healpix_pixel, sky_vector, TAPError, GAIA_DR3_COLUMNS, GAIA_DR4_COLUMNS, gaia_pixel
import ASDF
import FITSIO
import GWCS
using OrderedCollections: OrderedDict
import Random
import Parquet2
using Logging
using Test
import TOML

# Run `f` with the hook `hook` (`CRDS_REFERENCES`, `TAP_REQUEST`) holding `fake`, and restore what it held after, even
# when `f` throws, so that a failing testset does not leave its fake to the testsets after it.
function with_hook(f, hook::Ref, fake)
    old = hook[]
    hook[] = fake
    try
        return f()
    finally
        hook[] = old
    end
end

# Run `f` with stdout and stderr captured: (its value, what it printed).
function capture(f)
    mktemp() do path, io
        r = redirect_stdout(io) do
            redirect_stderr(f, io)
        end
        flush(io)
        return r, read(path, String)
    end
end

# A run folder with a configuration `toml` (the images list holds `images`, each made a small file).
function scratch_run(toml::AbstractString; images = ["r01_cal.asdf", "r02_cal.asdf"])
    dir = mktempdir()
    mkpath(joinpath(dir, "data"))
    for im in images
        write(joinpath(dir, "data", im), "pixels of $im")
    end
    write(joinpath(dir, "images.txt"), join(images, "\n") * "\n")
    write(joinpath(dir, "run.toml"), toml)
    return dir, joinpath(dir, "run.toml")
end


const BASE = """
run_dir = "run"
backend = "cpu"
precision = "float32"
[images]
list = "images.txt"
data_dir = "data"
"""

@testset "configuration" begin
    dir, file = scratch_run(BASE * "[loop]\nmax_iter = 20\n")
    cfg = load_config(file)
    @test cfg.root == dir && resolve_path(cfg, "run") == joinpath(dir, "run") && resolve_path(cfg, "/abs/x") == "/abs/x"
    @test_throws "not found" load_config(joinpath(dir, "nope.toml"))
    write(joinpath(dir, "bad.toml"), "run_dir = \n")
    @test_throws "is not valid TOML" load_config(joinpath(dir, "bad.toml"))
    write(joinpath(dir, "typo.toml"), BASE * "[regster]\n")
    @test_throws "unknown key \"regster\" at the top level" load_config(joinpath(dir, "typo.toml"))
    write(joinpath(dir, "typo2.toml"), BASE * "[photometry.imag]\n")
    @test_throws "unknown table [photometry.imag]; valid: [photometry.image], [photometry.joint]" load_config(joinpath(dir, "typo2.toml"))
    write(joinpath(dir, "notable.toml"), "loop = 3\n")
    @test_throws "[loop] must be a table" load_config(joinpath(dir, "notable.toml"))
    write(joinpath(dir, "nottable2.toml"), "[backend]\n")
    @test_throws "backend is a setting, not a table" load_config(joinpath(dir, "nottable2.toml"))

    t = Dict{String, Any}("a" => 1, "b" => "x", "c" => [1, 2], "d" => true, "e" => 2.5)
    @test setting(t, "s", "a", Int) === 1 && setting(t, "s", "a", Float64) === 1.0 && setting(t, "s", "b", String) == "x"
    @test setting(t, "s", "zz", Int; default = 7) == 7 && setting(nothing, "s", "zz", Int) === nothing
    @test_throws "[s].zz is required" setting(t, "s", "zz", Int; required = true)
    @test_throws "[s].b must be an integer, not \"x\"" setting(t, "s", "b", Int)
    @test_throws "[s].d must be a number, not true" setting(t, "s", "d", Float64)
    @test_throws "[s].c must be an array of strings" setting(t, "s", "c", Vector{String})
    @test_throws "unknown keys [s].b, [s].c" check_keys(t, "s", ("a", "d", "e"))
    @test_throws "[s].a and [s].b make the same choice" check_conflicts(t, "s", [("a", "b"), ("zz", "d")])
    @test check_conflicts(t, "s", [("a", "zz")]) === nothing

    # a stage's backend and precision over the run-wide ones; required one way or the other
    dir2, file2 = scratch_run(replace(BASE, "precision = \"float32\"\n" => "") * "[photometry.image]\nprecision = \"float64\"\n")
    cfg2 = load_config(file2)
    @test stage_setting(cfg2, "photometry.image", "precision", String) == "float64"
    @test stage_setting(cfg2, "photometry.image", "backend", Union{String, Vector{String}}) == "cpu"
    @test_throws "precision is required (at the top level, or for this stage as [photometry.joint].precision)" stage_setting(cfg2, "photometry.joint", "precision", String)

    # name lists: an array, or a file with comments; sorted and unique, so reordering or commenting changes nothing
    write(joinpath(dir, "exclude.txt"), "b  # reason\n\n# a comment\na\nb\n")
    @test name_list(cfg, "exclude.txt", "[x].exclude") == ["a", "b"] == name_list(cfg, ["b", "a", "a"], "[x].exclude")
    @test_throws "is not found" name_list(cfg, "missing.txt", "[x].exclude")

    # the astrometric reference: one table at most
    for (toml, want) in (("", nothing), ("[astrometry.reference.gaia_dr3]\ng_max = 20.5\n", "gaia_dr3"), ("[astrometry.reference.gaia_dr4]\n", "gaia_dr4"))
        _, f = scratch_run(BASE * toml)
        r = astrometry_reference(load_config(f))
        @test (r === nothing ? nothing : r[1]) == want
    end
    _, f = scratch_run(BASE * "[astrometry.reference.gaia_dr3]\n[astrometry.reference.catalog]\nfile = \"x.parquet\"\n")
    @test_throws "[astrometry.reference.catalog] and [astrometry.reference.gaia_dr3] are each a reference: set one of them" astrometry_reference(load_config(f))
    _, f = scratch_run(BASE * "[astrometry.reference.gaia_dr5]\n")
    @test_throws "unknown reference [astrometry.reference.gaia_dr5]" astrometry_reference(load_config(f))
    # a Gaia DR4 reference: its options, at DR4's epoch, and its own key
    _, f = scratch_run(BASE * "[astrometry.reference.gaia_dr4]\nunreliable = true\n")
    a = CrowdPhotCLI.astrometry_settings(load_config(f), "photometry.image")
    @test a.kind == "gaia_dr4" && a.reference == CrowdPhot.Astrometry.GaiaDR4Reference(unreliable = true) && a.reference.epoch == 2017.5
    @test a.record["astrometry.reference.gaia_dr4"]["unreliable"] == true && a.from_query && endswith(a.catalog, joinpath("query", "gaia_dr4"))
    _, f = scratch_run(BASE * "[astrometry.reference.gaia_dr3]\nunreliable = true\n")
    @test_throws "unknown key [astrometry.reference.gaia_dr3].unreliable" CrowdPhotCLI.astrometry_settings(load_config(f), "photometry.image")
end

@testset "fitting options" begin
    _, file = scratch_run(BASE * """
        [loop]
        max_iter = 20
        band_weights = {F158 = 2.0, F213 = 1.0}
        [loop.background]
        bkg_box_size = 30
        bkg_estimator = {type = "MMMBackground", median_factor = 3.0, mean_factor = 2.0}
        [fit]
        fit_rad = 4
        [detection]
        method = "dolphot"
        [photometry.image.loop]
        min_growth = 0.002
        band_weights = {F158 = 1.0}
        [photometry.image.loop.background]
        sigma = "nothing"
        [photometry.image.fit]
        fit_rad = 5
        [photometry.image.psf.refine]
        window = 3
        band_prior = true
        """)
    cfg = load_config(file)
    o, rec = fitting_options(cfg, "photometry.image"; psf_refine = true)
    @test o.max_iter == 20 && o.min_growth == 0.002 && o.fit.fit_rad == 5 && o.detect_sigma == JointLoopOptions().detect_sigma
    # nested option tables merge key by key; a table-valued option (band_weights, an estimator) is replaced whole
    @test o.background.bkg_box_size == (30, 30) && o.background.sigma === nothing && o.background.bkg_estimator isa CrowdPhotCLI.CrowdPhot.Background.MMMBackground
    @test o.band_weights == Dict(:F158 => 1.0)
    @test o.psf_refine.window == 3
    @test sort!(collect(keys(rec))) == ["detection", "fit", "loop", "photometry.image.psf.refine"]
    @test rec["loop"]["max_iter"] == 20 && !haskey(rec["loop"], "fit") && rec["fit"]["fit_rad"] == 5 && rec["photometry.image.psf.refine"]["window"] == 3
    @test rec["photometry.image.psf.refine"]["band_prior"] == true && o.psf_refine.band_limit === nothing     # the stage applies the cutoff per image
    # the run-wide options alone; without psf_refine the stage's table isn't read
    o2, rec2 = fitting_options(cfg, "")
    @test o2.fit.fit_rad == 4 && o2.min_growth == JointLoopOptions().min_growth && o2.psf_refine === nothing && !haskey(rec2, "photometry.image.psf.refine")

    for (toml, msg) in (("[loop]\nmax_iters = 3\n", "unknown key [loop].max_iters; valid: accept"),
                        ("[photometry.image.fit]\nfit_rad = \"big\"\n", "option [photometry.image.fit].fit_rad: \"big\" is not a Int"),
                        ("[loop]\nfit = {fit_rad = 3}\n", "[loop].fit: set these options in [fit]"),
                        ("[loop]\npsf_refine = {window = 3}\n", "[loop].psf_refine: set these options in the stage's [<stage>.psf.refine] table"),
                        ("[photometry.image.psf_refine]\nwindow = 3\n", "[photometry.image.psf_refine] is now [photometry.image.psf.refine]"),
                        ("[photometry.image.psf.refine]\nband_limit = 0.5\n", "[photometry.image.psf.refine].band_limit: the PSF's cutoff is [photometry.image.psf].band_limit"),
                        ("[detection]\nmethod = \"psf\"\n", "[detection]: method must be :dolphot or :matched_filter"),
                        ("[loop.background]\nbkg_box_size = \"x\"\n", "option [loop].background.bkg_box_size"),
                        ("[photometry.image.psf.refine]\nwindw = 3\n", "unknown key [photometry.image.psf.refine].windw"),
                        ("[loop]\naccept = \"typo\"\n", "the fitting options of [photometry.image]: accept must be :nu or :snm"),
                        ("[photometry.image.psf.refine]\ngauge = \"typo\"\n", "the fitting options of [photometry.image]: psf_refine gauge must be :moment, :derivative, :phase_sums or :equal_split"))
        _, f = scratch_run(BASE * toml)
        @test_throws msg fitting_options(load_config(f), "photometry.image"; psf_refine = true)
    end

    # a key the chosen mode ignores: a warning naming it and its table, written or not it is left out of the record
    _, f = scratch_run(BASE * "[detection]\nkernel_rad = 7\n[photometry.image.detection]\nkernel_rad = 8\n")
    o3, rec3 = @test_logs (:warn, "[detection].kernel_rad has no effect: it is the matched filter's, and [detection].method is not \"matched_filter\"") (:warn, r"\[photometry.image.detection\].kernel_rad has no effect") fitting_options(load_config(f), "photometry.image")
    @test o3.detection.kernel_rad == 8 && !haskey(rec3["detection"], "kernel_rad")
    _, f = scratch_run(BASE)
    @test !haskey(fitting_options(load_config(f), "photometry.image")[2]["detection"], "kernel_rad")
    _, f = scratch_run(BASE * "[detection]\nmethod = \"matched_filter\"\nchi2_rad_fwhm = 2.0\nkernel_rad = 4\nmodel_error = 0.1\n")
    o4, rec4 = @test_logs (:warn, r"\[detection\].chi2_rad_fwhm has no effect: .*which computes no χ²") (:warn, r"\[detection\].model_error has no effect") fitting_options(load_config(f), "photometry.image")
    @test rec4["detection"]["kernel_rad"] == 4 && all(k -> !haskey(rec4["detection"], k), ("chi2_rad_fwhm", "model_error", "aperture_rad_fwhm"))
end

@testset "images" begin
    dir, file = scratch_run(BASE)
    write(joinpath(dir, "images.txt"), "r01_cal.asdf\n# skipped\n\n/sub/r02_cal.asdf\n")
    ims = read_images(load_config(file))
    @test [im.name for im in ims] == ["r01_cal", "r02_cal"]
    @test ims[2].path == joinpath(dir, "data", "sub", "r02_cal.asdf")     # a leading / is relative to data_dir
    @test find_image(ims, "2") == 2 && find_image(ims, "r01_cal") == 1
    @test_throws "--image 3: the run has images 1 to 2" find_image(ims, "3")
    @test_throws "no image of that name" find_image(ims, "r03_cal")
    @test_throws "--image needs" find_image(ims, "")
    write(joinpath(dir, "images.txt"), "a/x.asdf\nb/x.fits\n")
    @test_throws "image names must be unique" read_images(load_config(file))
    write(joinpath(dir, "images.txt"), "a/Foo.asdf\nb/foo.fits\n")         # one output on a filesystem that ignores case
    @test_throws "image names must be unique, ignoring case" read_images(load_config(file))
    write(joinpath(dir, "images.txt"), "c/y.fits.gz\nd/z.fits.FZ\ne/w.v2.fits\n")       # compression suffixes go with the extension
    @test [im.name for im in read_images(load_config(file))] == ["y", "z", "w.v2"]
    write(joinpath(dir, "images.txt"), "a/x.fits\nb/x.fits.gz\n")
    @test_throws "image names must be unique" read_images(load_config(file))
    write(joinpath(dir, "images.txt"), "a/0123.fits\n")
    @test_throws "image names can't be only digits" read_images(load_config(file))
    # names in the forms of the run's bookkeeping beside each output; near misses are fine
    for bad in ("x.running", "x.failed", "x.tmp-abcdefgh", "x.old-ABCD1234", "x.FAILED", "x.Running", "x.TMP-abcdefgh")
        write(joinpath(dir, "images.txt"), "a/$bad.asdf\n")
        @test_throws "image names can't end in .running or .failed" read_images(load_config(file))
    end
    write(joinpath(dir, "images.txt"), "a/run.tmp-test.asdf\nb/x.tmp-abcdefghi.asdf\nc/x.failedrun.asdf\n")
    @test length(read_images(load_config(file))) == 3
    write(joinpath(dir, "images.txt"), "\n")
    @test_throws "lists no images" read_images(load_config(file))
    _, f = scratch_run(replace(BASE, "data_dir = \"data\"\n" => "loader = \"hst\"\n"))
    @test_throws "[images].loader must be one of \"auto\", \"roman\", \"wfc3ir\", \"generic_fits\"" images_settings(load_config(f))
    _, f = scratch_run(replace(BASE, "data_dir = \"data\"\n" => "instrument = \"roman\"\n"))
    @test_throws "unknown key [images].instrument" images_settings(load_config(f))      # renamed loader
    _, f = scratch_run(BASE)
    @test images_settings(load_config(f)).loader == "auto"
    _, f = scratch_run(replace(BASE, "list = \"images.txt\"\n" => ""))
    @test_throws "[images].list is required" images_settings(load_config(f))
    # streamed from MAST: the lines are file names, the paths mast:<name>, the names as a local file's
    MBASE = replace(BASE, "data_dir = \"data\"\n" => "source = \"mast\"\n")
    dir, f = scratch_run(MBASE)
    write(joinpath(dir, "images.txt"), "r0105501001001001001_0001_wfi02_f213_cal.asdf\n# skipped\nr0105501001001001001_0002_wfi02_f213_cal.asdf\n")
    ims = read_images(load_config(f))
    @test [im.path for im in ims] == ["mast:r0105501001001001001_0001_wfi02_f213_cal.asdf", "mast:r0105501001001001001_0002_wfi02_f213_cal.asdf"]
    @test [im.name for im in ims] == ["r0105501001001001001_0001_wfi02_f213_cal", "r0105501001001001001_0002_wfi02_f213_cal"]
    @test all(CrowdPhotCLI.image_available, ims)
    write(joinpath(dir, "images.txt"), "data/r01_cal.asdf\n")
    @test_throws "is not a file's name" read_images(load_config(f))
    _, f = scratch_run(MBASE * "data_dir = \"data\"\n")
    @test_throws "[images].data_dir is for local files" images_settings(load_config(f))
    _, f = scratch_run(MBASE * "loader = \"generic_fits\"\n")
    @test_throws "[images].loader = \"generic_fits\" can't stream from MAST: \"auto\" or one of \"roman\", \"wfc3ir\"" images_settings(load_config(f))
    _, f = scratch_run(MBASE * "loader = \"wfc3ir\"\n")
    @test images_settings(load_config(f)).loader == "wfc3ir"
    _, f = scratch_run(replace(BASE, "data_dir = \"data\"\n" => "source = \"s3\"\n"))
    @test_throws "[images].source must be" images_settings(load_config(f))
    @test images_settings(load_config(scratch_run(BASE)[2])).source == "files"
end

@testset "backends" begin
    @test resolve_backend("cpu", "float64").kind === :cpu
    @test check_backend(["gpu", "cpu"], "float32") == (["gpu", "cpu"], Float32)
    @test_throws "unknown backend \"tpu\"" check_backend("tpu", "float32")
    @test_throws "unknown precision \"float16\"" check_backend("cpu", "float16")
    @test_throws "Metal has no Float64" check_backend(["metal", "cpu"], "float64")
    @test_throws "empty list" check_backend(String[], "float32")
    # a vendor without hardware: strict alone, a warning in a list
    absent = first(k for k in ("cuda", "amdgpu", "metal") if has_hardware(Symbol(k)) === false)
    @test_throws "backend \"$absent\" is not available: no $absent hardware found" resolve_backend(absent, "float32")
    @test (@test_logs (:warn, r"not available") resolve_backend([absent, "cpu"], "float32")).kind === :cpu
    @test_throws "none of the backends" with_logger(() -> resolve_backend([absent, absent], "float32"), NullLogger())
    @test_throws "backend \"$absent\" is not available" resolve_backend([absent], "float32")     # a list of one is strict too
    # PoCL's cache goes into the run unless the user set it
    rd = mktempdir()
    withenv("POCL_CACHE_DIR" => nothing) do
        @test use_run_cache!(rd) == joinpath(rd, ".cache", "pocl") == ENV["POCL_CACHE_DIR"] && isdir(joinpath(rd, ".cache", "pocl"))
    end
    withenv("POCL_CACHE_DIR" => "/mine") do
        @test use_run_cache!(rd) == "/mine"
    end
end

@testset "outputs" begin
    root = mktempdir()
    out = joinpath(root, "photometry", "image", "r01")
    tmp = temp_dir(out)
    @test is_temp_dir(tmp, out) && startswith(basename(tmp), "r01.tmp-") && !is_temp_dir(joinpath(root, "elsewhere"), out)
    # exactly temp_dir's form: another output's folders don't match, even one whose name begins with this one's
    o2 = joinpath(dirname(out), "r01.tmp-bar")
    @test is_temp_dir(temp_dir(o2), o2) && !is_temp_dir(temp_dir(o2), out) && !is_temp_dir(joinpath(dirname(out), "r01.tmp-abc"), out) && !is_temp_dir(joinpath(dirname(out), "r01.tmp-abcdefghi"), out)
    mkpath(joinpath(tmp, "sub"))
    write(joinpath(tmp, "catalog.parquet"), "catalog bytes")
    write(joinpath(tmp, "sub", "psf.fits"), "psf bytes")
    rec = write_record(tmp, Dict{String, Any}("stage" => "test", "options" => Dict{String, Any}("loop" => Dict{String, Any}("max_iter" => 3))))
    @test rec["format_version"] == RECORD_VERSION && sort!(collect(keys(rec["outputs"]))) == ["catalog.parquet", "sub/psf.fits"]
    @test rec["outputs"]["catalog.parquet"]["size"] == 13 && rec["outputs"]["catalog.parquet"]["sha256"] == file_hash(joinpath(tmp, "catalog.parquet"))
    @test !isfile(joinpath(tmp, ".record.toml.partial"))
    @test finished_record(out) === nothing                  # not in place yet
    @test install!(tmp, out) && !ispath(tmp)
    @test finished_record(out)["stage"] == "test" && read_output(out)["record_hash"] == input_hash(out)
    @test input_hash(joinpath(out, "catalog.parquet")) == file_hash(joinpath(out, "catalog.parquet"))

    # finished by content: a missing file, or one of another size, is unfinished; the same size but other bytes passes
    # the skip check and fails a reader's
    f = joinpath(out, "catalog.parquet")
    write(f, "catalog bytez")
    @test finished_record(out) !== nothing && finished_record(out; hashes = true) === nothing
    @test_throws "is not a finished output" read_output(out)
    write(f, "short")
    @test finished_record(out) === nothing
    write(f, "catalog bytes")
    # an edited or truncated record is unfinished; another format version is an error
    recfile = joinpath(out, "record.toml")
    good = read(recfile, String)
    write(recfile, replace(good, "\"test\"" => "\"tset\""))
    @test finished_record(out) === nothing
    write(recfile, good[1:(end ÷ 2)])
    @test finished_record(out) === nothing
    d = TOML.parse(good); d["format_version"] = 99; d["record_hash"] = CrowdPhotCLI.record_hash(d)
    open(io -> TOML.print(io, d), recfile, "w")
    @test_throws "has format version 99" finished_record(out)
    write(recfile, good)

    # a finished output already there that is current wins (this one is redundant); one that isn't is replaced, but only
    # once the new one is finished
    tmp2 = temp_dir(out); mkdir(tmp2); write(joinpath(tmp2, "catalog.parquet"), "new catalog")
    write_record(tmp2, Dict{String, Any}("stage" => "test2"))
    @test !install!(tmp2, out) && !ispath(tmp2) && finished_record(out)["stage"] == "test"
    tmp3 = temp_dir(out); mkdir(tmp3); write(joinpath(tmp3, "catalog.parquet"), "new catalog")
    write_record(tmp3, Dict{String, Any}("stage" => "test3"))
    @test install!(tmp3, out; current = rec -> false) && finished_record(out)["stage"] == "test3"
    @test isempty(filter(n -> n != "r01" && startswith(n, "r01"), readdir(dirname(out))))       # no temporary or old folder left
    # an unfinished output (an interrupted copy) is replaced
    rm(joinpath(out, "record.toml"))
    tmp4 = temp_dir(out); mkdir(tmp4); write(joinpath(tmp4, "a"), "a")
    write_record(tmp4, Dict{String, Any}("stage" => "test4"))
    @test install!(tmp4, out) && finished_record(out)["stage"] == "test4"
    # a finished output there that isn't current (another unit's, with other settings) is replaced
    tmp5 = temp_dir(out); mkdir(tmp5); write(joinpath(tmp5, "a"), "b")
    write_record(tmp5, Dict{String, Any}("stage" => "test5"))
    @test install!(tmp5, out; current = rec -> rec["stage"] != "test4") && finished_record(out)["stage"] == "test5"
    # ... unless the stale mode says otherwise: kept with a warning, or an error; either way this one is discarded
    other() = (t = temp_dir(out); mkdir(t); write(joinpath(t, "a"), "c"); write_record(t, Dict{String, Any}("stage" => "other")); t)
    t = other()
    @test (@test_logs (:info, r"kept the output another unit finished meanwhile with other settings, as --keep-stale asks") install!(t, out; current = rec -> false, on_stale = :keep)) == false
    @test !ispath(t) && finished_record(out)["stage"] == "test5"
    t = other()
    @test_throws "finished by another unit, with other settings" install!(t, out; current = rec -> false, on_stale = :fail)
    @test !ispath(t) && finished_record(out)["stage"] == "test5"
    # a move that fails puts the previous output back
    @test_throws Exception install!(joinpath(root, "no-such-tmp"), out; current = rec -> false)
    @test finished_record(out)["stage"] == "test5" && isempty(filter(n -> occursin(".old-", n), readdir(dirname(out))))
    # a crash between a replacement's two moves: the finished output moved aside is put back
    old = joinpath(dirname(out), "r01.old-abcdefgh")
    mv(out, old)
    @test (@test_logs (:warn, r"put back the finished output") recover_swap!(out)) && finished_record(out)["stage"] == "test5" && !ispath(old)
    @test !recover_swap!(out)
    # ... also when a partial copy of the replacement is there
    mv(out, old); mkpath(out); write(joinpath(out, "half"), "x")
    @test (@test_logs (:warn, r"put back") recover_swap!(out)) && finished_record(out)["stage"] == "test5" && !ispath(old) && !isfile(joinpath(out, "half"))
end

@testset "image index" begin
    using CrowdPhotCLI: image_hash, image_hashes, image_inputs, image_index_file
    dir = mktempdir(); run_dir = joinpath(dir, "run")
    a = joinpath(dir, "a.fits"); write(a, "pixels of a")
    im = ImageEntry("a", a)
    h = image_hash(run_dir, im)
    @test h == file_hash(a)
    rec = TOML.parsefile(image_index_file(run_dir, "a"))
    @test rec["path"] == realpath(a) && rec["size"] == filesize(a) && rec["mtime"] == mtime(a) && rec["sha256"] == h
    # an unchanged file is not read again: the index's hash is believed (here, a planted one)
    planted = merge(rec, Dict("sha256" => "planted"))
    open(io -> TOML.print(io, planted), image_index_file(run_dir, "a"), "w")
    @test image_hash(run_dir, im) == "planted"
    # a modification time other than the index's (a file copied without its times): hashed again, and the same
    # content keeps its hash, with the index's time brought up to date
    open(io -> TOML.print(io, merge(rec, Dict("mtime" => rec["mtime"] - 10))), image_index_file(run_dir, "a"), "w")
    @test image_hash(run_dir, im) == h && TOML.parsefile(image_index_file(run_dir, "a"))["mtime"] == mtime(a)
    # new content: a new hash
    write(a, "reprocessed pixels of a")
    h2 = image_hash(run_dir, im)
    @test h2 != h && h2 == file_hash(a)
    # a symbolic link is hashed through to its target, which the index records
    link = joinpath(dir, "link.fits"); symlink(a, link)
    @test image_hash(run_dir, ImageEntry("l", link)) == h2 && TOML.parsefile(image_index_file(run_dir, "l"))["path"] == realpath(a)
    # the same file under two names, and a missing file, are errors naming them
    @test_throws "images with the same content (one file listed twice?): a and l" image_hashes(run_dir, [im, ImageEntry("l", link)])
    @test_throws "image b: the file" image_hash(run_dir, ImageEntry("b", joinpath(dir, "b.fits")))
    @test image_inputs(Dict("a" => "x")) == Dict{String, Any}("image a" => "x")
    # a file that changes while it is hashed: an error, and no index entry for the half-read content
    c = joinpath(dir, "c.fits"); write(c, "pixels of c")
    hasher = CrowdPhotCLI.file_hash
    @eval CrowdPhotCLI file_hash(p::AbstractString) = (r = open(io -> bytes2hex(sha256(io)), p); write(p, "pixels of c, rewritten"); r)
    try
        @test_throws "image c: the file" image_hash(run_dir, ImageEntry("c", c))
        @test !isfile(image_index_file(run_dir, "c"))
    finally
        @eval CrowdPhotCLI file_hash(path::AbstractString) = open(io -> bytes2hex(sha256(io)), path)
    end
    @test !any(f -> occursin(".tmp-", f), readdir(joinpath(run_dir, "images")))
end

@testset "image index: provenance" begin
    using CrowdPhotCLI: image_hash, image_index_file, image_provenance
    dir = mktempdir(); run_dir = joinpath(dir, "run")
    # a Roman file: the three values that say how it was made are recorded with its hash
    r = joinpath(dir, "r_cal.asdf")
    write(r, """
    #ASDF 1.0.0
    #ASDF_STANDARD 1.5.0
    %YAML 1.1
    --- !core/asdf-1.1.0
    roman:
      meta:
        sdf_software_version: '2026.4.2'
        calibration_software_version: '1.2.0'
        ref_file:
          crds: {context: roman_0104.pmap}
    ...
    """)
    prov = Dict{String, Any}("sdf_software_version" => "2026.4.2", "calibration_software_version" => "1.2.0", "crds_context" => "roman_0104.pmap")
    h = image_hash(run_dir, ImageEntry("r", r))
    @test h == file_hash(r) && TOML.parsefile(image_index_file(run_dir, "r"))["provenance"] == prov
    @test image_provenance(run_dir, "r") == prov
    # an index from before provenance was recorded: its hash stands (here, a planted one), and the provenance is added
    rec = TOML.parsefile(image_index_file(run_dir, "r"))
    open(io -> TOML.print(io, Dict(k => v for (k, v) in merge(rec, Dict("sha256" => "planted")) if k != "provenance")), image_index_file(run_dir, "r"), "w")
    @test image_hash(run_dir, ImageEntry("r", r)) == "planted" && image_provenance(run_dir, "r") == prov
    # a WFC3/IR file: its loader's values, from its primary header
    w = joinpath(dir, "w_flt.fits")
    FITSIO.FITS(w, "w") do g
        write(g, zeros(Float32, 1); header = FITSIO.FITSHeader(["TELESCOP", "INSTRUME", "DETECTOR", "CAL_VER", "CRDS_CTX", "OPUS_VER"],
                                                               ["HST", "WFC3", "IR", "3.7.3", "hst_1339.pmap", "HSTDP 2026_1"], fill("", 6)))
        for n in ("SCI", "ERR", "DQ")
            write(g, zeros(Float32, 2, 2); name = n)
        end
    end
    wprov = Dict{String, Any}("cal_ver" => "3.7.3", "crds_ctx" => "hst_1339.pmap", "opus_ver" => "HSTDP 2026_1")
    hw = image_hash(run_dir, ImageEntry("w", w))
    @test image_provenance(run_dir, "w") == wprov && TOML.parsefile(image_index_file(run_dir, "w"))["loader"] == "wfc3ir"
    # an index as PR #84 wrote one for a non-Roman file (an empty provenance, no loader): its hash stands, and the values
    # are added
    rec = TOML.parsefile(image_index_file(run_dir, "w"))
    open(io -> TOML.print(io, merge(Dict(k => v for (k, v) in rec if k != "loader"), Dict("sha256" => "planted", "provenance" => Dict()))), image_index_file(run_dir, "w"), "w")
    @test image_hash(run_dir, ImageEntry("w", w)) == "planted" && image_provenance(run_dir, "w") == wprov
    # another kind of file has none, nor does an image the run hasn't hashed
    f = joinpath(dir, "f.fits"); write(f, "pixels of f")
    image_hash(run_dir, ImageEntry("f", f))
    @test image_provenance(run_dir, "f") == Dict() && image_provenance(run_dir, "nothing") == Dict()
end
@testset "image index: streamed from MAST" begin
    using CrowdPhotCLI: image_hash, image_hashes, image_index_file
    run_dir = joinpath(mktempdir(), "run")
    p = "mast:r0105501001001001001_0001_wfi02_f213_cal.asdf"
    im = ImageEntry("r0105501001001001001_0001_wfi02_f213_cal", p)
    prov = (; sdf_software_version = "2026.4.2", calibration_software_version = "1.2.0", crds_context = "roman_0104.pmap")
    id = (; name = "r0105501001001001001_0001_wfi02_f213_cal.asdf", size = 208524877, md5 = "0d0f72acbfc09e82524bbe35f27c50db", prov...)
    pinned = CrowdPhot.MAST.PINNED
    try
        pinned[p] = id                                    # as the process read it from the file's head: no network here
        h = image_hash(run_dir, im)
        # the hash a Roman file's identity had before the values depended on its loader: runs started then stay fresh
        @test h == bytes2hex(CrowdPhotCLI.sha256(join((id.name, id.size, "md5:" * id.md5, id.sdf_software_version, id.calibration_software_version, id.crds_context), '\n')))
        rec = TOML.parsefile(image_index_file(run_dir, im.name))
        @test rec["path"] == p && rec["sha256"] == h && rec["md5"] == id.md5 && rec["size"] == id.size
        @test CrowdPhotCLI.image_provenance(run_dir, im.name) == Dict(string(k) => v for (k, v) in pairs(prov))
        # another process takes the identity from the index, without asking MAST, and keeps to it
        delete!(pinned, p)
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test image_hash(run_dir, im) == h && pinned[p] == id
        end
        # the S3 URL too, when the index has one
        urls = CrowdPhot.MAST.URLS
        @test !haskey(urls, p)
        rm(image_index_file(run_dir, im.name)); urls[p] = "https://s3/f.asdf"; image_hash(run_dir, im); delete!(urls, p)
        @test image_hash(run_dir, im) == h && pop!(urls, p) == "https://s3/f.asdf"
        # but not a presigned one (a file not yet in MAST's public bucket), which expires
        signed = CrowdPhot.MAST.SIGNED; D = CrowdPhot.MAST.Dates          # Dates, without a test dependency
        rm(image_index_file(run_dir, im.name)); signed[p] = ("https://s3/f.asdf?signed", D.now(D.UTC) + D.Hour(1))
        image_hash(run_dir, im); delete!(signed, p)
        @test !haskey(TOML.parsefile(image_index_file(run_dir, im.name)), "url")
        pinned[p] = merge(id, (; md5 = "1"^32))
        @test_throws "changed on MAST" image_hash(run_dir, im)
        # an index file that was edited, or is of another path, is not taken
        file = image_index_file(run_dir, im.name); text = read(file, String)
        write(file, replace(text, "1.2.0" => "1.2.1"))
        delete!(pinned, p)
        @test CrowdPhotCLI.use_mast_index!(run_dir, im) === nothing && !haskey(pinned, p)
        write(file, text)
        @test CrowdPhotCLI.use_mast_index!(run_dir, im) == h && pinned[p] == id
        @test CrowdPhotCLI.use_mast_index!(run_dir, ImageEntry(im.name, p * "x")) === nothing
        # each of the three values, and the content, makes another file, once the index file is deleted
        for c in ((; calibration_software_version = "1.3.0"), (; sdf_software_version = "2027.1.0"), (; crds_context = "roman_0110.pmap"), (; md5 = "1"^32))
            pinned[p] = merge(id, c); rm(file)
            @test image_hash(run_dir, im) != h
        end
        rm(file)
        # one file listed twice under two names is caught, as for local files
        pinned[p] = id
        q = "mast:r0105501001001001001_0001_wfi02_f213_cal.ASDF"
        pinned[q] = id
        @test_throws "images with the same content" image_hashes(run_dir, [im, ImageEntry("other", q)])
        # a file MAST can't give: an error naming the image
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test_throws "image x: mast:x.asdf can't be read from MAST" image_hash(run_dir, ImageEntry("x", "mast:x.asdf"))
        end
        # a WFC3/IR file: its loader's values, recorded by name and read back in its loader's order
        w = "mast:idho07guq_flt.fits"; wim = ImageEntry("idho07guq_flt", w)
        wprov = (; cal_ver = "3.7.3 (Jan-07-2026)", crds_ctx = "hst_1339.pmap", opus_ver = "HSTDP 2026_1")
        pinned[w] = (; name = "idho07guq_flt.fits", size = 16600320, md5 = "646d688fda0867a34cc9d7d8377175f1", wprov...)
        hw = image_hash(run_dir, wim)
        @test CrowdPhotCLI.image_provenance(run_dir, wim.name) == Dict(string(k) => v for (k, v) in pairs(wprov))
        wid = pop!(pinned, w)
        withenv("CROWDPHOT_OFFLINE" => "1") do
            @test image_hash(run_dir, wim) == hw && pinned[w] == wid
        end
    finally
        delete!(pinned, p); delete!(pinned, "mast:r0105501001001001001_0001_wfi02_f213_cal.ASDF"); delete!(pinned, "mast:idho07guq_flt.fits")
    end
end

@testset "stale" begin
    old = Dict{String, Any}("loop" => Dict{String, Any}("max_iter" => 20, "background" => Dict{String, Any}("bkg_box_size" => 30)),
                            "precision" => "float32", "x" => Dict{String, Any}("exclude" => ["a"]))
    new = Dict{String, Any}("loop" => Dict{String, Any}("max_iter" => 30, "background" => Dict{String, Any}("bkg_box_size" => 30, "sigma" => 3.0)),
                            "precision" => "float64", "x" => Dict{String, Any}("exclude" => ["a", "b"]))
    @test option_changes(old, new) == ["[loop].background.sigma: (not set) → 3.0", "[loop].max_iter: 20 → 30",
                                       "precision: \"float32\" → \"float64\"", "[x].exclude: [\"a\"] → [\"a\", \"b\"]"]
    @test isempty(option_changes(old, deepcopy(old)))
    @test isempty(option_changes(Dict{String, Any}("a" => Dict{String, Any}("v" => NaN)), Dict{String, Any}("a" => Dict{String, Any}("v" => NaN))))
    @test input_changes(Dict("a" => "1", "b" => "2"), Dict("a" => "1", "b" => "3", "c" => "4")) == ["input b: changed", "input c: new"]
    @test input_changes(Dict("a" => "1"), Dict{String, Any}()) == ["input a: no longer read"]
end

@testset "claims" begin
    # a stage that claims needs the interactive thread its claims' counters run on
    @test_throws "need Julia's interactive thread" CrowdPhotCLI.check_interactive(0)
    @test CrowdPhotCLI.check_interactive(1) === nothing
    root = mktempdir()
    out = joinpath(root, "tiles", "abc")
    tmp = temp_dir(out)
    c = try_claim(out, tmp; interval = 0.4)
    @test c isa Claim && isfile(claim_file(out)) && claim_file(out) == out * ".running"
    info = read_claim(claim_file(out))
    @test info["pid"] == getpid() && info["host"] == gethostname() && info["temp"] == tmp && info["counter"] == 0
    seen = try_claim(out, temp_dir(out); interval = 0.4)
    @test seen isa ClaimSeen && seen.info["token"] == info["token"]
    sleep(0.6)                                     # the holder beats every interval / 4
    @test read_claim(claim_file(out))["counter"] > seen.info["counter"]
    @test judge_claim(seen) === :alive
    release!(c)
    @test !isfile(claim_file(out))
    @test judge_claim(seen) === :gone
    sleep(0.3)
    @test !isfile(claim_file(out))                 # the stopped heartbeat doesn't write it back

    # a dead unit's claim: the counter doesn't move; its file and its temporary folder are deleted, nothing else
    dead_tmp = temp_dir(out); mkpath(dead_tmp); write(joinpath(dead_tmp, "partial"), "x")
    write(claim_file(out), sprint(io -> TOML.print(io, Dict("host" => "node7", "pid" => 1, "started" => "2026-01-01T00:00:00Z", "counter" => 5,
                                                          "interval" => 0.2, "token" => "dead", "temp" => dead_tmp))))
    seen2 = try_claim(out, temp_dir(out); interval = 0.4)
    @test seen2 isa ClaimSeen
    sleep(0.25)
    @test judge_claim(seen2) === :dead && !isfile(claim_file(out)) && !ispath(dead_tmp)
    # a claim naming a folder that isn't one of the output's temporary folders: that folder is left alone
    precious = joinpath(root, "precious"); mkpath(precious)
    write(claim_file(out), sprint(io -> TOML.print(io, Dict("counter" => 1, "interval" => 0.2, "token" => "dead2", "temp" => precious))))
    seen3 = try_claim(out, temp_dir(out))
    @test judge_claim(seen3) === :dead && isdir(precious)

    # a claim a crash left empty, or cut short, is judged by its bytes: unchanged, it is taken over
    for junk in ("", "host = \"node")
        write(claim_file(out), junk)
        s4 = try_claim(out, temp_dir(out))
        @test s4 isa ClaimSeen && s4.raw == junk && CrowdPhotCLI.seen_interval(s4, 0.1) == 0.1
        @test judge_claim(s4) === :dead && !isfile(claim_file(out))
    end

    # a holder that was taken over stops beating and leaves the new holder's claim alone
    c2 = try_claim(out, temp_dir(out); interval = 0.4)
    @test c2 isa Claim
    write(claim_file(out), sprint(io -> TOML.print(io, Dict("counter" => 0, "interval" => 0.4, "token" => "newholder", "temp" => ""))))
    sleep(0.3)
    @test read_claim(claim_file(out))["token"] == "newholder" && !c2.active
    release!(c2)
    @test read_claim(claim_file(out))["token"] == "newholder"
    rm(claim_file(out))
end

# A stage for the tests alone, exercising the driver: one unit per image, claimed, fitted (a backend and precision),
# writing a catalog and a text file.
const RUNS = Ref(0)
register_stage!(Stage(name = "placeholder image", table = "placeholder", unit = :image, parallel = true, tasks = true, fits = true,
    settings = function (cfg)
        t = subtable(cfg, "placeholder")
        check_keys(t, "placeholder", ("backend", "precision", "value", "exclude", "loop", "fit", "detection"))
        value = setting(t, "placeholder", "value", Int; default = 1)
        exclude = name_list(cfg, setting(t, "placeholder", "exclude", Union{String, Vector{String}}; default = String[]), "[placeholder].exclude")
        options, record = fitting_options(cfg, "placeholder")
        record["placeholder"] = Dict{String, Any}("value" => value, "exclude" => exclude)
        return (; value, exclude, options), record
    end,
    units = ctx -> [Unit(im.name, joinpath(stage_dir(ctx.run_dir, ctx.stage), im.name), k) for (k, im) in enumerate(read_images(ctx.cfg)) if im.name ∉ ctx.settings.exclude],
    inputs = (ctx, u) -> Dict{String, Any}("image" => input_hash(only(im.path for im in read_images(ctx.cfg) if im.name == u.name))),
    run = function (ctx, u, dir)
        RUNS[] += 1
        ctx.settings.value < 0 && throw(CLIError("value must not be negative"))
        ctx.settings.value == 13 && error("an unexpected failure")
        @warn "a warning from $(u.name)"
        write(joinpath(dir, "value.txt"), "$(ctx.settings.value) $(precision_type(ctx))")
        write_catalog(joinpath(dir, "catalog.parquet"), ["x" => [1.0, 2.0]]; units = Dict("x" => "pix"), meta = Dict("image" => u.name))
        return Dict{String, Any}("pixel_origin" => 0)
    end))

@testset "--task" begin
    names = ["r0$(k)_cal.asdf" for k in 1:5]
    dir, file = scratch_run(BASE * "[placeholder]\nvalue = 2\n"; images = names)
    runp(args...) = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file, args...]))
    done() = sort!([n for n in readdir(joinpath(dir, "run", "placeholder")) if finished_record(joinpath(dir, "run", "placeholder", n)) !== nothing])
    # task i of n takes the i-th block of consecutive units: of 5, task 1 of 2 the first two, task 2 the other three
    code, text = runp("--task", "2/2")
    @test code == 0 && done() == ["r03_cal", "r04_cal", "r05_cal"] && occursin("task 2 of 2, 3 of its units", text)
    code, text = runp("--task=1/2")
    @test code == 0 && done() == ["r01_cal", "r02_cal", "r03_cal", "r04_cal", "r05_cal"]
    code, text = runp("--task", "1/2")
    @test code == 0 && occursin("0 finished, 2 already finished", text) && occursin("2 already finished, skipped: r01_cal, r02_cal", text)
    # a unit found finished when this process reaches it (another process finished it meanwhile): skipped, and said so
    cfg = load_config(file); stage = CrowdPhotCLI.STAGES["placeholder image"]
    settings, options = stage.settings(cfg)
    ctx = CrowdPhotCLI.Context(cfg, stage, CrowdPhotCLI.run_dir(cfg), settings, merge(Dict{String, Any}(options), Dict{String, Any}("precision" => "float32")),
                               "cpu", "float32", nothing)
    r, text = capture(() -> CrowdPhotCLI.run_unit(ctx, first(stage.units(ctx)), CrowdPhotCLI.RecordingLogger(current_logger())))
    @test r === :skipped && occursin("placeholder image r01_cal: finished meanwhile by another process, skipped", text)
    # many units: the first five by name, and how many more
    @test CrowdPhotCLI._names([Unit("u$k", "") for k in 1:12]) == "u1, u2, u3, u4, u5, and 7 more"
    # with more tasks than units, some have none
    code, text = runp("--task", "1/7")
    @test code == 0 && occursin("0 of its units", text)
    for (bad, why) in (("3/2", "i must be from 1 to n"), ("0/2", "i must be from 1 to n"), ("2", "takes i/n"), ("a/b", "takes i/n"))
        code, text = runp("--task", bad)
        @test code == 2 && occursin(why, text)
    end
    code, text = runp("--task", "1/2", "--image", "1")
    @test code == 2 && occursin("one unit flag at most", text)
    # a stage that is one unit takes no --task
    @test_throws "query takes no --task: it is one unit" run_stage(CrowdPhotCLI.STAGES["query"], load_config(file); unit = (:task, "1/2"))
    # a usage error even before a missing configuration
    code, text = capture(() -> CrowdPhotCLI.main(["query", joinpath(dir, "missing.toml"), "--task", "1/2"]))
    @test code == 2 && occursin("query takes no --task", text)
end

@testset "a stage, end to end" begin
    dir, file = scratch_run(BASE * "[placeholder]\nvalue = 2\n")
    runp(args...) = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file, args...]))
    outs = [joinpath(dir, "run", "placeholder", n) for n in ("r01_cal", "r02_cal")]

    RUNS[] = 0
    code, text = runp()
    @test code == 0 && RUNS[] == 2 && occursin("placeholder image: 2 finished", text)
    rec = finished_record(outs[1]; hashes = true)
    @test rec["stage"] == "placeholder image" && rec["unit"] == "r01_cal" && rec["status"] == "finished" && rec["pixel_origin"] == 0
    @test rec["backend"] == Dict("kind" => "cpu", "device" => Sys.cpu_info()[1].model) && rec["options"]["precision"] == "float32"
    @test rec["options"]["placeholder"]["value"] == 2 && rec["options"]["loop"]["max_iter"] == JointLoopOptions().max_iter
    @test rec["inputs"]["image"] == file_hash(joinpath(dir, "data", "r01_cal.asdf")) && rec["warnings"] == ["a warning from r01_cal"]
    @test sort!(collect(keys(rec["outputs"]))) == ["catalog.parquet", "value.txt"] && rec["crowdphot_cli"] == string(pkgversion(CrowdPhotCLI))
    @test rec["threads"] == Dict("default" => Threads.nthreads(:default), "interactive" => Threads.nthreads(:interactive))
    @test !isfile(claim_file(outs[1])) && isdir(joinpath(dir, "run", ".cache", "pocl")) || haskey(ENV, "POCL_CACHE_DIR")

    # finished units are skipped
    code, text = runp()
    @test code == 0 && RUNS[] == 2 && occursin("0 finished, 2 already finished", text) && occursin("2 already finished, skipped: r01_cal, r02_cal", text)

    # a changed option: stale, an error before any work, naming each unit and what changed
    write(file, BASE * "[placeholder]\nvalue = 3\n[loop]\nmax_iter = 4\n")
    code, text = runp()
    @test code == 1 && RUNS[] == 2 && occursin("2 finished units are stale", text) && occursin("[placeholder].value: 2 → 3", text) &&
          occursin("[loop].max_iter: 10 → 4", text) && occursin("placeholder image r02_cal:", text)
    code, text = runp("--keep-stale")
    @test code == 0 && RUNS[] == 2 && occursin("2 stale units kept, as --keep-stale asks: r01_cal, r02_cal; changed: [loop].max_iter: 10 → 4; [placeholder].value: 2 → 3", text) &&
          !occursin("Warning", text)
    # a changed input is stale too; the backend isn't (it says where a unit ran, not what it made)
    write(joinpath(dir, "data", "r01_cal.asdf"), "reprocessed pixels")
    write(file, replace(BASE, "backend = \"cpu\"" => "backend = [\"cpu\"]") * "[placeholder]\nvalue = 2\n")
    code, text = runp()
    @test code == 1 && occursin("1 finished unit is stale", text) && occursin("input image: changed", text) && !occursin("r02_cal", text)
    code, text = runp("--rerun-stale")
    @test code == 0 && RUNS[] == 3 && occursin("1 finished, 1 already finished", text)
    @test finished_record(outs[1])["inputs"]["image"] == file_hash(joinpath(dir, "data", "r01_cal.asdf"))

    # one unit by index or name; unit flags of other kinds are a usage error
    write(file, BASE * "[placeholder]\nvalue = 5\n")
    code, text = runp("--image", "2", "--rerun-stale")
    @test code == 0 && RUNS[] == 4 && finished_record(outs[2])["options"]["placeholder"]["value"] == 5 && finished_record(outs[1])["options"]["placeholder"]["value"] == 2
    code, text = runp("--image=r01_cal", "--rerun-stale")
    @test code == 0 && RUNS[] == 5
    code, text = runp("--cell", "1")
    @test code == 2 && occursin("placeholder image takes --image, not --cell", text)
    code, text = runp("--rerun-stale", "--keep-stale")
    @test code == 2 && occursin("give one", text)

    # an excluded image has no unit; its output stays (an orphan, never removed automatically)
    write(file, BASE * "[placeholder]\nvalue = 5\nexclude = [\"r02_cal\"]\n")
    code, text = runp("--rerun-stale")
    @test code == 0 && isdir(outs[2]) && occursin("1 finished", text) && occursin("1 orphaned output (", text)
    @test CrowdPhotCLI.orphans(dirname(outs[1]), [Unit("r01_cal", outs[1])]) == [(outs[2], CrowdPhotCLI.du(outs[2]))]
    @test length(CrowdPhotCLI.orphans(dirname(outs[1]), Unit[])) == 2        # with no unit left, every output is an orphan
    # --image k is the k-th image of the run's list, whatever the stage left out
    code, text = runp("--image", "2")
    @test code == 1 && occursin("--image 2: no image 2 in this run (out of range, or left out", text)
    code, text = runp("--image", "1")
    @test code == 0 && occursin("0 finished, 1 already finished", text)

    # a failing unit: one line for an error in what the user gave, the trace for CrowdPhot's own; no output, no claim left
    dir2, file2 = scratch_run(BASE * "[placeholder]\nvalue = -1\n")
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file2]))
    @test code == 1 && occursin("placeholder image r01_cal failed: value must not be negative", text) && occursin("2 failed", text)
    @test !ispath(joinpath(dir2, "run", "placeholder", "r01_cal")) && isempty(filter(endswith(".running"), readdir(joinpath(dir2, "run", "placeholder"))))
    @test isempty(filter(n -> occursin(".tmp-", n), readdir(joinpath(dir2, "run", "placeholder"))))
    # each failure is recorded beside its output, with its host, time and error
    out2 = [joinpath(dir2, "run", "placeholder", n) for n in ("r01_cal", "r02_cal")]
    f1 = CrowdPhotCLI.read_toml(CrowdPhotCLI.failed_file(out2[1]))
    @test f1["error"] == "value must not be negative" && f1["host"] == gethostname() && f1["pid"] == getpid() && endswith(f1["time"], "Z")
    @test isfile(CrowdPhotCLI.failed_file(out2[2]))
    write(file2, BASE * "[placeholder]\nvalue = 13\n")
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file2, "--image", "1"]))
    @test code == 1 && occursin("an unexpected failure", text) && occursin("Stacktrace", text)
    f1 = CrowdPhotCLI.read_toml(CrowdPhotCLI.failed_file(out2[1]))                 # the latest attempt's, with its trace
    @test f1["error"] == "an unexpected failure" && !isempty(f1["trace"])
    # a later attempt removes the file when it takes the claim, so a finished output has none
    write(file2, BASE * "[placeholder]\nvalue = 2\n")
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file2]))
    @test code == 0 && occursin("2 finished", text) && !any(isfile ∘ CrowdPhotCLI.failed_file, out2)
    # a stage without claims: a failure is recorded too, and a later success removes it, though no claim cleared it;
    # it sweeps no temporary folders, since nothing stops two runs of it at once
    let s = CrowdPhotCLI.STAGES["placeholder image"]
        serial = Stage(name = "placeholder serial", table = s.table, unit = s.unit, parallel = false, fits = s.fits,
                       settings = s.settings, units = s.units, inputs = s.inputs, run = s.run)
        dir6, file6 = scratch_run(BASE * "[placeholder]\nvalue = -1\n")
        out6 = joinpath(dir6, "run", "placeholder", "r01_cal")
        code, _ = capture(() -> run_stage(serial, load_config(file6)))
        @test code == 1 && isfile(CrowdPhotCLI.failed_file(out6))
        stray = joinpath(dirname(out6), "r01_cal.tmp-ffffffff"); mkpath(stray)
        write(file6, BASE * "[placeholder]\nvalue = 2\n")
        code, _ = capture(() -> run_stage(serial, load_config(file6)))
        @test code == 0 && finished_record(out6) !== nothing && !isfile(CrowdPhotCLI.failed_file(out6)) && isdir(stray)
    end

    # what killed or interrupted attempts left (their temporary folders, a .failed file) is deleted by the unit that next
    # takes the output's claim; another output's folders and a moved-aside output (.old-) are not
    dir5, file5 = scratch_run(BASE * "[placeholder]\nvalue = 2\n")
    p5 = joinpath(dir5, "run", "placeholder"); out5 = joinpath(p5, "r01_cal"); mkpath(p5)
    left = [joinpath(p5, "r01_cal.tmp-$s") for s in ("aaaaaaaa", "bbbbbbbb")]
    foreach(d -> (mkpath(d); write(joinpath(d, "partial.txt"), "half a result")), left)
    keep = [joinpath(p5, "r01_calx.tmp-cccccccc"), joinpath(p5, "r02_cal.tmp-dddddddd"), joinpath(p5, "r01_cal.tmp-bar.tmp-eeeeeeee")]
    foreach(mkpath, keep)
    write(CrowdPhotCLI.failed_file(out5), "error = \"an old failure\"\n")
    # while another live unit holds the claim, nothing is touched
    live5 = try_claim(out5, temp_dir(out5); interval = 0.4)
    code, text = capture(() -> run_stage(CrowdPhotCLI.STAGES["placeholder image"], load_config(file5); claim_interval = 0.4))
    @test code == 0 && occursin("1 running elsewhere", text) && all(isdir, left) && isfile(CrowdPhotCLI.failed_file(out5))
    release!(live5)
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file5]))
    @test code == 0 && finished_record(out5) !== nothing && !any(ispath, left) && !isfile(CrowdPhotCLI.failed_file(out5))
    # r02_cal's own attempt cleared its leftover; the folder of an output whose name only begins the same is kept
    @test isdir(keep[1]) && !ispath(keep[2]) && isdir(keep[3])     # keep[3]: a temporary folder of an output "r01_cal.tmp-bar"

    # a crash during a replacement hid a stale finished output: preflight puts it back, so the stale error comes
    # before any work, and the unit with no output isn't computed
    dir4, file4 = scratch_run(BASE * "[placeholder]\nvalue = 2\n")
    @test capture(() -> CrowdPhotCLI.main(["placeholder", "image", file4]))[1] == 0
    outs4 = [joinpath(dir4, "run", "placeholder", n) for n in ("r01_cal", "r02_cal")]
    mv(outs4[2], joinpath(dirname(outs4[2]), "r02_cal.old-abcdefgh")); rm(outs4[1]; recursive = true)
    write(file4, BASE * "[placeholder]\nvalue = 3\n")
    RUNS[] = 0
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file4]))
    @test code == 1 && RUNS[] == 0 && occursin("put back the finished output", text) && occursin("1 finished unit is stale", text) && isdir(outs4[2])

    # ... also when the crashed unit's claim is still there: preflight waits one interval, and takes the dead claim over
    mv(outs4[2], joinpath(dirname(outs4[2]), "r02_cal.old-ijklmnop")); rm(outs4[1]; recursive = true, force = true)
    write(claim_file(outs4[2]), sprint(io -> TOML.print(io, Dict("host" => "node7", "pid" => 1, "counter" => 3, "interval" => 0.3, "token" => "dead", "temp" => ""))))
    write(file4, BASE * "[placeholder]\nvalue = 4\n")
    err, text = capture(() -> try run_stage(CrowdPhotCLI.STAGES["placeholder image"], load_config(file4); claim_interval = 0.3) catch e; e end)
    @test err isa CLIError && occursin("1 finished unit is stale", err.msg) && RUNS[] == 0 && occursin("put back the finished output", text)
    @test isdir(outs4[2]) && !isfile(claim_file(outs4[2]))
    write(file4, BASE * "[placeholder]\nvalue = 3\n")

    # the backend is resolved only when a unit computes: a run with nothing to compute needs none, and one that has
    # stops with one error before any unit runs
    absent = first(k for k in ("cuda", "amdgpu", "metal") if CrowdPhotCLI.has_hardware(Symbol(k)) === false)
    write(file4, BASE * "[placeholder]\nvalue = 3\n")
    @test capture(() -> CrowdPhotCLI.main(["placeholder", "image", file4, "--rerun-stale"]))[1] == 0 && RUNS[] == 2
    write(file4, replace(BASE, "backend = \"cpu\"" => "backend = \"$absent\"") * "[placeholder]\nvalue = 3\n")
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file4]))
    @test code == 0 && RUNS[] == 2 && occursin("0 finished, 2 already finished", text) && !occursin("not available", text)
    rm(outs4[2]; recursive = true)
    code, text = capture(() -> CrowdPhotCLI.main(["placeholder", "image", file4]))
    @test code == 1 && RUNS[] == 2 && occursin("crowdphot: error: backend \"$absent\" is not available", text) && count("is not available", text) == 1
    @test isempty(filter(n -> endswith(n, ".running") || occursin(".tmp-", n), readdir(dirname(outs4[2]))))

    # claims: a live unit's claim is left to it; a dead one's is taken over
    dir3, file3 = scratch_run(BASE * "[placeholder]\nvalue = 2\n")
    cfg3 = load_config(file3)
    out3 = joinpath(dir3, "run", "placeholder", "r01_cal")
    live = try_claim(out3, temp_dir(out3); interval = 0.4)
    code, text = capture(() -> run_stage(CrowdPhotCLI.STAGES["placeholder image"], cfg3; claim_interval = 0.4))
    @test code == 0 && occursin("1 finished, 1 running elsewhere", text) && finished_record(out3) === nothing
    release!(live)
    write(claim_file(out3), sprint(io -> TOML.print(io, Dict("host" => "node7", "pid" => 1, "counter" => 3, "interval" => 0.3, "token" => "dead", "temp" => ""))))
    code, text = capture(() -> run_stage(CrowdPhotCLI.STAGES["placeholder image"], cfg3; claim_interval = 0.4))
    @test code == 0 && occursin("taking it over", text) && finished_record(out3) !== nothing && !isfile(claim_file(out3))
    @test occursin("r01_cal: claimed by host node7, process 1, started ?; checked after this run's other units", text)
end

@testset "commands" begin
    dir, file = scratch_run(BASE * "[loop]\nmax_iter = 20\n[detection]\nkernel_rad = 7\n[photometry.image.loop]\nmin_growth = 0.002\n[placeholder]\nvalue = 2\n")
    code, text = capture(() -> CrowdPhotCLI.main(["check", file]))
    @test code == 0 && occursin("images: 2 from", text) && occursin("[loop].max_iter: 10 → 20", text) && occursin("[loop].min_growth: 0.01 → 0.002", text)
    @test occursin("[detection].kernel_rad has no effect", text) && occursin("[placeholder]:\n", text) && occursin("its settings: ok", text) && occursin("no problems found", text)
    @test count("kernel_rad has no effect", text) == 1
    write(file, BASE * "[loop]\nmax_iters = 20\n[placeholder]\nvalue = \"two\"\n[photometry.image]\nbackend = \"tpu\"\n")
    code, text = capture(() -> CrowdPhotCLI.main(["check", file]))
    @test code == 1 && occursin("3 problems", text) && occursin("unknown key [loop].max_iters", text) && occursin("[placeholder].value must be an integer", text) &&
          occursin("unknown backend \"tpu\"", text)
    write(file, replace(BASE, "backend = \"cpu\"\n" => "", "precision = \"float32\"\n" => "precision = \"float16\"\n"))
    code, text = capture(() -> CrowdPhotCLI.main(["check", file]))
    @test code == 1 && occursin("unknown precision \"float16\"", text) && occursin("backend is required (at the top level, or for this stage as [photometry.image].backend)", text)
    write(file, BASE * "[loop]\nmax_iters = 20\n[placeholder]\nvalue = \"two\"\n[photometry.image]\nbackend = \"tpu\"\n")
    code, text = capture(() -> CrowdPhotCLI.main(["backends", file]))
    @test code == 1 && occursin("cpu: ", text) && occursin("gpu: ", text) && occursin("run-wide:  backend \"cpu\", precision \"float32\" → cpu", text) &&
          occursin("[photometry.image]:  unknown backend \"tpu\"", text)
    write(file, BASE * "[placeholder]\nbackend = [\"gpu\", \"cpu\"]\n")
    code, text = capture(() -> CrowdPhotCLI.main(["backends", file]))
    @test code == 0 && occursin("[placeholder]:  backend [\"gpu\", \"cpu\"], precision \"float32\" → ", text)
    code, text = capture(() -> CrowdPhotCLI.main(["backends"]))
    @test code == 0 && occursin("metal: ", text)
    code, text = capture(() -> CrowdPhotCLI.main(["--help"]))
    @test code == 0 && occursin("usage: crowdphot", text) && occursin("placeholder image", text)
    code, text = capture(() -> CrowdPhotCLI.main(["--version"]))
    @test code == 0 && occursin("CrowdPhot", text)
    code, text = capture(() -> CrowdPhotCLI.main(["nope"]))
    @test code == 2 && occursin("unknown command \"nope\"", text)
    code, text = capture(() -> CrowdPhotCLI.main(["check"]))
    @test code == 2 && occursin("check takes one configuration file", text)
    code, text = capture(() -> CrowdPhotCLI.main(["check", joinpath(dir, "missing.toml")]))
    @test code == 1 && occursin("crowdphot: error: configuration", text) && !occursin("Stacktrace", text)
end

# ---- query, against a fake TAP service ----

# A VOTable as MAST writes one.
function votable(names, types, columns; units = Dict{String, String}())
    io = IOBuffer()
    print(io, """<?xml version="1.0" encoding="utf-8"?>\n<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">\n<RESOURCE type="results">\n<TABLE>\n""")
    for (n, t) in zip(names, types)
        println(io, """<FIELD name="$n" datatype="$t"$(haskey(units, n) ? " unit=\"$(units[n])\"" : "")/>""")
    end
    print(io, "<DATA>\n<TABLEDATA>\n")
    for i in eachindex(columns[1])
        print(io, "<TR>", join(("<TD>" * (x isa AbstractFloat && isnan(x) ? "" : string(x)) * "</TD>" for x in getindex.(columns, i))), "</TR>\n")
    end
    print(io, "</TABLEDATA>\n</DATA>\n</TABLE>\n</RESOURCE>\n</VOTABLE>\n")
    return String(take!(io))
end

# A synthetic Gaia catalog around (ra0, dec0), and a service answering the counts and fetches from it.
function fake_gaia(; n = 2000, ra0 = 268.6, dec0 = -28.6, half = 0.2)
    ra = ra0 .+ range(-half, half; length = n) ./ cosd(dec0) .* sin.(1:n)
    dec = dec0 .+ range(-half, half; length = n) .* cos.(3 .* (1:n))
    pix(r, d) = (x = sky_vector(r, d); healpix_pixel(12, x[3], atan(x[2], x[1])))
    cat = Dict{String, Vector}("source_id" => [Int64(pix(r, d)) << 35 + k for (k, (r, d)) in enumerate(zip(ra, dec))], "ra" => ra, "dec" => dec)
    for c in GAIA_DR3_COLUMNS[4:end]
        cat[c] = c in ("parallax", "pmra", "pmdec") ? [isodd(k) ? 0.1k : NaN for k in 1:n] : Float32.(15 .+ mod.(1:n, 7))
    end
    types = [c == "source_id" ? "long" : c in ("ra", "dec", "parallax", "pmra", "pmdec") ? "double" : "float" for c in GAIA_DR3_COLUMNS]
    queries = String[]
    function request(url, adql)
        push!(queries, adql)
        ids = cat["source_id"]
        m = match(r"source_id >= (\d+) AND source_id < (\d+)", adql)
        sel = m === nothing ? falses(length(ids)) : parse(Int64, m[1]) .<= ids .< parse(Int64, m[2])
        g = match(r"^SELECT FLOOR\(source_id / (\d+)\)", adql)
        if g !== nothing
            pixels = ids[sel] .÷ parse(Int64, g[1])
            u = unique(pixels)
            return votable(["pixel", "n"], ["double", "int"], Any[Float64.(u), [count(==(p), pixels) for p in u]])
        end
        return votable(GAIA_DR3_COLUMNS, types, [cat[c][sel] for c in GAIA_DR3_COLUMNS]; units = Dict("ra" => "deg", "dec" => "deg", "pmra" => "mas/yr"))
    end
    return cat, request, queries
end

# A FITS image with a TAN WCS centered on (ra, dec), 0.11"/pixel.
function tan_image(path, ra, dec; ny = 300, nx = 400)
    h = ["CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => ra, "CRVAL2" => dec,
         "CD1_1" => -0.11 / 3600, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 0.11 / 3600]
    FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, nx, ny); header = FITSIO.FITSHeader(first.(h), Any[last.(h)...], fill("", length(h))))
    end
end

@testset "query" begin
    cat, request, queries = fake_gaia()
    QBASE = replace(BASE, "data_dir = \"data\"\n" => "data_dir = \"data\"\nloader = \"generic_fits\"\n") * "[astrometry.reference.gaia_dr3]\nsource = \"tap\"\ng_max = 20.0\n"
    dir, file = scratch_run(QBASE * "[query]\nmargin = 0.5\n"; images = ["a.fits", "b.fits"])
    tan_image(joinpath(dir, "data", "a.fits"), 268.6, -28.6)
    tan_image(joinpath(dir, "data", "b.fits"), 268.62, -28.58)
    runq(args...) = capture(() -> CrowdPhotCLI.main(["query", file, args...]))
    out = joinpath(dir, "run", "query", "gaia_dr3")
    with_hook(CrowdPhotCLI.TAP_REQUEST, request) do
        code, text = runq()
        @test code == 0 && occursin("query: 1 finished", text)
        # the catalog: every source within the margin of a footprint, sorted, in row groups of level-8 pixels
        polys = [footprint_polygon(CrowdPhot.GenericFITS.load_metadata(joinpath(dir, "data", f))) for f in ("a.fits", "b.fits")]
        area = SkyArea(polys; margin = 0.5 / 60)
        expected = sort(cat["source_id"][[(r, d) in area for (r, d) in zip(cat["ra"], cat["dec"])]])
        cols, meta = read_catalog(joinpath(out, "catalog.parquet"))
        @test !isempty(expected) && cols.source_id == expected && keys(cols) == Tuple(Symbol.(GAIA_DR3_COLUMNS))
        @test eltype(cols.ra) == Float64 && eltype(cols.ruwe) == Float32
        @test meta["catalog"] == "gaia_dr3" && meta["epoch"] == "2016.0" && meta["healpix_level"] == "10" && meta["rows"] == string(length(expected)) && meta["format_version"] == "1"
        @test occursin("the footprints of 2 images, grown by 0.5 arcmin", meta["area"]) && occursin("\"level\": 8", meta["row_groups"])
        @test occursin("- {name: 'ra', unit: 'deg', datatype: float64}", meta["table_meta_yaml"])
        ngroups = count("\"level\"", meta["row_groups"])
        @test Parquet2.nrowgroups(Parquet2.Dataset(joinpath(out, "catalog.parquet"))) == ngroups
        rec = finished_record(out; hashes = true)
        @test rec["unit"] == "gaia_dr3" && rec["options"]["query"] == Dict("level" => 10, "margin" => 0.5) && haskey(rec["inputs"], "image a") && haskey(rec["inputs"], "loader")
        q = rec["query"]
        @test q["rows"] == length(expected) && q["row_groups"] == ngroups && q["service"] == CrowdPhot.Sky.GAIA_DR3_MAST.url && q["area"]["margin"] == 0.5
        @test [f["image"] for f in q["area"]["footprints"]] == ["a", "b"] && length(q["area"]["footprints"][1]["ra"]) == 32
        @test all(r -> length(r) == 3 && r[1] < r[2], q["ranges"]) && occursin("{first}", q["adql"]["fetch"])
        @test !haskey(rec, "backend")
        @test CrowdPhotCLI.BLAS.get_num_threads() == 1        # main sets it, for the whole process
        @test sort!(readdir(joinpath(dir, "run", "images"))) == ["a.toml", "b.toml"]   # the image index, made by the first stage to read them
        # finished: skipped without a query; stale on a change of options or images
        n = length(queries)
        code, text = runq()
        @test code == 0 && occursin("1 already finished", text) && length(queries) == n
        write(file, QBASE * "[query]\nmargin = 0.5\nlevel = 11\n")
        code, text = runq()
        @test code == 1 && occursin("[query].level: 10 → 11", text)
        write(file, QBASE * "[query]\nmargin = 0.5\n")
        write(joinpath(dir, "images.txt"), "a.fits\n")
        code, text = runq()
        @test code == 1 && occursin("input image b: no longer read", text)
        code, text = runq("--rerun-stale")
        @test code == 0 && occursin("query: 1 finished", text) && length(finished_record(out)["query"]["area"]["footprints"]) == 1
        # an image is its content: the same files copied to another data_dir are the same images
        cp(joinpath(dir, "data"), joinpath(dir, "data2"))
        write(file, replace(QBASE, "data_dir = \"data\"" => "data_dir = \"data2\"") * "[query]\nmargin = 0.5\n")
        n = length(queries)
        code, text = runq()
        @test code == 0 && occursin("1 already finished", text) && length(queries) == n
        write(file, QBASE * "[query]\nmargin = 0.5\n")
        # an area with no sources: an empty catalog, with its columns
        write(file, QBASE * "[query]\narea = {cone = [10.0, 10.0, 0.5]}\n")
        code, text = runq("--rerun-stale")
        @test code == 0 && finished_record(out)["query"]["rows"] == 0
        cols, _ = read_catalog(joinpath(out, "catalog.parquet"))
        @test isempty(cols.source_id) && keys(cols) == Tuple(Symbol.(GAIA_DR3_COLUMNS))
        # an explicit area: its margin warns and is not recorded; where is passed on
        write(file, QBASE * "[query]\nmargin = 2.0\nwhere = \"phot_g_mean_mag < 18\"\narea = {cone = [268.6, -28.6, 1.5]}\n")
        code, text = runq("--rerun-stale")
        @test code == 0 && occursin("[query].margin has no effect", text)
        rec = finished_record(out)
        @test rec["options"]["query"] == Dict("level" => 10, "where" => "phot_g_mean_mag < 18", "area" => Dict("cone" => [268.6, -28.6, 1.5]))
        @test isempty(rec["inputs"]) && occursin("AND (phot_g_mean_mag < 18)", queries[end]) && rec["warnings"] == ["[query].margin has no effect: [query].area is set, and the margin is around the images' footprints"]
        @test read_catalog(joinpath(out, "catalog.parquet"))[2]["where"] == "phot_g_mean_mag < 18"
        # where without a source takes the TAP service, the one that can apply it; the source itself makes nothing stale
        write(file, replace(QBASE, "source = \"tap\"\n" => "") * "[query]\nwhere = \"phot_g_mean_mag < 18\"\narea = {cone = [268.6, -28.6, 1.5]}\n")
        code, text = runq()
        @test code == 0 && occursin("1 already finished", text)
        rm(out; recursive = true)
        code, text = runq()
        @test code == 0 && occursin("from the TAP service, which [query].where needs", text) && finished_record(out)["query"]["source"] == "tap"
        write(file, QBASE * "[query]\narea = {polygon = [[268.5, -28.7], [268.7, -28.7], [268.7, -28.5]]}\n")
        code, text = runq("--rerun-stale")
        @test code == 0 && finished_record(out)["options"]["query"]["area"]["polygon"] == [[268.5, -28.7], [268.7, -28.7], [268.7, -28.5]]
        # what query refuses
        for (toml, msg) in ((replace(QBASE, "[astrometry.reference.gaia_dr3]\nsource = \"tap\"\ng_max = 20.0\n" => ""), "the run has no reference"),
                            (replace(QBASE, "source = \"tap\"\ng_max = 20.0" => "file = \"gaia.parquet\""), "that file is the catalog"),
                            (replace(QBASE, "gaia_dr3]\nsource = \"tap\"\ng_max = 20.0" => "catalog]\nfile = \"c.parquet\""), "[astrometry.reference.catalog] has nothing to fetch"),
                            (replace(QBASE, "g_max" => "gmax"), "unknown key [astrometry.reference.gaia_dr3].gmax"),
                            (replace(QBASE, "\"tap\"" => "\"esa\""), "[astrometry.reference.gaia_dr3].source must be \"s3\" or \"tap\""),
                            (replace(QBASE, "\"tap\"" => "\"s3\"") * "[query]\nwhere = \"ruwe < 1.4\"\n", "set source = \"tap\", or leave source out"),
                            (QBASE * "[query]\ncache = \"c\"\n", "the TAP service gives none"),
                            (replace(QBASE, "source = \"tap\"\n" => "") * "[query]\nwhere = \"ruwe < 1.4\"\ncache = \"c\"\n", "which [query].where needs, gives none"),
                            (QBASE * "[query]\nlevel = 13\n", "[query].level must be 0 to 12"),
                            (QBASE * "[query]\narea = {cone = [1, 2]}\n", "[query.area].cone must be [ra, dec, radius]"),
                            (QBASE * "[query]\narea = {cone = [1, 2, 3], polygon = [[1, 2]]}\n", "[query.area].cone and [query.area].polygon make the same choice"),
                            (QBASE * "[query]\narea = {polygon = [[1, 2], [3, 4]]}\n", "[query].area: a polygon needs at least 3 vertices"),
                            (QBASE * "[query]\nwhere = \" \"\n", "[query].where is empty"),
                            (QBASE * "[images.generic_fits]\nscience = true\n", "[images.generic_fits].science must be"),
                            (QBASE * "[images.generic_fits]\nscienc = 1\n", "unknown key [images.generic_fits].scienc"))
            write(file, toml)
            code, text = runq()
            @test code == 1 && occursin(msg, text)
        end
        # an image whose footprint can't be read fails the unit, naming it
        write(file, QBASE)
        write(joinpath(dir, "data", "a.fits"), "not a FITS file")
        code, text = runq("--rerun-stale")
        @test code == 1 && occursin("query gaia_dr3 failed: image a ", text) && occursin("its footprint can't be read", text)
        # check reads query's settings when the run uses it, and not otherwise
        code, text = capture(() -> CrowdPhotCLI.main(["check", file]))
        @test occursin("[query]:\n  its settings: ok", text)
        write(file, replace(QBASE, "[astrometry.reference.gaia_dr3]\nsource = \"tap\"\ng_max = 20.0\n" => ""))
        code, text = capture(() -> CrowdPhotCLI.main(["check", file]))
        @test code == 0 && !occursin("[query]", text)
    end
end

@testset "query Gaia DR3 from S3" begin
    cat, tap, _ = fake_gaia()
    # a fake S3 copy: one file, in one part, of the level-4 pixel holding the catalog's center, and the index
    p29 = [(x = sky_vector(r, d); healpix_pixel(29, x[3], atan(x[2], x[1]))) for (r, d) in zip(cat["ra"], cat["dec"])]
    s3 = mktempdir()
    for p in unique(p29 .>> 50)
        k = filter(k -> p29[k] >> 50 == p, sortperm(p29))
        mkpath(joinpath(s3, "dataset", "Norder=4", "Dir=0"))
        write_catalog(joinpath(s3, "dataset", "Norder=4", "Dir=0", "Npix=$p.parquet"), ["_healpix_29" => p29[k]; [c => cat[c][k] for c in GAIA_DR3_COLUMNS]]; statistics = ["_healpix_29"])
    end
    write(joinpath(s3, "partition_info.csv"), "Norder,Npix\n" * join("4,$p\n" for p in 0:3071))
    down = Ref(false)
    function request(url; method = "GET", headers = [])
        down[] && throw(TAPError("$url: HTTP 403", false))
        body = read(joinpath(s3, replace(first(split(url, '?')), CrowdPhot.Sky.GAIA_DR3_S3.url * "/" => "")))
        h = Dict("etag" => "\"v1\"", "content-length" => string(length(body)), "x-amz-checksum-crc32" => CrowdPhot.Sky.Base64.base64encode(hex2bytes(CrowdPhot.Sky._crc32(body))))
        return (; headers = h, body)
    end
    QBASE = replace(BASE, "data_dir = \"data\"\n" => "data_dir = \"data\"\nloader = \"generic_fits\"\n") * "[astrometry.reference.gaia_dr3]\n"
    dir, file = scratch_run(QBASE; images = ["a.fits"])
    tan_image(joinpath(dir, "data", "a.fits"), 268.6, -28.6)
    runq(args...) = capture(() -> CrowdPhotCLI.main(["query", file, args...]))
    out = joinpath(dir, "run", "query", "gaia_dr3")
    with_hook(CrowdPhotCLI.S3_REQUEST, request) do
        code, text = runq()
        @test code == 0 && occursin("query: 1 finished", text)
        s3cols, meta = read_catalog(joinpath(out, "catalog.parquet"))
        rec = finished_record(out)
        @test meta["source"] == "s3" && meta["service"] == CrowdPhot.Sky.GAIA_DR3_S3.url && meta["epoch"] == "2016.0"
        @test rec["query"]["source"] == "s3" && all(f -> f["etag"] == "\"v1\"", rec["query"]["files"]) && !haskey(rec["options"]["query"], "source")
        @test isdir(joinpath(dir, "run", "query", "cache", "gaia_dr3", "partition_info.csv"))
        # the TAP service gives the same catalog, and changing the source leaves the query finished
        write(file, QBASE * "source = \"tap\"\n")
        code, text = runq()
        @test code == 0 && occursin("1 already finished", text)
        rm(out; recursive = true)
        code, text = with_hook(() -> runq(), CrowdPhotCLI.TAP_REQUEST, tap)
        tapcols, meta = read_catalog(joinpath(out, "catalog.parquet"))
        @test code == 0 && meta["source"] == "tap" && !isempty(tapcols.source_id) && isequal(tapcols, s3cols)
        # S3 failing says what can be done; a shared cache has a folder for each release
        rm(out; recursive = true)
        down[] = true
        write(file, QBASE * "[query]\ncache = \"shared\"\n")
        code, text = runq()
        @test code == 1 && occursin("set [astrometry.reference.gaia_dr3].source = \"tap\"", text)
        down[] = false
        code, text = runq()
        @test code == 0 && isdir(joinpath(dir, "shared", "gaia_dr3", "partition_info.csv"))
    end
    # the reference's own file is not fetched from anywhere
    write(file, QBASE * "file = \"g.parquet\"\nsource = \"s3\"\n")
    @test_throws "has both file and source" CrowdPhotCLI.astrometry_settings(load_config(file), "photometry.image")
end

@testset "query Gaia DR4" begin
    cat, _, _ = fake_gaia()
    cat["unreliable_astrometry"] = [k % 3 == 0 for k in eachindex(cat["source_id"])]
    # a fake mirror: one file per level-4 pixel of the level-3 pixels holding the catalog, and the index
    mirror = mktempdir()
    ids = cat["source_id"]
    lines = String[]
    for c in sort!(unique(vcat([(4p):(4p + 3) for p in unique(gaia_pixel.(ids, 3))]...)))
        name = string(c >> 8; base = 16) * join(string((c >> (2k)) & 3) for k in 3:-1:0)
        path = "data/region=$name/sector_001/GaiaSource_$(name)_001_001.parquet"
        sel = gaia_pixel.(ids, 4) .== c
        mkpath(dirname(joinpath(mirror, path)))
        write_catalog(joinpath(mirror, path), [col => cat[col][sel] for col in GAIA_DR4_COLUMNS])
        push!(lines, "$(CrowdPhot.Sky._md5(joinpath(mirror, path)))  ./$path")
    end
    write(joinpath(mirror, "_MD5SUM.txt"), join(lines, "\n") * "\n")
    fetched = String[]
    download(url, path) = (push!(fetched, url); mkpath(dirname(path)); cp(joinpath(mirror, replace(url, CrowdPhot.Sky.GAIA_DR4_FLATIRON.url * "/" => "")), path; force = true))
    QBASE = replace(BASE, "data_dir = \"data\"\n" => "data_dir = \"data\"\nloader = \"generic_fits\"\n") * "[astrometry.reference.gaia_dr4]\ng_max = 20.0\n"
    dir, file = scratch_run(QBASE * "[query]\nmargin = 0.5\n"; images = ["a.fits"])
    tan_image(joinpath(dir, "data", "a.fits"), 268.6, -28.6)
    runq(args...) = capture(() -> CrowdPhotCLI.main(["query", file, args...]))
    out = joinpath(dir, "run", "query", "gaia_dr4")
    with_hook(CrowdPhotCLI.DR4_DOWNLOAD, download) do
        code, text = runq()
        @test code == 0 && occursin("query: 1 finished", text)
        area = SkyArea([footprint_polygon(CrowdPhot.GenericFITS.load_metadata(joinpath(dir, "data", "a.fits")))]; margin = 0.5 / 60)
        expected = sort(cat["source_id"][[(r, d) in area for (r, d) in zip(cat["ra"], cat["dec"])]])
        cols, meta = read_catalog(joinpath(out, "catalog.parquet"))
        @test !isempty(expected) && cols.source_id == expected && keys(cols) == Tuple(Symbol.(GAIA_DR4_COLUMNS))
        @test eltype(cols.ruwe) == Float64 && eltype(cols.unreliable_astrometry) == Bool
        @test meta["catalog"] == "gaia_dr4" && meta["epoch"] == "2017.5" && meta["service"] == CrowdPhot.Sky.GAIA_DR4_FLATIRON.url
        rec = finished_record(out)
        @test rec["unit"] == "gaia_dr4" && rec["options"]["query"] == Dict("level" => 10, "margin" => 0.5)
        @test rec["query"]["rows"] == length(expected) && !isempty(rec["query"]["files"]) && all(f -> length(f["md5"]) == 32, rec["query"]["files"])
        # the files are kept in the run's cache; a cache of one's own is not an option (the catalog does not depend on it)
        @test isfile(joinpath(dir, "run", "query", "cache", "gaia_dr4", "_MD5SUM.txt"))
        empty!(fetched)
        write(file, QBASE * "[query]\nmargin = 0.5\ncache = \"shared\"\n")
        code, text = runq()
        @test code == 0 && occursin("1 already finished", text) && isempty(fetched)
        write(file, QBASE * "[query]\nmargin = 0.6\ncache = \"shared\"\n")
        code, text = runq("--rerun-stale")
        @test code == 0 && isfile(joinpath(dir, "shared", "gaia_dr4", "_MD5SUM.txt")) && !isempty(fetched)
        # a catalog of another release than its reference's is an error, whichever way round; one that doesn't say is read
        a(kind, catalog) = (; kind, catalog, from_query = false)
        f = joinpath(out, "catalog.parquet")
        @test CrowdPhotCLI.read_reference(a("gaia_dr4", f)).source_id == read_catalog(f)[1].source_id
        @test_throws "is gaia_dr4's, whose positions are at another epoch" CrowdPhotCLI.read_reference(a("gaia_dr3", f))
        plain = joinpath(dir, "plain.parquet")
        write_catalog(plain, ["source_id" => [1, 2]])
        @test CrowdPhotCLI.read_reference(a("gaia_dr3", plain)).source_id == [1, 2]
        # what query refuses for DR4
        for (toml, msg) in ((QBASE * "[query]\nwhere = \"ruwe < 1.4\"\n", "Gaia DR4 is read from files"),
                            (QBASE * "[query]\nlevel = 5\n", "[query].level must be 6 to 12 for Gaia DR4"),
                            (QBASE * "source = \"tap\"\n", "[astrometry.reference.gaia_dr4].source must be \"flatiron\""))
            write(file, toml)
            code, text = runq()
            @test code == 1 && occursin(msg, text)
        end
    end
end

# A synthetic Roman L2 file (64 x 64, a TAN GWCS, 9 Gaussian stars of σ = 1 px) and a CRDS-format ePSF of the same
# Gaussian (2 x 2 nodes, oversampling 2, or `oversampling`), as the Roman loader and `crds_gridded_epsf` read them.
function synthetic_roman(dir; ny = 64, nx = 64, σ = 1.0, flux = 2000.0, bkg = 10.0, band = "F146", name = "r01_wfi02_f146_cal", seed = 1, crval = (268.5, -28.6),
                         description = "Synthetic PSFs made using stpsf version 2.3.1.", oversampling = 2)
    nd(a, T) = ASDF.NDArray(ASDF.LazyBlockHeaders(), nothing, a, reverse(collect(size(a))), T, nothing)
    stars = [(y, x) for y in (16.3, 32.6, 48.2) for x in (15.7, 31.4, 47.9)]
    sub = ((1:10) .- 5.5) ./ 10       # each pixel integrated by 10 x 10 midpoints
    g(y, x) = sum(exp(-((y + a)^2 + (x + b)^2) / (2σ^2)) for a in sub, b in sub) / (100 * 2π * σ^2)
    model = [sum(flux * g(i - y, j - x) for (y, x) in stars) for i in 1:ny, j in 1:nx]
    err = sqrt.(bkg .+ model)
    data = Float32.(bkg .+ model .+ err .* randn(Random.Xoshiro(seed), ny, nx))
    h = Dict{String, Any}("NAXIS" => 2, "NAXIS1" => nx, "NAXIS2" => ny, "CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => 32.5,
                          "CRPIX2" => 32.5, "CRVAL1" => crval[1], "CRVAL2" => crval[2], "CD1_1" => -3e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3e-5)
    GWCS.write_asdf(joinpath(dir, "wcs.asdf"), GWCS.parse_fits_wcs(h))
    wcs = ASDF.load(joinpath(dir, "wcs.asdf"); extensions = true)["wcs"]
    meta = OrderedDict("exposure" => OrderedDict("effective_exposure_time" => 100.0, "start_time" => "2026-11-01T00:00:00", "end_time" => "2026-11-01T00:01:40"),
                       "instrument" => OrderedDict("name" => "WFI", "detector" => "WFI02", "optical_element" => band),
                       "ref_file" => OrderedDict("crds" => OrderedDict("context" => "roman_0001.pmap")), "wcs" => wcs,
                       # the GWCS's own pixel area (sr), so the area map is about 1
                       "photometry" => OrderedDict("conversion_megajanskys" => 0.5, "pixel_area" => deg2rad(3e-5)^2))
    xfast(a) = permutedims(a)          # ASDF holds arrays in Python's order
    mkpath(joinpath(dir, "data"))
    ASDF.save(joinpath(dir, "data", name * ".asdf"),
              OrderedDict("roman" => OrderedDict("meta" => meta, "data" => nd(xfast(data), "float32"), "err" => nd(xfast(Float32.(err)), "float32"),
                                                 "var_poisson" => nd(xfast(Float32.(model)), "float32"), "dq" => nd(zeros(UInt32, nx, ny), "uint32"))))
    # 6 FWHM: the stamp reaches the 12 px within which a Roman PSF is calibrated for total fluxes
    p = CrowdPhot.PSF.tabulate_epsf(CrowdPhot.PSF.CircularGaussianPSF(; y = 0.0, x = 0.0, fwhm = 2sqrt(2log(2)) * σ, flux = 1.0, bkg = 0.0); oversampling, size_fwhm = 6)
    cube = Float32.(repeat(reshape(p.data, size(p.data)..., 1, 1, 1), 1, 1, 4, 2, 1))     # (x, y, node, spectral type, defocus)
    epsf = joinpath(dir, "roman_wfi_epsf_test.asdf")
    # STPSF's detector pixels: the L2 file's plus 3 (0-based, with the 4-pixel reference border)
    # tagged as CRDS tags its ePSF files, which the format's detection reads
    tag = "asdf://stsci.edu/datamodels/roman/tags/reference_files/epsf-1.0.0"
    # its extended PSF, the same Gaussian to 48 px (the default extent, 45, and the stencil's samples)
    ext = CrowdPhot.PSF.tabulate_epsf(CrowdPhot.PSF.CircularGaussianPSF(; y = 0.0, x = 0.0, fwhm = 2sqrt(2log(2)) * σ, flux = 1.0, bkg = 0.0); oversampling, size_fwhm = 20)
    ASDF.save(epsf, OrderedDict("roman" => ASDF.TaggedMapping(tag, OrderedDict("meta" => OrderedDict("pixel_x" => [4.0, nx + 3.0, 4.0, nx + 3.0], "pixel_y" => [4.0, 4.0, ny + 3.0, ny + 3.0],
                                                                             "oversample" => oversampling, "spectral_type" => ["A0V", "G2V"], "defocus" => [0],
                                                                             "description" => description),
                                                       "psf" => nd(cube, "float32"), "extended_psf" => nd(Float32.(permutedims(ext.data)), "float32")))))
    return stars, epsf
end

# A CRDS apcorr file as apcorr_0019 lays it out: per band, radii in arcsec (0.025 to 5) and the encircled energy of a
# Gaussian of σ = 1 native px (0.11"), which the CRDS fakes below return, so that every Roman image's PSF is calibrated.
function synthetic_apcorr(path)
    r = collect(0.025:0.025:5.0)
    ee = 1 .- exp.(-(r ./ 0.11) .^ 2 ./ 2)
    nd(a, T) = ASDF.NDArray(ASDF.LazyBlockHeaders(), nothing, a, reverse(collect(size(a))), T, nothing)
    entry = OrderedDict("ee_radii" => nd(r, "float64"), "ee_fractions" => nd(ee, "float64"))
    ASDF.save(path, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("reftype" => "APCORR"),
                                                       "data" => OrderedDict(b => entry for b in ("F062", "F087", "F146", "F158", "F213")))))
    return path
end
const APCORR = synthetic_apcorr(joinpath(mktempdir(), "roman_wfi_apcorr_test.asdf"))

@testset "photometry image" begin
    dir = mktempdir()
    stars, epsf = synthetic_roman(dir)
    write(joinpath(dir, "images.txt"), "r01_wfi02_f146_cal.asdf\n")
    write(joinpath(dir, "run.toml"), BASE * "[loop]\nmax_iter = 3\n[photometry.image.psf.refine]\nreserve_frac = 0.2\n")
    asked = []
    with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> (push!(asked, (; header, context, reftypes, mode)); Dict("apcorr" => APCORR, "epsf" => epsf))) do
        stage = CrowdPhotCLI.STAGES["photometry image"]
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
        @test code == 0 || (println(text); false)
        # the fit's table of passes through the logger, between the stage's own lines
        @test occursin("(1 of 1)", text) && occursin(r"pass +peaks +new", text) && occursin("PSF F146:", text) && occursin(r"wrote \d+ sources", text)
        out = joinpath(dir, "run", "photometry", "image", "r01_wfi02_f146_cal")
        @test sort(readdir(out)) == ["catalog.parquet", "history.parquet", "psf.fits", "psf_stars.parquet", "record.toml", "refine.parquet", "refine_profiles.parquet"]
        # CRDS was asked with the file's metadata and its own context
        a = only(asked)
        @test a.context == "roman_0001.pmap" && a.reftypes == ["epsf", "apcorr"] && a.header["ROMAN.META.INSTRUMENT.OPTICAL_ELEMENT"] == "F146"
        @test a.mode === CrowdPhotCLI.default_mode()            # CRDS_MODE's, as CRDSClient's own default
        # with CROWDPHOT_OFFLINE, CRDS is asked in its local mode, never contacting the server
        write(joinpath(dir, "off.toml"), replace(BASE, "run_dir = \"run\"" => "run_dir = \"run_off\"") * "[loop]\nmax_iter = 1\n")
        code, text = withenv(() -> capture(() -> run_stage(stage, load_config(joinpath(dir, "off.toml")))), "CROWDPHOT_OFFLINE" => "1")
        @test (code == 0 || (println(text); false)) && last(asked).mode === :local && last(asked).context == "roman_0001.pmap"
        cat, meta = read_catalog(joinpath(out, "catalog.parquet"))
        @test meta["band"] == "F146" && meta["pixel_origin"] == "0" && meta["sky_map"] == "wcs" && meta["image"] == "r01_wfi02_f146_cal"
        @test :x in keys(cat) && :u ∉ keys(cat) && :nimg ∉ keys(cat) && :shift_chi2 ∉ keys(cat) && :flux_chi2_F146 ∉ keys(cat) && :mag_F146 in keys(cat)
        # every star found where it is, in 0-based pixels
        @test length(cat.x) == length(stars)
        @test all(any(abs(cat.y[k] - (y - 1)) < 0.05 && abs(cat.x[k] - (x - 1)) < 0.05 for k in eachindex(cat.x)) for (y, x) in stars)
        # the sky positions are the file's WCS at the 1-based pixels, and their errors its scale (3e-5 deg/px, no rotation) times the pixels'
        to_sky = CrowdPhot.load_metadata(joinpath(dir, "data", "r01_wfi02_f146_cal.asdf")).to_sky
        @test all(isapprox(collect(to_sky(cat.y[k] + 1, cat.x[k] + 1)), [cat.ra[k], cat.dec[k]]; atol = 1e-10) for k in eachindex(cat.x))
        @test all(isapprox(cat.ra_err[k], 3e-5 * cat.x_err[k]; rtol = 1e-3) && isapprox(cat.dec_err[k], 3e-5 * cat.y_err[k]; rtol = 1e-3) for k in eachindex(cat.x))
        # the refinement's files: the last step's stars by source_id, a row per pass (one PSF group), and the profiles
        ps, _ = read_catalog(joinpath(out, "psf_stars.parquet"))
        @test 0 < length(ps.source_id) <= length(stars) && all(in(cat.source_id), ps.source_id) && count(ps.reserved) > 0 && !any(ps.reserved .& ps.fitted)
        @test eltype(ps.source_id) == eltype(cat.source_id) && eltype(ps.reserved) == Bool && eltype(ps.dof) <: Integer
        rf, _ = read_catalog(joinpath(out, "refine.parquet"))
        hist, _ = read_catalog(joinpath(out, "history.parquet"))
        @test rf.pass == hist.pass && all(==(1), rf.group) && all(>(0), rf.nsel) && all(isfinite, rf.chi2_reserve) && all(>(0), rf.iterations)
        pr, _ = read_catalog(joinpath(out, "refine_profiles.parquet"))
        @test Set(pr.sample) == Set(["fit", "reserve"]) && minimum(pr.ring) == 0 && Set(pr.snr_min) == Set([20.0, 50.0, 200.0])
        @test length(pr.pass) == length(rf.pass) * 2 * (maximum(pr.ring) + 1) * 3
        # the refined ePSF, at the starting nodes (L2 pixels 1 and 64), its window fit_rad
        psf = CrowdPhot.PSF.read_stpsf(joinpath(out, "psf.fits"); border = 4)
        @test sort(unique(psf.grid_y)) == [1.0, 64.0] && sort(unique(psf.grid_x)) == [1.0, 64.0]
        @test FITSIO.FITS(f -> FITSIO.read_header(f[1])["WINDOW"], joinpath(out, "psf.fits")) == 3
        # refinement within its 3 px window keeps the 12 px calibration: every node's factor and each source's correction 1
        rc = TOML.parsefile(joinpath(out, "record.toml"))["psf_calibration"]
        @test all(x -> isapprox(x, 1; atol = 1e-6), rc["node_scale_after_refinement"]) && all(x -> isapprox(x, 1; atol = 1e-6), rc["flux_correction"])
        @test occursin("each source's flux divided by the factor calibrating the refined PSF anew", meta["psf_calibration"])
        # the factors at the sources: the nodes' interpolated as the PSF blends them; a factor 0.1% from 1 warns
        g = CrowdPhot.PSF.GriddedPSFModel([CrowdPhot.PSF.CircularGaussianPRF(y = 0.0, x = 0.0, fwhm = 2.0, flux = 1.0, bkg = 0.0) for _ in 1:4],
                                          [1.0, 1.0, 64.0, 64.0], [1.0, 64.0, 1.0, 64.0])
        @test CrowdPhotCLI.source_factors(g, [1.0, 1.02, 0.98, 1.0], (; u = [1.0, 32.5], v = [64.0, 32.5]), (u, v) -> (u, v, nothing)) ≈ [1.02, 1.0]
        @test CrowdPhotCLI.calibration_warning("img", 1.32, [1.0, 1.0009]) === nothing
        @test occursin("img: the catalog's fluxes are only approximately calibrated: PSF refinement moved light across the 1.32\" radius",
                       CrowdPhotCLI.calibration_warning("img", 1.32, [0.997, 1.0]))
        # the catalog with the factors: fluxes divided, the flux-normalized qfit statistics multiplied, the rest as fitted
        fr = CrowdPhot.Joint.TanGrid(10.0, 20.0, 0.1, 30, 30); ts = (y, x) -> CrowdPhot.Joint.grid_to_world(fr, y, x)
        c2 = (; source_id = Int32[1, 2], u = [10.0, 20.0], v = [12.0, 5.0], u_err = [0.01, 0.01], v_err = [0.01, 0.01], uv_cov = [0.0, 0.0],
              flux_F146 = [100.0, 50.0], flux_err_F146 = [1.0, 2.0], qfit_F146 = [0.1, 0.2], qfit_expected_F146 = [0.05, 0.06], qfit_z_F146 = [1.0, -1.0],
              chisq_F146 = [1.0, 2.0])
        fc = [1.02, 0.98]
        cols = Dict(CrowdPhotCLI.image_catalog(c2, CrowdPhot.Joint.PolyMap(ts, (30, 30), fr), ts, "F146", 0, 25.0; flux = c2.flux_F146 ./ fc,
                                               flux_err = c2.flux_err_F146 ./ fc, fcorr = fc))
        @test cols["flux_F146"] ≈ c2.flux_F146 ./ fc && cols["flux_err_F146"] ≈ c2.flux_err_F146 ./ fc && cols["mag_F146"] ≈ 25.0 .- 2.5 .* log10.(c2.flux_F146 ./ fc)
        @test cols["qfit_F146"] ≈ c2.qfit_F146 .* fc && cols["qfit_expected_F146"] ≈ c2.qfit_expected_F146 .* fc
        @test cols["qfit_z_F146"] == c2.qfit_z_F146 && cols["chisq_F146"] == c2.chisq_F146
        rec = TOML.parsefile(joinpath(out, "record.toml"))
        @test rec["psf_start"]["file"] == basename(epsf) && rec["crds"] == Dict("context" => "roman_0001.pmap", "context_requested" => "file", "epsf" => basename(epsf), "apcorr" => basename(APCORR)) &&
              rec["image_provenance"]["r01_wfi02_f146_cal"]["crds_context"] == "roman_0001.pmap" && rec["image"]["pixel_origin"] == 0
        @test rec["options"]["images.roman"]["dq_flags"] == ["DO_NOT_USE", "NO_LIN_CORR", "HOT"] && haskey(rec["inputs"], "image r01_wfi02_f146_cal")
        # products: each on the image's pixels, in the L2 layout with the file's GWCS; asking for one makes the image stale
        write(joinpath(dir, "products.toml"), replace(BASE, "run_dir = \"run\"" => "run_dir = \"runp\"") *
                                                "[loop]\nmax_iter = 2\n[photometry.image]\nproducts = [\"residual\", \"model\", \"background\"]\n")
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "products.toml"))))
        @test code == 0 || (println(text); false)
        pout = joinpath(dir, "runp", "photometry", "image", "r01_wfi02_f146_cal")
        @test isfile(joinpath(pout, "residual.asdf")) && isfile(joinpath(pout, "model.asdf")) && isfile(joinpath(pout, "background.asdf")) &&
              !isfile(joinpath(pout, "rms.asdf"))
        md = CrowdPhot.load_metadata(joinpath(pout, "model.asdf"); loader = :roman)
        fmd = CrowdPhot.load_metadata(joinpath(dir, "data", "r01_wfi02_f146_cal.asdf"))
        @test (md.ny, md.nx) == (64, 64) && md.to_sky(10.0, 20.0) == fmd.to_sky(10.0, 20.0)
        @test md.meta["crowdphot"]["product"] == "model" && md.meta["crowdphot"]["pixel_origin"] == 0 && md.meta["crowdphot"]["unit"] == "nJy/pixel"
        @test md.meta["crowdphot"]["version"] == string(pkgversion(CrowdPhot))
        product(n) = permutedims(ASDF.load(joinpath(pout, "$n.asdf"); extensions = true)["roman"]["data"][])
        # the model is the stars and the background: model - background is the stars alone, and, in the catalog's units,
        # a source's sum over it is its fitted flux (an isolated star, its stamp holding the light)
        model = product("model") .- product("background")
        pcat, _ = read_catalog(joinpath(pout, "catalog.parquet"))
        k = argmax(pcat.flux_F146); y, x = round(Int, pcat.y[k]) + 1, round(Int, pcat.x[k]) + 1
        @test isapprox(sum(model[y - 6:y + 6, x - 6:x + 6]), pcat.flux_F146[k]; rtol = 0.02)
        @test all(maximum(model[round(Int, y) - 1:round(Int, y) + 1, round(Int, x) - 1:round(Int, x) + 1]) > 10 for (y, x) in stars)   # the stars are in the model
        @test TOML.parsefile(joinpath(pout, "record.toml"))["options"]["photometry.image"]["products"] == ["background", "model", "residual"]
        write(joinpath(dir, "products.toml"), replace(BASE, "run_dir = \"run\"" => "run_dir = \"runp\"") *
                                                "[loop]\nmax_iter = 2\n[photometry.image]\nproducts = [\"residual\", \"model\", \"background\", \"rms\"]\n")
        @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "products.toml")))
        write(joinpath(dir, "bad.toml"), BASE * "[photometry.image]\nproducts = [\"resid\"]\n")
        @test_throws "unknown \"resid\"; valid: \"residual\", \"model\", \"background\", \"rms\"" run_stage(stage, load_config(joinpath(dir, "bad.toml")))
        # finished, then stale when the starting PSF's choice changes
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
        @test code == 0 && occursin("1 already finished", text)
        write(joinpath(dir, "run.toml"), BASE * "[loop]\nmax_iter = 3\n[photometry.image.psf.refine]\nreserve_frac = 0.2\n[photometry.image.psf]\nspectral_type = \"A0V\"\n")
        @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "run.toml")))
        # the keys that moved, and a misspelled DQ flag, are errors before any work
        write(joinpath(dir, "later.toml"), BASE * "[photometry.image.psf]\nbootstrap = \"empirical\"\n")
        @test_throws "the bootstrap is now the table [photometry.image.psf.bootstrap], whose presence turns it on" run_stage(stage, load_config(joinpath(dir, "later.toml")))
        write(joinpath(dir, "later.toml"), BASE * "[photometry.image.psf]\nnodes = [2, 2]\n")
        @test_throws "[photometry.image.psf].nodes is now in [photometry.image.psf.bootstrap]" run_stage(stage, load_config(joinpath(dir, "later.toml")))
        write(joinpath(dir, "dq.toml"), BASE * "[images.roman]\ndq_flags = [\"DO_NOT_USE\", \"SATURATD\"]\n")
        @test_throws "unknown flag \"SATURATD\"" run_stage(stage, load_config(joinpath(dir, "dq.toml")))
        # Vega magnitudes with Roman's own AB-Vega offsets, fetched from CRDS beside the ePSF; ST is not published
        abv = joinpath(dir, "abvegaoffset.asdf")
        ASDF.save(abv, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("reftype" => "ABVEGAOFFSET"),
                                                          "data" => OrderedDict("F146" => OrderedDict("abvega_offset" => 1.03271)))))
        asked = []
        CrowdPhotCLI.CRDS_REFERENCES[] = (header; context, reftypes, mode) -> (push!(asked, reftypes); Dict("apcorr" => APCORR, "epsf" => epsf, "abvegaoffset" => abv))
        write(joinpath(dir, "vega.toml"), replace(BASE, "run_dir = \"run\"" => "run_dir = \"run_vega\"") * "[loop]\nmax_iter = 2\n[images.roman]\nmag_system = \"vega\"\n")
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "vega.toml"))))
        @test code == 0 || (println(text); false)
        vout = joinpath(dir, "run_vega", "photometry", "image", "r01_wfi02_f146_cal")
        vcat_, vmeta = read_catalog(joinpath(vout, "catalog.parquet"))
        @test only(asked) == ["epsf", "apcorr", "abvegaoffset"] && vmeta["mag_system"] == "Vega" && parse(Float64, vmeta["zeropoint"]) ≈ 31.4 - 1.03271
        @test vmeta["zeropoint_source"] == "the AB-Vega offset of abvegaoffset.asdf, CRDS context roman_0001.pmap"
        @test all(isapprox(m, 31.4 - 1.03271 - 2.5 * log10(f); atol = 1e-9) for (m, f) in zip(vcat_.mag_F146, vcat_.flux_F146) if f > 0)
        vrec = TOML.parsefile(joinpath(vout, "record.toml"))
        @test vrec["crds"]["abvegaoffset"] == "abvegaoffset.asdf" && vrec["options"]["images.roman"]["mag_system"] == "vega"
        for (v, msg) in (("st", "Roman publishes no conversion to ST magnitudes"), ("vegamag", "mag_system must be \"ab\" or \"vega\""))
            write(joinpath(dir, "msys.toml"), BASE * "[images.roman]\nmag_system = \"$v\"\n")
            @test_throws msg CrowdPhotCLI.roman_loader_settings(load_config(joinpath(dir, "msys.toml")))
        end
        CrowdPhotCLI.CRDS_REFERENCES[] = (header; context, reftypes, mode) -> Dict("apcorr" => APCORR, "epsf" => epsf)
        # spike_ratio: the image carries its CRDS ePSF's extended PSF, and the catalog the column; the synthetic PSF has no
        # light beyond its table, so no source has any from the spikes
        write(joinpath(dir, "spike.toml"), replace(BASE, "run_dir = \"run\"" => "run_dir = \"run_spike\"") * "[loop]\nmax_iter = 2\n[photometry.image]\ncolumns = [\"spike_ratio\"]\n")
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "spike.toml"))))
        @test code == 0 || (println(text); false)
        scat, _ = read_catalog(joinpath(dir, "run_spike", "photometry", "image", "r01_wfi02_f146_cal", "catalog.parquet"))
        @test !isempty(scat.spike_ratio) && all(==(0), scat.spike_ratio)
        # extended_orientation: an entry is an input of the images that read its file (here the CRDS ePSF, for spike_ratio),
        # so adding one makes the image stale, and removing it again.  A value other than "stored" or "rotated" is an error
        eo(v) = (write(joinpath(dir, "eo.toml"), read(joinpath(dir, "spike.toml"), String) * "[photometry.image.psf]\nextended_orientation = $v\n"); load_config(joinpath(dir, "eo.toml")))
        rot = "{\"$(basename(epsf))\" = \"rotated\"}"
        @test_throws r"stale.*psf extended_orientation roman_wfi_epsf_test.asdf"s run_stage(stage, eo(rot))
        code, text = capture(() -> run_stage(stage, eo(rot); mode = :rerun))
        @test code == 0 || (println(text); false)
        rrot = TOML.parsefile(joinpath(dir, "run_spike", "photometry", "image", "r01_wfi02_f146_cal", "record.toml"))
        @test rrot["inputs"]["psf extended_orientation $(basename(epsf))"] == "rotated" && !haskey(rrot["options"]["photometry.image.psf"], "extended_orientation")
        # the entry removed, the image is stale again, and redone without it
        @test_throws r"stale.*psf extended_orientation roman_wfi_epsf_test.asdf"s run_stage(stage, load_config(joinpath(dir, "spike.toml")))
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "spike.toml")); mode = :rerun))
        @test code == 0 || (println(text); false)
        @test_throws "extended_orientation: \"$(basename(epsf))\" must be \"stored\" or \"rotated\", not \"flipped\"" run_stage(stage, eo("{\"$(basename(epsf))\" = \"flipped\"}"))
        @test_throws "extended_orientation must be a table of CRDS ePSF file names" run_stage(stage, eo("\"rotated\""))
        # an entry no image reads is not used, with a warning: a run cut to some of its images keeps its config
        @test_logs (:warn, "[photometry.image.psf].extended_orientation: no image of the run reads roman_wfi_epsf_9999.asdf; the entry is not used") match_mode = :any CrowdPhotCLI.resolve_images!(
            first(stage.settings(eo("{\"roman_wfi_epsf_9999.asdf\" = \"rotated\"}"))))
        CrowdPhotCLI.CRDS_REFERENCES[] = (header; context, reftypes, mode) -> Dict("apcorr" => APCORR, "epsf" => epsf)
        # crds_context: a context's file name is used as it is, and a value neither a date nor "latest" is an error before CRDS
        # is asked (resolving a date or "latest" is CRDSClient's)
        ctx(c) = (write(joinpath(dir, "ctx.toml"), BASE * "[images.roman]\ncrds_context = \"$c\"\n"); CrowdPhotCLI.roman_loader_settings(load_config(joinpath(dir, "ctx.toml"))))
        @test ctx("roman_0093.pmap")[2]["crds_context"] == "roman_0093.pmap"
        # a context only the server resolves is an error offline, before CRDS is asked
        @test_throws "is resolved by CRDS's server, and CROWDPHOT_OFFLINE forbids contacting it" withenv(() -> ctx("latest"), "CROWDPHOT_OFFLINE" => "1")
        @test_throws "a date such as \"2026-11-30\" (UTC), or \"latest\", not \"newest\"" ctx("newest")
        @test_throws "or \"latest\", not \"2026-13-01\"" ctx("2026-13-01")
    end
end

include(joinpath(@__DIR__, "..", "..", "test", "psf", "stdpsf_file.jl"))      # write_stdpsf_file

# An STDPSF file (oversampling 4) of the Gaussian of σ = 1 px that `synthetic_roman` makes, at 2 x 2 nodes on its
# 1-based pixels 1 and 64.
function synthetic_stdpsf(path; σ = 1.0)
    sub = ((1:10) .- 5.5) ./ 10
    g(y, x) = sum(exp(-((y + a)^2 + (x + b)^2) / (2σ^2)) for a in sub, b in sub) / (100 * 2π * σ^2)
    stamp = [g((i - 51) / 4, (j - 51) / 4) for i in 1:101, j in 1:101]      # 101 x 101 at 4x, as J. Anderson's files: 12.5 px each way
    return write_stdpsf_file(path, fill(stamp, 4), [1.0, 64.0], [1.0, 64.0])
end

@testset "photometry image: a PSF file" begin
    dir = mktempdir()
    # oversampling 4, a real CRDS file's and the STDPSF's, so the CRDS extended PSF can be grafted onto the STDPSF
    stars, epsf = synthetic_roman(dir; oversampling = 4)
    synthetic_roman(dir; band = "F158", name = "r02_wfi02_f158_cal", oversampling = 4)
    mkpath(joinpath(dir, "psfs"))
    stdpsf = synthetic_stdpsf(joinpath(dir, "psfs", "F146_WFI02.fits"))
    stpsf = joinpath(dir, "psfs", "grid.fits")
    CrowdPhot.PSF.write_stpsf(stpsf, CrowdPhot.Roman.crds_gridded_epsf(epsf); border = 4)
    short = joinpath(dir, "psfs", "short.fits")          # the nodes alone, to 3 FWHM: an STPSF grid short of extent
    CrowdPhot.PSF.write_stpsf(short, CrowdPhot.Roman.crds_gridded_epsf(epsf; extended = false); border = 4)
    # each format detected from the content; an L2 image is not an ePSF; a FITS image of no format is an error
    @test CrowdPhotCLI.psf_file_format(stdpsf) == "stdpsf" && CrowdPhotCLI.psf_file_format(stpsf) == "stpsf" && CrowdPhotCLI.psf_file_format(epsf) == "roman"
    FITSIO.FITS(f -> write(f, zeros(Float32, 5, 5)), joinpath(dir, "psfs", "plain.fits"), "w")
    @test_throws "is in no known format" CrowdPhotCLI.psf_file_format(joinpath(dir, "psfs", "plain.fits"))
    asked = []
    with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> (push!(asked, header["ROMAN.META.INSTRUMENT.OPTICAL_ELEMENT"] => reftypes); Dict("apcorr" => APCORR, "epsf" => epsf))) do
        stage = CrowdPhotCLI.STAGES["photometry image"]
        function conf(name, psf; images = "r01_wfi02_f146_cal.asdf\n", run = "run")
            write(joinpath(dir, "images.txt"), images)
            write(joinpath(dir, name), replace(BASE, "run_dir = \"run\"" => "run_dir = \"$run\"") * "[loop]\nmax_iter = 2\n[photometry.image.psf]\n" * psf)
            return load_config(joinpath(dir, name))
        end
        # a path with the image's band and detector: the STDPSF file, with its CRDS ePSF's extended PSF grafted on (extended,
        # the default), and CRDS asked for that ePSF and the encircled energies (apcorr) that calibrate it for total fluxes
        code, text = capture(() -> run_stage(stage, conf("file.toml", "file = \"psfs/{band}_{detector}.fits\"\n")))
        @test code == 0 || (println(text); false)
        @test occursin("PSF F146_WFI02.fits (stdpsf), with the extended PSF of $(basename(epsf)) grafted on to 45.0 px, 4 nodes", text)
        @test asked == ["F146" => ["epsf", "apcorr"]]
        out = joinpath(dir, "run", "photometry", "image", "r01_wfi02_f146_cal")
        cat, _ = read_catalog(joinpath(out, "catalog.parquet"))
        @test length(cat.x) == length(stars) && all(any(abs(cat.y[k] - (y - 1)) < 0.05 && abs(cat.x[k] - (x - 1)) < 0.05 for k in eachindex(cat.x)) for (y, x) in stars)
        rec = TOML.parsefile(joinpath(out, "record.toml"))
        @test rec["psf_start"] == Dict("kind" => "file", "file" => stdpsf, "format" => "stdpsf") && rec["crds"]["apcorr"] == basename(APCORR)
        @test rec["crds"]["epsf"] == basename(epsf)
        @test rec["psf_calibration"]["radius"] ≈ 1.32 && rec["options"]["images.roman"]["total_fluxes"] == true          # 12 px at 0.11", on the sky
        @test haskey(rec["inputs"], "psf file $stdpsf") && !haskey(rec["options"]["photometry.image.psf"], "file")
        # the file's content is an input: changed, the image is stale, and the message names the file
        FITSIO.FITS(stdpsf, "r+") do f
            FITSIO.write_key(f[1], "COMMENT", "changed")
        end
        @test_throws "input psf file $stdpsf: changed" run_stage(stage, conf("file.toml", "file = \"psfs/{band}_{detector}.fits\"\n"))
        # with the calibration and extended off, CRDS is not asked, the file is used as it is, its normalization the fluxes',
        # and the record says so
        empty!(asked)
        code, text = capture(() -> run_stage(stage, conf("raw.toml", "file = \"psfs/{band}_{detector}.fits\"\nextended = false\n[images.roman]\ntotal_fluxes = false\n"; run = "run_raw")))
        @test code == 0 || (println(text); false)
        @test isempty(asked) && occursin("PSF not calibrated ([images.roman].total_fluxes = false)", text) && occursin("PSF F146_WFI02.fits (stdpsf), 4 nodes", text)
        raw = joinpath(dir, "run_raw", "photometry", "image", "r01_wfi02_f146_cal")
        rr = TOML.parsefile(joinpath(raw, "record.toml"))
        @test !haskey(rr, "psf_calibration") && !haskey(rr, "crds") && rr["options"]["images.roman"]["total_fluxes"] == false
        @test startswith(last(read_catalog(joinpath(raw, "catalog.parquet")))["psf_calibration"], "none ([images.roman].total_fluxes = false)")
        empty!(asked)
        # a table by band: an image whose band the table lacks starts from its CRDS ePSF, with a line saying so
        both = "r01_wfi02_f146_cal.asdf\nr02_wfi02_f158_cal.asdf\n"
        code, text = capture(() -> run_stage(stage, conf("table.toml", "file = {F146 = \"psfs/grid.fits\"}\n"; images = both, run = "run_table")))
        @test code == 0 || (println(text); false)
        @test occursin("PSF grid.fits (stpsf)", text) && occursin("band F158 is not in [photometry.image.psf].file: starting from its CRDS ePSF", text)
        # an STPSF grid reaching extent (45 px) is kept as it is, though its CRDS ePSF is read for the wings
        @test !occursin("grafted", text) && asked == ["F146" => ["epsf", "apcorr"], "F158" => ["epsf", "apcorr"]]
        r2 = TOML.parsefile(joinpath(dir, "run_table", "photometry", "image", "r02_wfi02_f158_cal", "record.toml"))
        @test r2["psf_start"]["kind"] == "crds" && !any(startswith("psf file"), keys(r2["inputs"]))
        # an STPSF grid short of it: continued beyond its stamps' edge with the CRDS extended PSF, to extent
        code, text = capture(() -> run_stage(stage, conf("short.toml", "file = \"psfs/short.fits\"\n"; run = "run_short")))
        @test code == 0 || (println(text); false)
        @test occursin("PSF short.fits (stpsf), with the extended PSF of $(basename(epsf)) grafted on to 45.0 px", text)
        n = CrowdPhot.PSF.read_stpsf(joinpath(dir, "run_short", "photometry", "image", "r01_wfi02_f146_cal", "psf.fits"); border = 0).psfs[1]
        @test (size(n.data, 1) - 1) / 2 / 4 >= 45
        # before any work: a band no image is in, a missing file, a placeholder of no meaning, and a format of none
        @test_throws "no image of the run is in band F062 (the run's bands: F146, F158)" run_stage(stage, conf("bad.toml", "file = {F062 = \"psfs/grid.fits\"}\n"; images = both))
        @test_throws "1 file is not found:\n  image r01_wfi02_f146_cal: $(joinpath(dir, "psfs", "r01_wfi02_f146_cal.fits")) (its PSF)" run_stage(stage, conf("bad.toml", "file = \"psfs/{name}.fits\"\n"))
        @test_throws "has {filter}; a path may contain only {name}, {band} and {detector}" run_stage(stage, conf("bad.toml", "file = \"psfs/{filter}.fits\"\n"))
        @test_throws "is in no known format" run_stage(stage, conf("bad.toml", "file = \"psfs/plain.fits\"\n"))
        @test_throws "format must be one of \"stpsf\", \"stdpsf\", \"roman\", not \"fits\"" run_stage(stage, conf("bad.toml", "file = \"psfs/grid.fits\"\nformat = \"fits\"\n"))
        @test !isdir(joinpath(dir, "run", "photometry", "image", "r02_wfi02_f158_cal"))
    end
end

# A synthetic FITS image laid out as HST's: 64 x 64, 9 Gaussian stars of σ = 1 px (as `synthetic_roman`'s), its band,
# times, instrument and detector in the primary header, the science HDU (SCI) with a TAN WCS, BUNIT and INHERIT = T, and
# its errors in ERR.
# `primary`, `sci`: cards added to the primary and SCI headers; `dq`: a DQ extension (int16 zeros), as a WFC3/IR _flt file has.
function synthetic_fits(dir; ny = 64, nx = 64, σ = 1.0, flux = 2000.0, bkg = 10.0, name = "f01_flt", primary = Dict{String, Any}(), sci = Dict{String, Any}(), dq = false)
    stars = [(y, x) for y in (16.3, 32.6, 48.2) for x in (15.7, 31.4, 47.9)]
    sub = ((1:10) .- 5.5) ./ 10
    g(y, x) = sum(exp(-((y + a)^2 + (x + b)^2) / (2σ^2)) for a in sub, b in sub) / (100 * 2π * σ^2)
    model = [sum(flux * g(i - y, j - x) for (y, x) in stars) for i in 1:ny, j in 1:nx]
    err = sqrt.(bkg .+ model)
    data = Float32.(bkg .+ model .+ err .* randn(Random.Xoshiro(2), ny, nx))
    hdr(d) = FITSIO.FITSHeader(collect(keys(d)), collect(values(d)), fill("", length(d)))
    sci_hdr = Dict{String, Any}("CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => 32.5, "CRPIX2" => 32.5, "CRVAL1" => 268.5, "CRVAL2" => -28.6,
                            "CD1_1" => -3e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3e-5, "BUNIT" => "ELECTRONS/S", "INHERIT" => true)
    mkpath(joinpath(dir, "data"))
    path = joinpath(dir, "data", name * ".fits")
    FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, 1); header = hdr(merge(Dict{String, Any}("FILTER" => "F160W", "EXPSTART" => 60000.25, "EXPTIME" => 100.0,
                                                                           "INSTRUME" => "TESTCAM", "DETECTOR" => "D1"), primary)))
        write(f, permutedims(data); header = hdr(merge(sci_hdr, sci)), name = "SCI")
        write(f, permutedims(Float32.(err)); name = "ERR")
        dq && write(f, zeros(Int16, nx, ny); name = "DQ")
    end
    return stars, path
end

@testset "photometry image: generic FITS images" begin
    dir = mktempdir()
    stars, fits = synthetic_fits(dir)
    _, epsf = synthetic_roman(dir)
    mkpath(joinpath(dir, "psfs"))
    stdpsf = synthetic_stdpsf(joinpath(dir, "psfs", "F160W.fits"))
    stpsf = joinpath(dir, "psfs", "grid.fits")
    CrowdPhot.PSF.write_stpsf(stpsf, CrowdPhot.Roman.crds_gridded_epsf(epsf))      # its nodes at the image's 1-based pixels 1 and 64
    asked = []
    with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> (push!(asked, reftypes); Dict("apcorr" => APCORR, "epsf" => epsf))) do
        stage = CrowdPhotCLI.STAGES["photometry image"]
        generic = "[images.generic_fits]\nscience = \"SCI\"\nstart_time_key = \"EXPSTART\"\nexposure_time_key = \"EXPTIME\"\n" *
                  "[images.generic_fits.errors]\nsource = \"map\"\nmap = \"ERR\"\ntype = \"rms\"\n"
        function conf(name, extra; images = "f01_flt.fits\n", run = "run", loader = "auto")
            write(joinpath(dir, "images.txt"), images)
            base = replace(BASE, "run_dir = \"run\"" => "run_dir = \"$run\"", "data_dir = \"data\"" => "data_dir = \"data\"\nloader = \"$loader\"")
            write(joinpath(dir, name), base * "[loop]\nmax_iter = 2\n" * extra)
            return load_config(joinpath(dir, name))
        end
        # a FITS image from an STDPSF file, its band and times inherited from the primary header, its errors from ERR
        psf = "[photometry.image]\nproducts = [\"residual\", \"model\"]\n[photometry.image.psf]\nfile = \"psfs/{band}.fits\"\n"
        code, text = capture(() -> run_stage(stage, conf("fits.toml", generic * psf; loader = "generic_fits")))
        @test code == 0 || (println(text); false)
        @test occursin("F160W, 64 x 64 px; PSF F160W.fits (stdpsf), 4 nodes", text) && isempty(asked)
        out = joinpath(dir, "run", "photometry", "image", "f01_flt")
        cat, meta = read_catalog(joinpath(out, "catalog.parquet"))
        # positions in the FITS WCS's 1-based pixels; magnitudes instrumental, in the image's units
        @test meta["pixel_origin"] == "1" && meta["flux_unit"] == "ELECTRONS/S" && meta["mag_system"] == "instrumental"
        @test length(cat.x) == length(stars) && all(any(abs(cat.y[k] - y) < 0.05 && abs(cat.x[k] - x) < 0.05 for k in eachindex(cat.x)) for (y, x) in stars)
        @test isapprox(abs(parse(Float64, meta["epoch"]) - (60000.25 + 50 / 86400)) * 86400, 0; atol = 1)        # EXPSTART plus half of EXPTIME (UTC)
        rec = TOML.parsefile(joinpath(out, "record.toml"))
        @test rec["psf_start"] == Dict("kind" => "file", "file" => stdpsf, "format" => "stdpsf") && !haskey(rec, "crds")
        @test rec["image"]["loader"] == "generic_fits" && rec["image"]["pixel_origin"] == 1 && isnan(rec["image"]["jy_per_unit"])
        @test rec["options"]["images.generic_fits"]["errors"] == Dict("source" => "map", "map" => "ERR", "type" => "rms") && !haskey(rec["options"], "images.roman")
        # the products: FITS, with the image's WCS, in the catalog's units per pixel; psf.fits at the image's own pixels
        md = CrowdPhot.GenericFITS.load_metadata(fits; science = "SCI")
        for p in ("residual", "model")
            pm = CrowdPhot.GenericFITS.load_metadata(joinpath(out, "$p.fits"))
            @test (pm.ny, pm.nx) == (64, 64) && pm.to_sky(10.0, 20.0) == md.to_sky(10.0, 20.0)
            @test pm.meta["PRODUCT"] == p && pm.meta["BUNIT"] == "ELECTRONS/S/pixel" && pm.meta["PIXORIG"] == 1 && pm.meta["IMAGE"] == "f01_flt"
            @test pm.meta["ORIGIN"] == "CrowdPhot" && pm.meta["CRPHTVER"] == string(pkgversion(CrowdPhot))
        end
        g = CrowdPhot.PSF.read_stpsf(joinpath(out, "psf.fits"))
        @test sort(unique(g.grid_y)) == [1.0, 64.0] && FITSIO.FITS(f -> FITSIO.read_header(f[1])["INSTRUME"], joinpath(out, "psf.fits")) == "TESTCAM"
        # a mixed run: each file to its loader; the Roman image's band is not in the table, so it starts from CRDS
        both = "f01_flt.fits\nr01_wfi02_f146_cal.asdf\n"
        code, text = capture(() -> run_stage(stage, conf("mixed.toml", generic * "[photometry.image.psf]\nfile = {F160W = \"psfs/grid.fits\"}\n"; images = both, run = "run_mixed")))
        @test code == 0 || (println(text); false)
        @test occursin("PSF grid.fits (stpsf)", text) && occursin("band F146 is not in [photometry.image.psf].file: starting from its CRDS ePSF", text) && asked == [["epsf", "apcorr"]]
        rm_ = TOML.parsefile(joinpath(dir, "run_mixed", "photometry", "image", "f01_flt", "record.toml"))
        @test haskey(rm_["options"], "images.roman") && haskey(rm_["options"], "images.generic_fits")
        # a mask file is an input: edited, the image is stale
        FITSIO.FITS(f -> write(f, zeros(Int16, 64, 64)), joinpath(dir, "mask_f01_flt.fits"), "w")
        masked = replace(generic, "[images.generic_fits.errors]" => "bad_pixels = \"mask_{name}.fits\"\n[images.generic_fits.errors]")
        code, text = capture(() -> run_stage(stage, conf("mask.toml", masked * "[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"; run = "run_mask")))
        @test code == 0 || (println(text); false)
        FITSIO.FITS(f -> write(f, ones(Int16, 64, 64)), joinpath(dir, "mask_f01_flt.fits"), "w")
        @test_throws "input bad_pixels file $(joinpath(dir, "mask_f01_flt.fits")): changed" run_stage(stage, conf("mask.toml", masked * "[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"; run = "run_mask"))
        # before any work: a FITS image has no default PSF; its errors' table is required; a missing mask; a source of none
        @test_throws "image f01_flt is a FITS image, which has no default starting PSF: [photometry.image.psf].file or model must give one" run_stage(stage, conf("bad.toml", generic))
        @test_throws "(its band F160W is not in the file table)" run_stage(stage, conf("bad.toml", generic * "[photometry.image.psf]\nfile = {F146 = \"psfs/grid.fits\"}\n"; images = both))
        noerr = "[images.generic_fits]\nscience = \"SCI\"\n[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"
        @test_throws "[images.generic_fits.errors] is required" run_stage(stage, conf("bad.toml", noerr))
        @test_throws "1 file is not found:\n  image f01_flt: $(joinpath(dir, "nomask.fits")) (bad_pixels)" run_stage(stage, conf("bad.toml",
            replace(generic, "[images.generic_fits.errors]" => "bad_pixels = \"nomask.fits\"\n[images.generic_fits.errors]") * "[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"))
        @test_throws "HDU 9 of [images.generic_fits] is not in its file" run_stage(stage, conf("bad.toml", replace(generic, "map = \"ERR\"" => "map = 9") * "[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"))
        # columns: the joint fit's statistics by name (a per-band one as <stat>_<band>), recorded; a change makes the image stale
        withcols(c; run = "run_cols") = conf("cols.toml", generic * "[photometry.image]\ncolumns = $c\n[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"; run)
        code, text = capture(() -> run_stage(stage, withcols("[\"qfit\", \"spread_model_b\", \"compactness_aperture\", \"qfit\"]")))
        @test code == 0 || (println(text); false)
        oc = joinpath(dir, "run_cols", "photometry", "image", "f01_flt")
        cn = propertynames(first(read_catalog(joinpath(oc, "catalog.parquet"))))
        @test all(in(cn), (:qfit_F160W, :spread_model_F160W, :spread_model_err_F160W, :compactness_aperture, :compactness_aperture_err, :spread_model, :chisq_F160W))
        @test !any(in(cn), (:flux_chi2_F160W, :shift_chi2, :qfit_expected_F160W))
        @test TOML.parsefile(joinpath(oc, "record.toml"))["options"]["photometry.image"]["columns"] == ["compactness_aperture", "qfit", "spread_model_b"]
        @test !haskey(rec["options"]["photometry.image"], "columns")         # none asked: none recorded, as before columns existed
        @test_throws r"\[photometry\.image\]\.columns: .*→" run_stage(stage, withcols("[\"qfit\"]"))
        # names the joint fit lacks, or one image cannot have, and an option a statistic needs, before any work
        @test_throws "[photometry.image].columns: unknown columns nope; available: chisq" run_stage(stage, withcols("[\"nope\"]"; run = "run_bad"))
        for (c, why) in (("flux_forced", "each image's own flux"), ("position_steps", "each image's own position step"),
                         ("flux_chi2", "the scatter of a band's images' fluxes, always NaN with one image"),
                         ("shift_chi2", "the scatter of the bands' positions, always NaN with one band"))
            @test_throws "[photometry.image].columns: \"$c\" is not available for one image: $why" run_stage(stage, withcols("[\"$c\"]"; run = "run_bad"))
        end
        @test_throws "[photometry.image].columns: column bkg_shift needs options.background_covariance = true" run_stage(stage, withcols("[\"bkg_shift\"]"; run = "run_bad"))
        # spike_ratio needs an extended PSF, which only the Roman loader has
        @test_throws "image f01_flt: [photometry.image].columns asks for spike_ratio, which needs an extended PSF model; only the Roman loader has one" run_stage(stage,
            withcols("[\"spike_ratio\"]"; run = "run_bad"))
        # epoch: allowed with a warning, the image's on every row; an image without one is an error before any fit
        code, text = capture(() -> run_stage(stage, withcols("[\"epoch\"]"; run = "run_epoch")))
        @test code == 0 && occursin("\"epoch\" writes the image's epoch on every row", text)
        ce, me = read_catalog(joinpath(dir, "run_epoch", "photometry", "image", "f01_flt", "catalog.parquet"))
        @test all(e -> isapprox(e, parse(Float64, me["epoch"]); atol = 1e-9), ce.epoch)
        notime = replace(generic, "start_time_key = \"EXPSTART\"\nexposure_time_key = \"EXPTIME\"\n" => "")
        @test_throws "image f01_flt: [photometry.image].columns asks for \"epoch\", and its file gives no time for it (the time keys of [images.generic_fits])" run_stage(stage,
            conf("ep.toml", notime * "[photometry.image]\ncolumns = [\"epoch\"]\n[photometry.image.psf]\nfile = \"psfs/F160W.fits\"\n"; run = "run_bad"))
        # computed errors use the run-wide [loop.background], recorded with them
        measured = replace(generic, "source = \"map\"\nmap = \"ERR\"\ntype = \"rms\"" => "source = \"measured\"\npoisson = false")
        s, rec = CrowdPhotCLI.generic_loader_settings(conf("bkg.toml", measured * "[loop.background]\nbkg_box_size = 16\n[photometry.image.loop.background]\nbkg_box_size = 32\n"))
        @test s.background.bkg_box_size == (16, 16) && rec["errors"]["background"]["bkg_box_size"] == [16, 16] && rec["errors"]["poisson"] == false
        @test_throws "source must be \"map\", \"measured\" or \"detector\", not \"guess\"" run_stage(stage, conf("bad.toml", replace(generic, "source = \"map\"" => "source = \"guess\"")))
    end
end

@testset "photometry image: WFC3/IR exposures" begin
    dir = mktempdir()
    wfc3 = Dict{String, Any}("TELESCOP" => "HST", "INSTRUME" => "WFC3", "DETECTOR" => "IR", "PHOTFNU" => 1.5e-7, "PHOTFLAM" => 1.9e-20)
    stars, flt = synthetic_fits(dir; name = "i01_flt", primary = wfc3, dq = true)
    mkpath(joinpath(dir, "psfs"))
    synthetic_stdpsf(joinpath(dir, "psfs", "F160W.fits"))
    # CrowdPhot's cache, holding STScI's encircled-energy table (the registry's WFC3IR_EE) but no PSF
    cp(joinpath(@__DIR__, "..", "..", "test", "observatories", "data", "ir_ee_corrections.txt"), joinpath(mkpath(joinpath(dir, "cache", "wfc3ir")), "WFC3IR_EE.txt"))
    stage = CrowdPhotCLI.STAGES["photometry image"]
    function conf(name, extra; run = "run", images = "i01_flt.fits\n")
        write(joinpath(dir, "images.txt"), images)
        write(joinpath(dir, name), replace(BASE, "run_dir = \"run\"" => "run_dir = \"$run\"") * "[loop]\nmax_iter = 2\n" * extra)
        return load_config(joinpath(dir, name))
    end
    @test CrowdPhot.image_loader(flt) === :wfc3ir
    # a pixel area map of 1s the image's size in place of STScI's: its own registry entry, in the cache, the real one restored after
    pam = joinpath(dir, "pam.fits")
    FITSIO.FITS(g -> (write(g, zeros(Float32, 1)); write(g, ones(Float32, 64, 64))), pam, "w")
    cp(pam, joinpath(dir, "cache", "wfc3ir", "WFC3IR_PAM.fits"))
    REG = CrowdPhot.ReferenceData.REGISTRY
    real_pam = REG["WFC3IR_PAM"]
    REG["WFC3IR_PAM"] = CrowdPhot.ReferenceData.DataFile(url = "file://" * pam, sha256 = bytes2hex(open(CrowdPhotCLI.sha256, pam)), filename = "ir_wfc3_map.fits",
                                                         bytes = filesize(pam), description = "", credit = "")
    try
        withenv("CROWDPHOT_CACHE_WRITABLE" => joinpath(dir, "cache"), "CROWDPHOT_CACHE_READONLY" => nothing, "CROWDPHOT_OFFLINE" => "1") do
            # chosen by its content; total fluxes in nJy, Vega magnitudes by STScI's published offset
            code, text = capture(() -> run_stage(stage, conf("w.toml", "[images.wfc3ir]\nmag_system = \"vega\"\n[photometry.image.psf]\nfile = \"psfs/{band}.fits\"\n")))
            @test code == 0 || (println(text); false)
            out = joinpath(dir, "run", "photometry", "image", "i01_flt")
            cat, meta = read_catalog(joinpath(out, "catalog.parquet"))
            rec = TOML.parsefile(joinpath(out, "record.toml"))
            a = rec["psf_calibration"]
            ee = a["encircled_energy"]
            @test occursin("PSF calibrated for total fluxes: each node scaled to $(round(ee; digits = 4)) within $(round(CrowdPhot.WFC3IR.NORM_RADIUS; digits = 4))\" on the sky", text) && a["table"] == "WFC3IR_EE" && a["radius"] ≈ CrowdPhot.WFC3IR.NORM_RADIUS
            @test length(a["node_scale"]) == 4 && !haskey(a, "node_scale_after_refinement")      # no refinement here
            @test meta["pixel_area_map"] == "WFC3IR_PAM" && rec["image"]["pixel_area_map"] == "WFC3IR_PAM" && occursin("WFC3IR_EE", meta["psf_calibration"])
            @test meta["flux_unit"] == "nJy" && meta["mag_system"] == "Vega"
            # psf.fits in the start's normalization (the STDPSF file's own), the calibration undone
            @test sort(sum.(getfield.(CrowdPhot.PSF.read_stpsf(joinpath(out, "psf.fits")).psfs, :data))) ≈
                  sort(sum.(getfield.(CrowdPhot.PSF.read_stdpsf(joinpath(dir, "psfs", "F160W.fits")).psfs, :data))) rtol = 1e-5
            @test parse(Float64, meta["zeropoint"]) ≈ 31.4 - (25.941 - 24.667) && occursin("WFC3IR_ZEROPOINTS_2024", meta["zeropoint_source"])
            @test rec["image"]["loader"] == "wfc3ir" && rec["image"]["jy_per_unit"] == 1.5e-7 && rec["options"]["images.wfc3ir"]["reference_set"] == "wfc3ir_v1"
            # each star's flux: its 2000 e-/s in nJy (PHOTFNU), all within the circle, over the encircled energy there
            r = sort(cat.flux_F160W ./ (2000 * 1.5e-7 * 1e9))
            @test length(r) == length(stars) && isapprox(r[5], 1 / ee; rtol = 0.02)
            # a subarray, 56 x 56 at (8, 4) (y, x) on the 64 x 64 full frame: the PSF file's nodes (full-frame pixels 1 and
            # 64) moved onto it, and psf.fits written back on the full frame's pixels
            synthetic_fits(dir; ny = 56, nx = 56, name = "i02_flt", primary = merge(wfc3, Dict{String, Any}("SUBARRAY" => true, "APERTURE" => "IRSUB256")),
                           sci = Dict{String, Any}("LTV1" => -4.0, "LTV2" => -8.0), dq = true)
            code, text = capture(() -> run_stage(stage, conf("s.toml", "[photometry.image.psf]\nfile = \"psfs/{band}.fits\"\n"; run = "run_s", images = "i02_flt.fits\n")))
            @test code == 0 || (println(text); false)
            out = joinpath(dir, "run_s", "photometry", "image", "i02_flt")
            written = CrowdPhot.PSF.read_stpsf(joinpath(out, "psf.fits"))
            @test sort(unique(written.grid_y)) == [1, 64] && sort(unique(written.grid_x)) == [1, 64]
            cat2, meta2 = read_catalog(joinpath(out, "catalog.parquet"))
            @test TOML.parsefile(joinpath(out, "record.toml"))["image"]["detector_offset"] == [8, 4] && meta2["detector_offset"] == "8 4"
            @test length(cat2.flux_F160W) == length(stars) && isapprox(sort(cat2.flux_F160W ./ (2000 * 1.5e-7 * 1e9))[5], 1 / ee; rtol = 0.02)
            # the default PSF, offline and not cached: the image fails, naming the file
            code, text = capture(() -> run_stage(stage, conf("d.toml", ""; run = "run_d")))
            @test code == 1 && occursin("the reference file STDPSF_WFC3IR_F160W (STDPSF_WFC3IR_F160W.fits) is not in CrowdPhot's cache, and CROWDPHOT_OFFLINE forbids downloading it", text)
        end
    finally
        REG["WFC3IR_PAM"] = real_pam       # restored even when a test throws
    end
    # the options, checked before any work
    s(extra) = CrowdPhotCLI.wfc3ir_loader_settings(conf("e.toml", extra))
    @test s("")[2] == Dict("dq_flags" => ["SOFTERR", "DATALOST", "DETECTORPROB", "SATPIXEL", "BADZERO", "HOTPIX", "UNSTABLE", "BADBIAS"], "mag_system" => "ab", "reference_set" => "wfc3ir_v1", "total_fluxes" => true)
    @test_throws "[images.wfc3ir].dq_flags: unknown flag \"HOT\"" s("[images.wfc3ir]\ndq_flags = [\"HOT\"]\n")
    @test_throws "[images.wfc3ir].mag_system must be \"ab\", \"vega\" or \"st\", not \"johnson\"" s("[images.wfc3ir]\nmag_system = \"johnson\"\n")
    @test_throws "[images.wfc3ir].reference_set: \"wfc3ir_v9\" is not a reference set of the wfc3ir loader" s("[images.wfc3ir]\nreference_set = \"wfc3ir_v9\"\n")
end

@testset "photometry image: model, broaden and bootstrap" begin
    dir = mktempdir()
    # bright stars, for the bootstrap's PSF stars (S/N above its snr_min, 100)
    stars, epsf = synthetic_roman(dir; flux = 2.0e5)
    with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> Dict("apcorr" => APCORR, "epsf" => epsf)) do
        stage = CrowdPhotCLI.STAGES["photometry image"]
        # the PSFs these build reach less than the 12 px a Roman PSF is calibrated within (a 64 x 64 image has no isolated
        # stars for a bootstrap that large), so here the calibration is off, but where it is tested below
        function conf(name, extra; run = "run", calibrate = false)
            write(joinpath(dir, "images.txt"), "r01_wfi02_f146_cal.asdf\n")
            write(joinpath(dir, name), replace(BASE, "run_dir = \"run\"" => "run_dir = \"$run\"") * "[loop]\nmax_iter = 2\n" *
                                       (calibrate ? "" : "[images.roman]\ntotal_fluxes = false\n") * extra)
            return load_config(joinpath(dir, name))
        end
        out(run) = joinpath(dir, run, "photometry", "image", "r01_wfi02_f146_cal")
        # every star found where it is (an analytic start, not refined, may leave a residual at these bright stars' cores
        # that is detected as a source of its own)
        found(cat) = all(any(abs(cat.y[k] - (y - 1)) < 0.05 && abs(cat.x[k] - (x - 1)) < 0.05 for k in eachindex(cat.x)) for (y, x) in stars)
        # an analytic start, tabulated: the stars found, and psf.fits a grid of one node at the image's center
        model = "[photometry.image.psf]\nmodel = {profile = \"CircularGaussianPSF\", fwhm = 2.355, oversampling = 2, size = 4}\n"
        code, text = capture(() -> run_stage(stage, conf("model.toml", model; run = "run_model")))
        @test code == 0 || (println(text); false)
        @test occursin("model CircularGaussianPSF (tabulated at oversampling 2 over 4.0 FWHM), 1 node", text)
        @test found(first(read_catalog(joinpath(out("run_model"), "catalog.parquet"))))
        g = CrowdPhot.PSF.read_stpsf(joinpath(out("run_model"), "psf.fits"); border = 4)
        @test g.grid_y == [32.5] && g.grid_x == [32.5]
        rec = TOML.parsefile(joinpath(out("run_model"), "record.toml"))
        @test rec["psf_start"] == Dict("kind" => "model", "profile" => "CircularGaussianPSF") && !haskey(rec, "crds")
        @test rec["options"]["photometry.image.psf"]["model"] == Dict("profile" => "CircularGaussianPSF", "fwhm" => 2.355, "oversampling" => 2, "size" => 4.0)
        # calibrated, the model must reach 12 px: 4 FWHM reaches 10, an error naming the remedy
        code, text = capture(() -> run_stage(stage, conf("model.toml", model; run = "run_model_cal", calibrate = true)))
        @test (code == 1 && occursin(r"the PSF's stamp reaches 10.0 x 10.0 px \(y x\) from its center, less than the [0-9.]+ x [0-9.]+ px of the 1.32\" circle Roman's WFI's PSFs are calibrated within", text)) ||
              (println(text); false)
        # broaden by band: the image's σ is an input, so a change of its band's σ makes it stale
        code, text = capture(() -> run_stage(stage, conf("broaden.toml", model * "broaden = {F146 = 0.3}\n"; run = "run_broaden")))
        @test code == 0 || (println(text); false)
        @test occursin("broadened by σ = 0.3 x 0.3 px (y x)", text)
        rb = TOML.parsefile(joinpath(out("run_broaden"), "record.toml"))
        @test rb["inputs"]["psf broaden"] == "σy 0.3, σx 0.3" && rb["psf_start"]["broaden"] == [0.3, 0.3] && !haskey(rb["options"]["photometry.image.psf"], "broaden")
        @test_throws "input psf broaden: changed" run_stage(stage, conf("broaden.toml", model * "broaden = {F146 = [0.4, 0.3]}\n"; run = "run_broaden"))
        # the bootstrap from the model, its PSF stars capped by snr_max, with its own render rule and masked fraction; its
        # report in the record
        boot = model * "[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\nsteps = 2\nsnr_max = 1e6\nprior_width = 0.2\n" *
               "max_masked = 0.3\nmodel_rad = \"auto\"\nmodel_rad_nsigma = 0.25\n" *
               "[photometry.image.psf.refine]\nreserve_frac = 0.2\n"
        code, text = capture(() -> run_stage(stage, conf("boot.toml", boot; run = "run_boot")))
        @test code == 0 || (println(text); false)
        @test occursin(r"bootstrap in [0-9.]+ s: \d+ PSF stars", text)
        @test found(first(read_catalog(joinpath(out("run_boot"), "catalog.parquet"))))
        rboot = TOML.parsefile(joinpath(out("run_boot"), "record.toml"))
        @test rboot["bootstrap"]["stars"]["chosen"] >= 2 && rboot["bootstrap"]["oversampling"] == 2 && rboot["bootstrap"]["refine_steps"] >= 1
        # the CRDS ePSF's extended PSF as the bootstrap's wings (extended, the default): its ePSF reaches extent
        @test rboot["bootstrap"]["extent"] == 45 && rboot["options"]["photometry.image.psf"]["extended"] == true
        # extended = false: no wings, the ePSF stops at the bootstrap's half-width; extent recorded as given
        code, text = capture(() -> run_stage(stage, conf("boot_nowings.toml", model * "extended = false\nextent = 30\n" *
                                                         "[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\nsteps = 2\n"; run = "run_boot_nowings")))
        @test code == 0 || (println(text); false)
        r0 = TOML.parsefile(joinpath(out("run_boot_nowings"), "record.toml"))
        @test !haskey(r0["bootstrap"], "extent") && r0["options"]["photometry.image.psf"]["extended"] == false && r0["options"]["photometry.image.psf"]["extent"] == 30
        # the wings' oversampling must be the bootstrap's (the CRDS file's is 2)
        code, text = capture(() -> run_stage(stage, conf("boot_os4.toml", model * "[photometry.image.psf.bootstrap]\noversampling = 4\nsize = 3\nsteps = 2\n";
                                                         run = "run_boot_os4")))
        @test code != 0 && occursin("set [photometry.image.psf.bootstrap].oversampling = 2, or extended = false", text)
        # the bootstrap's constant ePSF, refined in the fit, written at the image's center
        @test CrowdPhot.PSF.read_stpsf(joinpath(out("run_boot"), "psf.fits"); border = 4).grid_y == [32.5]
        @test rboot["options"]["photometry.image.psf"]["bootstrap"] == Dict("oversampling" => 2, "size" => 3, "steps" => 2, "snr_max" => 1.0e6, "prior_width" => 0.2,
                                                                         "max_masked" => 0.3, "model_rad" => "auto", "model_rad_nsigma" => 0.25)
        # before any work: the configuration's errors
        for (extra, msg) in (("[photometry.image.psf]\nmodel = {profile = \"Gauss\", fwhm = 2.0}\n", "[photometry.image.psf.model].profile must be one of"),
                             ("[photometry.image.psf]\nmodel = {profile = \"CircularMoffatPSF\", fwhm = 2.0}\n", "[photometry.image.psf.model].beta is required"),
                             ("[photometry.image.psf.bootstrap]\nsize = 3\n", "[photometry.image.psf.bootstrap].oversampling is required"),
                             ("[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\ngauge = \"moment\"\n", "[photometry.image.psf.bootstrap].gauge: the bootstrap sets it itself"),
                             ("[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\ncheck_constant = true\n", "it needs nodes with more than one node"),
                             ("[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\nsnr_min = 500\nsnr_max = 200\n", "snr_max must be above snr_min"),
                             ("[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\nmodel_rad = \"big\"\n", "model_rad must be \"auto\" or a positive number of native px"),
                             ("[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\nmax_masked = 1.0\n", "max_masked must be in [0, 1)"),
                             ("[photometry.image.psf.bootstrap]\noversampling = 2\nsize = 3\nmodel_rad_nsigma = inf\n", "model_rad_nsigma must be a finite positive number"),
                             ("[photometry.image.psf]\nbroaden = {F062 = 0.2}\n", "[photometry.image.psf].broaden: no image of the run is in band F062"),
                             ("[photometry.image.psf]\nband_limit = -1\n", "band_limit must be a cutoff in cycles per native pixel"),
                             ("[photometry.image.psf]\nextent = -1\n", "[photometry.image.psf].extent must be a positive number of native px"),
                             ("[photometry.image.psf]\nband_limit = \"none\"\n[photometry.image.psf.refine]\nband_prior = true\n", "band_limit = \"none\" turns it off"),
                             ("[photometry.image.psf]\nband_limit = {F158 = 1.0}\n[photometry.image.psf.refine]\nband_prior = true\n", "band_limit gives no cutoff for its band F146"))
            @test_throws msg run_stage(stage, conf("bad.toml", extra; run = "run_bad"))
        end
        # band_limit = "none" turns off Roman's default
        @test CrowdPhotCLI.psf_start_settings(conf("none.toml", "[photometry.image.psf]\nband_limit = \"none\"\n"))[1].band_limit === nothing
    end
end

# A Gaia DR3 catalog of `stars` (1-based (y, x)) at the sky positions `to_sky` gives them corrected by `shift` (px): the
# correction the astrometric fit should find; still stars, with small errors and no correlations.  Written as `query`
# writes Gaia, sorted by source_id (2^35 times the level-12 HEALPix pixel, as Gaia's) in row groups of whole pixels with
# each group's source_id range; with `far`, as many stars again 5 degrees away, in groups of their own.
function synthetic_gaia(path, stars, to_sky; shift = (0.3, -0.2), far = false)
    sky = [to_sky(y + shift[1], x + shift[2]) for (y, x) in stars]
    far && append!(sky, [(ra + 5, dec) for (ra, dec) in sky])
    n = length(sky)
    ids = [Int64(CrowdPhot.Sky.healpix_pixel(12, sind(dec), deg2rad(ra))) << 35 + k for (k, (ra, dec)) in enumerate(sky)]
    o = sortperm(ids)
    d = Dict{String, AbstractVector}(c => zeros(n) for c in GAIA_DR3_COLUMNS)
    d["source_id"] = ids[o]; d["ra"] = first.(sky)[o]; d["dec"] = last.(sky)[o]
    for c in ("ra_error", "dec_error", "parallax_error", "pmra_error", "pmdec_error")
        d[c] = fill(0.05, n)
    end
    d["phot_g_mean_mag"] = fill(15.0, n); d["phot_bp_mean_mag"] = fill(15.3, n); d["phot_rp_mean_mag"] = fill(14.6, n); d["ruwe"] = fill(1.0, n)
    write_catalog(path, [c => d[c] for c in GAIA_DR3_COLUMNS]; row_groups = [g.rows for g in CrowdPhotCLI.gaia_row_groups(d["source_id"])],
                  statistics = ["source_id"])
    return path
end

@testset "photometry image: astrometry" begin
    dir = mktempdir()
    stars, epsf = synthetic_roman(dir)
    write(joinpath(dir, "images.txt"), "r01_wfi02_f146_cal.asdf\n")
    file = joinpath(dir, "data", "r01_wfi02_f146_cal.asdf")
    to_sky = CrowdPhot.load_metadata(file).to_sky
    synthetic_gaia(joinpath(dir, "gaia.parquet"), stars, to_sky)
    # the synthetic stars have S/N about 40, below the default snr_min
    write(joinpath(dir, "run.toml"), BASE * "[loop]\nmax_iter = 3\n[astrometry]\nsnr_min = 20.0\n[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\n")
    with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> Dict("apcorr" => APCORR, "epsf" => epsf)) do
        stage = CrowdPhotCLI.STAGES["photometry image"]
        code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
        @test code == 0 || (println(text); false)
        out = joinpath(dir, "run", "photometry", "image", "r01_wfi02_f146_cal")
        @test isfile(joinpath(out, "astrometry.toml")) && occursin("astrometry in", text)
        # the correction found is the shift the Gaia positions were given, and the catalog's sky is through it
        a = CrowdPhot.Astrometry.read_astrometry(joinpath(out, "astrometry.toml"))
        @test a.image == "r01_wfi02_f146_cal" && a.image_hash == file_hash(file) && a.map.pixel_origin == 0
        @test all(isapprox.(a.map(1000.0, 1000.0), (0.3, -0.2); atol = 0.02))
        cat, meta = read_catalog(joinpath(out, "catalog.parquet"))
        @test meta["sky_map"] == "gaia_dr3"
        corrected = CrowdPhot.Astrometry.corrected_to_sky(a.map, to_sky)
        @test all(isapprox(collect(corrected(cat.y[k] + 1, cat.x[k] + 1)), [cat.ra[k], cat.dec[k]]; atol = 1e-10) for k in eachindex(cat.x))
        rec = TOML.parsefile(joinpath(out, "record.toml"))
        @test rec["astrometry"]["n_matched"] == length(stars) && haskey(rec["options"], "astrometry") && haskey(rec["inputs"], "reference gaia_dr3")
        # nine stars, too few for the pixel-phase test (the error model is held): no correction, and the record and the
        # catalog say why
        ph = rec["astrometry"]["phase"]
        @test ph["applied"] == false && ph["terms"] == 0 && ph["reason"] == "the error model was not fitted (few)" && meta["phase_correction"] == ph["reason"]
        @test rec["options"]["astrometry"]["phase_terms"] == 3 && rec["options"]["astrometry"]["phase_p"] == 0.001
        # only the row groups of the image's area are read: the stars 5 degrees away are not
        synthetic_gaia(joinpath(dir, "gaia.parquet"), stars, to_sky; far = true)
        a = CrowdPhotCLI.astrometry_settings(load_config(joinpath(dir, "run.toml")), "photometry.image")
        g = CrowdPhotCLI.reference_catalog(a, CrowdPhot.load_metadata(file))
        @test length(g.source_id) == length(stars) && all(<(268.6), g.ra)
        # the reference's content is an input: a changed catalog makes the image stale
        synthetic_gaia(joinpath(dir, "gaia.parquet"), stars, to_sky; shift = (0.31, -0.2))
        @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "run.toml")))
        # options: checked in the table that has them; the stage's table can't name a reference; a reference not built yet
        write(joinpath(dir, "bad.toml"), BASE * "[astrometry]\nsnr_minimum = 3.0\n[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\n")
        @test_throws "snr_minimum" run_stage(stage, load_config(joinpath(dir, "bad.toml")))
        write(joinpath(dir, "bad.toml"), BASE * "[photometry.image.astrometry.reference.gaia_dr3]\n[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\n")
        @test_throws "a run has one reference" run_stage(stage, load_config(joinpath(dir, "bad.toml")))
        write(joinpath(dir, "bad.toml"), BASE * "[astrometry.reference.mean]\n")
        @test_throws "is planned, not supported yet" run_stage(stage, load_config(joinpath(dir, "bad.toml")))
        # with query's output as the reference, an error before any work until query has run
        write(joinpath(dir, "q.toml"), replace(BASE, "run_dir = \"run\"" => "run_dir = \"runq\"") * "[astrometry.reference.gaia_dr3]\n")
        @test_throws "run `crowdphot query " run_stage(stage, load_config(joinpath(dir, "q.toml")))
        # the command names the configuration as the current folder reaches it
        @test cd(() -> CrowdPhotCLI.command(load_config(joinpath(dir, "q.toml")), "query"), dir) == "crowdphot query q.toml"
        @test cd(() -> CrowdPhotCLI.command(load_config(joinpath(dir, "q.toml")), "query"), joinpath(dir, "data")) == "crowdphot query ../q.toml"
        mkdir(joinpath(dir, "a b")); cp(joinpath(dir, "q.toml"), joinpath(dir, "a b", "q.toml"))
        @test cd(() -> CrowdPhotCLI.command(load_config(joinpath(dir, "a b", "q.toml")), "query"), dir) == "crowdphot query 'a b/q.toml'"
        # a configuration that is a link is named as the link (its paths are read from the link's folder)
        mkdir(joinpath(dir, "linked")); symlink(joinpath(dir, "q.toml"), joinpath(dir, "linked", "q.toml"))
        @test cd(() -> CrowdPhotCLI.command(load_config(joinpath(dir, "linked", "q.toml")), "query"), dir) == "crowdphot query linked/q.toml"
    end
end

# The pixel (1-based (y, x)) of an image whose map `to_sky` takes it to the sky position `s`, by Newton's method.
function sky_to_pixel(to_sky, s; p = (32.5, 32.5))
    for _ in 1:6
        f(q) = (r = to_sky(q...); [(r[1] - s[1]) * cosd(s[2]), r[2] - s[2]])
        J = hcat((f(p .+ (0.5, 0.0)) .- f(p .- (0.5, 0.0))), (f(p .+ (0.0, 0.5)) .- f(p .- (0.0, 0.5))))
        p = Tuple(collect(p) .- J \ f(p))
    end
    return p
end

@testset "register" begin
    dir = mktempdir()
    names = ["r0$(e)_wfi02_f146_cal" for e in 1:3]
    files = [joinpath(dir, "data", n * ".asdf") for n in names]
    for e in 1:3
        synthetic_roman(dir; name = names[e], seed = e, crval = (268.5 + 2e-4 * (e - 2), -28.6 + 1e-4 * (e - 2)))
    end
    write(joinpath(dir, "images.txt"), join(names .* ".asdf", "\n") * "\n")
    to_sky = [CrowdPhot.load_metadata(f).to_sky for f in files]
    # 300 stars on the sky; each image's WCS is off by its shift δ (the sky at pixel p is the WCS at p + δ), and its map from
    # photometry image has the shift but for 0.05 px
    rng = Random.Xoshiro(7)
    sky = [to_sky[2](4 + 57rand(rng), 4 + 57rand(rng)) for _ in 1:300]
    δ = [(0.3, -0.2), (0.1, 0.25), (-0.2, 0.1)]
    for e in 1:3
        out = joinpath(dir, "run", "photometry", "image", names[e]); mkpath(out)
        p = [sky_to_pixel(to_sky[e], s) .- δ[e] for s in sky]
        p = [q .+ 0.005 .* (randn(rng), randn(rng)) for q in p if 2 < q[1] < 63 && 2 < q[2] < 63]
        m = length(p); f = fill(1e4, m)
        # Roman's catalogs are 0-based
        write_catalog(joinpath(out, "catalog.parquet"), (; x = last.(p) .- 1, y = first.(p) .- 1, x_err = fill(0.005, m), y_err = fill(0.005, m), xy_cov = zeros(m),
                                                          flux_F146 = f, flux_err_F146 = f ./ 200, mag_F146 = fill(20.0, m)); meta = Dict("pixel_origin" => "0"))
        mf = CrowdPhot.Astrometry.map_frame(64, 64, 0)
        map = CrowdPhot.Astrometry.AstrometricMap(; cy = [δ[e][1] + 0.05], cx = [δ[e][2] - 0.05], mf.y0, mf.x0, mf.h, pixel_origin = 0, covariance = zeros(2, 2))
        CrowdPhot.Astrometry.write_astrometry(joinpath(out, "astrometry.toml"), map; image = names[e], image_hash = file_hash(files[e]))
        CrowdPhotCLI.write_record(out, Dict{String, Any}("image" => Dict{String, Any}("name" => names[e]), "inputs" => Dict{String, Any}("image $(names[e])" => file_hash(files[e]))))
    end
    # Gaia lists 80 of the stars, at image 2's truth
    synthetic_gaia(joinpath(dir, "gaia.parquet"), [sky_to_pixel(to_sky[2], s) .- δ[2] for s in sky[1:80]], to_sky[2]; shift = δ[2])
    # the field is 7" across: Gaia's isolation cut at 0.2", not 1"
    toml = BASE * "[astrometry]\nsnr_min = 20.0\n[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\nisolation = 0.2\n"
    write(joinpath(dir, "run.toml"), toml)
    stage = CrowdPhotCLI.STAGES["register"]
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
    @test code == 0 || (println(text); false)
    out = joinpath(dir, "run", "register")
    for e in 1:3
        a = CrowdPhot.Astrometry.read_astrometry(joinpath(out, "astrometry", names[e] * ".toml"))
        @test a.image == names[e] && a.image_hash == file_hash(files[e]) && a.map.pixel_origin == 0
        @test all(isapprox.(a.map(31.5, 31.5), δ[e]; atol = 0.01))
    end
    imgs, _ = read_catalog(joinpath(out, "images.parquet"))
    # the isolation cut (no brighter neighbor within 2 px) leaves about 90 of each image's stars
    @test imgs.image == names && all(imgs.n_det .> 60) && all(imgs.n_ref .> 15) && all(.!imgs.excluded)
    mt, _ = read_catalog(joinpath(out, "matches.parquet"))
    @test Set(mt.image) == Set(names) && count(>(0), unique(mt.ref_id)) > 15
    rec = TOML.parsefile(joinpath(out, "record.toml"))
    @test rec["options"]["astrometry"]["max_order"] == 5 && rec["options"]["register"]["exclude"] == String[]
    @test rec["options"]["register"]["fit_proper_motions"] == true && rec["options"]["register"]["epoch_gap"] == 30.0 && rec["register"]["proper_motions"] == false
    stars, smeta = read_catalog(joinpath(out, "stars.parquet"))
    @test length(stars.star) == rec["register"]["stars"] && all(isnan, stars.pmra) && smeta["proper_motions"] == "false"
    # one epoch: no motions, so no populations (nor memberships)
    @test !isfile(joinpath(out, "populations.parquet")) && !isfile(joinpath(out, "memberships.parquet")) && rec["options"]["register"]["full_memberships"] == false
    @test all(isnan, stars.pmra_data) && all(==(-1), stars.population) && all(>=(0), filter(isfinite, stars.ra_err_frame))
    @test haskey(rec["inputs"], "photometry image $(names[1])") && haskey(rec["inputs"], "reference gaia_dr3") && haskey(rec["inputs"], "image $(names[1])")
    @test rec["register"]["stars"] > 60 && rec["register"]["orders"][names[1]] >= 0
    # finished: skipped; a changed photometry image output makes it stale
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
    @test code == 0 && occursin("already finished", text)
    p1 = joinpath(dir, "run", "photometry", "image", names[1])
    CrowdPhotCLI.write_record(p1, Dict{String, Any}("image" => Dict{String, Any}("name" => names[1]), "note" => "rerun",
                                                    "inputs" => Dict{String, Any}("image $(names[1])" => file_hash(files[1]))))
    @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "run.toml")))
    # a catalog not made from the image file as it is now (or whose record does not say) is an error
    CrowdPhotCLI.write_record(p1, Dict{String, Any}("image" => Dict{String, Any}("name" => names[1]), "inputs" => Dict{String, Any}("image $(names[1])" => "0" ^ 64)))
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml")); mode = :rerun))
    @test code == 1 && occursin("made from another version of its file", text)
    CrowdPhotCLI.write_record(p1, Dict{String, Any}("image" => Dict{String, Any}("name" => names[1])))
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml")); mode = :rerun))
    @test code == 1 && occursin("made from an image file its record does not name", text)
    CrowdPhotCLI.write_record(p1, Dict{String, Any}("image" => Dict{String, Any}("name" => names[1]), "inputs" => Dict{String, Any}("image $(names[1])" => file_hash(files[1]))))
    # exclude: the image is fitted after the solve, against the others; from a file, with comments
    write(joinpath(dir, "ex.txt"), "# out of the solve\n$(names[3])   # a test\n\n")
    write(joinpath(dir, "ex.toml"), toml * "[register]\nexclude = \"ex.txt\"\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "ex.toml")); mode = :rerun))
    @test code == 0 || (println(text); false)
    rec = TOML.parsefile(joinpath(out, "record.toml"))
    @test rec["options"]["register"]["exclude"] == [names[3]] && endswith(rec["register"]["exclude_file"], "ex.txt")
    a = CrowdPhot.Astrometry.read_astrometry(joinpath(out, "astrometry", names[3] * ".toml"))
    @test all(isapprox.(a.map(31.5, 31.5), δ[3]; atol = 0.01))
    imgs, _ = read_catalog(joinpath(out, "images.parquet"))
    @test imgs.excluded == [false, false, true]
    # errors before any work, and a warning for the keys that do not apply
    for (extra, msg) in (("[register]\nexclude = [\"nope\"]\n", "[register].exclude names an image not in [images].list: nope"),
                         ("[register]\nexclude = $(repr(names))\n", "[register].exclude leaves no image in the solve"),
                         ("[register]\ncrossmatch_rad = -1.0\n", "[register]: crossmatch_rad must be positive"),
                         ("[register]\nmax_order = 3\n", "unknown key [register].max_order"),
                         ("[register.astrometry.reference.gaia_dr3]\n", "a run has one reference"))
        write(joinpath(dir, "bad.toml"), toml * extra)
        @test_throws msg run_stage(stage, load_config(joinpath(dir, "bad.toml")))
    end
    write(joinpath(dir, "bad.toml"), BASE)
    @test_throws "register ties the images to the astrometric reference, and the run has none" run_stage(stage, load_config(joinpath(dir, "bad.toml")))
    write(joinpath(dir, "warn.toml"), toml * "[register]\nbackend = \"gpu\"\n")
    @test_logs (:warn, r"\[register\].backend does not apply") match_mode = :any CrowdPhotCLI.register_settings(load_config(joinpath(dir, "warn.toml")))
    # an image not finished in photometry image: named, before any work
    write(joinpath(dir, "images.txt"), join(names .* ".asdf", "\n") * "\nr09_wfi02_f146_cal.asdf\n")
    synthetic_roman(dir; name = "r09_wfi02_f146_cal", seed = 9)
    @test_throws "1 is not: r09_wfi02_f146_cal" run_stage(stage, load_config(joinpath(dir, "run.toml")))
end

@testset "plan" begin
    dir = mktempdir()
    names = ["r0$(e)_wfi02_f146_cal" for e in 1:2]
    epsf = ""
    for e in 1:2
        _, epsf = synthetic_roman(dir; name = names[e], seed = e, crval = (268.5 + 2e-4 * (e - 1), -28.6))
    end
    write(joinpath(dir, "images.txt"), join(names .* ".asdf", "\n") * "\n")
    # no astrometric reference: the files' WCSs, every flux scale 1; the PSF a CRDS file for both, no catalogs needed
    toml = BASE * "[loop]\nmax_iter = 3\n[plan]\npsf = $(repr(epsf))\ndensity = 0.0\n"
    write(joinpath(dir, "run.toml"), toml)
    stage = CrowdPhotCLI.STAGES["plan"]
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
    @test code == 0 || (println(text); false)
    @test occursin("every image's flux scale is 1: the run has no astrometric reference", text)
    out = joinpath(dir, "run", "plan")
    r, i, j = CrowdPhot.Roman.skycell_at(CrowdPhot.load_metadata(joinpath(dir, "data", names[1] * ".asdf")).to_sky(32.5, 32.5)...)
    region, cell = CrowdPhot.Roman.region_name(r), CrowdPhot.Roman.skycell_name(r, i, j)
    @test readdir(out) == sort([region, "run_cells.toml", "record.toml"])
    jf = TOML.parsefile(joinpath(out, "run_cells.toml"))
    @test jf["cells"] == [Dict("number" => 1, "region" => region, "region_cell" => 1, "cell" => cell, "tiles" => 1, "uncovered" => false)]
    p = CrowdPhot.Joint.read_plan(joinpath(out, region))
    @test jf["regions"][region] == p.hash && p.meta["precision"] == "float32"
    # how the plan names things, in no tile's identity hash: the region, the skycells reference, the cells' names
    @test p.info == Dict("region" => region, "skycells" => "roman_wfi_skycells_0002.asdf") && p.cell_names == [cell] && !haskey(p.meta, "region")
    # the frame is the region's, at the images' scale rounded to a whole number of pixels per core, and the core is the cell's
    rec = TOML.parsefile(joinpath(out, "record.toml"))
    k = rec["plan"]["pixels_per_core"]
    @test k == round(Int, 264 / 0.108) && p.frame == CrowdPhot.Roman.skycell_frame(r, k) && p.cells == [CrowdPhot.Roman.skycell_core(r, k, i, j)]
    @test [im.name for im in p.images] == names && all(im -> im.meta["map_source"] == "wcs" && im.meta["flux_scale"] == 1.0 && im.meta["psf"] == epsf, p.images)
    @test p.images[1].meta["image_hash"] == file_hash(joinpath(dir, "data", names[1] * ".asdf")) && !haskey(p.images[1].meta, "map")
    @test rec["plan"]["images"][names[1]]["fraction_inside"] == 1.0 && rec["plan"]["regions"][region]["cells"][cell]["tiles"] == 1
    @test rec["options"]["plan"]["skycells"] == "all" && rec["options"]["plan"]["max_memory"] == Dict("cpu" => "none") && rec["options"]["photometry.joint"]["precision"] == "float32"
    @test haskey(rec["inputs"], "psf $(names[1])") && haskey(rec["inputs"], "image $(names[2])") && !haskey(rec["inputs"], "register images")
    # finished: skipped; the joint fit's options and precision are the plan's, so changing one makes it stale
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "run.toml"))))
    @test code == 0 && occursin("already finished", text)
    write(joinpath(dir, "f64.toml"), toml * "[photometry.joint]\nprecision = \"float64\"\n")
    @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "f64.toml")))
    # so do the loader's options (how a cell's fit loads the pixels) and, for a CRDS ePSF, which of its PSFs is taken; both are in the plan
    @test p.meta["loaders"]["images.roman"]["scale_err"] == true && p.images[1].meta["psf_format"] == "roman" && p.images[1].meta["psf_choice"]["spectral_type"] == "G2V" &&
          p.images[1].meta["psf_choice"]["extended"] == true && p.images[1].meta["psf_choice"]["extent"] == 45
    write(joinpath(dir, "scale.toml"), toml * "[images.roman]\nscale_err = false\n")
    @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "scale.toml")))
    write(joinpath(dir, "a0v.toml"), toml * "[photometry.image.psf]\nspectral_type = \"A0V\"\n")
    @test_throws "stale" run_stage(stage, load_config(joinpath(dir, "a0v.toml")))
    # the density from the images' catalogs (their sources over the area they cover) adds the sources to the estimate
    for (e, nm) in enumerate(names)
        out_e = joinpath(dir, "run", "photometry", "image", nm); mkpath(out_e)
        ts = CrowdPhot.load_metadata(joinpath(dir, "data", nm * ".asdf")).to_sky
        sky = [ts(y, x) for y in 4:6:60, x in 4:6:60]
        write_catalog(joinpath(out_e, "catalog.parquet"), (; ra = first.(vec(sky)), dec = last.(vec(sky))))
    end
    write(joinpath(dir, "cat.toml"), replace(toml, "density = 0.0\n" => ""))
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "cat.toml")); mode = :rerun))
    @test code == 0 || (println(text); false)
    pc = CrowdPhot.Joint.read_plan(joinpath(out, region))
    @test only(pc.tiles).mem_est > only(p.tiles).mem_est && haskey(TOML.parsefile(joinpath(out, "record.toml"))["inputs"], "catalog $(names[1])")
    # named cells: one far away is uncovered (its tile has no image), and one in a region no image comes near has no plan
    # folder but is numbered in run_cells.toml with the others; an area holding the images gives their cell
    far = CrowdPhot.Roman.skycell_name(r, i + 3, j)
    rd_, id_, jd_ = CrowdPhot.Roman.skycell_at(10.0, 60.0); distant = CrowdPhot.Roman.skycell_name(rd_, id_, jd_)
    write(joinpath(dir, "named.toml"), toml * "skycells = [$(repr(far)), $(repr(cell)), $(repr(distant))]\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "named.toml")); mode = :rerun))
    @test code == 0 || (println(text); false)
    rec = TOML.parsefile(joinpath(out, "record.toml"))
    cr = rec["plan"]["regions"][region]["cells"]
    @test cr[far]["uncovered"] && cr[far]["tiles"] == 0 && !cr[cell]["uncovered"] && rec["plan"]["cells"] == 3
    rc = Dict(e["cell"] => e for e in TOML.parsefile(joinpath(out, "run_cells.toml"))["cells"])
    @test sort([e["number"] for e in values(rc)]) == 1:3 && rc[distant]["region"] == CrowdPhot.Roman.region_name(rd_) && rc[distant]["tiles"] == 0 &&
          rc[distant]["uncovered"] && rc[far]["uncovered"] && !rc[cell]["uncovered"]
    @test !isdir(joinpath(out, CrowdPhot.Roman.region_name(rd_))) && rec["plan"]["regions"][CrowdPhot.Roman.region_name(rd_)]["cells"][distant]["uncovered"]
    write(joinpath(dir, "area.toml"), toml * "area = {cone = [268.5, -28.6, 0.2]}\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "area.toml")); mode = :rerun))
    @test code == 0 && collect(keys(TOML.parsefile(joinpath(out, "record.toml"))["plan"]["regions"][region]["cells"])) == [cell]
    # a thin polygon touches every core it crosses (its boundary is sampled every arcsec): from a region's tangent point 700"
    # west, a thousandth of an arcsec high, it crosses cores 0 to 3 (i counts cells west)
    rt = CrowdPhot.Roman.projection_regions()[2992]; a0, d0 = rt.ra_tangent, rt.dec_tangent; w = 700 / 3600 / cosd(d0); h = 0.001 / 3600
    thin = CrowdPhot.Sky.SkyPolygon([a0, a0 - w, a0 - w, a0], [d0, d0, d0 + h, d0 + h])
    @test sort([i for (_, i, _) in CrowdPhotCLI.area_cells(thin)]) == 0:3
    # a cone's boundary every arcsec, also about a pole
    b = CrowdPhotCLI.boundary_points(CrowdPhot.Sky.SkyCone(10.0, -30.0, 1.0), 1.0)
    @test length(b) >= 2π * sind(1) * 206264.8 && all(p -> isapprox(CrowdPhotCLI._separation(p..., 10.0, -30.0), 1.0; atol = 1e-9), b)
    @test length(unique(round.(first.(CrowdPhotCLI.boundary_points(CrowdPhot.Sky.SkyCone(0.0, 90.0, 1.0), 60.0)); digits = 3))) > 100
    # a memory budget: one tile fits a generous one, a budget no split can meet is an error naming the region; a budget per kind.
    # On the CPU the estimate also counts the cell's images, loaded whole (8 bytes per pixel and their PSFs), and an
    # allowance for the process, so a budget below that is an error however the cell is split
    write(joinpath(dir, "mem.toml"), toml * "max_memory = \"6GB\"\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "mem.toml")); mode = :rerun))
    mrec = TOML.parsefile(joinpath(out, "record.toml"))
    @test code == 0 && mrec["options"]["plan"]["max_memory"] == Dict("cpu" => 6e9)
    mc = only(values(mrec["plan"]["regions"][region]["cells"]))
    held = sum(im -> 8 * prod(im.dims), CrowdPhot.Joint.read_plan(joinpath(out, region)).images)
    @test mc["cpu_reserve"] > CrowdPhotCLI.PROCESS_ALLOWANCE + held && only(mc["mem_est"]["cpu"]) > mc["cpu_reserve"]
    write(joinpath(dir, "mem.toml"), toml * "max_memory = \"3GB\"\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "mem.toml")); mode = :rerun))
    @test code == 1 && occursin("plan, region $region: cell 1", text) && occursin("reaches max_memory = 3000000000 bytes on the CPU by itself", text)
    @test CrowdPhotCLI.parse_bytes("22GiB", "x") == 22 * 2.0^30 && CrowdPhotCLI.parse_bytes("1.5 TB", "x") == 1.5e12
    # errors before any work
    for (extra, msg) in (("max_memory = \"16 gigs\"\n", "[plan].max_memory must be a positive number of bytes"),
                         ("max_memory = {gpu = \"20GB\"}\n", "[plan].max_memory has no budget for \"cpu\""),
                         ("skycells = [\"270m27x5y29\"]\n", "[plan].skycells: \"270m27x5y29\" is not a skycell name"),
                         ("skycells = \"some\"\n", "[plan].skycells must be \"all\" or an array"),
                         ("area = {cone = [268.5, -28.6, 1.0]}\nskycells = \"all\"\n", "[plan].skycells and [plan].area make the same choice"),
                         ("exclude = [\"nope\"]\n", "[plan].exclude names an image not in [images].list: nope"),
                         ("exclude = $(repr(names))\n", "[plan].exclude leaves no image"),
                         ("apply_flux_scales = true\n", "[plan].apply_flux_scales = true takes each image's flux scale from register"),
                         ("overlap = -1\n", "[plan].overlap must be \"auto\" or a whole number"),
                         ("area = {cone = [268.5, -28.6, 3000.0]}\n", "[plan].area reaches more than 45 degrees"),
                         ("frame_scale = 0.11\nfoo = 1\n", "unknown key [plan].foo"))
        write(joinpath(dir, "bad.toml"), toml * extra)
        @test_throws msg run_stage(stage, load_config(joinpath(dir, "bad.toml")); mode = :rerun)
    end
    write(joinpath(dir, "warn.toml"), toml * "density_factor = 2.0\n")
    @test_logs (:warn, r"\[plan\].density_factor does not apply") match_mode = :any CrowdPhotCLI.plan_settings(load_config(joinpath(dir, "warn.toml")))
    # a generic image's mask from a file of its own: carried with the image, and its content an input
    gdir = mktempdir(); synthetic_fits(gdir); mask = joinpath(gdir, "mask_f01_flt.fits"); write(mask, "mask v1")
    write(joinpath(gdir, "images.txt"), "f01_flt.fits\n")
    write(joinpath(gdir, "g.toml"), replace(BASE, "data_dir = \"data\"" => "data_dir = \"data\"\nloader = \"generic_fits\"") *
          "[images.generic_fits]\nscience = \"SCI\"\nstart_time_key = \"EXPSTART\"\nexposure_time_key = \"EXPTIME\"\nbad_pixels = \"mask_{name}.fits\"\n" *
          "[images.generic_fits.errors]\nsource = \"map\"\nmap = \"ERR\"\ntype = \"rms\"\n[plan]\npsf = $(repr(epsf))\ndensity = 0.0\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(gdir, "g.toml"))))
    @test code == 0 || (println(text); false)
    gout = joinpath(gdir, "run", "plan")
    gm = only(CrowdPhot.Joint.read_plan(joinpath(gout, only(filter(n -> isdir(joinpath(gout, n)), readdir(gout))))).images).meta
    @test gm["bad_pixels"] == mask && gm["bad_pixels_hash"] == file_hash(mask) && !haskey(gm, "error_map")
    write(mask, "mask v2")
    @test_throws "stale" run_stage(stage, load_config(joinpath(gdir, "g.toml")))
    # spike_ratio needs an extended PSF, which only Roman images have: a run without one stops at plan
    write(joinpath(gdir, "spike.toml"), read(joinpath(gdir, "g.toml"), String) * "[photometry.joint]\ncolumns = [\"spike_ratio\"]\n")
    @test_throws "[photometry.joint].columns asks for spike_ratio, which needs an extended PSF model; only the Roman loader has one" run_stage(stage,
        load_config(joinpath(gdir, "spike.toml")); mode = :rerun)
    # with an astrometric reference, an image without a map (no register, none from photometry image) is an error naming it
    write(joinpath(dir, "ref.toml"), toml * "[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\n")
    @test_throws "image $(names[1]) has no astrometric map" run_stage(stage, load_config(joinpath(dir, "ref.toml")); mode = :rerun)
    # an image in [plan].exclude needs none: it is in no tile, and its footprint comes from its file's WCS
    out = joinpath(dir, "run", "photometry", "image", names[2]); mkpath(out)
    mf = CrowdPhot.Astrometry.map_frame(64, 64, 0)
    CrowdPhot.Astrometry.write_astrometry(joinpath(out, "astrometry.toml"), CrowdPhot.Astrometry.AstrometricMap(; cy = [0.0], cx = [0.0], mf.y0, mf.x0, mf.h,
        pixel_origin = 0, covariance = zeros(2, 2)); image = names[2], image_hash = file_hash(joinpath(dir, "data", "$(names[2]).asdf")))
    write(joinpath(dir, "ex.toml"), replace(toml, "[plan]\n" => "[plan]\nexclude = [$(repr(names[1]))]\n") * "[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\n")
    code, text = capture(() -> run_stage(stage, load_config(joinpath(dir, "ex.toml")); mode = :rerun))
    @test code == 0 || (println(text); false)
    pims = TOML.parsefile(joinpath(dir, "run", "plan", "record.toml"))["plan"]["images"]
    @test pims[names[1]]["map_source"] == "wcs" && pims[names[2]]["map_source"] == "photometry image"
    # and photometry joint finds the plan current: the excluded image's map source is not compared
    joint = CrowdPhotCLI.STAGES["photometry joint"]; jcfg = load_config(joinpath(dir, "ex.toml"))
    jctx() = CrowdPhotCLI.Context(jcfg, joint, CrowdPhotCLI.run_dir(jcfg), first(joint.settings(jcfg)), Dict{String, Any}(), "cpu", "float32", nothing)
    @test !isempty(joint.units(jctx()))
    # but its gaining a map later is a change: its footprint sets the frame's scale
    out = joinpath(dir, "run", "photometry", "image", names[1]); mkpath(out)
    CrowdPhot.Astrometry.write_astrometry(joinpath(out, "astrometry.toml"), CrowdPhot.Astrometry.AstrometricMap(; cy = [0.0], cx = [0.0], mf.y0, mf.x0, mf.h,
        pixel_origin = 0, covariance = zeros(2, 2)); image = names[1], image_hash = file_hash(joinpath(dir, "data", "$(names[1]).asdf")))
    @test_throws "image $(names[1]): the plan used the file's WCS; now it would use photometry image's map" joint.units(jctx())
end

@testset "photometry joint" begin
    dir = mktempdir()
    names = ["r0$(e)_wfi02_f146_cal" for e in 1:2]
    epsf = ""
    for e in 1:2
        _, epsf = synthetic_roman(dir; name = names[e], seed = e, crval = (268.5 + 2e-4 * (e - 1), -28.6))
    end
    write(joinpath(dir, "images.txt"), join(names .* ".asdf", "\n") * "\n")
    # no astrometric reference: the files' WCSs; the PSF a CRDS file for both; a map, a coadd, and the forced fluxes
    toml = BASE * "[loop]\nmax_iter = 2\n[plan]\npsf = $(repr(epsf))\ndensity = 0.0\n" *
           "[photometry.joint]\nproducts = [\"nu\", \"coadd_data\", \"coadd_nimg\"]\ncolumns = [\"flux_forced\"]\n"
    write(joinpath(dir, "run.toml"), toml)
    cfg() = load_config(joinpath(dir, "run.toml"))
    plan, joint = CrowdPhotCLI.STAGES["plan"], CrowdPhotCLI.STAGES["photometry joint"]
    # before plan: an error naming it
    @test_throws "plan has not run" run_stage(joint, cfg())
    code, text = capture(() -> run_stage(plan, cfg()))
    @test code == 0 || (println(text); false)
    region = only(filter(n -> isdir(joinpath(dir, "run", "plan", n)), readdir(joinpath(dir, "run", "plan"))))
    p = CrowdPhot.Joint.read_plan(joinpath(dir, "run", "plan", region))
    t = only(p.tiles)
    with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> Dict("apcorr" => APCORR)) do
        # a run planned before the image index recorded provenance: the cell's record has it all the same
        for n in names
            f = CrowdPhotCLI.image_index_file(joinpath(dir, "run"), n)
            rec = TOML.parsefile(f); delete!(rec, "provenance")
            open(io -> TOML.print(io, rec), f, "w")
        end
        code, text = capture(() -> run_stage(joint, cfg()))
        @test code == 0 || (println(text); false)
        cell = only(p.cell_names)
        out = joinpath(dir, "run", "photometry", "joint", "cells", cell)
        tiles = joinpath(dir, "run", "photometry", "joint", "tiles")
        @test sort(readdir(out)) == ["catalog.parquet", "coadd_F146.fits", "forced.parquet", "maps.fits", "record.toml"]
        # the tile's working files are removed once the cell's outputs are in place
        @test !isdir(joinpath(tiles, t.hash))
        cat, meta = read_catalog(joinpath(out, "catalog.parquet"))
        # each image's nine stars at the same pixels, its WCS 0.72" from the other's: 18 stars on the sky, with magnitudes beside the fluxes
        @test length(cat.u) == 18 && all(in(propertynames(cat)), (:u, :v, :depth, :ra, :dec, :flux_F146, :mag_F146, :mag_err_F146, :chisq_F146))
        @test !hasproperty(cat, :tile) && cat.source_id == 1:18 && all(>(0), cat.depth)
        @test all(isfinite, cat.mag_F146) && cat.mag_F146 ≈ parse(Float64, meta["zeropoint_F146"]) .- 2.5 .* log10.(cat.flux_F146)
        @test meta["cell"] == cell && meta["plan_hash"] == p.hash && meta["region"] == region && meta["bands"] == "F146" &&
              meta["pixel_indices"] == "1-based" && meta["flux_unit_F146"] == "nJy" && meta["mag_system_F146"] == "AB"
        # the sky positions are the frame's at u, v
        @test all(isapprox.(CrowdPhot.Joint.grid_to_world(p.frame, cat.u[1], cat.v[1]), (cat.ra[1], cat.dec[1]); atol = 1e-10))
        F, _ = read_catalog(joinpath(out, "forced.parquet"))
        @test sort(unique(F.image_name)) == names && length(F.source_id) == 36 && sort(unique(F.source_id)) == 1:18
        # the products over the cell's core, with the frame's WCS: K = 2 detection nodes per frame pixel each way
        K = p.options.detection.detection_oversampling
        FITSIO.FITS(joinpath(out, "maps.fits")) do f
            @test FITSIO.read_header(f[1])["EXTNAME"] == "nu" && size(read(f[1])) == K .* length.(reverse(only(p.cells)))
        end
        FITSIO.FITS(joinpath(out, "coadd_F146.fits")) do f
            @test [FITSIO.read_header(h)["EXTNAME"] for h in f] == ["data", "nimg"] && maximum(read(f[2])) == 2
            # each value's unit in its header (the band's flux unit per detection-grid pixel); none for a count
            @test FITSIO.read_header(f["data"])["BUNIT"] == "nJy/pixel" && !haskey(FITSIO.read_header(f["nimg"]), "BUNIT")
        end
        rec = TOML.parsefile(joinpath(out, "record.toml"))
        tr = only(rec["tiles"])
        @test rec["cell"]["number"] == 1 && rec["cell"]["region"] == region && rec["cell"]["plan_hash"] == p.hash && rec["status"] == "finished"
        @test tr["hash"] == t.hash && tr["status"] == "fitted" && !tr["reused"] && sort([c["name"] for c in tr["cutouts"]]) == names && haskey(tr, "memory_estimate")
        @test !haskey(tr, "heap_limit")                                  # no [plan].max_memory: Julia's heap is left unlimited
        @test rec["sources"]["kept"] == 18 && rec["inputs"]["tiles"] == [t.hash] && rec["options"]["photometry.joint"]["format"] == "fits"
        # how each image was made, and the CRDS context and references the fit took for it
        @test sort(collect(keys(rec["image_provenance"]))) == names && all(p -> p["crds_context"] == "roman_0001.pmap", values(rec["image_provenance"]))
        @test rec["crds"] == Dict(n => Dict("context" => "roman_0001.pmap", "context_requested" => "file", "apcorr" => basename(APCORR)) for n in names)
        @test !haskey(tr, "crds")
        # finished: skipped, whichever flag selects it (the cell's number or name); --task over the cells
        for flags in ((;), (; unit = (:cell, "1")), (; unit = (:cell, cell)), (; unit = (:task, "1/1")))
            code, text = capture(() -> run_stage(joint, cfg(); flags...))
            @test code == 0 && occursin("already finished", text)
        end
        # tasks take blocks of consecutive cells: with one cell and two tasks, the first's block is empty
        code, text = capture(() -> run_stage(joint, cfg(); unit = (:task, "1/2")))
        @test code == 0 && occursin("0 of its units", text)
        @test_throws "--cell 2: no cell 2 in this run" run_stage(joint, cfg(); unit = (:cell, "2"))
        @test_throws "--cell \"first\": no cell of that name" run_stage(joint, cfg(); unit = (:cell, "first"))
        # spike_ratio: each Roman image carries its CRDS ePSF's extended PSF (asked of CRDS as its "epsf"), and the catalog the
        # column; the synthetic PSF has no light beyond its table, so no source has any from the spikes
        write(joinpath(dir, "spike.toml"), replace(toml, "run_dir = \"run\"" => "run_dir = \"run_spike\"", "columns = [\"flux_forced\"]" => "columns = [\"spike_ratio\"]"))
        sp = load_config(joinpath(dir, "spike.toml"))
        asked = []
        with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> (push!(asked, reftypes); Dict("apcorr" => APCORR, "epsf" => epsf))) do
            for st in (plan, joint)
                code, text = capture(() -> run_stage(st, sp))
                @test code == 0 || (println(text); false)
            end
        end
        sc_, _ = read_catalog(joinpath(dir, "run_spike", "photometry", "joint", "cells", only(p.cell_names), "catalog.parquet"))
        @test length(sc_.u) == 18 && all(==(0), sc_.spike_ratio) && any(r -> "epsf" in r, asked)
        # which of the CRDS file's PSFs are the wings: the plan's record of [photometry.image.psf]'s choice, an input of it
        ps = CrowdPhot.Joint.read_plan(joinpath(dir, "run_spike", "plan", region))
        @test all(im -> sort(collect(keys(im.meta["wings_choice"]))) == ["ipc", "pixel_integration"], ps.images)
        @test haskey(TOML.parsefile(joinpath(dir, "run_spike", "plan", "record.toml"))["inputs"], "wings choice $(names[1])")
        # a change to that choice makes the plan stale
        write(joinpath(dir, "spike_noipc.toml"), read(joinpath(dir, "spike.toml"), String) * "[photometry.image.psf]\nipc = false\n")
        @test_throws r"the plan is stale.*input wings choice r01_wfi02_f146_cal: changed"s run_stage(joint, load_config(joinpath(dir, "spike_noipc.toml")))
        # extended_orientation: the plan records each image's CRDS ePSF, and the wings' choice carries the entry for that file;
        # an entry naming another file leaves the plan current, one naming the image's makes it stale, and the plan made again records it
        @test all(im -> im.meta["wings_epsf"] == basename(epsf), ps.images)
        spike_eo(f) = (write(joinpath(dir, "spike_eo.toml"), read(joinpath(dir, "spike.toml"), String) * "[photometry.image.psf]\nextended_orientation = {\"$f\" = \"rotated\"}\n");
                       load_config(joinpath(dir, "spike_eo.toml")))
        code, text = capture(() -> run_stage(joint, spike_eo("roman_wfi_epsf_other.asdf")))
        @test code == 0 && occursin("already finished", text) || (println(text); false)
        @test_throws r"the plan is stale.*input wings choice r01_wfi02_f146_cal: changed"s run_stage(joint, spike_eo(basename(epsf)))
        # the plan made again carries the entry, and the cell fits with it; made again without it, it carries none
        with_hook(CrowdPhotCLI.CRDS_REFERENCES, (header; context, reftypes, mode) -> Dict("apcorr" => APCORR, "epsf" => epsf)) do
            for (c, ok) in ((spike_eo(basename(epsf)), true), (sp, false))
                code, text = capture(() -> run_stage(plan, c; mode = :rerun))
                @test code == 0 || (println(text); false)
                @test all(im -> get(im.meta["wings_choice"], "extended_orientation", nothing) == (ok ? "rotated" : nothing),
                          CrowdPhot.Joint.read_plan(joinpath(dir, "run_spike", "plan", region)).images)
                code, text = capture(() -> run_stage(joint, c; mode = :rerun))
                @test code == 0 || (println(text); false)
            end
        end
        # the format is the stage's option: changed, the cell is stale; redone in ASDF, keeping its tile's working files
        write(joinpath(dir, "asdf.toml"), toml * "format = \"asdf\"\nkeep_tiles = true\n")
        @test_throws r"1 finished unit is stale.*format: \"fits\" → \"asdf\""s run_stage(joint, load_config(joinpath(dir, "asdf.toml")))
        # a save an earlier attempt left unfinished (killed while writing) is removed when the cell is fitted again
        abandoned = mkpath(joinpath(tiles, ".$(t.hash).tmp-abandoned"))
        code, text = capture(() -> run_stage(joint, load_config(joinpath(dir, "asdf.toml")); mode = :rerun))
        @test code == 0 || (println(text); false)
        @test !ispath(abandoned)
        @test sort(readdir(out)) == ["catalog.parquet", "coadd_F146.asdf", "forced.parquet", "maps.asdf", "record.toml"]
        @test sort(readdir(joinpath(tiles, t.hash))) == ["catalog.parquet", "coadd_F146.fits", "forced.parquet", "maps.fits", "tile.toml"]
        a = ASDF.load(joinpath(out, "coadd_F146.asdf"); extensions = true)
        w = GWCS.parse_wcs(a["wcs"])
        @test size(a["data"][]) == reverse(K .* length.(only(p.cells)))           # the core, in Python's (row, col) order
        @test a["units"] == Dict("data" => "nJy/pixel")                             # beside the arrays; none for nimg
        @test all(isapprox.(GWCS.pixel_to_world(w, 0, 0), CrowdPhot.Joint.grid_to_world(CrowdPhot.Joint.oversample(p.frame, K), K * (first(only(p.cells)[1]) - 1) + 1,
                                                                                    K * (first(only(p.cells)[2]) - 1) + 1); atol = 1e-10))
        # back to FITS: the kept tile is reused, not fitted again, and the catalog is the same
        write(joinpath(dir, "keep.toml"), toml * "keep_tiles = true\n")
        code, text = capture(() -> run_stage(joint, load_config(joinpath(dir, "keep.toml")); mode = :rerun))
        @test code == 0 && occursin("finished earlier, reused", text) && only(TOML.parsefile(joinpath(out, "record.toml"))["tiles"])["reused"]
        @test isequal(read_catalog(joinpath(out, "catalog.parquet"))[1], cat) && isdir(joinpath(tiles, t.hash))
        # a change to the fit's options makes the plan stale: the stage stops, naming it
        write(joinpath(dir, "more.toml"), replace(toml, "max_iter = 2" => "max_iter = 3"))
        @test_throws r"the plan is stale.*\[loop\]\.max_iter: 2 → 3"s run_stage(joint, load_config(joinpath(dir, "more.toml")))
        # and a CRDS ePSF's choice of its PSFs ([photometry.image.psf], an input of the plan's, not an option)
        write(joinpath(dir, "a0v.toml"), toml * "[photometry.image.psf]\nspectral_type = \"A0V\"\n")
        @test_throws r"the plan is stale.*input psf choice r01_wfi02_f146_cal: changed"s run_stage(joint, load_config(joinpath(dir, "a0v.toml")))
        # and an astrometric reference added since the plan: each image's map would now be photometry image's, not the WCS
        write(joinpath(dir, "ref.toml"), toml * "[astrometry.reference.gaia_dr3]\nfile = \"gaia.parquet\"\n")
        @test_throws r"the plan is stale.*image r01_wfi02_f146_cal: the plan used the file's WCS; now it would use photometry image's map"s run_stage(joint, load_config(joinpath(dir, "ref.toml")))
        # every cell's catalog has the plan's bands' magnitude columns, NaN for a band without data in the cell
        cols, units = CrowdPhotCLI.joint_catalog((; flux_A = [10.0], flux_err_A = [1.0], flux_B = [NaN], flux_err_B = [NaN]), [:A, :B],
                                                 Dict(:A => (; zeropoint = 31.4, flux_unit = "nJy")))
        bycol = Dict(cols)
        @test first.(cols) == ["flux_A", "flux_err_A", "mag_A", "mag_err_A", "flux_B", "flux_err_B", "mag_B", "mag_err_B"]
        @test bycol["mag_A"] ≈ [31.4 - 2.5] && isnan(only(bycol["mag_B"])) && units["flux_A"] == "nJy" && !haskey(units, "flux_B") && units["mag_B"] == "mag"
        # blocks of consecutive cells by number: of 3, task 1 of 2 takes cell 1, task 2 cells 2 and 3; units without a
        # number go by their position
        us = [Unit("a", "/x/a", 1), Unit("b", "/x/b", 2), Unit("c", "/x/c", 3)]
        @test [u.index for u in CrowdPhotCLI._task_units(us, 1, 2)] == [1] && [u.index for u in CrowdPhotCLI._task_units(us, 2, 2)] == [2, 3]
        @test [u.name for u in CrowdPhotCLI._task_units([Unit("a", "/a"), Unit("b", "/b"), Unit("c", "/c")], 2, 2)] == ["b", "c"]
        # so does an image removed from the list since the plan
        write(joinpath(dir, "images.txt"), join(names[1:1] .* ".asdf", "\n") * "\n")
        @test_throws r"the plan is stale.*input image r02_wfi02_f146_cal: changed"s run_stage(joint, cfg())
        write(joinpath(dir, "images.txt"), join(names .* ".asdf", "\n") * "\n")
        # a named cell no image comes near: re-planned, the finished cell keeps its tiles' hashes and is kept, and the
        # distant one gets a folder holding only its record
        rd_, id_, jd_ = CrowdPhot.Roman.skycell_at(10.0, 60.0); distant = CrowdPhot.Roman.skycell_name(rd_, id_, jd_)
        write(joinpath(dir, "named.toml"), replace(toml, "density = 0.0\n" => "density = 0.0\nskycells = [$(repr(cell)), $(repr(distant))]\n"))
        code, text = capture(() -> run_stage(plan, load_config(joinpath(dir, "named.toml")); mode = :rerun))
        @test code == 0 || (println(text); false)
        code, text = capture(() -> run_stage(joint, load_config(joinpath(dir, "named.toml"))))
        @test code == 0 && occursin("1 already finished", text) && occursin("uncovered, no image reaches it", text)
        dd = joinpath(dir, "run", "photometry", "joint", "cells", distant)
        @test readdir(dd) == ["record.toml"] && TOML.parsefile(joinpath(dd, "record.toml"))["status"] == "uncovered"
        # images straddling a cell corner: each cell reads both, and the next cell keeps them rather than loading them
        # again; each star is in exactly one cell's catalog
        cdir = mktempdir()
        r, i, j = CrowdPhot.Roman.skycell_at(268.5, -28.6)
        k = round(Int, 264 / 0.108); fr = CrowdPhot.Roman.skycell_frame(r, k); core = CrowdPhot.Roman.skycell_core(r, k, i, j)
        corner = CrowdPhot.Joint.grid_to_world(fr, first(core[1]) - 0.5, first(core[2]) - 0.5)
        for e in 1:2
            synthetic_roman(cdir; name = names[e], seed = e, crval = (corner[1] + 2e-4 * (e - 1), corner[2]))
        end
        write(joinpath(cdir, "images.txt"), join(names .* ".asdf", "\n") * "\n")
        write(joinpath(cdir, "run.toml"), replace(toml, "products = [\"nu\", \"coadd_data\", \"coadd_nimg\"]\ncolumns = [\"flux_forced\"]\n" => ""))
        code, text = capture(() -> run_stage(plan, load_config(joinpath(cdir, "run.toml"))))
        @test code == 0 || (println(text); false)
        ncells = length(TOML.parsefile(joinpath(cdir, "run", "plan", "run_cells.toml"))["cells"])
        code, text = capture(() -> run_stage(joint, load_config(joinpath(cdir, "run.toml"))))
        @test code == 0 || (println(text); false)
        @test ncells == 4 && occursin("2 images: 0 kept from the last cell, 2 loaded", text) && count("2 images: 2 kept from the last cell, 0 loaded", text) == 3
        cells = readdir(joinpath(cdir, "run", "photometry", "joint", "cells"); join = true)
        cats = [first(read_catalog(joinpath(c, "catalog.parquet"))) for c in cells]
        @test length(cells) == 4 && sum(c -> length(c.u), cats) == 18
        @test all(((c, x),) -> all(q -> CrowdPhot.Roman.skycell_name(CrowdPhot.Roman.skycell_at(q...)...) == basename(c), zip(x.ra, x.dec)), zip(cells, cats))
        # a per-image product is plan's error, before any work
        write(joinpath(dir, "bad.toml"), replace(toml, "products = [\"nu\"," => "products = [\"residual\", \"nu\","))
        @test_throws "[photometry.joint].products: \"residual\" is a per-image product" run_stage(plan, load_config(joinpath(dir, "bad.toml")); mode = :rerun)
    end
end

# The examples' configurations are what users copy: they must stay valid as the stages are built (no data needed).
@testset "photometry joint: Julia's heap limited to [plan].max_memory" begin
    getmax() = ccall(:jl_gc_get_max_memory, UInt64, ())
    old = getmax()
    try
        # the budget of the kind the process runs on, where it is the host's memory: the CPU's, a Metal GPU's
        @test (@test_logs (:info, r"Julia's heap limited to 8.000 GiB \(\[plan\].max_memory's cpu budget\)") CrowdPhotCLI.heap_limit!(:cpu, Dict("cpu" => 8.0 * 2^30); user_set = false)) == UInt64(8) << 30
        @test getmax() == UInt64(8) << 30
        @test CrowdPhotCLI.heap_limit!(:metal, Dict("gpu" => 4.0 * 2^30); user_set = false) == UInt64(4) << 30 && getmax() == UInt64(4) << 30
        # not a CUDA or AMD GPU's (its own memory), nor without a budget, nor over the user's own limit: unchanged
        ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), old)
        for (kind, budgets, user) in ((:cuda, Dict("gpu" => 4.0 * 2^30), false), (:amdgpu, Dict("gpu" => 4.0 * 2^30), false),
                                      (:cpu, Dict("cpu" => Inf), false), (:cpu, Dict("cpu" => 8.0 * 2^30), true))
            @test CrowdPhotCLI.heap_limit!(kind, budgets; user_set = user) === nothing && getmax() == old
        end
    finally
        ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), old)
    end
end

@testset "examples' configurations" begin
    for cfg in (joinpath(@__DIR__, "..", "..", "examples", "roman", "cli", "m13", "config.toml"),)
        code, text = capture(() -> check(cfg))
        @test code == 0 || (println(text); false)
    end
end

@testset "row groups" begin
    ids = sort([Int64(p) << 43 + k for p in (5, 6) for k in 1:7])       # level-8 pixels 5 and 6, 7 sources each
    g = CrowdPhotCLI.gaia_row_groups(ids)
    @test [(x.level, x.pixel, x.rows) for x in g] == [(8, 5, 1:7), (8, 6, 8:14)] && g[1].first == 5 << 43 && g[1].stop == 6 << 43
    # a pixel over the limit is split into its children, recursively, keeping only those with sources
    g = CrowdPhotCLI.gaia_row_groups(ids; max_rows = 3)
    @test all(x -> length(x.rows) <= 3 || x.level == 12, g) && reduce(vcat, collect.(x.rows for x in g)) == 1:14
    @test all(x -> all(i -> x.first <= ids[i] < x.stop, x.rows), g) && issorted([x.first for x in g])
    @test isempty(CrowdPhotCLI.gaia_row_groups(Int64[]))
    @test_throws "sorted by source_id" CrowdPhotCLI.gaia_row_groups(reverse(ids))
end
