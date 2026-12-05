# Maintainer script: download reference files and print their entries for src/reference_data.jl (`ReferenceData.REGISTRY`),
# with the SHA-256 and size computed from the bytes, never typed by hand.
#
#     julia --project=test dev/reference_data_entries.jl stdpsf_wfc3ir     # one of the sources below
#     julia --project=test dev/reference_data_entries.jl verify            # check every registered file still matches
#
# Check each printed entry before pasting it in: its name is the file's (the registry may use a clearer one, such as
# WFC3IR_EE for ir_ee_corrections.txt) and its description is what the script could read from the file.
using CrowdPhot, Downloads, SHA

# The sources this script knows: name => (base URL, file names, a function (file name, local path) -> description).
const ANDERSON = "J. Anderson, HST1PASS PSF library (https://www.stsci.edu/~jayander/HST1PASS/)"
function stdpsf_description(instrument, f, path)
    m = CrowdPhot.PSF.read_stdpsf(path)
    ny, nx = length(unique(m.grid_y)), length(unique(m.grid_x))
    return "J. Anderson's $instrument $(match(r"_(F\d+[A-Z]+)", f)[1]) STDPSF, $ny x $nx nodes"
end
const SOURCES = Dict(
    "stdpsf_wfc3ir" => ("https://www.stsci.edu/~jayander/HST1PASS/LIB/PSFs/STDPSFs/WFC3IR/",
                        ["STDPSF_WFC3IR_F098M.fits", "STDPSF_WFC3IR_F105W.fits", "STDPSF_WFC3IR_F110W.fits", "STDPSF_WFC3IR_F125W.fits",
                         "STDPSF_WFC3IR_F127M.fits", "STDPSF_WFC3IR_F139M_1x1.fits", "STDPSF_WFC3IR_F140W.fits", "STDPSF_WFC3IR_F153M.fits",
                         "STDPSF_WFC3IR_F160W.fits"],
                        (f, path) -> stdpsf_description("WFC3/IR", f, path), ANDERSON),
    "ee_wfc3ir" => ("https://www.stsci.edu/files/live/sites/www/files/home/hst/instrumentation/wfc3/data-analysis/photometric-calibration/ir-encircled-energy/_documents/",
                    ["ir_ee_corrections.txt"], (f, path) -> "STScI's WFC3/IR encircled energies, all filters, at radii 0.13\" to 6\"",
                    "STScI, WFC3/IR encircled energy (ISR WFC3-2009-37)"),
    "pam_wfc3ir" => ("https://www.stsci.edu/files/live/sites/www/files/home/hst/instrumentation/wfc3/data-analysis/pixel-area-maps/_documents/",
                     ["ir_wfc3_map.fits"], (f, path) -> "STScI's WFC3/IR pixel area map, for full-frame _flt images",
                     "STScI, WFC3 pixel area maps (ISR WFC3-2010-08)"))

function main(source)
    base, files, describe, credit = SOURCES[source]
    mktempdir() do dir
        for f in files
            path = Downloads.download(base * f, joinpath(dir, f))
            sha = bytes2hex(open(sha256, path))
            name = first(splitext(f))
            println("""    $(repr(name)) => DataFile(url = $(repr(base * f)),
                                    sha256 = $(repr(sha)), filename = $(repr(f)), bytes = $(filesize(path)),
                                    description = $(repr(describe(f, path))), credit = $(repr(credit))),""")
        end
    end
end

# Download every DataFile of the registry and compare its SHA-256 and size with the entry's: each mismatch, and each
# download that fails, is listed, and the script exits with status 1 if there is any.
function verify()
    R = CrowdPhot.ReferenceData.REGISTRY
    names = sort!([n for (n, e) in R if e isa CrowdPhot.ReferenceData.DataFile])
    problems = String[]
    mktempdir() do dir
        for n in names
            e = R[n]
            path = joinpath(dir, n)
            try
                Downloads.download(e.url, path)
            catch err
                push!(problems, "$n: the download failed: $(sprint(showerror, err))")
                continue
            end
            sha, bytes = bytes2hex(open(sha256, path)), filesize(path)
            ok = sha == e.sha256 && bytes == e.bytes
            ok || push!(problems, "$n: sha256 $sha, $bytes bytes; the registry has $(e.sha256), $(e.bytes) bytes")
            println(rpad(n, 32), ok ? "ok" : "DIFFERS")
        end
    end
    isempty(problems) || (println("\n", join(problems, "\n")); exit(1))
    println("all $(length(names)) files match the registry")
end

only(ARGS) == "verify" ? verify() : main(only(ARGS))
