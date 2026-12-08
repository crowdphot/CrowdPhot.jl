# An STDPSF file of `stamps` (in order of y, then x, x fastest) at the 1-based pixel positions `xs` and `ys`, its grid
# keys padded to 10 with 9999 and its node counts written in `keys_case`, as J. Anderson's files are.  Shared by
# CrowdPhot's and CrowdPhotCLI's tests.
function write_stdpsf_file(path, stamps, xs, ys; keys_case = "NXPSFs")
    cube = stack(permutedims.(stamps))                     # FITS's axis 1 is the stamp's x
    names = vcat([keys_case, replace(keys_case, "X" => "Y")], ["IPSFX" * lpad(i, 2, '0') for i in 1:10], ["JPSFY" * lpad(i, 2, '0') for i in 1:10])
    vals = vcat(Any[length(xs), length(ys)], [i <= length(xs) ? xs[i] : 9999 for i in 1:10], [i <= length(ys) ? ys[i] : 9999 for i in 1:10])
    FITSIO.FITS(f -> write(f, Float32.(cube); header = FITSIO.FITSHeader(names, vals, fill("", length(names)))), path, "w")
    return path
end
