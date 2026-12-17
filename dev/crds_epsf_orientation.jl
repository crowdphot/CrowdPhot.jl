# Maintainer script: check a CRDS delivery of Roman WFI ePSF reference files for arrays stored rotated by 180 degrees
# against the L2 images (issue #68), for the list of such files, CrowdPhot.Roman.ROTATED_EPSFS.  It writes a Markdown
# report; the CRDS ePSF workflow (.github/workflows/CRDSEpsf.yml) runs it when CRDS publishes a new delivery and opens
# an issue with it.
#
#     julia --project=CrowdPhotCLI dev/crds_epsf_orientation.jl                            # the latest context's delivery
#     julia --project=CrowdPhotCLI dev/crds_epsf_orientation.jl roman_wfi_epsf_0006.rmap   # a given one
#     ... --all              every new file of the delivery, not one per band (each file is about 70 MB)
#     ... --out report.md    the report to a file, not stdout
#
# The files of a delivery are those of its rules (.rmap) that the rules it was derived from do not have.  For each file
# checked, the report gives the STPSF version its description states, if any (STPSF before 2.3.1 is rotated:
# spacetelescope/stpsf#196), and how its extended PSF matches its nodes: the correlations of their angular profiles
# between 2 and 4 native px, as stored and rotated by 180 degrees, on the in-focus G2V slice.  A delivery needs a
# look if any file states an STPSF version before 2.3.1, has STPSF nodes of an unstated version (a mutual comparison
# cannot see both arrays rotated), or has an extended PSF that matches its nodes rotated or neither way clearly.
# After checking, put the delivery's rules in dev/crds_epsf_checked.txt, and an affected delivery in ROTATED_EPSFS.
using CRDSClient, CrowdPhot

const RM = CrowdPhot.Roman
const OBS = "roman"
const STPSF_ROTATION_FIX = v"2.3.1"

# The latest context's ePSF rules (load_mapping is CRDSClient's own, not exported)
function latest_epsf_rmap()
    ctx = CRDSClient.resolve_context("latest"; observatory = OBS)
    imap = CRDSClient.load_mapping(OBS, ctx, :auto).imaps["WFI"]
    return ctx, CRDSClient.load_mapping(OBS, imap, :auto).rmaps["EPSF"]
end

# A rules file's (detector, band, file) entries, every file each (detector, band) selects
function rmap_files(rmap)
    CRDSClient.load_mapping(OBS, rmap, :auto)
    text = read(CRDSClient.mapping_path(OBS, rmap), String)
    return [(m[1], m[2], f.match) for m in eachmatch(r"\('(WFI\d+)',\s*'(\w+)'\)\s*:\s*UseAfter\(\{(.*?)\}\)"s, text)
            for f in eachmatch(r"roman_wfi_epsf_\d+\.asdf", m[3])]
end

# A table's angular profile between 2 and 4 native px about the sample c (72 bins, its mean removed); `flip` reads it
# rotated by 180 degrees about c
function ring_profile(A, c, os, flip)
    a = zeros(72); n = zeros(Int, 72); h = 4os
    for j in -h:h, i in -h:h
        2 <= hypot(i, j) / os <= 4 || continue
        b = mod(floor(Int, (atan(i, j) + π) / 2π * 72), 72) + 1
        a[b] += flip ? A[c[1] - i, c[2] - j] : A[c[1] + i, c[2] + j]; n[b] += 1
    end
    v = a ./ max.(n, 1)
    return v .- sum(v) / 72
end

corr(p, q) = (d = sqrt(sum(abs2, p) * sum(abs2, q)); d > 0 ? sum(p .* q) / d : 0.0)

# What a file says about its making and how its extended PSF matches its nodes
function check_file(path)
    afr = RM._roman_tree(RM._load_asdf(path), path)
    meta = afr["meta"]
    # the description, sentence by sentence: STPSF-made nodes say so in a sentence not about the extended PSF
    # ("Simulated point spread functions (PSFs) made using stpsf version 2.0.0"); a version in a sentence about the
    # extended PSF is its own, else the nodes' is
    sentences = split(string(get(meta, "description", "")), r"(?<=\.)\s+")
    vof(t) = (m = match(r"stpsf\s+version\s+v?(\d+\.\d+(?:\.\d+)?)"i, t); m === nothing ? nothing : VersionNumber(m[1]))
    about_ext(t) = occursin(r"extended"i, t)
    ns = findfirst(t -> occursin(r"made using stpsf"i, t) && !about_ext(t), sentences)
    node_version = ns === nothing ? nothing : vof(sentences[ns])
    ev = filter(!isnothing, [vof(t) for t in sentences if about_ext(t)])
    ext_version = isempty(ev) ? node_version : first(ev)
    # the in-focus G2V slice: defocus reshapes the 2-4 px structure (the older files' defocused slices decide unclearly
    # or wrongly), and the spectral type changes the correlations by under 0.03
    dl, sp = meta["defocus"], meta["spectral_type"]
    s = RM._crds_stamps(afr, path; defocus = dl[something(findfirst(==(0), dl), 1)], spectral_type = "G2V" in sp ? "G2V" : first(sp),
                        psf_subtype = "psf", pixel_integration = :exact)
    has_ext = haskey(afr, "extended_psf")
    c_same = c_opp = NaN
    if has_ext
        E = RM._crds_extended(afr, path, "psf", s.os, s.T, :exact)
        mean_node = sum(s.stamps) / length(s.stamps)
        pn = ring_profile(mean_node, (size(mean_node) .+ 1) .÷ 2, s.os, false)
        ce = (size(E) .+ 1) .÷ 2
        c_same, c_opp = corr(pn, ring_profile(E, ce, s.os, false)), corr(pn, ring_profile(E, ce, s.os, true))
    end
    return (; stpsf_nodes = ns !== nothing, node_version, ext_version, has_ext, c_same, c_opp)
end

# The orientation a check implies, and whether it needs a look
function verdict(c)
    byv(v) = v < STPSF_ROTATION_FIX ? :rotated : :stored
    nodes = c.node_version !== nothing ? byv(c.node_version) : c.stpsf_nodes ? :unknown : :stored
    c.has_ext || return (; nodes, extended = :none, look = nodes !== :stored)
    relative = max(c.c_same, c.c_opp) >= 0.5 && abs(c.c_same - c.c_opp) >= 0.3 ? (c.c_same > c.c_opp ? :same : :opposite) : :unclear
    bycomparison = nodes === :unknown || relative === :unclear ? :unclear :
                   relative === :same ? nodes : (nodes === :stored ? :rotated : :stored)
    extended = c.ext_version !== nothing ? byv(c.ext_version) : bycomparison
    disagree = c.ext_version !== nothing && bycomparison !== :unclear && bycomparison !== extended
    return (; nodes, extended, look = nodes !== :stored || extended !== :stored || disagree)
end

function main(args)
    all_files = "--all" in args
    i = findfirst(==("--out"), args); out = i === nothing ? nothing : args[i + 1]
    given = filter(a -> endswith(a, ".rmap"), args)
    ctx, rmap = isempty(given) ? latest_epsf_rmap() : ("(not looked up)", only(given))
    parent = string(get(CRDSClient.load_mapping(OBS, rmap, :auto).header, "derived_from", ""))
    old = endswith(parent, ".rmap") ? Set(last.(rmap_files(parent))) : Set{String}()
    new = sort(unique(filter(e -> !(e[3] in old), rmap_files(rmap))); by = e -> (e[2], e[1]))
    files = unique(e[3] for e in new)
    io = IOBuffer()
    println(io, "## CRDS ePSF delivery $rmap\n")
    println(io, "Context $ctx; derived from $(isempty(parent) ? "nothing" : parent). $(length(files)) new files" *
                (isempty(files) ? "." : ", numbered $(join(extrema(f -> parse(Int, match(r"\d+", f).match), files), " to ")).") * "\n")
    if isempty(files)
        println(io, "Nothing new to check.")
    else
        # one per band (the first detector), or all
        chosen = all_files ? new : [first(filter(e -> e[2] == b, new)) for b in unique(e[2] for e in new)]
        println(io, "| file | detector | band | STPSF version (nodes / extended) | extended vs nodes: as stored / rotated | nodes | extended | look |")
        println(io, "|---|---|---|---|---|---|---|---|")
        looks = 0
        for (det, band, f) in chosen
            path = CRDSClient.fetch_reference(f; observatory = OBS)
            c = check_file(path); v = verdict(c); looks += v.look
            vs = "$(something(c.node_version, c.stpsf_nodes ? "unstated" : "-")) / $(something(c.ext_version, "-"))"
            cs = c.has_ext ? "$(round(c.c_same; digits = 2)) / $(round(c.c_opp; digits = 2))" : "-"
            listed = RM._rotated_epsf(f) !== nothing ? " (listed)" : ""
            println(io, "| $f$listed | $det | $band | $vs | $cs | $(v.nodes) | $(v.extended) | $(v.look ? "**yes**" : "no") |")
        end
        println(io, "\nChecked $(length(chosen)) of the $(length(files)) new files$(all_files ? "" : ", one per band"). ",
                looks == 0 ? "All are as stored: add $rmap to dev/crds_epsf_checked.txt." :
                "$looks need a look: if the delivery is affected, add it to CrowdPhot.Roman.ROTATED_EPSFS " *
                "(src/observatories/roman/epsf.jl); then add $rmap to dev/crds_epsf_checked.txt.")
    end
    report = String(take!(io))
    out === nothing ? print(report) : write(out, report)
    return nothing
end

main(ARGS)
