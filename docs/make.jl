using CrowdPhot
using CrowdPhot.PSF
using CrowdPhot.Background
using Documenter
# using Documenter.Remotes: GitHub
using DocumenterCitations: CitationBibliography

setup = quote
    using CrowdPhot
    using CrowdPhot.PSF
    using CrowdPhot.Background
end

DocMeta.setdocmeta!(CrowdPhot, :DocTestSetup, setup; recursive = true)

const CI = get(ENV, "CI", "false") == "true"
bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style=:numeric)

makedocs(;
    sitename = "CrowdPhot.jl",
    modules = [CrowdPhot, CrowdPhot.PSF, CrowdPhot.Background, CrowdPhot.Sky],
    format = Documenter.HTML(;
        prettyurls = CI,
        assets = String[],
        size_threshold_warn = 200 * 2^10,         # Documenter's defaults: 100 KiB, 200 KiB, and 500 KiB
        size_threshold = 400 * 2^10,
        search_size_threshold_warn = 2^20,
    ),
    authors = "Chris Garling",
    # repo = GitHub("crowdphot/CrowdPhot.jl"),
    pages = [
        "Home" => "index.md",
        "Installing" => "installing.md",
        "Reference Data" => "reference_data.md",
        "Command-Line Interface" => [
            "Overview" => "cli/index.md",
            "Images" => "cli/images.md",
            "Loaders" => [
                "Overview" => "cli/loaders/index.md",
                "Roman" => "cli/loaders/roman.md",
                "HST WFC3/IR" => "cli/loaders/wfc3ir.md",
                "Generic FITS" => "cli/loaders/generic_fits.md",
            ],
            "PSF files" => "cli/psf_files.md",
            "Astrometry" => "cli/astrometry.md",
            "query" => "cli/query.md",
            "photometry image" => "cli/photometry_image.md",
            "register" => "cli/register.md",
            "plan" => "cli/plan.md",
            "photometry joint" => "cli/photometry_joint.md",
            "How Runs Work" => "cli/runs.md",
        ],
        "Julia API" => [
            "Overview" => "api.md",
            "Pixel Coordinate Conventions" => "pixel_conventions.md",
            "Tutorials" => [
                "HST ACS DRC" => "tutorials/HST-DRC.md",
            ],
            "Background Estimation" => "background.md",
            "Detection" => "detection.md",
            "Centroid Refinement and Morphology" => "morphology.md",
            # "Candidate Selection" => "picking.md",
            "PSFs" => [
                "PSF API" => "psf/psf_api.md",
                "Parametric PSF Models" => "psf/parametric_models.md",
                "Effective PSF Models" => [
                    "ePSF Overview" => "psf/empirical/epsf_overview.md",
                    "ImagePSF" => "psf/empirical/image_psf.md",
                ],
                "Spatially Varying PSF Models" => [
                    "GriddedPSFModel" => "psf/variable/gridded_psf.md",
                ],
                "Picking PSF Stars" => "psf/picking.md",
            ],
            "Photometry" => [
                "PSF Fitting Photometry" => "photometry/psf_fitting.md",
                "Curves of Growth" => "photometry/curve_of_growth.md",
            ],
            "Joint Photometry" => [
                "Overview" => "joint/index.md",
                "PSF Bootstrap" => "joint/bootstrap.md",
                "Joint Output" => "joint/output.md",
            ],
            "Astrometric Correction" => "astrometry.md",
            "Sky Areas and Gaia" => "sky.md",
            "Observatories" => [
                "Roman Tools" => "observatories/roman.md",
            ],
            "Simulation" => "simulation.md",
            "Levenberg-Marquardt Fitter" => "lm_fitter.md",
            "Utilities" => "utilities.md",
        ],
        "Design Notes" => [
            "Reproducibility" => "reproducibility.md",
        ],
        "Index" => "doc_index.md",
        "References" => "refs.md",
        ],
    doctest = true,
    linkcheck = CI,
    warnonly = [:missing_docs, :linkcheck],
    plugins = [bib],
)

deploydocs(;
    repo = "github.com/crowdphot/CrowdPhot.jl.git",
    devbranch = "main",
    push_preview = true,
    versions = ["stable" => "v^", "v#.#"], # Restrict to minor releases
)