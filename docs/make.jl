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
        "Getting Started" => [
            "Pixel Coordinate Conventions" => "pixel_conventions.md",
            "Reproducibility" => "reproducibility.md",
        ],
        "Tutorials" => [
            "HST ACS DRC" => "tutorials/HST-DRC.md",
        ],
        "Command-Line Interface" => [
            "Overview" => "cli/index.md",
            "Images and loaders" => "cli/images.md",
            "Astrometry" => "cli/astrometry.md",
            "query" => "cli/query.md",
            "photometry image" => "cli/photometry_image.md",
            "register" => "cli/register.md",
            "plan" => "cli/plan.md",
        ],
        "Joint Photometry" => [
            "Overview" => "joint/index.md",
            "PSF Bootstrap" => "joint/bootstrap.md",
            "Joint Output" => "joint/output.md",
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
        "Observatories" => [
            "Roman" => "observatories/roman.md",
            "Generic FITS" => "observatories/generic_fits.md",
            "Choosing a Loader" => "observatories/loaders.md",
        ],
        "Levenberg-Marquardt Fitter" => "lm_fitter.md",
        "Simulation" => "simulation.md",
        "Sky Areas and Gaia" => "sky.md",
        "Astrometric Correction" => "astrometry.md",
        "Utilities" => "utilities.md",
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