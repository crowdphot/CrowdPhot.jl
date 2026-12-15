"""
    CrowdPhot.Roman

Everything specific to the Nancy Grace Roman Space Telescope.
Includes reading WFI data products, CRDS reference files, and interpreting
data quality flags.
"""
module Roman

using ASDF
using Dates: Dates, DateTime
import Downloads
import MD5
import GWCS
import Logging
using Statistics: median, median!
using StaticArrays: SVector
using StructArrays: StructArray

using ..CrowdPhot: correlate, image_name, _offline, _iso_time, _calendar_mjd, _datetime, _tai_mjd, _tai_to_utc, _calibrate_nodes
import ..CrowdPhot.PSF
using ..CrowdPhot.PSF: ImagePSF, GriddedPSFModel
using ..CrowdPhot.Joint: TanGrid, grid_to_world, world_to_grid
using ..CrowdPhot.Sky: sky_map

export DQ_FLAGS, dq_mask_value, parse_dq_mask, load_l2, load_area, crds_gridded_epsf, crds_extended_epsf, crds_epsf_orientation, is_crds_epsf,
    jansky_per_flux_unit, abvega_offset, ProjectionRegion, projection_regions, projection_region, region_to_world, skycells, region_name,
    skycell_name, parse_skycell, skycell_at, skycell_frame, skycell_core

include("optics.jl")      # first: photom.jl's calibration radius is in its pixel scale
include("dq.jl")
include("io.jl")
include("mast.jl")      # images streamed from MAST: after io.jl, whose loader reads them
include("photom.jl")
include("epsf.jl")
include("skycells.jl")

# The loader API every loader module provides, called qualified (`Roman.load_image`), so not exported.
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :recognizes, :load_image, :load_metadata, :is_mast, :mast_identity, :mast_fetch, :provenance, :mast_head, :mast_url, :mast_metadata_tree, :MAST_LOCATOR, :MAST_PARTS, :MAST_WAIT, :write_image, :band_limit, :encircled_energy, :calibrate_psf, :REFERENCE_BORDER, :DEFAULT_DQ_FLAGS))
end

end # module Roman
