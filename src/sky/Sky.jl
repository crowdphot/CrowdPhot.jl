"""
    CrowdPhot.Sky

Areas of the sky and the catalogs in them: nested HEALPix pixels, polygons and cones and their unions, image
footprints, Gaia DR3 from a TAP service by ranges of `source_id`, and Gaia DR4 from a mirror of its bulk download.
"""
module Sky

import Downloads
import MD5
using ..CrowdPhot: _offline, _put_in_place
import FITSIO
import GWCS
using LinearAlgebra: cross, dot, norm
using StaticArrays: SMatrix, SVector, @SMatrix
using XML: FlatNode, eachelement, tag, string_value

export SkyPolygon, SkyCone, SkyArea, healpix_cover, footprint_polygon, query_gaia_dr3, query_gaia_dr4

include("healpix.jl")
include("regions.jl")
include("footprints.jl")
include("tap.jl")
include("gaia.jl")
include("propagation.jl")

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :healpix_center, :healpix_pixel, :healpix_max_radius, :healpix_npix, :healpix_ranges, :sky_vector, :sky_distance, :sky_map, :sky_errors,
              :TAPError, :tap_request, :read_votable, :GAIA_DR3_MAST, :GAIA_DR3_COLUMNS, :GAIA_DR3_EPOCH, :gaia_source_range, :gaia_source_ranges, :gaia_pixel, :gaia_at_epoch,
              :GAIA_DR4_FLATIRON, :GAIA_DR4_COLUMNS, :GAIA_DR4_EPOCH, :gaia_dr4_region, :gaia_dr4_index, :gaia_dr4_files, :download_file))
end

end
