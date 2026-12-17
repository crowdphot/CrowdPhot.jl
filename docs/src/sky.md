```@meta
CurrentModule = CrowdPhot.Sky
```

# [Sky areas and Gaia](@id sky)

The `CrowdPhot.Sky` submodule holds what [`crowdphot query`](@ref cli_query) is made of, for scripts that fetch a
reference catalog themselves: areas of the sky, the nested HEALPix pixels that cover them, the footprints of images,
Gaia DR3 from a public bucket of Amazon S3 or from a TAP service, and Gaia DR4 from a mirror of its bulk download.

```julia
using CrowdPhot
using CrowdPhot.Sky

fp = CrowdPhot.Roman.load_metadata("r0000101001001001001_0001_wfi02_f146_cal.asdf")
area = SkyArea([footprint_polygon(fp)]; margin = 1 / 60)      # degrees
using Parquet2                                                  # to read the files
gaia = query_gaia_dr4(area; cache = "gaia_dr4_files")           # or Gaia DR3: query_gaia_dr3_s3(area; cache = "gaia_dr3_files")
gaia.columns.source_id, gaia.columns.ra, gaia.units["ra"]
```

## Areas

Positions are degrees (ICRS). A polygon's edges are great-circle arcs, and distances are angles on the sphere, so
an area can be of any size and lie anywhere, across `ra = 0` or over a pole.

```@docs
SkyPolygon
SkyCone
SkyArea
Base.in(::Tuple{Real, Real}, ::SkyArea)
sky_distance
sky_vector
```

## Footprints

An image's footprint is its size and its map from pixels to the sky, `(; ny, nx, to_sky)`, with
`to_sky(y, x) -> (ra, dec)` on 1-based pixels. A loader's `load_metadata` reads it with the rest of the
image's metadata: [`CrowdPhot.Roman.load_metadata`](@ref) a Roman L2 file's, and
[`CrowdPhot.GenericFITS.load_metadata`](@ref) a FITS image's.

```@docs
footprint_polygon
sky_map
sky_errors
```

## HEALPix

Nested pixels, written from the scheme's definition [Gorski2005](@cite), and checked against Healpix.jl.

```@docs
healpix_cover
healpix_center
healpix_pixel
healpix_max_radius
healpix_npix
healpix_ranges
```

## Gaia DR4 from a mirror of its bulk download

```@docs
query_gaia_dr4
GAIA_DR4_FLATIRON
GAIA_DR4_COLUMNS
GAIA_DR4_EPOCH
gaia_dr4_region
gaia_dr4_index
gaia_dr4_files
download_file
```

## Gaia DR3 from Amazon S3

```@docs
query_gaia_dr3_s3
GAIA_DR3_S3
s3_request
```

## Gaia DR3 from a TAP service

```@docs
query_gaia_dr3
GAIA_DR3_MAST
GAIA_DR3_COLUMNS
GAIA_DR3_EPOCH
gaia_at_epoch
gaia_source_range
gaia_pixel
tap_request
read_votable
TAPError
```
