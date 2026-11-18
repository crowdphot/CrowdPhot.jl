```@meta
CurrentModule = CrowdPhot
```

# Utilities

## Total Error

```@docs
calc_total_error
```

## Sigma Clipping

```@docs
sigma_clip
sigma_clip!
```

## Photometric Calibration

Converting a fitted flux to a calibrated magnitude requires scaling the fitted flux
to a physical unit and applying a zero point. Zeropoint application is generic and so
is included here. Scaling the fitted flux to a physical unit requires instrument-specific
information and is implemented in the observatory modules,
for example [`CrowdPhot.Roman.jansky_per_flux_unit`](@ref) for Roman WFI.

```julia
using CrowdPhot: Roman

f = Roman.jansky_per_flux_unit(l2.meta)
ABmag = abmag.(res.phot.flux .* f)
ABmag_err = abmag_err.(res.phot.flux, res.phot.flux_err)
```

Note that `abmag_err` takes the *uncalibrated* flux and its error. The magnitude
error depends only on their ratio, so it is unaffected by the zero point.

```@docs
abmag
abmag_err
```

## [Catalog files](@id catalog_files)

CrowdPhot writes catalogs as Parquet files: flat columns of numbers, booleans and strings, with the catalog's
values (its band, units, calibration, ...) in the file's key-value metadata. Those values and each column's unit
are also written in the form astropy reads on its own (`table_meta_yaml`), so `astropy.table.Table.read(path)`
gives the columns with their units and the values as the table's `meta`; the values alone are also written for
pandas (`PANDAS_ATTRS`), which `pandas.read_parquet(path)` gives as `DataFrame.attrs`.
The writer and reader are CrowdPhot's Parquet2 extension: they need Parquet2.jl loaded.

```julia
using CrowdPhot: write_catalog, read_catalog
import Parquet2

write_catalog("catalog.parquet", ["x" => x, "y" => y, "flux_F158" => flux];
              units = Dict("x" => "pix", "y" => "pix", "flux_F158" => "nJy"), meta = Dict("band" => "F158"))
columns, meta = read_catalog("catalog.parquet")
```

```@docs
CrowdPhot.write_catalog
CrowdPhot.read_catalog
```
