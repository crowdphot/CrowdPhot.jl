# [`query`](@id cli_query)

```
crowdphot query <config.toml>
```

Fetches the reference catalog for the run's area from a TAP service and writes it as a Parquet file, the format every
CrowdPhot catalog uses. The catalog is the one the run's reference table names:
[`[astrometry.reference.gaia_dr3]`](@ref cli_reference_gaia) is MAST's copy of Gaia DR3,
which `photometry image` and `register` use as the astrometric reference. `query` is an error in a run without
this table, with another reference, or when the table sets `file`, since then there is nothing to fetch. A Gaia file
made another way works as well, as long as it has the same columns ([below](@ref cli_query_columns)).

The query is one unit. Like every stage it is skipped when finished and checked for staleness
([stale units](@ref cli_stale)): it runs again only when its options, the image list or the loader's settings that
decide the footprints change ([below](@ref cli_query_stale)).

The work is done by CrowdPhot's [`CrowdPhot.Sky.query_gaia_dr3`](@ref) on a [`SkyArea`](@ref CrowdPhot.Sky.SkyArea),
so a script can fetch the same catalog without the command line ([Sky areas and Gaia](@ref sky)).

## What it does

The query works for areas from one image to several degrees across. It splits the area into HEALPix pixels, and
asks the service only for ranges of `source_id`, never for a region: a Gaia `source_id` is
``2^{35}`` times the source's level-12 nested HEALPix index plus a smaller number, so a HEALPix pixel at level ``N``
is exactly the range of `source_id` from ``p \cdot 2^{59 - 2N}`` to ``(p + 1) \cdot 2^{59 - 2N}``, and ranges of the
table's key are fast to count and fetch.

1. **The area.** By default, the union of the images' footprints, each grown by `margin`. A footprint is read from
   the image's WCS without loading its pixels ([below](@ref cli_query_footprints)). Or an explicit cone or polygon
   (`area`).
2. **The pixels.** The nested HEALPix pixels at `level` that hold a point of the area grown by a further 1′, computed
   here, without the service: from the 12 base pixels down, a pixel is kept while its center is within its largest
   radius of the grown area. Pixel numbers that follow one another form one `source_id` range, so the cover becomes
   a short list of runs. The extra 1′ is for sources whose identifier encodes a pixel other than the one their DR3
   position lies in: an identifier was made from an earlier position. Of 29,868 sources in a Galactic bulge field,
   168 lay outside the level-12 pixel their identifier encodes, all within 49″ of its center, inside the pixel's
   radius (54″); with the extra 1′, such a source is fetched wherever it lies in the area.
3. **Count.** Each run's rows per pixel, counted by the service in one grouped query. A pixel holding more than
   the service's limit of rows per query (100,000) is counted again per child at the next level, down to level 12.
   The counts are packed, in order, into ranges of at most 100,000 rows, which together span the run.
4. **Fetch.** Each range's columns, one synchronous query per range, read from the service's VOTable response.
5. **Check.** Each range must return exactly as many rows as it counted, each of them inside the range, and every
   `source_id` must be unique. Any failure is an error, and nothing is written.
6. **Filter** to the area: the pixels cover more than the area, and the sources outside it (farther than `margin`
   from every footprint) are dropped here, by their positions. A source is tested against the footprints near the
   pixel its position lies in, not the one its identifier encodes.
7. **Write** the catalog, sorted by `source_id`, in row groups of whole HEALPix pixels
   ([below](@ref cli_query_rowgroups)), and its record.

Counts and fetches run `concurrency` at a time. A query that fails for a transient reason is tried again, after 2 s,
then 4, 8 and 16 s, before the stage fails. The transient reasons are the connection failing, a timeout, an HTTP 5xx
or 429 response, an error the service reports as a timeout, and a response that is not well-formed XML: a response
cut short would otherwise read as a table with fewer rows. A query the service rejects (an ADQL error, which a bad
`where` gives) fails at once with the service's message. After a failure, no new query starts. Queries are HTTP GET
requests, with the ADQL in the URL. An area with no sources gives an empty catalog, with every column.

This is how MAST's service behaves (measured 2026-11-08 and 2026-11-17): at most 100,000 rows per query; cones of at
most 1° radius; synchronous queries cut off after about 60 s; a query over a region is slow (a count of a 4° × 4°
box near the Galactic Center, 6.4 million sources, took 454 s), while a range of `source_id` is fast (a count of
951,388 rows in 0.5 s, and 65,134 rows of the catalog's columns in 3.1 s); its `QUERY_STATUS` does not mark truncated
results reliably (a complete grouped count ends with `OVERFLOW`), so completeness rests on the counts; and a POST
query on a connection the server had closed failed without being sent again, which GET queries avoid. Four Roman
detectors near the Galactic Center, with the 1′ margin, took 50 level-10 pixels in 16 runs: 193,818 rows fetched in
16 ranges and 56,747 kept, in about a minute.

### [Footprints](@id cli_query_footprints)

An image's footprint is its size and its WCS, read through the run's loader without the pixels: a Roman file's
GWCS from its ASDF tree, a generic image's FITS WCS from the header of its science HDU (`[images.generic].science`,
[Images and loaders](@ref cli_images)). The WCS's world axes must be right ascension and declination, in either
order, in ICRS, or in FK5 at equinox J2000, which differs from ICRS by tens of milliarcseconds (a FITS header's
frame as FITS's rules give it, defaults included: `RADESYS = 'FK5'` alone is J2000, and so is `EQUINOX = 2000`
alone); any other frame (Galactic, FK4, FK5 at another equinox) is an error naming the image. Its outline on the
sky is 9 points along each edge of the image's pixels (their outer edges, half a pixel beyond the edge pixels'
centers), joined by great-circle arcs. Reading a Roman
file's footprint takes about 0.24 s. On Roman files the outline's corners agree with the files' own `s_region` to
0.08″.

## Configuration

The `[query]` table:

```toml
[query]
margin = 1.0                    # arcmin around the images' footprints
```

| Key | Default | Meaning |
|:--|:--|:--|
| `area` | the footprints | `{cone = [ra, dec, radius]}` (deg, deg, arcmin), or `{polygon = [[ra, dec], ...]}` (deg; at least 3 vertices, edges are great-circle arcs, smaller than a hemisphere), instead of the images' footprints |
| `margin` | `1.0` | arcmin added around each footprint; with `area`, it has no effect, and setting it warns |
| `level` | `10` | the HEALPix level of the cover, 0 to 12 (level 10 pixels are about 3.4′ across): a finer level fetches less beyond the area, a coarser one makes fewer queries |
| `where` | none | an extra ADQL condition, for very large or dense areas (below) |
| `concurrency` | `4` | queries run at once |

Of the reference table, this stage reads only its name and whether it sets `file`, and checks its keys, so changing
the table's cuts leaves a finished query as it is. `gaia_dr3` is MAST's Gaia DR3 TAP service
(`https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3`, table `dbo.gaia_source`).

**No cuts at query time.** The query keeps every source in the area. Which Gaia stars are used (`g_max`,
`ruwe_max`, `isolation`) is decided where they are used, in `[astrometry.reference.gaia_dr3]`. The isolation test needs
every neighbor, faint and high-RUWE ones included, so a cut at query time would weaken it without saying so. Keeping
the full catalog also means that changing a cut never needs a new query. `where` (for example
`"phot_g_mean_mag < 21"`) can shrink the result in a very large or dense area; it applies to the counts and the
fetches alike, the record and the file note it, and the isolation test then sees only the sources it kept.

### [When a finished query is stale](@id cli_query_stale)

The options recorded and compared are `level`, `where` (when set), and `margin` or `area`. `concurrency` is not
among them: it changes how fast the catalog comes, not the catalog. With the images' footprints as the area, the
inputs compared are the images' names (as a set; a name is an image's identity in the run,
[Images and loaders](@ref cli_images)) with `[images].instrument` and `[images.generic].science`, the settings that
decide which footprints are read. The images' contents are not read: that would read every image's WCS on every
invocation, a finished one included (about 0.24 s a Roman file). So the same names in another `data_dir`, or an image
rewritten in place with another WCS, leave the query finished; to fetch again, delete `query/gaia_dr3/`. A
reprocessing that refines a WCS moves a footprint by far less than the margin.

**Open:** releases beyond `gaia_dr3`. Gaia DR4 will be added as its own table once its schema is known, including whether its
`source_id` still encodes the HEALPix index (the query above depends on it) and which services host it. A catalog
whose identifiers do not encode HEALPix would need region queries instead (cones of at most 1° at MAST, with
duplicates removed by identifier).

## Outputs

`<run_dir>/query/<catalog>/`, where `<catalog>` is the reference table's name (`gaia_dr3`; a later release, its own
table, writes beside it):

| File | Content |
|:--|:--|
| `catalog.parquet` | the catalog (below) |
| `record.toml` | as every stage's ([rules](@ref cli)), with no backend, plus a `[query]` table (below) |

The record's `[query]` table holds `catalog`, `format_version`, the `service` URL and `table`, `healpix_level`,
`where` (when set), `rows` (the catalog's), `row_groups` (their number), `queried` (when the query started, UTC), the
ADQL of the count and of the fetch with `{first}`, `{stop}` and `{shift}` standing for the numbers, `ranges` (each
range fetched as `[first, stop, rows counted]`, before filtering), and `area`: the cone or polygon, or the `margin`
and each image's outline (`image`, with the vertices' `ra` and `dec`).

`photometry image` and `register` read this file, unless `[astrometry.reference.gaia_dr3].file` names another.

### [`catalog.parquet` for `gaia_dr3`](@id cli_query_columns)

| Column | Type | Unit | |
|:--|:--|:--|:--|
| `source_id` | `Int64` | | Gaia DR3 source identifier |
| `ra`, `dec` | `Float64` | deg | at the catalog's epoch, 2016.0 |
| `parallax` | `Float64` | mas | |
| `pmra`, `pmdec` | `Float64` | mas/yr | `pmra` is ``\mu_\alpha \cos\delta`` |
| `ra_error`, `dec_error`, `parallax_error`, `pmra_error`, `pmdec_error` | `Float32` | mas, mas/yr | `ra_error` is ``\sigma_\alpha \cos\delta`` |
| `ra_dec_corr`, `ra_parallax_corr`, `ra_pmra_corr`, `ra_pmdec_corr`, `dec_parallax_corr`, `dec_pmra_corr`, `dec_pmdec_corr`, `parallax_pmra_corr`, `parallax_pmdec_corr`, `pmra_pmdec_corr` | `Float32` | | the astrometric correlations |
| `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag` | `Float32` | mag | |
| `ruwe` | `Float32` | | |

The types are the service's (`double` and `float` in its VOTable), and so are the units. A value the catalog lacks (a
two-parameter source's parallax and proper motion, say) is `NaN`. The rows are sorted by `source_id`, which is
HEALPix nested order.

### [Reading part of the catalog](@id cli_query_rowgroups)

A catalog of several degrees serves jobs that each need a few arcminutes of it: a `photometry image` job needs only
the Gaia sources in its image's footprint. So the file is split into Parquet row groups, each of whole HEALPix pixels,
which a reader can read alone without the rest of the file (the file's footer locates each one, so this holds on a
shared filesystem or object storage too):

- A row group is one level-8 pixel (about 14′ across) with sources, or, where that pixel holds more than 100,000
  sources, each of its children with sources, split the same way again where one still holds more, down to level 12.
  A 7.5′ image overlaps about four level-8 pixels.
- The file's key-value metadata holds `row_groups`, an index of the groups in order, as JSON: for each, its HEALPix
  `level` and `pixel`, its `source_id` range (`source_id_first`, and `source_id_stop`, the first identifier after
  it) and its `rows`.
- Each row group also carries Parquet statistics (the minimum and maximum) for `source_id`, and for no other column.
- A stage that needs only part of the catalog computes the HEALPix cover of its footprint grown by the same 1′ the
  query adds (the groups follow the pixels the identifiers encode, which can differ from the pixels the DR3 positions
  lie in, [above](@ref cli_query)), reads the row groups whose `source_id` ranges meet the cover's, and keeps the
  rows by position. `register` reads the whole file.

From Python, pyarrow reads one row group with `pyarrow.parquet.ParquetFile(path).read_row_group(i)`, with `i`
(0-based) from the `row_groups` index. pyarrow's `filters` on `source_id` (`pyarrow.parquet.read_table(path,
filters=[("source_id", ">=", lo), ("source_id", "<", hi)])`) always give the right rows. They skip the other row
groups only when the file also records its columns' sort orders, without which pyarrow ignores the minimum and
maximum altogether. Files written with Parquet2 0.2.37 (the newest release) or earlier do not record them, so there
the filters read every row group, and the index is the way to read part of the file.

The file's key-value metadata also holds `catalog`, `format_version`, the `service` and `table`, the `area` (in
words), `healpix_level`, `rows`, `queried`, `where` (when set), and the astropy and pandas keys (`table_meta_yaml`,
with each column's unit as the service gives it, and `PANDAS_ATTRS`), as the photometry catalogs do.

A Gaia file made another way (a query of ESA's archive, say) can be given as `[astrometry.reference.gaia_dr3].file`: a Parquet file with
these columns and units. Without a `row_groups` index, every job reads it whole.
