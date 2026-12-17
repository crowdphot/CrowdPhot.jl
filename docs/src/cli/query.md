# [`query`](@id cli_query)

```
crowdphot query <config.toml>
```

Fetches the reference catalog for the run's area and writes it as a Parquet file (CrowdPhot's standard catalog
format). The catalog fetched is determined by the name of the configuration's reference table,
`[astrometry.reference.<reference_name>]`:

- [`[astrometry.reference.gaia_dr4]`](@ref cli_reference_gaia_dr4): Gaia DR4, read from a mirror of the release's
  bulk download, the Flatiron Institute's by default ([Gaia DR4](@ref cli_query_dr4));
- [`[astrometry.reference.gaia_dr3]`](@ref cli_reference_gaia): Gaia DR3, queried from MAST's TAP service.

`photometry image` and `register` use the catalog saved by the `query` step for their astrometric registrations.
Using `query` is an error in a run without one of these tables, with another reference
(`[astrometry.reference.catalog]`, `[astrometry.reference.mean]` or `[astrometry.reference.image]`), or when the
table sets `file`, since then there is nothing to fetch. A Gaia file made another way works as well, as long as it has the same columns
([below](@ref cli_query_columns)).

The query is a single unit (it takes no `--image` or `--cell`), and like every stage it is skipped when
finished and checked for staleness ([stale units](@ref cli_stale)): it runs again only when its options, the image
list, or the loader's settings that decide the footprints change ([below](@ref cli_query_stale)). It will *not* run
again if the images' WCSs change, or other files replace them under the same names; to rerun in this situation,
delete `query/gaia_dr4/` (or `query/gaia_dr3/`).

The work is done by CrowdPhot's [`CrowdPhot.Sky.query_gaia_dr4`](@ref) or [`CrowdPhot.Sky.query_gaia_dr3`](@ref) on a
[`SkyArea`](@ref CrowdPhot.Sky.SkyArea), so a script can fetch the same catalog without the command line
([Sky areas and Gaia](@ref sky)). The rest of this page describes DR3's TAP query, then what differs for DR4.

## Overview

`query` fetches every Gaia source within `margin` arcminutes of the images' footprints, or inside an explicit `area`.
It reads each footprint from the image's WCS, without loading the pixels, and covers the footprints, grown by the
margin, with [HEALPix](@ref sky) pixels at `level`. The sources of a pixel are a range of Gaia's `source_id`, which the
service counts and returns quickly, so the query counts the sources in each range, fetches them, `concurrency` queries
at a time, and checks that each query returned every source it counted. A finer `level` fits the pixels more closely
to the area, so less is fetched beyond it, at the cost of more queries. The sources farther than the margin from
every footprint are then dropped, and the catalog is written sorted by `source_id`, in row groups of whole HEALPix
pixels that a later stage can read on their own. `where`, an ADQL condition, limits what is counted and fetched, for
very large or dense areas. Additional details on the steps, with what the service does and how long it takes, are under
[How it works](@ref cli_query_steps).

## Configuration

The `[query]` table, with every key at its default and the optional ones commented out:

```toml
[query]            # optional: every key has a default, and the table can be left out
margin = 1.0       # arcmin around each image's footprint
level = 10         # HEALPix level of the pixels that cover the area, 0 to 12
concurrency = 4    # queries run at once
# where = "phot_g_mean_mag < 21"      # only for very large or dense areas: limits what is fetched
# with area, the footprints are not used, and margin has no effect
# area = {cone = [268.6, -28.6, 10.0]}                                   # ra, dec (deg), radius (arcmin)
# area = {polygon = [[268.5, -28.7], [268.7, -28.7], [268.7, -28.5]]}    # vertices (deg)
```

| Key | Type and unit | Default | Meaning |
|:--|:--|:--|:--|
| `area` | inline table: `{cone = [ra, dec, radius]}` or `{polygon = [[ra, dec], ...]}` | the images' footprints | the area to query instead of the footprints. A cone's `ra` and `dec` (its center) are in degrees and its `radius` in arcminutes. A polygon's vertices are `[ra, dec]` pairs in degrees, at least 3, in order (either way round); its edges are great-circle arcs, and it must be smaller than a hemisphere. Positions are ICRS. The area is not grown by `margin` |
| `margin` | number, arcmin, 0 or more | `1.0` | the distance around each footprint within which every Gaia source is fetched and kept ([steps 1, 2 and 6](@ref cli_query_steps)); with `area`, it has no effect, and setting it warns |
| `level` | integer, 0 to 12 | `10` | the HEALPix level of the pixels that cover the area. At level ``N`` the sky is split into ``12 \cdot 4^N`` pixels of equal area, about ``58.6° / 2^N`` across: level 8 pixels are about 14′, level 10 about 3.4′, level 12 about 0.86′ (HEALPix's nested scheme [Gorski2005](@cite); [Sky areas and Gaia](@ref sky)). A finer level fetches less beyond the area, a coarser one makes fewer queries. 12 is the finest, as Gaia's `source_id` encodes level-12 pixels |
| `where` | string, an ADQL condition | none | added to every count and fetch with `AND`, on the columns of the service's table (`"phot_g_mean_mag < 21"`), for very large or dense areas ([below](@ref cli_query_cuts)) |
| `concurrency` | integer, 1 or more | `4` (DR3), `2` (DR4) | the number of queries (DR4: downloads) run at once |
| `cache` | string, a folder | `<run_dir>/query/cache/gaia_dr4` | DR4 only: where the mirror's files are kept, relative to the configuration file. A folder shared by several runs downloads each file once |

Of the reference table, this stage reads only its name and whether it sets `file`, and checks its keys, so changing
the table's cuts leaves a finished query as it is. `gaia_dr3` is MAST's Gaia DR3 TAP service
(`https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3`, table `dbo.gaia_source`).

### [No cuts at query time](@id cli_query_cuts)

The query keeps every source in the area. Which Gaia stars are used (`g_max`, `ruwe_max`, `isolation`) is decided
where they are used, in the reference table. The isolation test needs every neighbor, faint and
high-RUWE ones included, so a cut at query time would weaken it without saying so. Keeping the full catalog also means
that changing a cut never needs a new query. `where` (for example `"phot_g_mean_mag < 21"`) can shrink the result in a
very large or dense area; it applies to the counts and the fetches alike, the record and the file note it, and the
isolation test then sees only the sources it kept.

### [When a finished query is stale](@id cli_query_stale)

The options recorded and compared are `level`, `where` (when set), and `margin` or `area`. `concurrency` and `cache`
are not among them: they change how fast the catalog comes, not the catalog. With the images' footprints as the area, the
inputs compared are the images' names (as a set; a name is an image's identity in the run,
[Images](@ref cli_images)) with `[images].loader` and `[images.generic_fits].science`, the settings that
decide which footprints are read. The images' contents are not read, since that would read every image's WCS on every
invocation, a finished one included (about 0.24 s a Roman file). So the same names in another `data_dir`, or an image
rewritten in place with another WCS, leave the query finished; to fetch again, delete `query/gaia_dr3/`.

## Outputs

`<run_dir>/query/<catalog>/`, where `<catalog>` is the reference table's name (`gaia_dr4` or `gaia_dr3`):

| File | Content |
|:--|:--|
| `catalog.parquet` | the catalog (below) |
| `record.toml` | as every stage's ([How Runs Work](@ref cli_runs)), with no backend, plus a `[query]` table (below) |

The record's `[query]` table:

| Key | Type | Meaning |
|:--|:--|:--|
| `catalog` | string | the reference's name, `"gaia_dr3"` |
| `format_version` | integer | the catalog format's version (1) |
| `service` | string | the TAP service's base URL |
| `table` | string | the table queried there (`dbo.gaia_source`) |
| `healpix_level` | integer | `level` |
| `where` | string | the extra ADQL condition, only when set |
| `area` | table | the configured `cone` or `polygon`; or `margin` (arcmin) and `footprints`, an array of tables each holding `image` (its name) and `ra` and `dec` (its outline's vertices, deg) |
| `ranges` | array of `[integer, integer, integer]` | each range fetched: its first `source_id`, the `source_id` after its last, and the rows counted (before [step 6](@ref cli_query_steps)) |
| `adql` | table | `count` and `fetch`: the ADQL of each, with `{first}`, `{stop}` and `{shift}` standing for the numbers |
| `rows` | integer | the catalog's rows |
| `row_groups` | integer | the number of row groups ([below](@ref cli_query_rowgroups)) |
| `queried` | string | when the query started (ISO 8601, UTC) |

`photometry image` and `register` read this file, unless the reference table's `file` names another.

### [`catalog.parquet` for `gaia_dr3` and `gaia_dr4`](@id cli_query_columns)

DR4's catalog has DR3's columns (DR4's `gaia_source` has them all, under the same names), at DR4's epoch, 2017.5,
every float as `Float64`, and one more column, `unreliable_astrometry` (`Bool`; null in DR4 is written `false`, as it
is null only where `ruwe` is, below). DR3's:

| Column | Type | Unit | |
|:--|:--|:--|:--|
| `source_id` | `Int64` | | Gaia DR3 source identifier |
| `ra`, `dec` | `Float64` | deg | at the catalog's epoch, 2016.0 |
| `parallax` | `Float64` | mas | |
| `pmra`, `pmdec` | `Float64` | mas/yr | `pmra` is ``\mu_\alpha \cos\delta`` |
| `ra_error`, `dec_error`, `parallax_error`, `pmra_error`, `pmdec_error` | `Float32` | mas, mas/yr | `ra_error` is ``\sigma_\alpha \cos\delta`` |
| `ra_dec_corr`, `ra_parallax_corr`, `ra_pmra_corr`, `ra_pmdec_corr`, `dec_parallax_corr`, `dec_pmra_corr`, `dec_pmdec_corr`, `parallax_pmra_corr`, `parallax_pmdec_corr`, `pmra_pmdec_corr` | `Float32` | | the astrometric correlations |
| `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag` | `Float32` | mag | |
| `ruwe` | `Float32` | | the renormalized unit weight error |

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
  lie in, [How it works](@ref cli_query_steps)), reads the row groups whose `source_id` ranges meet the cover's, and
  keeps the rows by position. `register` reads the whole file.

From Python, pyarrow reads one row group with `pyarrow.parquet.ParquetFile(path).read_row_group(i)`, with `i`
(0-based) from the `row_groups` index. pyarrow's `filters` on `source_id` (`pyarrow.parquet.read_table(path,
filters=[("source_id", ">=", lo), ("source_id", "<", hi)])`) always give the right rows. They skip the other row
groups only when the file also records its columns' sort orders, without which pyarrow ignores the minimum and
maximum altogether. Files written with Parquet2 0.2.37 (the newest release) or earlier do not record them, so there
the filters read every row group, and the index is the way to read part of the file.

The file's key-value metadata, whose values are all strings, as Parquet's are:

| Key | Meaning |
|:--|:--|
| `catalog` | the reference's name, `gaia_dr3`. A catalog given to another release's reference is an error |
| `epoch` | the Julian year (TCB) of the positions, `2016.0` |
| `format_version` | the catalog format's version, `1` |
| `service` | the TAP service's base URL |
| `table` | the table queried there |
| `area` | the area, in words (`the footprints of 4 images, grown by 1.0 arcmin`) |
| `healpix_level` | `level` |
| `where` | the extra ADQL condition, only when set |
| `rows` | the catalog's rows |
| `queried` | when the query started (ISO 8601, UTC) |
| `row_groups` | the index of the row groups, as JSON (above) |
| `table_meta_yaml` | astropy's: each column's name, unit (as the service gives it) and datatype, then the values above as the table's `meta` |
| `PANDAS_ATTRS` | pandas': the values above as a JSON object, read as `DataFrame.attrs` |

The astropy and pandas keys are written as the photometry catalogs' are.

A Gaia file made another way (a query of ESA's archive, say) can be given as the reference table's `file`: a
Parquet file with these columns and units (for DR4, `unreliable_astrometry` may also be an integer, 1 for flagged). Without a `row_groups` index,
every job reads it whole.

## [How it works](@id cli_query_steps)

The query works for areas from one image to several degrees across. It splits the area into HEALPix pixels, and
asks the service only for ranges of `source_id`, never for a region. A Gaia `source_id` is
``2^{35}`` times the source's level-12 nested HEALPix index plus a smaller number, so a HEALPix pixel at level ``N``
is exactly the range of `source_id` from ``p \cdot 2^{59 - 2N}`` to ``(p + 1) \cdot 2^{59 - 2N}``, and ranges of the
table's key are fast to count and fetch.

1. **The area.** By default, the union of the images' footprints, each grown by `margin`. A footprint is read from
   the image's WCS without loading its pixels ([below](@ref cli_query_footprints)). Or an explicit cone or polygon
   (`area`), not grown. The area decides both what is fetched (step 2) and what is kept (step 6), so `margin` is the
   distance around the footprints within which every Gaia source is in the catalog.
2. **The pixels.** The nested HEALPix pixels at `level` that hold a point of the area grown by a further 1′. From
   the 12 base pixels down, a pixel is kept while its center is within its largest radius of the grown area. Pixel
   numbers that follow one another form one `source_id` range, so the cover becomes a short list of runs. The extra
   1′ is for sources whose identifier encodes a pixel other than the one their DR3 position lies in. Of 29,868
   sources in a Galactic bulge field, 168 lay outside the level-12 pixel their identifier encodes, all within 49″ of
   its center, inside the pixel's radius (54″); with the extra 1′, such a source is fetched wherever it lies in the
   area.
3. **Count.** Each run's rows per pixel, counted by the service in one grouped query. A pixel holding more than
   the service's limit of rows per query (100,000) is counted again per child at the next level, down to level 12.
   The counts are packed, in order, into ranges of at most 100,000 rows, which together span the run.
4. **Fetch.** Each range's columns, one synchronous query per range, read from the service's VOTable response.
5. **Check.** Each range must return exactly as many rows as it counted, each of them inside the range, and every
   `source_id` must be unique. Any failure is an error, and nothing is written.
6. **Filter** to the area of step 1: the pixels cover more than the area, and the sources outside it (farther than
   `margin` from every footprint, or outside an explicit `area`) are dropped here, by their positions. A source is
   tested against the footprints near the pixel its position lies in, not the one its identifier encodes.
7. **Write** the catalog, sorted by `source_id`, in row groups of whole HEALPix pixels
   ([below](@ref cli_query_rowgroups)), and its record.

Counts and fetches run `concurrency` at a time. A query that fails for a transient reason is tried again, after 2 s,
then 4, 8 and 16 s, before the stage fails. The transient reasons are the connection failing, a transfer slower than
1 byte/s for 20 s (a query has no overall time limit), an HTTP 5xx or 429 response, an error the service reports as
a timeout, and a response that is not well-formed XML (a response cut short would otherwise read as a table with
fewer rows). A query the service rejects (an ADQL error, which a bad `where` gives) fails at once with the service's
message. After a failure, no new query starts. Queries are HTTP GET requests, with the ADQL in the URL. An area with
no sources gives an empty catalog, with every column.

This is how MAST's service behaves (measured 2026-11-08 and 2026-11-17): at most 100,000 rows per query; cones of at
most 1° radius; synchronous queries cut off after about 60 s; a query over a region is slow (a count of a 4° × 4°
box near the Galactic Center, 6.4 million sources, took 454 s), while a range of `source_id` is fast (a count of
951,388 rows in 0.5 s, and 65,134 rows of the catalog's columns in 3.1 s); its `QUERY_STATUS` does not mark truncated
results reliably (a complete grouped count ends with `OVERFLOW`), so completeness rests on the counts; and a POST
query on a connection the server had closed failed without being sent again, which GET queries avoid. Four Roman
detectors near the Galactic Center, with the 1′ margin, took 50 level-10 pixels in 16 runs: 193,818 rows fetched in
16 ranges and 56,747 kept, in about a minute.

### [Footprints](@id cli_query_footprints)

An image's footprint is its size and its WCS, read through the run's loader without the pixels
([Loaders](@ref cli_loaders)). Positions are ICRS, the system CrowdPhot uses internally: a WCS in any other
celestial system that GWCS can convert to ICRS
([GWCS.jl's celestial systems](https://juliaastro.org/GWCS.jl/stable/pipelines/#Celestial-systems)) is converted,
its system as FITS's rules give it, defaults included (`RADESYS = 'FK5'` alone is J2000). A WCS without celestial
axes, or in a system GWCS cannot convert, is an error naming the image. Its outline on the
sky is 9 points along each edge of the image's pixels (their outer edges, half a pixel beyond the edge pixels'
centers), joined by great-circle arcs. Reading a Roman file's footprint takes about 0.24 s. On Roman files the
outline's corners agree with the files' own `s_region` to 0.08″.

## [Gaia DR4](@id cli_query_dr4)

DR4 is not queried from a TAP service: at its release (2026-12), MAST had no DR4 service and ESA's archive was
overloaded. `query` reads it instead from a mirror of the bulk download, by default the Flatiron Institute's public
one (`https://users.flatironinstitute.org/~gaia/dr4/GaiaSource`, [`GAIA_DR4_FLATIRON`](@ref CrowdPhot.Sky.GAIA_DR4_FLATIRON)).
The download splits `gaia_source` into Parquet files by nested HEALPix region (`data/region=<name>/sector_<k>/...`,
`<name>` the base pixel in hexadecimal and then one base-4 digit per level, regions as deep as level 6), listed with
their MD5 sums in `_MD5SUM.txt`. DR4's `source_id` encodes the level-12 HEALPix pixel as DR3's does, so the catalog
is written, and read by later stages, as DR3's is.

1. **The index** (`_MD5SUM.txt`, 0.3 MB) is downloaded into the cache, each time; with `CROWDPHOT_OFFLINE` set, it is
   read from there.
2. **The area and its pixels**, as for DR3 (steps 1 and 2 below, the extra 1′ included), at `level` 6 to 12.
3. **The files** whose regions hold those pixels are downloaded into the cache, `concurrency` at a time, unless
   already there; they do not change within the release. Each is checked against its MD5 sum in the index: a cached
   file that fails is downloaded again, and a download that fails is tried again. A file is 100 to 300 MB: M13, with
   18 images, needs one, of 135 MB, and checking it takes a quarter of a second. A transient failure, such as a
   download cut partway, is tried again, as a TAP query is. A file is put in place only once it is whole and checked,
   so runs that share a cache can download at the same time.
4. **Read** each file's columns, the floats as `Float64` with nulls as `NaN`, and **filter** them to the area by
   position, one file at a time.
5. Check that every `source_id` is unique, and **write** the catalog, as step 7 below.

`where` is refused (there is no ADQL to add it to); the reference's own cuts do the same. The record's `[query]`
table has `catalog`, `format_version`, `service` (the mirror's URL), `index`, `healpix_level`, `area`, `rows`,
`queried` and `row_groups` as DR3's, and `files`, an array of tables each holding a file's `path` in the mirror,
its `md5` (the index's, which the file matched), and its `rows` before the filter. The catalog's metadata has `epoch`, `2017.5`.
The cache stays after the query, for another query of the same field. No later stage reads it, so it can be deleted
once `query` has finished. A large area needs several GB: the Galactic Center mosaic of program 1054, 12 square degrees
with the margin, needs 28 files, 5.6 GB, and about 7 GB of memory while `query` runs.
On M13 (18 images, 1′ margin) the query keeps 44,905 sources and takes about a minute once the file is cached.

## Other catalogs

**Open:** catalogs whose identifiers do not encode HEALPix would need region queries instead (cones of at most 1° at
MAST, with duplicates removed by identifier).
