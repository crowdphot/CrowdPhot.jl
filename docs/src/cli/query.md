# [`query`](@id cli_query)

!!! warning "Design, not yet implemented"
    The contract of the catalog query, being built to. Items marked **Open** are not decided.

```
crowdphot query <config.toml>
```

Fetches a reference catalog for the run's area from a TAP service and writes it as a Parquet file, the format every
CrowdPhot catalog uses. The catalog is the one named by the run's reference table:
[`[astrometry.reference.gaia_dr3]`](@ref cli_reference_gaia) is MAST's copy of Gaia DR3,
which `photometry image` and `register` use as the astrometric reference. `query` throws an error in a run without
this table, or when the table sets `file`, since either way there is nothing to fetch. A Gaia file made another way works as well,
as long as it has the same columns ([below](@ref cli_query_columns)).

The query is one unit. Like every stage it is skipped when finished and checked for staleness
([stale units](@ref cli_stale)), so it runs again only when its options or the image list change.

## What it does

The query works for areas from one image to several degrees across. It splits the area into HEALPix pixels, and
asks the service only for ranges of `source_id`, never for a region: a Gaia `source_id` is
``2^{35}`` times the source's level-12 nested HEALPix index plus a smaller number, so a HEALPix pixel at level ``N``
is exactly the range of `source_id` from ``p \cdot 2^{59 - 2N}`` to ``(p + 1) \cdot 2^{59 - 2N}``, and ranges of the
table's key are fast to count and fetch.

1. **The region.** By default, each image's footprint (read from its WCS, without loading the pixels), grown by
   `margin`; the region is their union. Or an explicit cone or polygon.
2. **The pixels.** The HEALPix pixels at level `level` that cover the region, computed here, without the service.
   Nested pixel numbers that follow one another form one `source_id` range, so the cover becomes a short list of
   ranges.
3. **Count.** The rows in each range, counted by the service. A range over the service's limit of rows per query is
   split at its pixels' children, with one more count, until every range is under the limit.
4. **Fetch.** Each range's columns, one synchronous query per range, read from the service's VOTable response.
5. **Check.** Each range must return exactly as many rows as it counted, and every `source_id` must be unique (the
   ranges are disjoint, so no source can come twice). Any failure is an error, and nothing is written.
6. **Filter** to the region: the pixels cover a little more than the region, and the sources outside it are dropped
   here, by their positions.
7. **Write** the catalog, in row groups of whole HEALPix pixels ([below](@ref cli_query_rowgroups)), and its record.

Ranges are counted and fetched a few at a time, and a request that fails for a transient reason (a timeout, a
server error) is retried with a growing wait before the query fails.

This is how MAST's service behaves (measured 2026-11-08): at most 100,000 rows per query; cones of at most 1° radius;
synchronous queries cut off after about 60 s; a query over a region is slow (a count of a 4° × 4° box near the
Galactic Center, 6.4 million sources, took 454 s), while a range of `source_id` is fast (a count of 951,388 rows in
0.5 s, and 65,134 rows of the catalog's columns in 3.1 s); and its `QUERY_STATUS` does not mark truncated results
reliably, so completeness rests on the counts.

## Configuration

The `[query]` table:

```toml
[query]
margin = 1.0                    # arcmin around the images' footprints
```

| Key | Default | Meaning |
|:--|:--|:--|
| `region` | the footprints | `{cone = [ra, dec, radius]}` (deg, deg, arcmin), or `{polygon = [[ra, dec], ...]}` (deg), instead of the images' footprints |
| `margin` | `1.0` | arcmin added around each footprint |
| `level` | `10` | the HEALPix level of the cover (level 10 pixels are about 3.4′ across): a finer level fetches less beyond the region, a coarser one makes fewer ranges |
| `where` | none | an extra ADQL condition, for very large or dense regions (below) |
| `concurrency` | `4` | ranges counted or fetched at once |

Of the reference table, this stage uses only its name, so changing the table's cuts leaves a finished query as it is.
`gaia_dr3` is MAST's Gaia DR3 TAP service (`https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3`, table
`dbo.gaia_source`).

**No cuts at query time.** The query keeps every source in the region. Which Gaia stars are used (`g_max`,
`ruwe_max`, `isolation`) is decided where they are used, in `[astrometry.reference.gaia_dr3]`. The isolation test needs
every neighbor, faint and high-RUWE ones included, so a cut at query time would weaken it without saying so. Keeping
the full catalog also means that changing a cut never needs a new query. `where` (for example
`"phot_g_mean_mag < 21"`) can shrink the result in a very large or dense region; the record notes it, and the
isolation test then sees only the sources it kept.

**Open:** releases beyond `gaia_dr3`. Gaia DR4 will be added as its own table once its schema is known, including whether its
`source_id` still encodes the HEALPix index (the query above depends on it) and which services host it. A catalog
whose identifiers do not encode HEALPix would need region queries instead (cones of at most 1° at MAST, with
duplicates removed by identifier).

## Outputs

`<run_dir>/query/<catalog>/`, where `<catalog>` is the reference table's name (`gaia_dr3`):

| File | Content |
|:--|:--|
| `catalog.parquet` | the catalog (below) |
| `record.toml` | as every stage's ([rules](@ref cli)), plus the service, table, region, HEALPix level, the `source_id` ranges with their counts, the ADQL of each kind of query, the row count and the time of the query |

`photometry image` and `register` read this file, unless `[astrometry.reference.gaia_dr3].file` names another.

### [`catalog.parquet` for `gaia_dr3`](@id cli_query_columns)

| Column | Unit | |
|:--|:--|:--|
| `source_id` | | Gaia DR3 source identifier (`Int64`) |
| `ra`, `dec` | deg | at the catalog's epoch, 2016.0 |
| `parallax` | mas | |
| `pmra`, `pmdec` | mas/yr | `pmra` is ``\mu_\alpha \cos\delta`` |
| `ra_error`, `dec_error`, `parallax_error`, `pmra_error`, `pmdec_error` | mas, mas/yr | `ra_error` is ``\sigma_\alpha \cos\delta`` |
| `ra_dec_corr`, `ra_parallax_corr`, `ra_pmra_corr`, `ra_pmdec_corr`, `dec_parallax_corr`, `dec_pmra_corr`, `dec_pmdec_corr`, `parallax_pmra_corr`, `parallax_pmdec_corr`, `pmra_pmdec_corr` | | the astrometric correlations |
| `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag` | mag | |
| `ruwe` | | |

A value the catalog lacks (a two-parameter source's parallax and proper motion, say) is `NaN`. The rows are sorted by
`source_id`, which is HEALPix nested order.

### [Reading part of the catalog](@id cli_query_rowgroups)

A catalog of several degrees serves jobs that each need a few arcminutes of it: a `photometry image` job needs only
the Gaia sources in its image's footprint. So the file is split into Parquet row groups, each of whole HEALPix pixels,
which a reader can read alone without the rest of the file (the file's footer locates each one, so this holds on a
shared filesystem or object storage too):

- A row group is one level-8 pixel (about 14′ across), or, where that pixel holds more than 100,000 sources, each of
  its children at the next level that does not. A 7.5′ image overlaps about four.
- The file's key-value metadata holds `row_groups`, an index of the groups in order: each group's HEALPix level,
  pixel and `source_id` range.
- Each row group also carries Parquet statistics (the minimum and maximum) for `source_id`, and for no other column,
  so that readers that filter by statistics can skip groups without the index.
- A stage that needs only part of the catalog computes the HEALPix cover of its footprint, looks up the row groups it
  overlaps in the index, and reads only those. `register` reads the whole file.

From Python, pyarrow reads one row group with `pyarrow.parquet.ParquetFile(path).read_row_group(i)`, with `i`
(0-based) from the `row_groups` index. pyarrow's `filters` on `source_id` (`pyarrow.parquet.read_table(path,
filters=[("source_id", ">=", lo), ("source_id", "<", hi)])`) always give the right rows, and skip the other row groups
only when the file also records its columns' sort orders, without which readers ignore the statistics. Files written
with Parquet2 0.2.37 or earlier do not record them, so there the filters read every row group.

The file's key-value metadata holds the service, table, region, HEALPix level, row count, time of the query and
format version, and the astropy and pandas keys (`table_meta_yaml`, with each column's unit as the service gives it, and
`PANDAS_ATTRS`), as the photometry catalogs do.

A Gaia file made another way (a query of ESA's archive, say) can be given as `[astrometry.reference.gaia_dr3].file`: a Parquet file with
these columns and units. Without a `row_groups` index, every job reads it whole.
