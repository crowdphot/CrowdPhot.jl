using CrowdPhot: write_catalog, read_catalog
import Parquet2           # loads CrowdPhot's Parquet2 extension, the catalogs' methods
using Test

@testset "catalogs" begin
    dir = mktempdir()
    p = joinpath(dir, "cat.parquet")
    write_catalog(p, ["x" => [1.5, 2.5], "y" => Float32[3, 4], "flux_HSC-G" => [10.0, NaN], "pass_number" => Int32[1, 2], "flag" => [true, false], "name" => ["a", "b'c"]];
                  units = Dict("x" => "pix", "y" => "pix", "flux_HSC-G" => "nJy"), meta = Dict("band" => "HSC-G", "note" => "it's \"quoted\""))
    cols, meta = read_catalog(p)
    @test keys(cols) == (:x, :y, Symbol("flux_HSC-G"), :pass_number, :flag, :name)
    @test cols.x == [1.5, 2.5] && eltype(cols.y) == Float32 && isequal(cols[Symbol("flux_HSC-G")], [10.0, NaN]) && cols.pass_number == Int32[1, 2]
    @test cols.flag == [true, false] && cols.name == ["a", "b'c"]
    @test meta["band"] == "HSC-G" && meta["table::len::name"] == "3"
    @test meta["PANDAS_ATTRS"] == "{\"band\": \"HSC-G\", \"note\": \"it's \\\"quoted\\\"\"}"
    @test occursin("- {name: 'x', unit: 'pix', datatype: float64}", meta["table_meta_yaml"]) &&
          occursin("- {name: 'name', datatype: string}", meta["table_meta_yaml"]) && occursin("- {'note': 'it''s \"quoted\"'}", meta["table_meta_yaml"])
    @test_throws "metadata must be strings" write_catalog(joinpath(dir, "b.parquet"), ["x" => [1.0]]; meta = Dict("n" => 1))
    @test_throws "a unit for \"z\", which is not a column" write_catalog(joinpath(dir, "b.parquet"), ["x" => [1.0]]; units = Dict("z" => "pix"))
    @test_throws "columns of different lengths" write_catalog(joinpath(dir, "b.parquet"), ["x" => [1.0], "y" => [1.0, 2.0]])
    @test_throws "can't hold" write_catalog(joinpath(dir, "b.parquet"), ["x" => [1 + 2im]])
    @test_throws "is written from the other metadata" write_catalog(joinpath(dir, "b.parquet"), ["x" => [1.0]]; meta = Dict("PANDAS_ATTRS" => "{}"))
    # row groups, with statistics for one column
    p = joinpath(dir, "groups.parquet")
    write_catalog(p, ["id" => collect(1:10), "v" => collect(10.0:-1:1)]; row_groups = [1:3, 4:9, 10:10], statistics = ["id"])
    ds = Parquet2.Dataset(p)
    @test Parquet2.nrowgroups(ds) == 3 && [Parquet2.nrow(rg) for rg in Parquet2.rowgroups(ds)] == [3, 6, 1]
    @test read_catalog(p)[1].id == 1:10
    # by ranges of a column with statistics: the groups that can hold a row in [a, b), every row of each
    @test read_catalog(p; ranges = "id" => [(5, 6)])[1].id == 4:9
    @test read_catalog(p; ranges = "id" => [(1, 2), (10, 11)])[1] == (; id = [1, 2, 3, 10], v = [10.0, 9.0, 8.0, 1.0])
    none = read_catalog(p; ranges = "id" => [(20, 30)])[1]
    @test keys(none) == (:id, :v) && isempty(none.id) && eltype(none.v) == Float64
    @test read_catalog(p; ranges = "id" => [(4, 4)])[1].id == Int[]                            # [4, 4) is empty
    @test read_catalog(p; ranges = "id" => [(5, 5)])[1].id == Int[]                            # inside a group too
    # NaN statistics say nothing: the group is read
    f = joinpath(dir, "nan.parquet")
    write_catalog(f, ["v" => [1.0, NaN, 2.0]]; statistics = ["v"])
    @test length(read_catalog(f; ranges = "v" => [(1.0, 2.0)])[1].v) == 3
    # without statistics a group is read
    q = joinpath(dir, "nostats.parquet")
    write_catalog(q, ["id" => collect(1:10)]; row_groups = [1:3, 4:9, 10:10])
    @test read_catalog(q; ranges = "id" => [(20, 30)])[1].id == 1:10
    @test read_catalog(q; ranges = "id" => [(5, 5)])[1].id == Int[]                            # no range at all: no rows
    @test_throws "consecutive ranges covering rows 1 to 10" write_catalog(p, ["id" => collect(1:10)]; row_groups = [1:3, 5:10])
    @test_throws "statistics for \"w\"" write_catalog(p, ["id" => collect(1:10)]; statistics = ["w"])
    write_catalog(p, ["id" => Int[]]; row_groups = UnitRange{Int}[])
    @test isempty(read_catalog(p)[1].id)
end
