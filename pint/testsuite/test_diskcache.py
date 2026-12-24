from __future__ import annotations

import decimal
import pickle
import time
import tomllib

import flexparser as fp
import pytest

import pint
from pint.facets.plain import UnitDefinition

from .helpers import internal
from .test_toml import PINT_DIR, VERSION, summary

FS_SLEEP = 0.010


@pytest.fixture
def float_cache_filename(tmp_path):
    ureg = pint.UnitRegistry(cache_folder=tmp_path / "cache_with_float")
    assert internal(ureg)._diskcache
    assert internal(ureg)._diskcache.cache_folder

    return tuple(internal(ureg)._diskcache.cache_folder.glob("*.pickle"))


def test_must_be_three_files(float_cache_filename):
    # There should be 3 files here:
    # - cached defaults_en.txt
    # - cached constants_en.txt
    # - cached RegistryCache
    assert len(float_cache_filename) == 3, float_cache_filename


def test_no_cache():
    ureg = pint.UnitRegistry(cache_folder=None)
    assert internal(ureg)._diskcache is None
    assert ureg.cache_folder is None


def test_decimal(tmp_path, float_cache_filename):
    ureg = pint.UnitRegistry(
        cache_folder=tmp_path / "cache_with_decimal", non_int_type=decimal.Decimal
    )
    assert internal(ureg)._diskcache
    assert internal(ureg)._diskcache.cache_folder == tmp_path / "cache_with_decimal"
    assert ureg.cache_folder == tmp_path / "cache_with_decimal"

    files = tuple(internal(ureg)._diskcache.cache_folder.glob("*.pickle"))
    assert len(files) == 3

    # check that the filenames with decimal are different to the ones with float
    float_filenames = tuple(p.name for p in float_cache_filename)
    for p in files:
        assert p.name not in float_filenames

    for p in files:
        with p.open(mode="rb") as fi:
            obj = pickle.load(fi)
            if not isinstance(obj, fp.ParsedSource):
                continue
            for definition in obj.parsed_source.filter_by(UnitDefinition):
                if definition.name == "pi":
                    assert isinstance(definition.converter.scale, decimal.Decimal)
                    return
    assert False


def test_auto(float_cache_filename):
    float_filenames = tuple(p.name for p in float_cache_filename)

    ureg = pint.UnitRegistry(cache_folder=":auto:")
    assert internal(ureg)._diskcache
    assert internal(ureg)._diskcache.cache_folder
    auto_files = tuple(
        p.name for p in internal(ureg)._diskcache.cache_folder.glob("*.pickle")
    )
    for file in float_filenames:
        assert file in auto_files


def test_change_file(tmp_path):
    # Generate a definition file
    dfile = tmp_path / "definitions.txt"
    dfile.write_text("x = 1234")

    # Load the definition file
    # (this will create two cache files, one for the file another for RegistryCache)
    ureg = pint.UnitRegistry(dfile, cache_folder=tmp_path)
    assert ureg.x == 1234
    files = tuple(internal(ureg)._diskcache.cache_folder.glob("*.pickle"))
    assert len(files) == 2

    # Modify the definition file
    # Add some sleep to make sure that the time stamp difference is signficant.
    time.sleep(FS_SLEEP)
    dfile.write_text("x = 1235")

    # Verify that the definiton file was loaded (the cache was invalidated).
    ureg = pint.UnitRegistry(dfile, cache_folder=tmp_path)
    assert ureg.x == 1235
    files = tuple(internal(ureg)._diskcache.cache_folder.glob("*.pickle"))
    assert len(files) == 4


def test_toml_cache_files_created(tmp_path, monkeypatch):
    toml_path = PINT_DIR / "default_en.toml"

    # First load (cache miss) creates Level 1 definitions + Level 2 RegistryCache.
    ureg1 = pint.UnitRegistry(toml_path, cache_folder=tmp_path)
    assert internal(ureg1)._diskcache is not None
    assert len(tuple(tmp_path.glob("*.pickle"))) == 2

    # Second load (cache hit) must not re-parse the TOML file.
    orig_load = tomllib.load
    parse_calls = 0

    def counting_load(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(tomllib, "load", counting_load)

    pint.UnitRegistry(toml_path, cache_folder=tmp_path)
    assert parse_calls == 0
    assert len(tuple(tmp_path.glob("*.pickle"))) == 2


def test_toml_cache_hit_matches_uncached(tmp_path):
    toml_path = PINT_DIR / "default_en.toml"

    uncached = pint.UnitRegistry(toml_path, cache_folder=None)
    miss = pint.UnitRegistry(toml_path, cache_folder=tmp_path)
    assert len(tuple(tmp_path.glob("*.pickle"))) == 2
    hit = pint.UnitRegistry(toml_path, cache_folder=tmp_path)
    assert len(tuple(tmp_path.glob("*.pickle"))) == 2

    expected = summary(uncached)
    assert summary(miss) == expected

    # On a Level 2 hit, _build_cache skips the loop that lazily materializes
    # referenced prefixed units (e.g. kilometer, micrometer) into _units;
    # the same happens for .txt files. Verify all other sections match and
    # every omitted unit is still resolvable.
    hit_summary = summary(hit)
    for key in expected:
        if key != "units":
            assert hit_summary[key] == expected[key]
    hit_units = hit_summary["units"]
    expected_units = expected["units"]
    assert hit_units.keys() <= expected_units.keys()
    for name, value in hit_units.items():
        assert value == expected_units[name]
    for name in expected_units.keys() - hit_units.keys():
        assert name in hit

    for ureg in (uncached, miss, hit):
        with ureg.context("sp"):
            assert ureg.Quantity(500, "nm").to("THz").magnitude == pytest.approx(
                599.58, 1e-4
            )


def test_toml_no_cache():
    ureg = pint.UnitRegistry(PINT_DIR / "default_en.toml", cache_folder=None)
    assert internal(ureg)._diskcache is None
    assert ureg.cache_folder is None


def test_toml_str_and_path_share_cache(tmp_path):
    toml_path = PINT_DIR / "default_en.toml"

    pint.UnitRegistry(toml_path, cache_folder=tmp_path)
    path_files = {p.name for p in tmp_path.glob("*.pickle")}
    assert len(path_files) == 2

    pint.UnitRegistry(str(toml_path), cache_folder=tmp_path)
    str_files = {p.name for p in tmp_path.glob("*.pickle")}
    assert str_files == path_files


def test_toml_decimal_and_float_same_folder(tmp_path):
    toml_path = PINT_DIR / "default_en.toml"

    pint.UnitRegistry(toml_path, cache_folder=tmp_path)
    float_stems = {p.stem for p in tmp_path.glob("*.pickle")}
    assert len(float_stems) == 2

    pint.UnitRegistry(toml_path, cache_folder=tmp_path, non_int_type=decimal.Decimal)
    all_stems = {p.stem for p in tmp_path.glob("*.pickle")}
    assert len(all_stems) == 4
    decimal_stems = all_stems - float_stems
    assert len(decimal_stems) == 2
    assert float_stems.isdisjoint(decimal_stems)

    # Reload from cache with Decimal and verify Decimal types are preserved.
    ureg_dec = pint.UnitRegistry(
        toml_path, cache_folder=tmp_path, non_int_type=decimal.Decimal
    )
    assert {p.stem for p in tmp_path.glob("*.pickle")} == all_stems
    logbase = ureg_dec._units["neper"].converter.logbase
    assert isinstance(logbase, decimal.Decimal)
    assert logbase == decimal.Decimal(
        "2.71828182845904523536028747135266249775724709369995"
    )
    offset = ureg_dec._units["degree_Celsius"].converter.offset
    assert isinstance(offset, decimal.Decimal)
    assert offset == decimal.Decimal("273.15")
    kilo = ureg_dec._prefixes["kilo"].value
    assert isinstance(kilo, decimal.Decimal)
    assert kilo == decimal.Decimal("1e3")


def test_toml_change_file_invalidates_cache(tmp_path):
    dfile = tmp_path / "definitions.toml"
    dfile.write_text(VERSION + '[unit]\nx = { value = "1234" }\n', encoding="utf-8")

    ureg = pint.UnitRegistry(dfile, cache_folder=tmp_path)
    assert ureg.x == 1234
    assert len(tuple(tmp_path.glob("*.pickle"))) == 2

    time.sleep(FS_SLEEP)
    dfile.write_text(VERSION + '[unit]\nx = { value = "1235" }\n', encoding="utf-8")

    ureg = pint.UnitRegistry(dfile, cache_folder=tmp_path)
    assert ureg.x == 1235
    assert len(tuple(tmp_path.glob("*.pickle"))) == 4


@pytest.mark.parametrize(
    ("content", "exc_type"),
    [
        ("version = [1.0\n", tomllib.TOMLDecodeError),
        ('[unit]\nx = { value = "1" }\n', pint.DefinitionSyntaxError),
        (VERSION + "[unknown_section]\na = 1\n", pint.DefinitionSyntaxError),
    ],
)
def test_toml_invalid_file_does_not_cache(tmp_path, content, exc_type):
    dfile = tmp_path / "invalid.toml"
    dfile.write_text(content, encoding="utf-8")
    cache_dir = tmp_path / "cache"

    with pytest.raises(exc_type):
        pint.UnitRegistry(dfile, cache_folder=cache_dir)

    assert list(cache_dir.glob("*.pickle")) == []


def test_toml_and_txt_same_cache_folder_no_collision(tmp_path):
    # Case A: default_en.txt + default_en.toml in the same cache folder.
    cache_default = tmp_path / "default_cache"
    pint.UnitRegistry(PINT_DIR / "default_en.txt", cache_folder=cache_default)
    assert len(tuple(cache_default.glob("*.pickle"))) == 3

    pint.UnitRegistry(PINT_DIR / "default_en.toml", cache_folder=cache_default)
    assert len(tuple(cache_default.glob("*.pickle"))) == 5

    txt_hit = pint.UnitRegistry(PINT_DIR / "default_en.txt", cache_folder=cache_default)
    toml_hit = pint.UnitRegistry(
        PINT_DIR / "default_en.toml", cache_folder=cache_default
    )
    assert len(tuple(cache_default.glob("*.pickle"))) == 5
    assert summary(toml_hit) == summary(txt_hit)

    # Case B: identical bytes in .txt and .toml (valid in both formats with different meaning).
    cache_same = tmp_path / "same_bytes_cache"
    content = "version = 1\n"
    txt_file = tmp_path / "same.txt"
    toml_file = tmp_path / "same.toml"
    txt_file.write_text(content, encoding="utf-8")
    toml_file.write_text(content, encoding="utf-8")

    ureg_txt = pint.UnitRegistry(txt_file, cache_folder=cache_same)
    assert len(tuple(cache_same.glob("*.pickle"))) == 2
    assert "version" in ureg_txt._units
    assert ureg_txt.version == 1

    ureg_toml = pint.UnitRegistry(toml_file, cache_folder=cache_same)
    assert len(tuple(cache_same.glob("*.pickle"))) == 4
    assert "version" not in ureg_toml._units

    ureg_txt2 = pint.UnitRegistry(txt_file, cache_folder=cache_same)
    ureg_toml2 = pint.UnitRegistry(toml_file, cache_folder=cache_same)
    assert len(tuple(cache_same.glob("*.pickle"))) == 4
    assert "version" in ureg_txt2._units
    assert "version" not in ureg_toml2._units


def test_toml_multiple_load_definitions(tmp_path, monkeypatch):
    file1 = tmp_path / "base.toml"
    file2 = tmp_path / "extra.toml"
    file1.write_text(
        VERSION + '[unit]\nfoo = { value = "10" }\nbar = { value = "2 * foo" }\n',
        encoding="utf-8",
    )
    file2.write_text(
        VERSION + '[unit]\nfoo = { value = "20" }\nbaz = { value = "3 * foo" }\n',
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"

    ureg = pint.UnitRegistry(file1, cache_folder=cache_dir, on_redefinition="ignore")
    assert ureg.foo == 10
    assert len(tuple(cache_dir.glob("*.pickle"))) == 2

    ureg.load_definitions(file2)
    assert ureg.foo == 20
    assert ureg.baz == 60
    assert ureg.Quantity(1, "bar").to("foo").magnitude == pytest.approx(2)
    assert len(tuple(cache_dir.glob("*.pickle"))) == 3

    orig_load = tomllib.load
    parse_calls = 0

    def counting_load(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(tomllib, "load", counting_load)

    ureg2 = pint.UnitRegistry(file1, cache_folder=cache_dir, on_redefinition="ignore")
    ureg2.load_definitions(file2)
    assert parse_calls == 0
    assert len(tuple(cache_dir.glob("*.pickle"))) == 3
    assert ureg2.foo == 20
    assert ureg2.baz == 60


def test_toml_empty_definitions_file(tmp_path, monkeypatch):
    dfile = tmp_path / "empty.toml"
    dfile.write_text(VERSION, encoding="utf-8")
    cache_dir = tmp_path / "cache"

    ureg1 = pint.UnitRegistry(dfile, cache_folder=cache_dir)
    assert len(ureg1._units) == 0
    assert len(tuple(cache_dir.glob("*.pickle"))) == 2

    orig_load = tomllib.load
    parse_calls = 0

    def counting_load(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(tomllib, "load", counting_load)

    ureg2 = pint.UnitRegistry(dfile, cache_folder=cache_dir)
    assert len(ureg2._units) == 0
    assert parse_calls == 0
    assert len(tuple(cache_dir.glob("*.pickle"))) == 2
