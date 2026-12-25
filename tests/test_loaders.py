"""Loader tests: one interface, lazy where the format allows it."""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl
import pytest

from insightsmith import __version__
from insightsmith.errors import UnsupportedFormatError
from insightsmith.io.loaders import _MILESTONES, load
from insightsmith.io.sniff import Format, sniff


@pytest.mark.parametrize(
    "sample",
    ["csv", "tsv", "pipe_csv", "parquet", "feather", "jsonl", "ndjson", "xlsx_real", "json_array"],
)
def test_load_returns_a_lazyframe_that_collects(samples: dict[str, Path], sample: str) -> None:
    frame = load(sniff(samples[sample]))
    assert isinstance(frame, pl.LazyFrame)
    assert frame.collect().height > 0


@pytest.mark.parametrize("sample", ["parquet", "feather", "jsonl", "csv"])
def test_scannable_formats_stay_lazy(samples: dict[str, Path], sample: str) -> None:
    """These must not be materialised on load — that is the point of LazyFrame."""
    frame = load(sniff(samples[sample]))
    # A pushed-down limit is only possible if nothing was collected eagerly.
    assert frame.head(1).collect().height == 1


def test_values_survive_the_round_trip(samples: dict[str, Path]) -> None:
    frame = load(sniff(samples["parquet"])).collect()
    assert frame.columns == ["region", "units", "revenue"]
    assert frame["units"].to_list() == [12, 7, 23, 4, 19]


def test_semicolons_and_decimal_commas_become_real_floats(samples: dict[str, Path]) -> None:
    """cp1252 + ';' + ',' decimal must land as Float64, not strings."""
    frame = load(sniff(samples["german_csv"])).collect()
    assert frame["Umsatz"].dtype == pl.Float64
    assert frame["Umsatz"].to_list() == [120.50, 70.25, 230.00, 40.75]
    # And the transcoding must not mangle the non-ASCII bytes.
    assert frame["Region"].to_list() == ["Nord", "Süd", "Ost", "Köln"]


def test_tsv_separator_is_honoured(samples: dict[str, Path]) -> None:
    frame = load(sniff(samples["tsv"])).collect()
    assert frame.width == 3


def test_comment_lines_are_skipped(samples: dict[str, Path]) -> None:
    frame = load(sniff(samples["csv_commented"])).collect()
    assert frame.columns == ["region", "units"]
    assert frame.height == 3


def test_headerless_csv_keeps_every_row(samples: dict[str, Path]) -> None:
    spec = sniff(samples["csv_no_header"])
    assert spec.dialect is not None
    assert not spec.dialect.has_header
    assert load(spec).collect().height == 4


def test_quoted_delimiters_do_not_split_fields(samples: dict[str, Path]) -> None:
    frame = load(sniff(samples["csv_quoted"])).collect()
    assert frame.width == 3
    assert frame["note"][0] == "a, b, and c"


def test_gzip_csv(samples: dict[str, Path]) -> None:
    assert load(sniff(samples["gz_csv"])).collect().height == 3


def test_gzip_parquet_is_decompressed(samples: dict[str, Path]) -> None:
    spec = sniff(samples["gz_parquet"])
    assert spec.format is Format.PARQUET
    assert load(spec).collect().height == 5


def test_single_member_zip(samples: dict[str, Path]) -> None:
    assert load(sniff(samples["zip_csv"])).collect().height == 3


@pytest.mark.parametrize(
    ("sample", "fmt"),
    [("sqlite", "sqlite"), ("xml", "xml"), ("html", "html"), ("zip_multi", "zip"), ("ods", "ods")],
)
def test_unsupported_formats_say_so(samples: dict[str, Path], sample: str, fmt: str) -> None:
    with pytest.raises(UnsupportedFormatError) as caught:
        load(sniff(samples[sample]))
    assert fmt in str(caught.value)


def test_zstd_refuses_with_a_reason(samples: dict[str, Path]) -> None:
    with pytest.raises(UnsupportedFormatError, match="decompress"):
        load(sniff(samples["zstd_csv"]))


def test_unparseable_dates_do_not_sink_the_whole_file(tmp_path: Path) -> None:
    """polars' try_parse_dates aborts the read on the first date it dislikes.

    A file whose dates it cannot handle must still load, with those values left
    as strings, rather than failing outright.
    """
    path = tmp_path / "sales.csv"
    path.write_text(
        "id,Date,amount\n1,04/01/10 00:00:00,10\n2,07/01/10 00:00:00,20\n3,11/01/11 00:00:00,30\n",
        encoding="utf-8",
    )
    frame = load(sniff(path)).collect()
    assert frame.height == 3
    assert frame["Date"].dtype == pl.String


def test_lying_extension_still_loads_correctly(samples: dict[str, Path]) -> None:
    """A parquet file named .csv loads as parquet, because sniff said so."""
    frame = load(sniff(samples["parquet_as_csv"])).collect()
    assert frame["units"].to_list() == [12, 7, 23, 4, 19]


def test_records_keyed_by_id_load_as_rows(tmp_path: Path) -> None:
    """`{"a": {...}, "b": {...}}` is a table, not one row a thousand columns wide.

    Read literally, every field that should be queryable is buried in a struct
    and a question about any of them cannot be answered at all.
    """
    path = tmp_path / "keyed.json"
    path.write_text(
        json.dumps(
            {
                "Abomasnow": {"Type": "Grass", "Base Exp": "173"},
                "Starly": {"Type": "Normal", "Base Exp": "49"},
                "Charizard": {"Type": "Fire", "Base Exp": "267"},
            }
        ),
        encoding="utf-8",
    )

    frame = load(sniff(path)).collect()

    assert frame.height == 3
    assert frame.columns == ["key", "Type", "Base Exp"]
    assert sorted(frame["key"].to_list()) == ["Abomasnow", "Charizard", "Starly"]
    assert frame.filter(pl.col("key") == "Starly")["Type"].item() == "Normal"


def test_a_genuinely_wide_single_row_object_is_left_alone(tmp_path: Path) -> None:
    """The claim is only made when it is unambiguous."""
    path = tmp_path / "wide.json"
    path.write_text(
        json.dumps({"alpha": {"a": 1}, "beta": {"b": 2}, "gamma": {"c": 3}}), encoding="utf-8"
    )

    frame = load(sniff(path)).collect()

    assert frame.height == 1, "structs with different fields are not keyed records"
    assert "key" not in frame.columns


def test_an_ordinary_array_of_records_is_untouched(tmp_path: Path) -> None:
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([{"a": 1, "b": 2}, {"a": 3, "b": 4}]), encoding="utf-8")

    frame = load(sniff(path)).collect()

    assert frame.columns == ["a", "b"]
    assert frame.height == 2


def test_three_decimal_prices_load_as_numbers(tmp_path: Path) -> None:
    # FIXES Q10
    path = tmp_path / "prices.csv"
    path.write_bytes(b"id,price\n1,0.125\n2,1.250\n3,2.375\n4,10.500\n")

    frame = load(sniff(path)).collect()

    assert frame["price"].dtype == pl.Float64
    assert frame["price"].to_list() == [0.125, 1.25, 2.375, 10.5]


def test_a_detected_thousands_separator_is_applied(tmp_path: Path) -> None:
    # FIXES Q10
    """The sniffer found the comma groups and the loader left them as text."""
    path = tmp_path / "amounts.csv"
    path.write_bytes(b'id,amount\n1,"1,234.56"\n2,"2,345.00"\n3,"10,000.25"\n')

    frame = load(sniff(path)).collect()

    assert frame["amount"].dtype == pl.Float64
    assert frame["amount"].to_list() == [1234.56, 2345.0, 10000.25]


def test_dot_thousands_with_a_decimal_comma_are_applied(samples: dict[str, Path]) -> None:
    # FIXES Q10
    frame = load(sniff(samples["grouped_csv"])).collect()

    assert frame["population"].to_list() == [3664088, 1852478, 1488202]
    assert frame["area"].to_list() == [891.68, 755.22, 310.70]


def test_a_late_cp1252_byte_loads(tmp_path: Path) -> None:
    # FIXES Q10
    path = tmp_path / "late.csv"
    path.write_bytes(
        b"id,name\n"
        + b"".join(b"%d,plain ascii name %d\n" % (i, i) for i in range(600))
        + "601,Café Müller\n".encode("cp1252")
    )

    frame = load(sniff(path)).collect()

    assert frame["name"][-1] == "Café Müller"


def test_polish_text_loads_intact(tmp_path: Path) -> None:
    # FIXES Q10
    path = tmp_path / "miasta.csv"
    text = "id,miasto\n" + "".join(f"{i},Warszawa\n" for i in range(300)) + "301,Łódź\n"
    path.write_bytes(text.encode("cp1250"))

    assert load(sniff(path)).collect()["miasto"][-1] == "Łódź"


def _release(text: str) -> tuple[int, ...]:
    found = re.match(r"(\d+)\.(\d+)\.(\d+)", text)
    assert found is not None, text
    return tuple(int(part) for part in found.groups())


def test_no_message_promises_a_release_that_already_shipped() -> None:
    # 1.0.0 still told an SPSS user that support "arrives in 0.9.0".
    current = _release(__version__)
    for fmt, reason in _MILESTONES.items():
        for promised in re.findall(r"\d+\.\d+\.\d+", reason):
            assert _release(promised) > current, f"{fmt.value}: {reason}"
