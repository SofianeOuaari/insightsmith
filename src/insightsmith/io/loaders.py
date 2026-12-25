"""Loading, behind one entry point: :func:`load`.

Lazy wherever the format allows it — Parquet, Arrow IPC, NDJSON and UTF-8 CSV
all scan without materialising. Everything else is read eagerly and wrapped with
``.lazy()`` so callers see a single type regardless.
"""

from __future__ import annotations

import gzip
import io
import re
import zipfile
from importlib.util import find_spec
from typing import Final

import polars as pl

from insightsmith.errors import InsightsmithError, MissingDependencyError, UnsupportedFormatError
from insightsmith.io.sniff import Compression, Dialect, Format, SourceSpec

__all__ = ["LOADABLE_FORMATS", "load"]

LOADABLE_FORMATS: Final = frozenset(
    {
        Format.CSV,
        Format.TSV,
        Format.EXCEL,
        Format.EXCEL_LEGACY,
        Format.PARQUET,
        Format.ARROW,
        Format.JSON,
        Format.JSONL,
    }
)

#: Name given to the key of a records-keyed-by-id JSON document, which has none
#: of its own.
KEY_COLUMN: Final = "key"
#: Two keyed records could be a coincidence; this many is a table.
_MIN_KEYED_RECORDS: Final = 3

# polars accepts only these for CSV; anything else has to be transcoded first.
_NATIVE_ENCODINGS: Final = frozenset({"utf-8", "utf8", "ascii", "utf-8-sig"})
#: Rows read to decide which text columns are numbers with thousands separators,
#: the same window polars uses to infer every other column's type.
_INFER_ROWS: Final = 10_000

_MILESTONES: Final[dict[Format, str]] = {
    Format.SQLITE: "SQL sources arrive in 1.2.0",
    Format.DUCKDB: "SQL sources arrive in 1.2.0",
    Format.XML: "XML streaming arrives in 1.1.0",
    Format.HTML: "HTML tables arrive in 1.1.0",
    Format.ORC: "ORC arrives in 1.1.0",
    Format.HDF5: "HDF5 arrives in 1.1.0",
    # No release is named: the one these were planned for shipped without them.
    Format.SPSS: "export it to CSV or Parquet for now",
    Format.STATA: "export it to CSV or Parquet for now",
    Format.SAS: "export it to CSV or Parquet for now",
    Format.ODS: "only OOXML spreadsheets are supported; re-save as .xlsx",
    Format.ZIP: "point at a single member instead of the archive",
    Format.UNKNOWN: "the format could not be determined",
}


def load(spec: SourceSpec) -> pl.LazyFrame:
    """Load the source described by ``spec``.

    Raises:
        InsightsmithError: if no format was detected; the sniffer's own reason
            ("file is empty") is the message.
        UnsupportedFormatError: if the format is detected but not loadable yet.
        MissingDependencyError: if an optional extra is required and absent.
    """
    if spec.format is Format.UNKNOWN and spec.warnings:
        # The sniffer says why it gave up. "The format could not be determined"
        # on an empty file sends the reader looking for a format problem.
        raise InsightsmithError(f"{spec.path.name}: {'; '.join(spec.warnings)}")
    if spec.format not in LOADABLE_FORMATS:
        raise UnsupportedFormatError(spec.format.value, detail=_MILESTONES.get(spec.format))
    if spec.compression is Compression.ZSTD:
        raise UnsupportedFormatError(
            "zstd-compressed",
            detail="no stdlib decompressor before Python 3.14; decompress it first",
        )

    payload = _payload(spec)

    if spec.format in {Format.CSV, Format.TSV}:
        return _load_delimited(spec, payload)
    if spec.format in {Format.EXCEL, Format.EXCEL_LEGACY}:
        return _load_excel(spec, payload)
    if spec.format is Format.PARQUET:
        source = io.BytesIO(payload) if payload is not None else spec.path
        return pl.scan_parquet(source)
    if spec.format is Format.ARROW:
        source = io.BytesIO(payload) if payload is not None else spec.path
        return pl.scan_ipc(source)
    if spec.format is Format.JSONL:
        if payload is not None:
            return pl.read_ndjson(io.BytesIO(payload)).lazy()
        return pl.scan_ndjson(spec.path)
    # JSON is a single document: there is nothing to stream.
    frame = pl.read_json(io.BytesIO(payload) if payload is not None else spec.path)
    return _unkey(frame).lazy()


def _unkey(frame: pl.DataFrame) -> pl.DataFrame:
    """Turn records-keyed-by-id into rows.

    ``{"Abomasnow": {...}, "Starly": {...}}`` is how a table gets serialised when
    each row already has a natural identifier — it is what pandas writes for
    ``orient="index"`` — but read literally it is one row a thousand columns
    wide, with every real field buried in a struct. Every column that should have
    been queryable is a value instead, so a question about any of them cannot be
    answered at all.

    The shape is only claimed when it is unambiguous: a single row, several
    struct columns, and every struct carrying identical fields. A genuinely wide
    one-row document fails that test and is left exactly as it was.
    """
    if frame.height != 1 or frame.width < _MIN_KEYED_RECORDS:
        return frame
    fields: set[tuple[str, ...]] = set()
    for dtype in frame.schema.values():
        if not isinstance(dtype, pl.Struct):
            return frame
        fields.add(tuple(field.name for field in dtype.fields))
        if len(fields) > 1:
            return frame
    names = next(iter(fields), ())
    if not names or KEY_COLUMN in names:
        return frame

    row = frame.row(0, named=True)
    records = [{KEY_COLUMN: key, **value} for key, value in row.items() if value is not None]
    return pl.DataFrame(records) if records else frame


def _payload(spec: SourceSpec) -> bytes | None:
    """Bytes polars must be handed directly, or ``None`` to let it open the path.

    Returning ``None`` is the fast path — it keeps scanning lazy.
    """
    if spec.compression is Compression.ZIP:
        return _unzip(spec)

    needs_transcode = (
        spec.format in {Format.CSV, Format.TSV} and spec.encoding.lower() not in _NATIVE_ENCODINGS
    )
    if spec.compression is Compression.GZIP:
        # polars decompresses gzip for CSV itself; other readers do not.
        if spec.format in {Format.CSV, Format.TSV} and not needs_transcode:
            return None
        raw = gzip.decompress(spec.path.read_bytes())
        return _transcode(raw, spec.encoding) if needs_transcode else raw

    if needs_transcode:
        return _transcode(spec.path.read_bytes(), spec.encoding)
    return None


def _unzip(spec: SourceSpec) -> bytes:
    with zipfile.ZipFile(spec.path) as zf:
        members = [n for n in zf.namelist() if not n.endswith("/")]
        if len(members) != 1:
            raise UnsupportedFormatError("zip", detail=f"expected one member, found {len(members)}")
        raw = zf.read(members[0])
    if spec.format in {Format.CSV, Format.TSV} and spec.encoding.lower() not in _NATIVE_ENCODINGS:
        return _transcode(raw, spec.encoding)
    return raw


def _transcode(raw: bytes, encoding: str) -> bytes:
    """polars reads UTF-8 only, so cp1252/latin-1/utf-16 sources get re-encoded.

    This materialises the source, which is the price of correctness on files
    polars cannot scan directly.
    """
    return raw.decode(encoding, errors="replace").encode("utf-8")


def _load_delimited(spec: SourceSpec, payload: bytes | None) -> pl.LazyFrame:
    dialect = spec.dialect or Dialect()
    options: dict[str, object] = {
        "separator": dialect.delimiter,
        "has_header": dialect.has_header,
        "quote_char": dialect.quotechar,
        "comment_prefix": dialect.comment_prefix,
        "decimal_comma": dialect.decimal == ",",
        # NOT try_parse_dates=True. polars infers a datetime column from the first
        # rows and then hard-fails the entire read on the first value its parser
        # cannot handle — "04/01/10 00:00:00" makes an otherwise fine file
        # unreadable. Dates arrive as strings and profiling infers the format,
        # which can report an ambiguous one instead of silently picking.
        "infer_schema_length": 10_000,
    }
    if payload is not None:
        frame = pl.read_csv(io.BytesIO(payload), **options).lazy()  # type: ignore[arg-type]
    else:
        frame = pl.scan_csv(spec.path, **options)  # type: ignore[arg-type]
    if dialect.thousands:
        frame = _apply_thousands(frame, dialect.thousands, dialect.decimal)
    return frame


def _apply_thousands(frame: pl.LazyFrame, thousands: str, decimal: str) -> pl.LazyFrame:
    """Turn ``"1,234.56"`` text into the number it is.

    polars has no thousands option, so a column the sniffer saw grouped stayed
    String and every sum over it failed. A column is converted only when every
    value in the first rows is a number in that convention and at least one is
    grouped; a later value that is not becomes null rather than failing the read.
    """
    head = frame.head(_INFER_ROWS).collect()
    sep, dec = re.escape(thousands), re.escape(decimal)
    pattern = rf"^-?(?:\d{{1,3}}(?:{sep}\d{{3}})+|\d+)(?:{dec}\d+)?$"
    converted = []
    for name, dtype in head.schema.items():
        if dtype != pl.String:
            continue
        values = head[name].drop_nulls().str.strip_chars()
        if values.is_empty() or not values.str.contains(pattern).all():
            continue
        if not values.str.contains(thousands, literal=True).any():
            continue
        text = pl.col(name).str.strip_chars().str.replace_all(thousands, "", literal=True)
        if values.str.contains(decimal, literal=True).any():
            converted.append(
                text.str.replace(decimal, ".", literal=True).cast(pl.Float64, strict=False)
            )
        else:
            converted.append(text.cast(pl.Int64, strict=False))
    return frame.with_columns(converted) if converted else frame


def _load_excel(spec: SourceSpec, payload: bytes | None) -> pl.LazyFrame:
    if find_spec("fastexcel") is None:
        raise MissingDependencyError("fastexcel", "excel", purpose="reading spreadsheets")
    source = io.BytesIO(payload) if payload is not None else spec.path
    # Default options read the first worksheet, so this is always one frame.
    return pl.read_excel(source, engine="calamine").lazy()
