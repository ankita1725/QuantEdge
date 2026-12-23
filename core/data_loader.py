"""Data loading utilities for CSV (wide/long) and yfinance sources.

All loaders return a :class:`MarketData` dataclass containing an adjusted-close
``prices`` DataFrame (indexed by Date) and an optional ``volume`` DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, IO, Sequence
import hashlib

import pandas as pd

import config
from core._dates import parse_dates

PathOrBuffer = str | Path | IO[str] | IO[bytes]

_LONG_REQUIRED_COLS = {"Date", "Symbol", "Close"}


@dataclass
class MarketData:
    """Standard container returned by all QuantEdge data loaders.

    Attributes:
        prices: DataFrame of close / adjusted-close prices indexed by Date,
            with one column per ticker symbol.
        volume: Optional DataFrame of trading volumes aligned to ``prices``.
        source: Human-readable description of where the data originated.
        format_detected: ``"wide"``, ``"long"``, or ``"yfinance"``.
        metadata: Extra loader diagnostics (e.g., cache hit, invalid dates,
            ``date_format_inferred``).
    """

    prices: pd.DataFrame
    volume: pd.DataFrame | None = None
    source: str = ""
    format_detected: str = "wide"
    metadata: dict[str, Any] = field(default_factory=dict)


def _read_csv_raw(path_or_buffer: PathOrBuffer) -> pd.DataFrame:
    """Read a CSV file path or buffer."""
    if isinstance(path_or_buffer, (str, Path)):
        path = Path(path_or_buffer)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        return pd.read_csv(path)
    return pd.read_csv(path_or_buffer)


def _source_label(path_or_buffer: PathOrBuffer) -> str:
    """Return a readable source label for a path or file-like buffer."""
    if isinstance(path_or_buffer, (str, Path)):
        return str(path_or_buffer)
    return getattr(path_or_buffer, "name", "<buffer>")


def _detect_format(columns: Sequence[str]) -> str:
    """Detect whether CSV columns follow wide or long schema."""
    col_set = {str(c).strip() for c in columns}
    if _LONG_REQUIRED_COLS.issubset(col_set):
        return "long"
    return "wide"


def load_wide_csv(
    path_or_buffer: PathOrBuffer,
    date_format: str | None = None,
) -> MarketData:
    """Load wide-format CSV data (``Date,<TICKER_1>,<TICKER_2>,...``).

    Raw row order, duplicate dates, missing values, non-numeric columns, and
    unparseable date entries (as ``NaT``) are intentionally preserved so that
    :func:`core.validation.validate_prices` can report them explicitly before
    :func:`core.preprocessing.clean_prices` cleans the dataset.

    Args:
        path_or_buffer: Filesystem path or readable file-like object.
        date_format: Optional explicit ``strftime`` format for the ``Date``
            column (defaults to strict ISO 8601).

    Returns:
        :class:`MarketData` with ``format_detected="wide"``.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: If the CSV has no ``Date`` column or no asset columns.
    """
    raw = _read_csv_raw(path_or_buffer)
    raw.columns = [str(c).strip() for c in raw.columns]

    if "Date" not in raw.columns:
        raise ValueError(
            "Wide CSV must contain a 'Date' column. "
            f"Found columns: {list(raw.columns)}"
        )

    asset_cols = [c for c in raw.columns if c != "Date"]
    if not asset_cols:
        raise ValueError("Wide CSV must contain at least one asset price column.")

    index, invalid_dates, was_tz_aware, inferred_format = parse_dates(
        raw["Date"], date_format=date_format
    )
    prices = raw[asset_cols].copy()
    prices.index = index

    metadata: dict[str, Any] = {
        "invalid_date_count": invalid_dates,
        "was_tz_aware": was_tz_aware,
        "original_row_count": len(raw),
    }
    if inferred_format is not None:
        metadata["date_format_inferred"] = inferred_format
        prices.attrs["date_format_inferred"] = inferred_format

    return MarketData(
        prices=prices,
        volume=None,
        source=_source_label(path_or_buffer),
        format_detected="wide",
        metadata=metadata,
    )


def _pivot_long_metric(
    df: pd.DataFrame,
    value_col: str,
    symbol_order: list[str],
) -> pd.DataFrame:
    """Pivot a long metric column while preserving duplicate dates and order.

    If a ``(Date, Symbol)`` pair appears more than once, an occurrence counter
    keeps all rows in the pivoted frame so downstream validation can report
    duplicate dates and preprocessing can apply ``keep="last"``.
    """
    work = df[["_raw_order", "_date_parsed", "Symbol", value_col]].copy()
    work["_occ"] = work.groupby(["_date_parsed", "Symbol"], dropna=False).cumcount()

    row_order = (
        work.groupby(["_date_parsed", "_occ"], dropna=False)["_raw_order"]
        .min()
        .reset_index()
        .sort_values("_raw_order")
    )

    pivoted = work.pivot(
        index=["_date_parsed", "_occ"],
        columns="Symbol",
        values=value_col,
    )
    pivoted = pivoted.reindex(
        pd.MultiIndex.from_frame(row_order[["_date_parsed", "_occ"]])
    )
    pivoted.index = pd.DatetimeIndex(
        pivoted.index.get_level_values("_date_parsed"), name="Date"
    )
    pivoted.columns.name = None

    present_order = [s for s in symbol_order if s in pivoted.columns]
    extra_cols = [c for c in pivoted.columns if c not in present_order]
    return pivoted[present_order + extra_cols]


def load_long_csv(
    path_or_buffer: PathOrBuffer,
    date_format: str | None = None,
) -> MarketData:
    """Load long-format CSV data (``Date,Symbol,Close[,Volume]``).

    Preserves symbol encounter order, duplicate dates, missing values, and
    unparseable dates (as ``NaT``) so downstream validation can inspect the
    exact raw data quality.

    Args:
        path_or_buffer: Filesystem path or readable file-like object.
        date_format: Optional explicit ``strftime`` format for the ``Date``
            column (defaults to strict ISO 8601).

    Returns:
        :class:`MarketData` with ``format_detected="long"`` and ``volume``
        populated if a ``Volume`` column is present.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: If required columns (``Date``, ``Symbol``, ``Close``) are
            missing or the file has no rows.
    """
    raw = _read_csv_raw(path_or_buffer)
    raw.columns = [str(c).strip() for c in raw.columns]

    missing = sorted(_LONG_REQUIRED_COLS - set(raw.columns))
    if missing:
        raise ValueError(
            f"Long CSV is missing required column(s): {missing}. "
            f"Found columns: {list(raw.columns)}"
        )

    if raw.empty:
        raise ValueError("Long CSV contains no data rows.")

    raw = raw.copy()
    raw["Symbol"] = raw["Symbol"].astype(str).str.strip()
    date_index, invalid_dates, was_tz_aware, inferred_format = parse_dates(
        raw["Date"], date_format=date_format
    )
    raw["_date_parsed"] = date_index
    raw["_raw_order"] = range(len(raw))

    symbol_order = list(dict.fromkeys(raw["Symbol"].tolist()))
    prices = _pivot_long_metric(raw, "Close", symbol_order)

    volume: pd.DataFrame | None = None
    if "Volume" in raw.columns:
        volume = _pivot_long_metric(raw, "Volume", symbol_order)

    metadata: dict[str, Any] = {
        "invalid_date_count": invalid_dates,
        "was_tz_aware": was_tz_aware,
        "original_row_count": len(raw),
    }
    if inferred_format is not None:
        metadata["date_format_inferred"] = inferred_format
        prices.attrs["date_format_inferred"] = inferred_format

    return MarketData(
        prices=prices,
        volume=volume,
        source=_source_label(path_or_buffer),
        format_detected="long",
        metadata=metadata,
    )


def load_csv(
    path_or_buffer: PathOrBuffer,
    date_format: str | None = None,
) -> MarketData:
    """Auto-detect wide vs. long CSV format and load into :class:`MarketData`.

    Args:
        path_or_buffer: Filesystem path or readable file-like object.
        date_format: Optional explicit ``strftime`` format passed through to
            :func:`load_wide_csv` or :func:`load_long_csv`.

    Returns:
        :class:`MarketData` from either :func:`load_wide_csv` or
        :func:`load_long_csv`.
    """
    if isinstance(path_or_buffer, (str, Path)):
        raw = _read_csv_raw(path_or_buffer)
        fmt = _detect_format(raw.columns)
        return (
            load_long_csv(path_or_buffer, date_format=date_format)
            if fmt == "long"
            else load_wide_csv(path_or_buffer, date_format=date_format)
        )

    content = path_or_buffer.read()
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    header_cols = pd.read_csv(StringIO(text), nrows=0).columns
    fmt = _detect_format(header_cols)
    loader = load_long_csv if fmt == "long" else load_wide_csv
    data = loader(StringIO(text), date_format=date_format)
    data.source = _source_label(path_or_buffer)
    return data


def _cache_paths(
    tickers: list[str],
    start: str,
    end: str,
    cache_dir: Path,
) -> tuple[Path, Path]:
    """Build deterministic cache file paths for prices and volume."""
    key_str = f"{'_'.join(sorted(tickers))}_{start}_{end}"
    short_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:12]
    stem = f"yf_{short_hash}_{start}_{end}"
    return cache_dir / f"{stem}_prices.csv", cache_dir / f"{stem}_volume.csv"


def _extract_yf_field(
    raw: pd.DataFrame,
    field_name: str,
    tickers: list[str],
) -> pd.DataFrame | None:
    """Extract a single OHLCV field from yfinance output (single or multi)."""
    if raw.empty:
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if field_name not in level0:
            return None
        df = raw[field_name].copy()
        ordered = [t for t in tickers if t in df.columns]
        return df[ordered] if ordered else df

    if field_name in raw.columns:
        return raw[[field_name]].rename(columns={field_name: tickers[0]})
    return None


def _finalize_yf_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure tz-naive, sorted, unique DatetimeIndex for yfinance frames."""
    out = df.copy()
    idx, _, _, _ = parse_dates(out.index)
    out.index = idx
    out = out.sort_index(kind="mergesort")
    out = out[~out.index.duplicated(keep="last")]
    return out


def fetch_yfinance(
    tickers: Sequence[str] | str,
    start: str = config.DEFAULT_START,
    end: str = config.DEFAULT_END,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> MarketData:
    """Download split- and dividend-adjusted close prices via ``yfinance``.

    Uses ``auto_adjust=True`` per ``docs/methodology.md`` Section 1 and caches
    results locally under ``data/processed/``.

    Args:
        tickers: Ticker symbol or sequence of ticker symbols.
        start: Inclusive start date (``YYYY-MM-DD``).
        end: Exclusive end date passed to ``yfinance.download`` (``YYYY-MM-DD``).
        cache_dir: Directory for local CSV cache. Defaults to
            ``config.PROCESSED_DATA_DIR``.
        use_cache: Whether to read/write local cache files.
        refresh: If ``True``, ignore any existing cache and overwrite it with
            freshly downloaded data (when ``use_cache=True``).

    Returns:
        :class:`MarketData` with ``format_detected="yfinance"``, adjusted close
        ``prices``, and ``volume`` when available.

    Raises:
        ValueError: If ``tickers`` is empty or no data is returned for one or
            more requested tickers.
        RuntimeError: If ``yfinance`` is unavailable or the download fails (e.g.,
            offline / network error).
    """
    ticker_list = (
        [tickers.strip().upper()]
        if isinstance(tickers, str)
        else [t.strip().upper() for t in tickers if t.strip()]
    )
    ticker_list = list(dict.fromkeys(ticker_list))
    if not ticker_list:
        raise ValueError("At least one ticker symbol must be provided.")

    target_cache_dir = Path(cache_dir) if cache_dir is not None else config.PROCESSED_DATA_DIR
    prices_cache, volume_cache = _cache_paths(ticker_list, start, end, target_cache_dir)

    if use_cache and not refresh and prices_cache.exists():
        cached_prices = _finalize_yf_frame(load_wide_csv(prices_cache).prices)
        ordered = [t for t in ticker_list if t in cached_prices.columns]
        if len(ordered) == len(ticker_list):
            cached_volume: pd.DataFrame | None = None
            if volume_cache.exists():
                cached_volume = _finalize_yf_frame(load_wide_csv(volume_cache).prices)
                cached_volume = cached_volume[[t for t in ordered if t in cached_volume.columns]]
            return MarketData(
                prices=cached_prices[ordered],
                volume=cached_volume,
                source=f"yfinance cache ({prices_cache.name})",
                format_detected="yfinance",
                metadata={"cache_hit": True, "tickers": ordered, "start": start, "end": end},
            )

    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "The 'yfinance' package is not installed. Run 'pip install -r requirements.txt'."
        ) from exc

    try:
        raw = yf.download(
            tickers=ticker_list,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            group_by="column",
            threads=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download market data for {ticker_list} ({start} to {end}). "
            "Check your internet connection or use offline sample data via load_sample(). "
            f"Underlying error: {exc}"
        ) from exc

    if raw is None or raw.empty:
        raise ValueError(
            f"No market data returned by yfinance for {ticker_list} ({start} to {end}). "
            "Verify ticker symbols exist and that you have network connectivity."
        )

    prices = _extract_yf_field(raw, "Close", ticker_list)
    if prices is None or prices.empty:
        raise ValueError(
            f"yfinance response did not contain 'Close' prices for {ticker_list}."
        )

    prices = _finalize_yf_frame(prices)
    missing_tickers = [t for t in ticker_list if t not in prices.columns or prices[t].isna().all()]
    if missing_tickers:
        raise ValueError(
            f"Ticker(s) not found or returned only missing data: {missing_tickers}. "
            "Check ticker spelling or date range."
        )

    prices = prices[ticker_list]
    volume = _extract_yf_field(raw, "Volume", ticker_list)
    if volume is not None and not volume.empty:
        volume = _finalize_yf_frame(volume)
        vol_cols = [t for t in ticker_list if t in volume.columns]
        volume = volume[vol_cols] if vol_cols else None

    if use_cache:
        target_cache_dir.mkdir(parents=True, exist_ok=True)
        prices.to_csv(prices_cache, index_label="Date")
        if volume is not None:
            volume.to_csv(volume_cache, index_label="Date")

    return MarketData(
        prices=prices,
        volume=volume,
        source=f"yfinance ({', '.join(ticker_list)}, {start} to {end})",
        format_detected="yfinance",
        metadata={
            "cache_hit": False,
            "refreshed": refresh,
            "auto_adjust": True,
            "tickers": ticker_list,
            "start": start,
            "end": end,
        },
    )


def load_sample(path: Path | str | None = None) -> MarketData:
    """Load the bundled offline sample adjusted-close dataset.

    Args:
        path: Optional override path. Defaults to ``config.SAMPLE_PRICES_PATH``.

    Returns:
        :class:`MarketData` loaded from ``data/sample_prices.csv``.
    """
    sample_path = Path(path) if path is not None else config.SAMPLE_PRICES_PATH
    data = load_wide_csv(sample_path)
    data.metadata["sample"] = True
    return data
