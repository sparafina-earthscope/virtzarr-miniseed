"""Station metadata, fetched live from EarthScope's ``fdsnws-station`` service.

The service is the source of truth for station metadata, so the reader asks it
rather than trusting a copy stored in the repository. :func:`fetch_station_metadata`
takes inventory rows (see :func:`~earthscope_virtual.inventory.open_inventory`)
and returns one row of discovery fields per channel, for the channel epoch in
force at the channel's last sample.

It asks for whole networks in the service's text format, limited to the
inventory's time span: one ``level=channel`` query (coordinates, orientation,
sensor, sensitivity) and one ``level=station`` query (site names) per
``networks_per_request`` networks, then matches channels locally. For
processing (instrument response), query the service for the time window you
process instead, e.g. with ObsPy.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import httpx

DEFAULT_STATION_URL = "https://service.earthscope.org/fdsnws/station/1/"
STATION_COLUMNS = (
    "site", "latitude", "longitude", "elevation", "depth", "azimuth", "dip",
    "sensor", "units", "scale", "epoch_start", "epoch_end",
)
_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
# Where each epoch's start time is in the text format's rows (its end follows).
_CHANNEL_START, _STATION_START = 15, 6


def fetch_station_metadata(
    inventory: pd.DataFrame,
    *,
    url: str = DEFAULT_STATION_URL,
    networks_per_request: int = 50,
    timeout: float = 120.0,
    retries: int = 3,
) -> pd.DataFrame:
    """Station metadata for each channel of ``inventory``, indexed by ``path``.

    ``inventory`` needs the columns ``path``, ``network``, ``station``,
    ``location``, ``channel``, ``start`` and ``end`` (as
    :func:`~earthscope_virtual.inventory.open_inventory` returns). Each row
    describes the channel epoch in force at ``end``: the epoch covering it,
    else the latest one starting before it, else the earliest. Channels the
    service does not know get empty strings, NaN and NaT.

    Columns: ``site``, ``latitude``, ``longitude``, ``elevation`` (m),
    ``depth`` (m), ``azimuth``, ``dip`` (degrees), ``sensor``, ``units`` (of
    ``scale``, e.g. ``m/s``), ``scale`` (overall sensitivity), and the epoch's
    ``epoch_start`` / ``epoch_end`` (NaT: open).
    """
    import httpx  # here, not at module level: workers decoding chunks never need it

    if networks_per_request < 1:
        raise ValueError(f"networks_per_request must be at least 1, got {networks_per_request}")
    rows = inventory[["path", "network", "station", "location", "channel", "start", "end"]]
    channel_epochs: dict[tuple[str, ...], list[list[str]]] = {}
    station_epochs: dict[tuple[str, ...], list[list[str]]] = {}
    if len(rows):
        window = {"starttime": _time(rows["start"].min()), "endtime": _time(rows["end"].max())}
        networks = sorted(rows["network"].unique())
        with httpx.Client(timeout=timeout) as client:
            for lo in range(0, len(networks), networks_per_request):
                params = {"net": ",".join(networks[lo:lo + networks_per_request]), "format": "text", **window}
                for f in _query(client, url, {**params, "level": "channel"}, retries):
                    channel_epochs.setdefault(tuple(f[:4]), []).append(f)
                for f in _query(client, url, {**params, "level": "station"}, retries):
                    station_epochs.setdefault(tuple(f[:2]), []).append(f)

    out = []
    for r in rows.to_dict("records"):
        at = pd.Timestamp(r["end"])
        ch = _epoch_at(
            channel_epochs.get((r["network"], r["station"], r["location"], r["channel"]), []), at, _CHANNEL_START
        )
        st = _epoch_at(station_epochs.get((r["network"], r["station"]), []), at, _STATION_START)
        out.append({
            "path": r["path"],
            "site": st[5] if st else "",
            "latitude": _float(ch, 4),
            "longitude": _float(ch, 5),
            "elevation": _float(ch, 6),
            "depth": _float(ch, 7),
            "azimuth": _float(ch, 8),
            "dip": _float(ch, 9),
            "sensor": ch[10] if ch else "",
            "units": ch[13] if ch else "",
            "scale": _float(ch, 11),
            "epoch_start": _timestamp(ch[15]) if ch else pd.NaT,
            "epoch_end": _timestamp(ch[16]) if ch else pd.NaT,
        })
    return pd.DataFrame(out, columns=["path", *STATION_COLUMNS]).set_index("path")


def _query(client: httpx.Client, url: str, params: dict[str, str], retries: int) -> list[list[str]]:
    """Rows (``|``-separated fields) of a text-format query; empty when nothing matches (204)."""
    import httpx

    for attempt in range(retries + 1):
        try:
            response = client.get(url.rstrip("/") + "/query", params=params)
        except httpx.TransportError:
            if attempt == retries:
                raise
        else:
            if response.status_code == 204:
                return []
            if response.status_code not in _RETRY_STATUS or attempt == retries:
                response.raise_for_status()
                lines = response.text.splitlines()
                return [line.split("|") for line in lines if line.strip() and not line.startswith("#")]
        time.sleep(2.0 * 2**attempt)
    raise AssertionError("unreachable")


def _epoch_at(epochs: list[list[str]], at: pd.Timestamp, start: int) -> list[str] | None:
    """The epoch covering ``at`` (``[start, end)``), else the latest starting before it, else the earliest.

    ``start`` is the index of the epoch's start-time field; its end time follows it.
    """
    if not epochs:
        return None
    ordered = sorted(epochs, key=lambda f: _timestamp(f[start]))
    before = [f for f in ordered if _timestamp(f[start]) <= at]
    for f in reversed(before):
        end = _timestamp(f[start + 1])
        if pd.isna(end) or at < end:
            return f
    return before[-1] if before else ordered[0]


def _float(fields: list[str] | None, i: int) -> float:
    try:
        return float(fields[i]) if fields else float("nan")
    except ValueError:  # empty field
        return float("nan")


def _time(value: Any) -> str:
    return str(np.datetime64(value, "s"))


def _timestamp(value: str) -> Any:
    """``value`` as a pandas Timestamp; NaT if empty (an open epoch)."""
    return pd.Timestamp(value) if value.strip() else pd.NaT
