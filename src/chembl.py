"""Download hERG bioactivity data from the ChEMBL REST API, with provenance.

Why not `chembl_webresource_client`: the official client's last release was 2024 and its
declared Python support stops at 3.11. The REST API itself is stable and paging it is
~50 lines, so the project depends on `requests` instead of an unmaintained wrapper.

Why the manifest matters: ChEMBL ships a new release every few months, and the same query
returns more rows after each one. Without recording the release version, the row count and
a hash of the payload, "I got RMSE 0.62" is not reproducible. Every downstream stage reads
the cached parquet, never the live API, so a run is frozen until you explicitly refresh.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import requests

log = logging.getLogger(__name__)

# Only these fields are requested. `only=` shrinks the payload a lot, and every field
# here is either the measurement itself or provenance we need for curation and splits.
ACTIVITY_FIELDS = (
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "document_chembl_id",
    "document_year",
    "target_chembl_id",
    "data_validity_comment",
    "activity_comment",
    "potential_duplicate",
    "src_id",
)


@dataclass(frozen=True)
class Manifest:
    """Everything needed to say *which* ChEMBL snapshot a result came from."""

    target_chembl_id: str
    chembl_release: str
    chembl_release_date: str
    retrieved_at_utc: str
    standard_types: tuple[str, ...]
    n_rows: int
    n_unique_molecules: int
    n_unique_documents: int
    sha256: str

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _get(url: str, params: dict[str, Any] | None, timeout: int, retries: int) -> dict[str, Any]:
    """GET with exponential backoff. A transient 502 from EBI should not kill a 20-page pull."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout,
                                headers={"Accept": "application/json"})
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
            sleep_s = 2.0 * (2**attempt)
            log.warning("ChEMBL request failed (attempt %d/%d): %s - retrying in %.0fs",
                        attempt + 1, retries, exc, sleep_s)
            time.sleep(sleep_s)
    raise RuntimeError(f"ChEMBL request failed after {retries} attempts: {last}")


def chembl_status(cfg_chembl: dict[str, Any]) -> tuple[str, str]:
    """Return (release name, release date). Recorded in the manifest."""
    data = _get(f"{cfg_chembl['base_url']}/status.json", None,
                cfg_chembl["timeout_s"], cfg_chembl["retries"])
    return str(data.get("chembl_db_version", "unknown")), str(data.get("chembl_release_date", ""))


def _iter_activity_pages(cfg_chembl: dict[str, Any], standard_type: str) -> Iterator[list[dict]]:
    """Page through /activity. ChEMBL caps `limit` at 1000 regardless of what you ask for."""
    base = cfg_chembl["base_url"]
    params = {
        "target_chembl_id": cfg_chembl["target"],
        "standard_type": standard_type,
        "limit": cfg_chembl["page_size"],
        "offset": 0,
        "only": ",".join(ACTIVITY_FIELDS),
    }
    url = f"{base}/activity.json"
    total: int | None = None
    fetched = 0
    while True:
        data = _get(url, params, cfg_chembl["timeout_s"], cfg_chembl["retries"])
        page = data.get("activities", [])
        meta = data.get("page_meta", {})
        if total is None:
            total = int(meta.get("total_count", 0))
            log.info("%s: %d records to fetch", standard_type, total)
        if not page:
            break
        fetched += len(page)
        log.info("%s: %d/%d", standard_type, fetched, total)
        yield page
        nxt = meta.get("next")
        if not nxt:
            break
        # `next` is a relative path already carrying limit/offset/only.
        url, params = f"https://www.ebi.ac.uk{nxt}", None


def download_activities(cfg: dict[str, Any], force_refresh: bool = False) -> tuple[pd.DataFrame, Manifest]:
    """Fetch (or load from cache) every activity record of the configured types.

    The cache is keyed only by target, so refreshing is an explicit choice: pass
    --refresh-data on the command line when you actually want a newer ChEMBL release.
    """
    c = cfg["chembl"]
    raw_dir = cfg["_paths"].raw
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f"activities_{c['target']}.parquet"
    manifest_path = raw_dir / f"activities_{c['target']}.manifest.json"

    if cache.exists() and manifest_path.exists() and not force_refresh:
        df = pd.read_parquet(cache)
        man = Manifest(**json.loads(manifest_path.read_text(encoding="utf-8")))
        log.info("Loaded %d cached activity rows (%s)", len(df), man.chembl_release)
        return df, man

    release, release_date = chembl_status(c)
    frames = []
    for stype in c["standard_types"]:
        rows = [r for page in _iter_activity_pages(c, stype) for r in page]
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        raise RuntimeError("ChEMBL returned no activity rows - check the target id and network.")
    df = pd.concat(frames, ignore_index=True)

    # Hash the payload, not the file: parquet bytes are not stable across library versions.
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(df.astype(str), index=False).values.tobytes()
    ).hexdigest()
    man = Manifest(
        target_chembl_id=c["target"],
        chembl_release=release,
        chembl_release_date=release_date,
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        standard_types=tuple(c["standard_types"]),
        n_rows=len(df),
        n_unique_molecules=int(df["molecule_chembl_id"].nunique()),
        n_unique_documents=int(df["document_chembl_id"].nunique()),
        sha256=digest,
    )
    df.to_parquet(cache, index=False)
    man.to_json(manifest_path)
    log.info("Downloaded %d rows (%s), cached at %s", len(df), release, cache)
    return df, man
