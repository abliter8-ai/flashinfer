"""Versioned tuning decisions indexed by candidate program identities."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import _flashinfer_filelock as filelock

from .types import FrozenMapping


def _json(value):
    if isinstance(value, FrozenMapping):
        value = value.to_dict()
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def cache_identity(
    namespace: Mapping[str, object], device_ordinal: int, *, cache_policy: str = "cold"
):
    import torch

    if cache_policy not in ("cold", "warm"):
        raise ValueError("cache_policy must be cold or warm")
    raw_version = os.environ.get("B12X_TUNING_CACHE_VERSION", "1")
    try:
        version = int(raw_version)
    except ValueError:
        raise ValueError(
            "B12X_TUNING_CACHE_VERSION must be a positive integer"
        ) from None
    if version <= 0:
        raise ValueError("B12X_TUNING_CACHE_VERSION must be a positive integer")
    with torch.cuda.device(device_ordinal):
        name = torch.cuda.get_device_name(device_ordinal).strip()
        if not name:
            raise RuntimeError("CUDA device name is unavailable")
        properties = torch.cuda.get_device_properties(device_ordinal)
        # Key on the silicon, not the product label. One part ships under
        # several names (for example RTX PRO 6000 Blackwell "Workstation
        # Edition" and "Max-Q Workstation Edition"), so a tensor-parallel group
        # that mixes those labels would otherwise fail reconcile() across ranks
        # even though every rank can reuse the same decisions. Reported total
        # memory is excluded for the same reason: those two labels report it
        # several MiB apart. The name is still read above so an unusable device
        # fails closed.
        from .._lib.utils.device import clamp_sm_count

        sm_count = clamp_sm_count(device_ordinal, int(properties.multi_processor_count))
        return {
            "schema_version": 23,
            "tuning_cache_version": version,
            "measurement": "stream_gated_events_v3"
            if cache_policy == "cold"
            else "stream_gated_events_v3_warm",
            "namespace": dict(namespace),
            "compute_capability": [int(properties.major), int(properties.minor)],
            "sm_count": sm_count,
        }


class SelectionCache:
    """Locked reload/merge/atomic publication prevents concurrent lost updates."""

    def __init__(self, root: str | Path, identity: Mapping[str, object]):
        self.identity = json.loads(_json(identity))
        if self.identity.get("schema_version") != 23:
            raise ValueError("preparation selection cache requires schema 23")
        version = self.identity.get("tuning_cache_version")
        if type(version) is not int or version <= 0:
            raise ValueError("selection cache requires a positive tuning_cache_version")
        self.path = Path(root) / f"{digest(self.identity)}.json"
        self._content_sha256 = None
        self._records_len_at_digest = 0
        self.records, self._content_sha256, self._records_len_at_digest = (
            self._read_disk()
        )
        self._agreed_records = None
        self._pending = {}
        # Deferred saves accumulate in memory and reach the file in one locked
        # merge per flush instead of one per record.
        self.deferred = False

    def _read_disk(self):
        if not self.path.exists():
            content_sha256 = hashlib.sha256(
                _json({"identity": self.identity, "records": {}}).encode("utf-8")
            ).hexdigest()
            return {}, content_sha256, 0
        raw = self.path.read_bytes()
        content_sha256 = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"identity", "records"}:
            raise ValueError("invalid preparation selection cache")
        if payload["identity"] != self.identity:
            raise ValueError("selection identity differs from its cache key")
        records = payload["records"]
        return records, content_sha256, len(records)

    def snapshot_digest(self) -> dict[str, object]:
        """Return a compact content digest for cross-rank cache sync skip."""
        records = self.records if self._agreed_records is None else self._agreed_records
        if (
            self._agreed_records is None
            and self._content_sha256 is not None
            and not self._pending
            and len(records) == self._records_len_at_digest
        ):
            content_sha256 = self._content_sha256
        else:
            content_sha256 = hashlib.sha256(
                _json({"identity": self.identity, "records": records}).encode("utf-8")
            ).hexdigest()
            if self._agreed_records is None and not self._pending:
                self._content_sha256 = content_sha256
                self._records_len_at_digest = len(records)
        return {
            "version": 1,
            "sha256": content_sha256,
            "record_count": len(records),
        }

    def reconcile_if_matching_digests(self, snapshots) -> bool:
        """Skip full JSON reconciliation when every rank already sees identical records."""
        if not snapshots:
            return False
        local_digest = self.snapshot_digest()
        for snapshot in snapshots:
            if snapshot.identity.to_dict() != self.identity:
                raise ValueError("tuning cache identities differ across ranks")
        if any(snapshot.digest is None for snapshot in snapshots):
            return False
        first = snapshots[0].digest
        if any(
            snapshot.digest.get("version") != local_digest["version"]
            or snapshot.digest.get("sha256") != local_digest["sha256"]
            or snapshot.digest.get("record_count") != local_digest["record_count"]
            or snapshot.digest.get("sha256") != first.get("sha256")
            for snapshot in snapshots
        ):
            return False
        source = self.records if self._agreed_records is None else self._agreed_records
        self._agreed_records = dict(source)
        return True

    def get(self, key):
        records = self.records if self._agreed_records is None else self._agreed_records
        record = records.get(key)
        return None if record is None else FrozenMapping(record)

    def reconcile(self, snapshots):
        """Use the first completed record in rank order for this session.

        Executable artifacts remain local. Only selection metadata is shared;
        preparation still compiles and primes each selected configuration locally.
        """
        agreed = {}
        for snapshot in snapshots:
            if snapshot.identity.to_dict() != self.identity:
                raise ValueError("tuning cache identities differ across ranks")
            records = snapshot.records.to_dict()
            for key, record in records.items():
                agreed.setdefault(key, record)
        self._agreed_records = agreed

    def set_agreed_records(self, records: Mapping[str, object]) -> None:
        """Install pre-reconciled selection records for cross-rank agreement."""
        self._agreed_records = dict(records)

    def flush(self):
        """Merge pending records into the file under its lock.

        Entries marked ``overwrite=False`` insert only when absent on disk so
        non-leader ranks cannot clobber an authoritative or reconciled entry.
        A key first seeded by a non-leader rank remains unchanged until rank 0
        or a post-consensus ``selected_configs`` pass overwrites it. Disk
        writes are skipped when all pending entries are already satisfied on
        disk, and in-memory ``self.records`` is not polluted with foreign keys
        written concurrently by peer processes mid-session.
        """
        if not self._pending:
            return
        pending, self._pending = self._pending, {}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_suffix(".lock").open("a") as lock:
                filelock.lock(lock.fileno())
                disk_records, disk_sha, _ = self._read_disk()
                merged = dict(disk_records)
                changed = False
                for key, (record, overwrite) in pending.items():
                    if not overwrite and key in merged:
                        continue
                    if merged.get(key) != record:
                        merged[key] = record
                        changed = True
                if changed:
                    encoded = _json(
                        {"identity": self.identity, "records": merged}
                    ).encode("utf-8")
                    content_sha256 = hashlib.sha256(encoded).hexdigest()
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=self.path.parent,
                            suffix=".tmp",
                            delete=False,
                        ) as stream:
                            temporary = stream.name
                            stream.write(encoded)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, self.path)
                    finally:
                        if temporary is not None and os.path.exists(temporary):
                            os.unlink(temporary)
                else:
                    content_sha256 = disk_sha
                if merged == self.records:
                    self._content_sha256 = content_sha256
                    self._records_len_at_digest = len(self.records)
                else:
                    self._content_sha256 = None
        except BaseException:
            restored = dict(pending)
            for key, (record, overwrite) in self._pending.items():
                prev = restored.get(key)
                restored[key] = (
                    record,
                    overwrite or (prev is not None and prev[1]),
                )
            self._pending = restored
            raise

    def save(
        self,
        key,
        *,
        assignment,
        config,
        coverage,
        programs,
        overwrite: bool = True,
    ):
        """Record a completed selection; it reaches the file at the next flush."""
        record = {
            "assignment": FrozenMapping(assignment).to_dict(),
            "config": FrozenMapping(config).to_dict(),
            "coverage": FrozenMapping(coverage).to_dict(),
            "programs": [
                list(item)
                for item in sorted(
                    {(program.dialect, program.key) for program in programs}
                )
            ],
        }
        update = {key: record}
        self.records.update(update)
        if self._agreed_records is not None:
            self._agreed_records.update(update)
        prev = self._pending.get(key)
        effective_overwrite = bool(overwrite) or (prev is not None and prev[1])
        self._pending[key] = (record, effective_overwrite)
        self._content_sha256 = None
        if not self.deferred or len(self._pending) >= 64:
            self.flush()
