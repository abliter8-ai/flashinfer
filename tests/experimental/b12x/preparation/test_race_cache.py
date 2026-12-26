"""Transactional tuning progress survives process loss and concurrent ranks."""

import multiprocessing
import os

import pytest

from b12x.preparation._race_cache import RaceCache, RaceCheckpoint


def _crash_writer(path):
    cache = RaceCache(path)
    cache.save("race", RaceCheckpoint({0: 3.0, 1: 1.0}, 1))
    cache.connection.execute("BEGIN IMMEDIATE")
    cache.connection.execute("DELETE FROM races_v1")
    os._exit(17)


def _rank_writer(path, rank):
    cache = RaceCache(path)
    for count in range(1, 6):
        cache.save(str(rank), RaceCheckpoint({i: 1.0 + i for i in range(count)}, 0))
    cache.close()


def test_committed_batch_survives_process_exit_and_uncommitted_transaction(tmp_path):
    path = tmp_path / "progress.sqlite3"
    process = multiprocessing.get_context("spawn").Process(
        target=_crash_writer, args=(path,)
    )
    process.start()
    process.join(30)
    try:
        assert process.exitcode == 17
        cache = RaceCache(path)
        try:
            assert cache.load("race") == RaceCheckpoint({0: 3.0, 1: 1.0}, 1)
            assert cache.load("other-race") is None
        finally:
            cache.close()
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def test_concurrent_ranks_keep_independent_checkpoints(tmp_path):
    path = tmp_path / "progress.sqlite3"
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_rank_writer, args=(path, rank)) for rank in range(4)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
        cache = RaceCache(path)
        try:
            for rank in range(4):
                assert cache.load(str(rank)) == RaceCheckpoint(
                    {i: 1.0 + i for i in range(5)}, 0
                )
            cache.save("0", RaceCheckpoint({0: 2.0}, 0))
            assert len(cache.load("0").measurements) == 5
        finally:
            cache.close()
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()


def test_ledger_records_append_in_order_and_filter_by_key(tmp_path):
    cache = RaceCache(tmp_path / "progress.sqlite3")
    try:
        cache.append_ledger(
            "a", shard_index=0, shard_count=1, session="s1", record={"n": 1}
        )
        cache.append_ledger(
            "b", shard_index=1, shard_count=2, session="s2", record={"n": 2}
        )
        cache.append_ledger(
            "a", shard_index=0, shard_count=1, session="s3", record={"n": 3}
        )
        rows = cache.ledger_records()
        assert [row["record"]["n"] for row in rows] == [1, 2, 3]
        assert [row["id"] for row in rows] == sorted(row["id"] for row in rows)
        assert [row["session"] for row in cache.ledger_records("a")] == ["s1", "s3"]
        assert cache.ledger_records("b")[0]["shard_count"] == 2
        assert cache.ledger_records("missing") == []
        with pytest.raises(ValueError):
            cache.append_ledger(
                "c",
                shard_index=0,
                shard_count=1,
                session="s",
                record={"x": float("nan")},
            )
        assert len(cache.ledger_records()) == 3
    finally:
        cache.close()
    # Reopening an existing database keeps the appended records.
    cache = RaceCache(tmp_path / "progress.sqlite3")
    try:
        assert len(cache.ledger_records()) == 3
    finally:
        cache.close()


def test_race_cache_schema_ready_fast_path_recreates_index_and_keeps_synchronous_full(
    tmp_path, monkeypatch
):
    import sqlite3
    from b12x.preparation import _race_cache

    path = tmp_path / "progress.sqlite3"
    cache = RaceCache(path)
    try:
        assert (
            cache.connection.execute("PRAGMA journal_mode").fetchone()[0].lower()
            == "wal"
        )
        # SQLite synchronous=FULL corresponds to integer 2.
        assert cache.connection.execute("PRAGMA synchronous").fetchone()[0] == 2
    finally:
        cache.close()

    # Warm open skips FileLock when WAL + required tables + ledger_v1_key exist.
    monkeypatch.setattr(
        _race_cache,
        "FileLock",
        lambda *args, **kwargs: pytest.fail("warm RaceCache open acquired FileLock"),
    )
    warm = RaceCache(path)
    try:
        assert warm.connection.execute("PRAGMA synchronous").fetchone()[0] == 2
    finally:
        warm.close()

    # Dropping ledger_v1_key causes _schema_ready() to return False and recreate it.
    monkeypatch.undo()
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP INDEX ledger_v1_key")
        conn.commit()
    finally:
        conn.close()

    reopened = RaceCache(path)
    try:
        index_row = reopened.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND name = 'ledger_v1_key'"
        ).fetchone()
        assert index_row is not None
        assert reopened.connection.execute("PRAGMA synchronous").fetchone()[0] == 2
    finally:
        reopened.close()


def test_race_checkpoint_playoff_metadata_is_backward_compatible_and_monotonic(
    tmp_path,
):
    path = tmp_path / "progress.sqlite3"
    cache = RaceCache(path)
    try:
        # Legacy payloads omit batches_run, playoff_done, and batch_winners.
        cache.connection.execute(
            "INSERT INTO races_v1 (key, measured_count, payload) VALUES (?, ?, ?)",
            ("legacy", 2, '{"measurements":[[0,3.0],[1,1.0]],"champion":1}'),
        )
        legacy = cache.load("legacy")
        assert legacy == RaceCheckpoint({0: 3.0, 1: 1.0}, 1)
        assert legacy.batches_run is None
        assert legacy.playoff_done is False
        assert legacy.batch_winners == ()

        done_checkpoint = RaceCheckpoint(
            {0: 9.5, 1: 10.8, 2: 11.5, 3: 10.5},
            0,
            batches_run=4,
            playoff_done=True,
            batch_winners=(0, 3, 1),
        )
        cache.save("race", done_checkpoint)
        assert cache.load("race") == done_checkpoint

        # A slower writer at the same measured_count without playoff_done must
        # not regress a completed playoff checkpoint.
        cache.save(
            "race",
            RaceCheckpoint(
                {0: 11.8, 1: 10.8, 2: 13.0, 3: 11.1},
                1,
                batches_run=4,
                playoff_done=False,
                batch_winners=(0, 3, 1),
            ),
        )
        assert cache.load("race") == done_checkpoint

        # Strictly more measured candidates still supersede an earlier entry.
        larger = RaceCheckpoint(
            {0: 9.5, 1: 10.8, 2: 11.5, 3: 10.5, 4: 12.0},
            0,
            batches_run=5,
            playoff_done=False,
            batch_winners=(0, 3, 1),
        )
        cache.save("race", larger)
        assert cache.load("race") == larger
    finally:
        cache.close()
