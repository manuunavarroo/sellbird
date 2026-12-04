"""The migration runner when several connections reach a new database at once.

The dashboard's first load fires several requests together, each calling
init_db; the agent may start at the same moment. Each must see the others'
work instead of running a migration twice ("duplicate column name").
"""

import asyncio
import os
import sqlite3
import tempfile

import aiosqlite
import pytest

from sellbird.state import MIGRATIONS, StateManager, _sql_statements


@pytest.mark.asyncio
async def test_concurrent_first_init_runs_each_migration_once():
    for _ in range(5):  # a race: give it several chances to show
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "sellbird.db")
            managers = [StateManager(db_path) for _ in range(8)]
            results = await asyncio.gather(
                *(m.init_db() for m in managers), return_exceptions=True
            )
            assert [r for r in results if isinstance(r, BaseException)] == []
            async with aiosqlite.connect(db_path) as db:
                async with db.execute("PRAGMA user_version") as cursor:
                    assert (await cursor.fetchone())[0] == len(MIGRATIONS)


@pytest.mark.asyncio
async def test_init_skips_a_migration_another_connection_finished():
    """Read version 3, then lose the race for v4: v4 must not run again."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "sellbird.db")
        setup = sqlite3.connect(db_path)
        setup.execute("PRAGMA journal_mode=WAL")
        for script in MIGRATIONS[:3]:
            setup.executescript(script)
        setup.execute("PRAGMA user_version = 3")
        setup.commit()
        setup.close()

        # A rival is mid-way through v4: it holds the write lock, and its
        # work isn't committed, so init_db still reads version 3.
        rival = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        rival.execute("BEGIN IMMEDIATE")
        for statement in _sql_statements(MIGRATIONS[3]):
            rival.execute(statement)
        rival.execute("PRAGMA user_version = 4")

        init = asyncio.create_task(StateManager(db_path).init_db())
        await asyncio.sleep(0.5)  # init_db reads v3, then waits for the lock
        assert not init.done()
        rival.execute("COMMIT")
        rival.close()
        await asyncio.wait_for(init, timeout=10)

        async with aiosqlite.connect(db_path) as db:
            async with db.execute("PRAGMA user_version") as cursor:
                assert (await cursor.fetchone())[0] == len(MIGRATIONS)


@pytest.mark.asyncio
async def test_failed_migration_rolls_back_and_keeps_version(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "sellbird.db")
        broken = list(MIGRATIONS) + [
            "CREATE TABLE half_done (id TEXT);\nSELECT * FROM no_such_table;"
        ]
        monkeypatch.setattr("sellbird.state.MIGRATIONS", broken)
        with pytest.raises(sqlite3.OperationalError):
            await StateManager(db_path).init_db()
        async with aiosqlite.connect(db_path) as db:
            async with db.execute("PRAGMA user_version") as cursor:
                assert (await cursor.fetchone())[0] == len(MIGRATIONS)
            async with db.execute(
                "SELECT name FROM sqlite_master WHERE name = 'half_done'"
            ) as cursor:
                assert await cursor.fetchone() is None


def test_sql_statements_keeps_trigger_bodies_whole():
    script = """
    -- a comment; with a semicolon
    CREATE TABLE t (a TEXT DEFAULT 'x;y');
    CREATE TRIGGER trg BEFORE INSERT ON t
    BEGIN
        SELECT RAISE(ABORT, 'no; never');
    END;
    CREATE INDEX i ON t(a); CREATE INDEX j ON t(a);
    -- trailing comment
    """
    statements = _sql_statements(script)
    assert len(statements) == 4
    assert statements[1].startswith("CREATE TRIGGER") and statements[1].endswith("END;")


def test_sql_statements_matches_executescript_for_every_migration():
    by_script = sqlite3.connect(":memory:")
    by_statement = sqlite3.connect(":memory:")
    for script in MIGRATIONS:
        by_script.executescript(script)
        for statement in _sql_statements(script):
            by_statement.execute(statement)
    schema = "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
    assert by_statement.execute(schema).fetchall() == by_script.execute(schema).fetchall()


def test_sql_statements_refuses_an_unfinished_statement():
    with pytest.raises(ValueError):
        _sql_statements("CREATE TABLE t (a TEXT);\nCREATE TABLE u (b TEXT)")
