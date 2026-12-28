from pathlib import Path

from src.storage.checkpoints import CheckpointStore


def test_checkpoint_store_roundtrip_and_clear(tmp_path: Path):
    store = CheckpointStore(tmp_path / "checkpoints")
    assert not store.is_completed("bronze_comments", "2026-12-27", "p1")
    assert store.get_completed_ids("bronze_comments", "2026-12-27") == set()

    store.mark_completed("bronze_comments", "2026-12-27", "p1", metadata={"comments": 120})
    store.mark_batch_completed("bronze_comments", "2026-12-27", ["p2", "p3"])

    # Reload via a brand new store instance to verify disk persistence
    reloaded = CheckpointStore(tmp_path / "checkpoints")
    assert reloaded.is_completed("bronze_comments", "2026-12-27", "p1")
    assert reloaded.get_completed_ids("bronze_comments", "2026-12-27") == {"p1", "p2", "p3"}
    assert not list((tmp_path / "checkpoints").glob("*.tmp"))

    reloaded.clear("bronze_comments", "2026-12-27")
    assert reloaded.get_completed_ids("bronze_comments", "2026-12-27") == set()
