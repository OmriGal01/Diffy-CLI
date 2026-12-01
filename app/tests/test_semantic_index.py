"""Unit tests for diffy.semantic_index (mocked embedder, zero model downloads)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from diffy.semantic_index import (
    FastEmbedder,
    SemanticCodeIndex,
    WORKSPACE_INDEX_DIR_NAME,
    format_semantic_search_result,
)
from diffy.workspace import Workspace


class KeywordFakeEmbedder:
    """Deterministic bag-of-concepts fake embedder for fast offline unit tests."""

    _CONCEPTS: tuple[tuple[str, ...], ...] = (
        ("json", "load", "disk", "storage", "file"),
        ("corrupt", "missing", "recover", "unreadable", "jsondecodeerror", "ioerror"),
        ("save", "write", "dump", "persist"),
        ("average", "mean", "divide"),
        ("total", "sum"),
        ("min", "smallest", "minimum"),
        ("category", "group", "alphabetical", "sort"),
        ("cli", "argv", "numeric", "number", "reject", "valueerror", "usage"),
    )

    def __init__(self, model_name: str = "fake/test-embedder") -> None:
        self.model_name = model_name
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def status_message(self) -> str:
        return "ready"

    def start_background_warmup(
        self,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        return None

    def wait_until_ready(
        self,
        on_waiting: Callable[[str], None] | None = None,
    ) -> tuple[bool, str | None]:
        return True, None

    def _encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.zeros(len(self._CONCEPTS), dtype=np.float32)
        for idx, keywords in enumerate(self._CONCEPTS):
            vec[idx] = float(sum(1 for kw in keywords if kw in lower))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_passages(
        self,
        texts: Sequence[str],
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        self.passage_calls.append(list(texts))
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(
        self,
        text: str,
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        self.query_calls.append(text)
        return self._encode_one(text)


def test_semantic_index_builds_caches_and_reuses_without_reembedding(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file(
        "storage.py",
        "def load_expenses(path):\n    '''Recover empty list on missing or corrupt json.'''\n    return []\n",
    )
    workspace.write_file(
        "analytics.py",
        "def calculate_average(items):\n    '''Compute mean amount.'''\n    return 0.0\n",
    )
    workspace.write_file(".env", "OPENROUTER_API_KEY=super-secret\n")

    embedder = KeywordFakeEmbedder()
    index = SemanticCodeIndex(workspace=workspace, embedder=embedder)

    result = index.search("missing or corrupt json file", top_k=2)
    assert len(embedder.passage_calls) == 1
    assert result.refresh_stats.added_files == 2
    assert result.refresh_stats.total_chunks == 2
    assert result.hits[0].chunk.path == "storage.py"
    assert result.hits[0].chunk.symbol == "load_expenses"
    assert (tmp_path / WORKSPACE_INDEX_DIR_NAME / "index_meta.json").is_file()
    assert (tmp_path / WORKSPACE_INDEX_DIR_NAME / "embeddings.npz").is_file()
    # Secrets and cache itself must stay excluded from workspace discovery and index.
    assert all(chunk.path not in {".env", ".diffy_cache"} for chunk in index.chunks)

    # Fresh SemanticCodeIndex instance loads persisted cache with ZERO passage re-embedding.
    embedder_reloaded = KeywordFakeEmbedder()
    index_reloaded = SemanticCodeIndex(workspace=workspace, embedder=embedder_reloaded)
    result2 = index_reloaded.search("compute mean", top_k=2)
    assert len(embedder_reloaded.passage_calls) == 0
    assert result2.refresh_stats.unchanged_files == 2
    assert result2.refresh_stats.rebuilt is False
    assert result2.hits[0].chunk.symbol == "calculate_average"


def test_semantic_index_incremental_add_edit_delete_updates_line_ranges(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file(
        "storage.py",
        "def load_expenses(path):\n    '''Load json file.'''\n    return []\n",
    )
    workspace.write_file(
        "analytics.py",
        "def calculate_total(items):\n    '''Sum total.'''\n    return 0.0\n",
    )

    embedder = KeywordFakeEmbedder()
    index = SemanticCodeIndex(workspace=workspace, embedder=embedder)
    first_stats = index.refresh()
    assert first_stats.added_files == 2
    assert len(embedder.passage_calls) == 1

    # 1. Edit analytics.py (shift calculate_total down by 3 lines) -> only analytics.py re-embedded.
    workspace.write_file(
        "analytics.py",
        "# line 1\n# line 2\n# line 3\ndef calculate_total(items):\n    '''Sum total.'''\n    return 0.0\n",
    )
    edit_stats = index.refresh()
    assert edit_stats.updated_files == 1
    assert edit_stats.unchanged_files == 1
    assert len(embedder.passage_calls) == 2
    assert len(embedder.passage_calls[-1]) == 1  # only the edited chunk!

    after_edit = index.search("sum total", top_k=1)
    assert after_edit.hits[0].chunk.symbol == "calculate_total"
    assert after_edit.hits[0].chunk.start_line == 4
    assert after_edit.hits[0].chunk.end_line == 6

    # 2. Add a brand-new file -> only the new file is embedded.
    workspace.write_file(
        "cli.py",
        "def parse_cli():\n    '''Reject non-numeric argv.'''\n    pass\n",
    )
    add_stats = index.refresh()
    assert add_stats.added_files == 1
    assert add_stats.unchanged_files == 2
    assert len(embedder.passage_calls) == 3
    assert len(embedder.passage_calls[-1]) == 1

    # 3. Delete storage.py -> removed cleanly with zero passage embeddings.
    (tmp_path / "storage.py").unlink()
    del_stats = index.refresh()
    assert del_stats.removed_files == 1
    assert del_stats.unchanged_files == 2
    assert len(embedder.passage_calls) == 3  # no new embeddings needed for a deletion
    assert all(chunk.path != "storage.py" for chunk in index.chunks)


def test_semantic_index_rebuilds_when_model_changes_or_cache_corrupt(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("a.py", "def calculate_total():\n    return 1\n")

    embedder_v1 = KeywordFakeEmbedder(model_name="model-v1")
    index_v1 = SemanticCodeIndex(workspace=workspace, embedder=embedder_v1)
    index_v1.refresh()
    assert len(embedder_v1.passage_calls) == 1

    # Different model name forces a clean rebuild.
    embedder_v2 = KeywordFakeEmbedder(model_name="model-v2")
    index_v2 = SemanticCodeIndex(workspace=workspace, embedder=embedder_v2)
    stats_v2 = index_v2.refresh()
    assert stats_v2.rebuilt is True
    assert len(embedder_v2.passage_calls) == 1

    # Corrupt JSON cache also rebuilds cleanly instead of crashing.
    (tmp_path / WORKSPACE_INDEX_DIR_NAME / "index_meta.json").write_text("{bad", encoding="utf-8")
    embedder_v3 = KeywordFakeEmbedder(model_name="model-v2")
    index_v3 = SemanticCodeIndex(workspace=workspace, embedder=embedder_v3)
    stats_v3 = index_v3.refresh()
    assert stats_v3.rebuilt is True
    assert stats_v3.total_chunks == 1


def test_format_semantic_search_result_includes_paths_ranges_and_read_lines_hint(
    tmp_path: Path,
) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("analytics.py", "def calculate_min(x):\n    '''Smallest value.'''\n    return 0\n")

    index = SemanticCodeIndex(workspace=workspace, embedder=KeywordFakeEmbedder())
    result = index.search("smallest amount", top_k=3)
    formatted = format_semantic_search_result(result)

    assert "analytics.py:1-3 (calculate_min)" in formatted
    assert "read_lines" in formatted


def test_fast_embedder_background_warmup_blocks_only_until_loaded_and_normalizes(
    tmp_path: Path,
) -> None:
    gate = threading.Event()

    class DummyOnnxModel:
        def passage_embed(self, texts: list[str]) -> list[np.ndarray]:
            # Unnormalized vectors to verify FastEmbedder L2-normalizes output.
            return [np.array([3.0, 4.0], dtype=np.float32) for _ in texts]

        def query_embed(self, texts: list[str]) -> list[np.ndarray]:
            return [np.array([6.0, 8.0], dtype=np.float32) for _ in texts]

    def fake_factory(_name: str, _cache_dir: Path) -> DummyOnnxModel:
        gate.wait(timeout=5.0)
        return DummyOnnxModel()

    statuses: list[str] = []
    waits: list[str] = []
    embedder = FastEmbedder(
        model_name="fake/granite",
        cache_dir=tmp_path / "model_cache",
        model_factory=fake_factory,
        cache_checker=lambda _name, _dir: False,
    )

    embedder.start_background_warmup(on_status=statuses.append)
    assert len(statuses) == 1
    assert "not cached yet" in statuses[0]
    assert embedder.is_ready is False

    # Release the background thread shortly after wait_until_ready begins waiting.
    def release_soon() -> None:
        gate.set()

    timer = threading.Timer(0.05, release_soon)
    timer.start()
    try:
        ready, err = embedder.wait_until_ready(on_waiting=waits.append)
    finally:
        timer.cancel()

    assert ready is True
    assert err is None
    assert embedder.is_ready is True
    assert len(waits) == 1

    passages = embedder.embed_passages(["hello"])
    query = embedder.embed_query("hello")
    assert passages.shape == (1, 2)
    assert pytest.approx(float(np.linalg.norm(passages[0])), rel=1e-5) == 1.0
    assert pytest.approx(float(np.linalg.norm(query)), rel=1e-5) == 1.0
    assert pytest.approx(float(passages[0] @ query), rel=1e-5) == 1.0


def test_fast_embedder_reports_factory_errors_cleanly(tmp_path: Path) -> None:
    def failing_factory(_name: str, _cache_dir: Path) -> object:
        raise RuntimeError("offline download failed")

    embedder = FastEmbedder(
        model_name="fake/broken",
        cache_dir=tmp_path / "cache",
        model_factory=failing_factory,
        cache_checker=lambda _name, _dir: True,
    )
    statuses: list[str] = []
    embedder.start_background_warmup(on_status=statuses.append)
    assert "Loading cached embedding model" in statuses[0]

    ready, err = embedder.wait_until_ready()
    assert ready is False
    assert err is not None and "offline download failed" in err
    with pytest.raises(RuntimeError, match="offline download failed"):
        embedder.embed_query("test")
