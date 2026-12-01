"""Local semantic code index with async ONNX model warmup and incremental SHA-256 caching."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from diffy.chunking import CodeChunk, chunk_source_file
from diffy.patching import compute_content_sha256
from diffy.workspace import Workspace

DEFAULT_EMBEDDING_MODEL = "ibm-granite/granite-embedding-small-english-r2"
DEFAULT_MODEL_CACHE_DIR = Path.home() / ".cache" / "diffy" / "models"
WORKSPACE_INDEX_DIR_NAME = ".diffy_cache"
INDEX_META_FILENAME = "index_meta.json"
INDEX_VECTORS_FILENAME = "embeddings.npz"
INDEX_SCHEMA_VERSION = 1
DEFAULT_SEMANTIC_TOP_K = 5


class EmbedderProtocol(Protocol):
    """Minimal interface for a local text/code embedding backend (simplifies test mocking)."""

    model_name: str

    @property
    def is_ready(self) -> bool: ...

    @property
    def status_message(self) -> str: ...

    def start_background_warmup(
        self,
        on_status: Callable[[str], None] | None = None,
    ) -> None: ...

    def wait_until_ready(
        self,
        on_waiting: Callable[[str], None] | None = None,
    ) -> tuple[bool, str | None]: ...

    def embed_passages(
        self,
        texts: Sequence[str],
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray: ...

    def embed_query(
        self,
        text: str,
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray: ...


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize every row in a 2D float32 array without dividing by zero."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


def _default_fastembed_factory(model_name: str, cache_dir: Path) -> Any:
    """Instantiate FastEmbed's TextEmbedding lazily so unit tests avoid importing ONNX runtime."""
    # Silence noisy Windows symlink warnings from huggingface_hub during first-time downloads.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from fastembed import TextEmbedding

    cache_dir.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))


def _resolve_hf_repo_for_model(model_name: str) -> str | None:
    """Look up the HuggingFace repo slug used by FastEmbed for a supported model name."""
    try:
        from fastembed import TextEmbedding

        for entry in TextEmbedding.list_supported_models():
            if entry.get("model") == model_name:
                sources = entry.get("sources") or {}
                hf_repo = sources.get("hf")
                if isinstance(hf_repo, str) and hf_repo.strip():
                    return hf_repo.strip()
    except Exception:
        return None
    return None


class FastEmbedder:
    """Local ONNX embedding runner with async background warmup mirroring DockerTestRunner."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path | str = DEFAULT_MODEL_CACHE_DIR,
        model_factory: Callable[[str, Path], Any] = _default_fastembed_factory,
        cache_checker: Callable[[str, Path], bool] | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir).expanduser()
        self._model_factory = model_factory
        self._cache_checker = cache_checker

        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._warmup_started = False
        self._ready = False
        self._startup_error: str | None = None
        self._status_message = "not loaded"
        self._model: Any = None

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def status_message(self) -> str:
        with self._lock:
            return self._status_message

    def _set_status(self, message: str) -> None:
        with self._lock:
            self._status_message = message

    def is_cached_locally(self) -> bool:
        """Best-effort check for whether this model's ONNX weights already exist in cache_dir."""
        if self._cache_checker is not None:
            return self._cache_checker(self.model_name, self.cache_dir)

        if not self.cache_dir.is_dir():
            return False

        candidates: list[str] = [self.model_name.replace("/", "--")]
        hf_repo = _resolve_hf_repo_for_model(self.model_name)
        if hf_repo:
            candidates.insert(0, hf_repo.replace("/", "--"))

        for slug in candidates:
            model_dir = self.cache_dir / f"models--{slug}"
            if model_dir.is_dir() and any(model_dir.rglob("*.onnx")):
                return True
        return False

    def _finish_warmup(
        self,
        ready: bool,
        model: Any,
        error: str | None,
        status: str,
    ) -> None:
        with self._lock:
            self._ready = ready
            self._model = model
            self._startup_error = error
            self._status_message = status
        self._ready_event.set()

    def _warmup_worker(self) -> None:
        """Load (and download if missing) the ONNX embedding model off the main thread."""
        try:
            model = self._model_factory(self.model_name, self.cache_dir)
            self._finish_warmup(True, model, None, "ready")
        except Exception as exc:
            self._finish_warmup(
                False,
                None,
                f"Failed to load embedding model '{self.model_name}': {exc}",
                "error",
            )

    def start_background_warmup(
        self,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        """Start loading the model in a background thread, announcing status before the REPL prompt."""
        with self._lock:
            if self._warmup_started:
                return
            self._warmup_started = True

        cached = self.is_cached_locally()
        if cached:
            self._set_status("loading cached model in background...")
            if on_status is not None:
                on_status(
                    f"Loading cached embedding model '{self.model_name}' in the background..."
                )
        else:
            self._set_status("downloading & loading in background...")
            if on_status is not None:
                on_status(
                    f"Embedding model '{self.model_name}' is not cached yet; "
                    f"downloading and loading in the background to {self.cache_dir}..."
                )

        thread = threading.Thread(
            target=self._warmup_worker,
            name="diffy-embedder-warmup",
            daemon=True,
        )
        thread.start()

    def wait_until_ready(
        self,
        on_waiting: Callable[[str], None] | None = None,
    ) -> tuple[bool, str | None]:
        """Block until background model loading finishes (starting warmup if needed)."""
        if not self._warmup_started:
            self.start_background_warmup()

        if not self._ready_event.is_set():
            if on_waiting is not None:
                on_waiting(self.status_message)
            self._ready_event.wait()

        with self._lock:
            return self._ready, self._startup_error

    def _require_model(self, on_waiting: Callable[[str], None] | None = None) -> Any:
        ready, error = self.wait_until_ready(on_waiting=on_waiting)
        if not ready or self._model is None:
            raise RuntimeError(error or f"Embedding model '{self.model_name}' is unavailable.")
        return self._model

    @staticmethod
    def _collect_vectors(raw_iterable: Iterable[Any]) -> np.ndarray:
        vectors = [np.asarray(vec, dtype=np.float32) for vec in raw_iterable]
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        return _l2_normalize_rows(np.vstack(vectors))

    def embed_passages(
        self,
        texts: Sequence[str],
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        """Embed code chunks using passage_embed when available, returning L2-normalized rows."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._require_model(on_waiting=on_waiting)
        if hasattr(model, "passage_embed"):
            raw = model.passage_embed(list(texts))
        else:
            raw = model.embed(list(texts))
        return self._collect_vectors(raw)

    def embed_query(
        self,
        text: str,
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        """Embed a single search query using query_embed when available, returning a unit vector."""
        model = self._require_model(on_waiting=on_waiting)
        if hasattr(model, "query_embed"):
            raw = model.query_embed([text])
        else:
            raw = model.embed([text])
        matrix = self._collect_vectors(raw)
        if matrix.shape[0] != 1:
            raise RuntimeError("Embedder returned an unexpected number of query vectors.")
        return matrix[0]


@dataclass(frozen=True)
class SemanticSearchHit:
    """One ranked semantic search match pointing to a workspace chunk."""

    chunk: CodeChunk
    score: float


@dataclass(frozen=True)
class IndexRefreshStats:
    """Summary of what changed during an incremental index refresh."""

    total_files: int
    total_chunks: int
    added_files: int
    updated_files: int
    removed_files: int
    unchanged_files: int
    rebuilt: bool = False


@dataclass(frozen=True)
class SemanticSearchResult:
    """Ranked semantic hits plus post-index lookup timing and refresh telemetry."""

    query: str
    model_name: str
    hits: tuple[SemanticSearchHit, ...]
    lookup_seconds: float
    refresh_stats: IndexRefreshStats


class SemanticCodeIndex:
    """Cached, incrementally-updated workspace semantic index backed by .diffy_cache/."""

    def __init__(
        self,
        workspace: Workspace,
        embedder: EmbedderProtocol,
        cache_dir_name: str = WORKSPACE_INDEX_DIR_NAME,
    ) -> None:
        self.workspace = workspace
        self.embedder = embedder
        self.cache_dir = workspace.root / cache_dir_name
        self._meta_path = self.cache_dir / INDEX_META_FILENAME
        self._vectors_path = self.cache_dir / INDEX_VECTORS_FILENAME

        self._loaded = False
        self._cached_model_name: str | None = None
        self._file_hashes: dict[str, str] = {}
        self._chunks: list[CodeChunk] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)

    @property
    def chunks(self) -> tuple[CodeChunk, ...]:
        """Return currently loaded chunks (call refresh() first to guarantee freshness)."""
        return tuple(self._chunks)

    def _reset_state(self) -> None:
        self._cached_model_name = None
        self._file_hashes = {}
        self._chunks = []
        self._vectors = np.empty((0, 0), dtype=np.float32)

    def _load_from_disk(self) -> bool:
        """Load persisted cache if valid for the active model; return True if loaded cleanly."""
        if not self._meta_path.is_file() or not self._vectors_path.is_file():
            self._reset_state()
            return False

        try:
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if meta.get("schema_version") != INDEX_SCHEMA_VERSION:
                self._reset_state()
                return False
            if meta.get("model_name") != self.embedder.model_name:
                self._reset_state()
                return False

            raw_hashes = meta.get("file_hashes")
            raw_chunks = meta.get("chunks")
            if not isinstance(raw_hashes, dict) or not isinstance(raw_chunks, list):
                self._reset_state()
                return False

            loaded_chunks = [
                CodeChunk(
                    path=str(item["path"]),
                    symbol=str(item["symbol"]),
                    kind=str(item["kind"]),
                    start_line=int(item["start_line"]),
                    end_line=int(item["end_line"]),
                    code=str(item["code"]),
                )
                for item in raw_chunks
            ]

            with np.load(self._vectors_path) as data:
                vectors = np.asarray(data["vectors"], dtype=np.float32)

            if loaded_chunks:
                if vectors.ndim != 2 or vectors.shape[0] != len(loaded_chunks):
                    self._reset_state()
                    return False
            else:
                vectors = np.empty((0, 0), dtype=np.float32)

            self._cached_model_name = self.embedder.model_name
            self._file_hashes = {str(k): str(v) for k, v in raw_hashes.items()}
            self._chunks = loaded_chunks
            self._vectors = vectors
            return True
        except Exception:
            self._reset_state()
            return False

    def _save_to_disk(self) -> None:
        """Persist metadata and vectors inside <workspace>/.diffy_cache/."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "model_name": self.embedder.model_name,
            "file_hashes": self._file_hashes,
            "chunks": [
                {
                    "path": chunk.path,
                    "symbol": chunk.symbol,
                    "kind": chunk.kind,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "code": chunk.code,
                }
                for chunk in self._chunks
            ],
        }
        tmp_meta = self._meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_meta.replace(self._meta_path)

        # np.savez_compressed appends '.npz' if missing, so write via an explicit binary handle.
        tmp_vectors = self._vectors_path.with_suffix(".npz.tmp")
        with tmp_vectors.open("wb") as handle:
            np.savez_compressed(handle, vectors=self._vectors)
        tmp_vectors.replace(self._vectors_path)

    def refresh(
        self,
        on_waiting: Callable[[str], None] | None = None,
    ) -> IndexRefreshStats:
        """Incrementally update the index for added, modified, or deleted workspace files."""
        rebuilt = False
        if not self._loaded or self._cached_model_name != self.embedder.model_name:
            loaded_ok = self._load_from_disk()
            self._loaded = True
            if not loaded_ok:
                rebuilt = True

        current_contents: dict[str, str] = {}
        current_hashes: dict[str, str] = {}
        for rel_path in self.workspace.list_files():
            try:
                content = self.workspace.read_file(rel_path)
            except (UnicodeDecodeError, OSError):
                continue
            current_contents[rel_path] = content
            current_hashes[rel_path] = compute_content_sha256(content)

        cached_paths = set(self._file_hashes)
        current_paths = set(current_hashes)

        removed_paths = sorted(cached_paths - current_paths)
        added_paths = sorted(current_paths - cached_paths)
        updated_paths = sorted(
            path
            for path in (current_paths & cached_paths)
            if self._file_hashes[path] != current_hashes[path]
        )
        unchanged_paths = sorted(
            path
            for path in (current_paths & cached_paths)
            if self._file_hashes[path] == current_hashes[path]
        )

        # Fast path: nothing changed on disk and cache is already persisted.
        if not rebuilt and not added_paths and not updated_paths and not removed_paths:
            return IndexRefreshStats(
                total_files=len(current_hashes),
                total_chunks=len(self._chunks),
                added_files=0,
                updated_files=0,
                removed_files=0,
                unchanged_files=len(unchanged_paths),
                rebuilt=False,
            )

        unchanged_set = set(unchanged_paths)
        kept_indices = [
            idx for idx, chunk in enumerate(self._chunks) if chunk.path in unchanged_set
        ]
        kept_chunks = [self._chunks[idx] for idx in kept_indices]
        kept_vectors = (
            self._vectors[kept_indices]
            if kept_indices and self._vectors.size > 0
            else np.empty((0, 0), dtype=np.float32)
        )

        new_chunks: list[CodeChunk] = []
        for rel_path in [*added_paths, *updated_paths]:
            new_chunks.extend(chunk_source_file(rel_path, current_contents[rel_path]))

        if new_chunks:
            new_vectors = self.embedder.embed_passages(
                [chunk.embedding_text() for chunk in new_chunks],
                on_waiting=on_waiting,
            )
            if kept_vectors.size > 0:
                combined_vectors = np.vstack([kept_vectors, new_vectors]).astype(
                    np.float32, copy=False
                )
            else:
                combined_vectors = new_vectors.astype(np.float32, copy=False)
        else:
            combined_vectors = kept_vectors

        combined_chunks = kept_chunks + new_chunks
        if combined_chunks:
            # Keep deterministic ordering by (path, start_line, end_line).
            order = sorted(
                range(len(combined_chunks)),
                key=lambda i: (
                    combined_chunks[i].path,
                    combined_chunks[i].start_line,
                    combined_chunks[i].end_line,
                ),
            )
            self._chunks = [combined_chunks[i] for i in order]
            self._vectors = combined_vectors[order]
        else:
            self._chunks = []
            self._vectors = np.empty((0, 0), dtype=np.float32)

        self._cached_model_name = self.embedder.model_name
        self._file_hashes = current_hashes
        self._save_to_disk()

        return IndexRefreshStats(
            total_files=len(current_hashes),
            total_chunks=len(self._chunks),
            added_files=len(added_paths),
            updated_files=len(updated_paths),
            removed_files=len(removed_paths),
            unchanged_files=len(unchanged_paths),
            rebuilt=rebuilt,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_SEMANTIC_TOP_K,
        on_waiting: Callable[[str], None] | None = None,
    ) -> SemanticSearchResult:
        """Refresh the index if needed, then rank chunks by cosine similarity."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Semantic search query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        refresh_stats = self.refresh(on_waiting=on_waiting)
        if not self._chunks or self._vectors.size == 0:
            return SemanticSearchResult(
                query=cleaned_query,
                model_name=self.embedder.model_name,
                hits=(),
                lookup_seconds=0.0,
                refresh_stats=refresh_stats,
            )

        # Ensure background model warmup finished before timing post-index lookup latency.
        ready, error = self.embedder.wait_until_ready(on_waiting=on_waiting)
        if not ready:
            raise RuntimeError(error or f"Embedding model '{self.embedder.model_name}' is unavailable.")

        start_time = time.perf_counter()
        query_vec = self.embedder.embed_query(cleaned_query)
        scores = self._vectors @ query_vec
        ranked_indices = np.argsort(-scores)[: min(top_k, len(self._chunks))]
        hits = tuple(
            SemanticSearchHit(
                chunk=self._chunks[int(idx)],
                score=float(scores[int(idx)]),
            )
            for idx in ranked_indices
        )
        elapsed = time.perf_counter() - start_time

        return SemanticSearchResult(
            query=cleaned_query,
            model_name=self.embedder.model_name,
            hits=hits,
            lookup_seconds=elapsed,
            refresh_stats=refresh_stats,
        )


def format_semantic_search_result(result: SemanticSearchResult) -> str:
    """Format semantic matches with paths, 1-based line ranges, symbols, and scores."""
    if not result.hits:
        return (
            f'No indexed code blocks found for "{result.query}" '
            f"(model={result.model_name})."
        )

    ms = result.lookup_seconds * 1000.0
    lines = [
        f'Semantic search hits for "{result.query}" '
        f"(model={result.model_name}, {len(result.hits)} hit(s), {ms:.1f} ms):"
    ]
    for rank, hit in enumerate(result.hits, start=1):
        preview = hit.chunk.preview_line
        if len(preview) > 80:
            preview = preview[:77] + "..."
        lines.append(
            f"{rank}. {hit.chunk.location} ({hit.chunk.symbol}) "
            f"[score={hit.score:.3f}] — {preview}"
        )
    lines.append("Use read_lines(path, start_line, end_line) to inspect the matching code.")
    return "\n".join(lines)
