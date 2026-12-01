# Diffy — Design Decisions (Draft)

> Working notes capturing architectural decisions made across milestones, to be expanded into the final README later.

## 1. Repo Layout & Packaging
- **Strict boundaries:** Harness code lives in `app/`, the evolving demo project lives in `demo/`, and future hidden acceptance tests live outside `demo/`.
- **Dependency management:** `uv` inside `app/` (`pyproject.toml` + `uv.lock`) for reproducible installs and a clean CLI entry point (`uv --directory app run diffy`).

## 2. CLI & Command Architecture
- **Interactive REPL + shell subcommands:** Running `diffy` opens a chat loop (`cli.py`) where normal input goes to the agent and `/` commands trigger harness actions. One-shot benchmarks (`diffy compare`) are Typer shell subcommands.
- **Command Registry (`commands.py`):** Single source of truth for slash command names, usage, help output, banner summary, aliases, and dispatch—no duplicated `if/elif` chains.

## 3. Workspace Sandboxing (`workspace.py`)
- Every file read, write, diff, and search resolves paths against the workspace root (`Path.resolve()` + `is_relative_to(root)`), rejecting `../` traversal and absolute paths.
- Secrets (`.env*`, keys), Git internals (`.git`), dependencies (`.venv`, `node_modules`), and generated/cache files (`__pycache__`, `.pytest_cache`) are excluded from discovery and search.

## 4. OpenRouter Client & Config (`config.py`, `llm.py`)
- Uses the official `openai` Python SDK directly against `https://openrouter.ai/api/v1` with `extra_body={"usage": {"include": True}}` to capture token counts, elapsed time, and cost.
- API keys (`OPENROUTER_API_KEY`, `RESPAN_API_KEY`) are loaded from env/`.env` (never committed) and marked `field(repr=False)` so they never leak into logs or tracebacks.
- Whole-file structured responses (`whole_file.py`) are validated with **Pydantic v2**; automated tests mock all LLM/Respan calls (\$0 API cost).

## 5. Atomic Unified Diff Patching (`patching.py`, `diff_edit.py`)
- **Reference line numbers:** Files sent to the model include 1-based line numbers so hunk headers are accurate.
- **Pre-approval safety checks:** Before prompting `[y/N]`, Diffy validates workspace boundaries, checks a SHA-256 snapshot (rejecting stale files modified after read), and dry-runs `git apply --check --recount --unidiff-zero` in an isolated temp directory.
- **Atomic writes:** Only after `git apply` succeeds completely in the temp copy are files written back to the workspace—bad patches never leave partial edits.
- **LLM diff resilience:** `--recount` tolerates miscounted `@@` totals, `--unidiff-zero` allows valid mid-file hunks with zero trailing context, blank context lines with trailing spaces are normalized (preserving Python indentation), and patch failures return the actual surrounding lines from disk.

## 6. Native Tool Loop, Context Management & Respan Tracing
- **Tool Registry (`tools.py`, `agent.py`):** OpenRouter native tool calling (`read_file`, `apply_diff`, `run_tests`, plus Milestone 5 multi-file tools) with a configurable `max_model_calls` cap that always prints calls made, limit, and stop reason.
- **Context Manager (`context.py`):** Retains multi-turn conversation history, truncates oversized tool outputs, and compacts history using the active model—either automatically past `DIFFY_MAX_CONTEXT_TOKENS` (default `12,000`) or manually via `/compact`—always keeping tool-call/result pairs intact.
- **Respan Tracing (`tracing.py`):** Uses `respan-ai` with `OpenAIInstrumentor()` only (quiet startup), `is_batching_enabled=False` (immediate export so `Ctrl+C` never drops completed spans), and `@workflow` / `@tool` spans while LLM traffic goes directly to OpenRouter.

## 7. Isolated Docker Test Sandbox & Self-Repair (`sandbox.Dockerfile`, `test_runner.py`)
- **Project-agnostic runner:** Target tests live in the workspace (`demo/tests/`), while Diffy runs a configurable test command (default `pytest`) and parses exit codes, counts, and full failing test names + error messages.
- **Privilege separation:** Diffy stays on the host (with network + API keys), while generated code and tests run inside a disposable container (`--rm --network none --read-only --tmpfs /tmp --memory 256m --cpus 1`, non-root `sandbox` user, `.env*` excluded) with a visible timeout and `docker rm -f` kill on hang.
- **Async Docker warmup:** On launch, Diffy checks Docker Engine quickly, announces if Docker is loading *before* `diffy> `, and boots Docker Desktop / builds the image in a background thread so the user can type immediately—blocking only once a prompt or `/test` runs.
- **Fail-closed verification & test lock:** Any edit triggers full-suite verification before reporting success. Zero tests collected, Docker/command failure, or timeout marks the edit `UNVERIFIED`. Failing tests automatically enable a per-turn `repair_lock` blocking `apply_diff` on test files during repair (normal turns allow test edits unless `/protect-tests on`).

## 8. Multi-File Navigation & Search (Milestone 5)
- **Progressive disclosure:** `list_files` → `search_text` → `read_lines` (plus `write_file` for creating new source files) so the model finds and edits files from plain-English requests without dumping the whole repo into the prompt.
- **Portable search backend:** Uses `ripgrep` (`rg`) when available, falling back to `grep`, and finally a pure-Python scanner—all sharing the same workspace exclusion rules.

## 9. Local Semantic Code Search & Incremental Index (Milestone 6)
- **Hybrid retrieval toolset:** Keeps `search_text` for exact symbols/strings (fast and exact, like Claude Code / Codex CLI) alongside `semantic_search` for conceptual plain-English lookups (like Cursor / Windsurf), returning `(path, start_line-end_line)` so the model reads full code on demand via `read_lines`.
- **Why `fastembed` + `numpy`:** Runs quantized local ONNX models on CPU via ONNX Runtime (~100–200 MB install, fast startup, no 2–3 GB PyTorch footprint like `sentence-transformers`, and no separate local daemon like Ollama). Downloaded ONNX weights live in a single user-level cache folder (`~/.cache/diffy/models`, overridable via `DIFFY_MODEL_CACHE_DIR`)—outside the repo and submission ZIP, persistent across reboots, and trivial to delete. Exact cosine similarity over a unit-normalized `numpy` `float32` matrix runs in < 1 ms for workspace-sized repos without a vector DB server.
- **Async background model warmup:** Mirroring `DockerTestRunner`, Diffy starts warming up (downloading if not cached, and loading into memory) the embedding model in a background daemon thread on CLI launch—announcing status synchronously before `diffy> ` so the prompt never stalls—and only blocks inside tools/commands that actually require embeddings (`semantic_search`, `/reindex`).
- **AST-aware chunking + metadata:** Parses Python files with `ast` into function/method boundaries (falling back to overlapping line windows for non-Python files or temporary syntax errors), prepending file path + symbol metadata so short methods retain context.
- **Workspace cache (`.diffy_cache/`) with incremental SHA-256 updates:** Stores chunk metadata (`index_meta.json`) and vectors (`embeddings.npz`) inside `<workspace>/.diffy_cache/` (excluded from `workspace.py`, `.gitignore`, and the Docker test sandbox). On refresh, unchanged files reuse cached vectors while added, edited, or deleted files update incrementally.
- **Model selection:** Defaults to `ibm-granite/granite-embedding-small-english-r2` (modern R2 / ModernBERT architecture, 180 MB ONNX, 384d, 8,192-token context, Apache 2.0 ungated) and is configurable via `DIFFY_EMBEDDING_MODEL` behind an `EmbedderProtocol` (making model swaps trivial and keeping unit tests 100% offline/mocked).
