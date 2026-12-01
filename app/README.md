# Diffy

**Diffy** is a Python terminal coding harness powered by OpenRouter. Given a target project workspace, it lets an LLM discover files (via exact text search and local semantic code embeddings), inspect code slices, propose and atomically apply unified diffs, and verify edits inside a sealed no-network Docker test sandbox.

---

## Table of Contents

1. [Installation](#1-installation)
2. [Startup](#2-startup)
3. [Dependencies](#3-dependencies)
4. [App Flow & Architecture](#4-app-flow--architecture)
5. [Design Choices](#5-design-choices)
6. [Commands](#6-commands)
7. [Benchmarks](#7-benchmarks)

---

## 1. Installation

### Prerequisites
- **Python 3.12+**
- **[`uv`](https://docs.astral.sh/uv/)** (manages the virtualenv, lockfile, and `diffy` entrypoint inside `app/`)
- **Git** (used for `git apply` atomic patching and `git archive` clean benchmark baselines)
- **Docker** (used to run target unit tests and hidden acceptance tests in an isolated `--network none` container)
- **Optional:** [`ripgrep`](https://github.com/BurntSushi/ripgrep) (`rg`) for fastest exact text search (Diffy automatically falls back to `grep`, then pure Python)

### Setup
Run commands from the repository root (the directory containing `app/`, `demo/`, and `evals/`):

```bash
# 1. Install harness dependencies into app/.venv
uv --directory app sync

# 2. Create your local .env file from the template (never committed)
cp app/.env.example app/.env
```

Edit `app/.env` and set your keys:

```env
OPENROUTER_API_KEY=sk-or-...
# Optional: enable Respan tracing for LLM & tool spans
RESPAN_API_KEY=...
```

### Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | *(required for LLM calls)* | OpenRouter API key (not required for offline `search-compare`). |
| `RESPAN_API_KEY` | *(optional)* | Enables Respan tracing (`@workflow`, `@tool`, and OpenAI SDK spans). |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API base URL. |
| `DIFFY_DEFAULT_MODEL` | `z-ai/glm-5.3-flash` | Default OpenRouter model ID. |
| `DIFFY_MAX_CONTEXT_TOKENS` | `12000` | Approximate token cap before automatic context compaction triggers. |
| `DIFFY_MAX_TOOL_OUTPUT_CHARS` | `12000` | Maximum characters retained per tool output in history (head + tail kept). |
| `DIFFY_TEST_COMMAND` | `python -m pytest -v --tb=short -o cache_dir=/tmp/pytest_cache` | Command executed inside the Docker test sandbox. |
| `DIFFY_TEST_TIMEOUT` | `30` | Timeout in seconds for each Docker test run. |
| `DIFFY_SANDBOX_IMAGE` | `diffy-test-sandbox:latest` | Docker image built from `app/sandbox.Dockerfile`. |
| `DIFFY_EXTRA_IGNORES` | *(empty)* | Comma-separated extra workspace ignore patterns (e.g. `data,*.log`). |
| `DIFFY_EMBEDDING_MODEL` | `ibm-granite/granite-embedding-small-english-r2` | Local FastEmbed ONNX model ID for `semantic_search`. |
| `DIFFY_MODEL_CACHE_DIR` | `~/.cache/diffy/models` | User-level cache folder for downloaded ONNX embedding weights. |

### Verify Installation (Offline / `$0` API Cost)

```bash
uv --directory app run --offline python -m pytest
```

All 107 automated unit and integration tests mock OpenRouter, Respan, Docker, and FastEmbed so they run in a few seconds with zero network or API cost.

---

## 2. Startup

Launch an interactive coding session targeting a workspace (for example `../demo`):

```bash
uv --directory app run diffy --workspace ../demo
```

Common startup options:

```bash
# Pick a specific model, higher model-call budget, and reasoning effort
uv --directory app run diffy \
  --workspace ../demo \
  --model openai/gpt-5-mini \
  --max-calls 12 \
  --effort low

# Enable auto-approval of validated diffs (skips [y/N] confirmation prompts)
uv --directory app run diffy --workspace ../demo --auto-approve

# Run in legacy single-turn diff or whole-file mode
uv --directory app run diffy --workspace ../demo --mode diff
```

### What happens on startup
1. **Configuration & workspace check:** Loads `.env`/environment variables and verifies the workspace directory exists.
2. **Pre-flight model validation:** Queries OpenRouter's free `/api/v1/models` catalog to verify the selected model is available and supports native `"tools"` (in `agent` mode). If invalid or unavailable, Diffy explains why and lets you pick another model interactively before starting.
3. **Async background warmups:** Diffy checks Docker Engine and the local embedding model cache without blocking the prompt:
   - If Docker Engine isn't running or `diffy-test-sandbox:latest` hasn't been built yet, Docker starts/builds on a background thread.
   - If `ibm-granite/granite-embedding-small-english-r2` isn't cached in `~/.cache/diffy/models`, it downloads and loads into memory on a background thread.
   - You get the `diffy> ` prompt immediately and only wait if a turn actually needs Docker or `semantic_search` before warmup finishes.

---

## 3. Dependencies

### Python Packages (`app/pyproject.toml`)

| Package | Role |
| --- | --- |
| `openai` | Official OpenAI Python SDK pointed directly at OpenRouter's OpenAI-compatible API (`extra_body` for cost & reasoning effort). |
| `typer` | CLI argument parsing, validation, and subcommands (`diffy`, `compare`, `search-compare`, `model-compare`). |
| `rich` | Terminal UI: startup banner, syntax-highlighted diff previews, test result panels, and benchmark tables. |
| `pydantic` | Strict schema validation for whole-file JSON edit responses. |
| `python-dotenv` | Loads local `.env` configuration without overriding existing shell environment variables. |
| `respan-ai` | Optional telemetry exporting `@workflow`, `@tool`, and OpenAI SDK spans to Respan without proxying LLM traffic. |
| `fastembed` | Lightweight CPU ONNX Runtime embeddings (~180 MB model weights, no PyTorch or local server daemon required). |
| `numpy` | Exact cosine similarity search over unit-normalized `float32` code chunk vectors and `.npz` cache storage. |
| `pytest` *(dev)* | Offline unit and integration test suite (`app/tests/`). |

### External Runtime Tools
- **`git`:** Used by `editing/patching.py` (`git apply --check --recount --unidiff-zero`) and `benchmarks/model_benchmark.py` (`git archive`).
- **`docker`:** Builds `app/sandbox.Dockerfile` and runs target test suites in a disposable, no-network, read-only container.
- **`rg` (optional):** Preferred exact text search backend in `retrieval/search.py`, with automatic fallback to `grep` and pure Python.

---

## 4. App Flow & Architecture

### Repository & Package Layout

The repository separates the **harness** (`app/`), the **target project** (`demo/`), and **external demo evaluation inputs** (`evals/`):

```text
.
├── app/                         # Project-agnostic Diffy harness (uv-managed)
│   ├── pyproject.toml
│   ├── sandbox.Dockerfile       # Minimal non-root Python + pytest container
│   ├── src/diffy/
│   │   ├── config.py            # Env loading, defaults, redacted Settings
│   │   ├── workspace.py         # Path sandbox, ignore policy, hashing, clean copy
│   │   ├── providers/           # OpenRouter LLM client, model catalog, Respan tracing
│   │   │   ├── llm.py
│   │   │   ├── models.py
│   │   │   └── tracing.py
│   │   ├── editing/             # Atomic git-apply patching, diff & whole-file modes
│   │   │   ├── patching.py
│   │   │   ├── diff_edit.py
│   │   │   └── whole_file.py
│   │   ├── retrieval/           # Exact search, Python AST chunker, local embeddings
│   │   │   ├── search.py
│   │   │   ├── chunking.py
│   │   │   └── semantic_index.py
│   │   ├── runtime/             # Agent loop, context compaction, tools, Docker runner
│   │   │   ├── agent.py
│   │   │   ├── context.py
│   │   │   ├── tools.py
│   │   │   └── test_runner.py
│   │   ├── ui/                  # Typer CLI, interactive REPL session, slash commands
│   │   │   ├── cli.py
│   │   │   ├── session.py
│   │   │   └── commands.py
│   │   └── benchmarks/          # Generic benchmark engines (diff, search, model)
│   │       ├── diff_benchmark.py
│   │       ├── search_benchmark.py
│   │       └── model_benchmark.py
│   └── tests/                   # 107 offline unit + integration tests
├── demo/                        # Multi-file ExpenseTracker target project + unit tests
└── evals/                       # Demo-specific lookup questions, task spec & hidden acceptance test
```

### Component Flow Diagram

```mermaid
flowchart TD
    User["Developer in Terminal"] --> CLI["ui/cli.py (Typer CLI and Model Check)"]

    subgraph UI["UI and Benchmarks"]
        CLI -->|"Interactive REPL"| Session["ui/session.py (ChatSession)"]
        CLI -->|"compare / search-compare / model-compare"| Bench["benchmarks/ (Diff, Search, Model)"]
        Session -->|"/command"| Cmds["ui/commands.py (CommandRegistry)"]
    end

    Bench -.->|"Task specs and hidden tests"| Evals["evals/ (Outside Workspace)"]

    subgraph Runtime["Agent Runtime"]
        Session -->|"Coding prompt"| Agent["runtime/agent.py (Tool-Calling Loop)"]
        Agent <-->|"History and compaction"| Context["runtime/context.py (ContextManager)"]
        Agent -->|"Tool calls"| Tools["runtime/tools.py (ToolRegistry)"]
    end

    subgraph Providers["External Providers"]
        Agent -->|"Chat, tools, effort"| LLM["providers/llm.py (OpenRouterClient)"]
        LLM -->|"HTTPS"| OpenRouter["OpenRouter API"]
        CLI -.->|"Pre-flight catalog check"| Catalog["providers/models.py (ModelCatalog)"]
        Agent -.->|"Workflow and tool spans"| Tracing["providers/tracing.py (Respan)"]
    end

    subgraph CodeAccess["Editing and Retrieval"]
        Tools -->|"list / read / write"| WS["workspace.py (Sandboxed Workspace)"]
        Tools -->|"search_text"| Search["retrieval/search.py (rg, grep, Python)"]
        Tools -->|"semantic_search"| SemIdx["retrieval/semantic_index.py (FastEmbed + .diffy_cache)"]
        SemIdx --> Chunk["retrieval/chunking.py (Python AST + Line Windows)"]
        Tools -->|"apply_diff"| Patch["editing/patching.py (SHA-256 + git apply)"]
        Search --> WS
        SemIdx --> WS
        Patch --> WS
    end

    subgraph Sandbox["Isolated Test Sandbox"]
        Tools -->|"run_tests"| Runner["runtime/test_runner.py (DockerTestRunner)"]
        Agent -->|"Auto-verify edits"| Runner
        Bench -->|"Visible + staged hidden tests"| Runner
        Runner -->|"Clean copy without secrets"| Docker["Docker Container (network none, read-only, non-root)"]
        Docker -->|"Fail: repair_lock / Pass: VERIFIED"| Agent
    end
```

---

## 5. Design Choices

### 1. Layered Repo & Package Boundaries
- **Three-way repo split (`app/` vs `demo/` vs `evals/`):** Keeps `app/` 100% project-agnostic so benchmarks and tools work on any repository, while `evals/` (hidden acceptance tests, demo task specs, lookup questions) stays strictly outside `demo/` so the agent, `search_text`, and `.diffy_cache` can never see it.
- **Acyclic subpackage layering:** `config.py` + `workspace.py` form the base layer → `providers/`, `editing/`, and `retrieval/` provide independent capabilities → `runtime/` orchestrates the agent loop, tools, context, and Docker sandbox → `ui/` and `benchmarks/` sit on top as entry points.

### 2. Workspace Sandboxing & Secret Hygiene (`workspace.py`)
- Every file read, write, diff, and search resolves paths via `Path.resolve()` + `is_relative_to(root)`, blocking `../` traversal and absolute paths.
- Secrets (`.env*`, `secrets.json`, `*.pem`, `*api_key*`), Git internals (`.git`), dependencies (`.venv`, `node_modules`), caches (`.diffy_cache`, `__pycache__`), and user-configured `DIFFY_EXTRA_IGNORES` are excluded from file listing, search, embeddings, and Docker staging.
- API keys in `Settings` use `field(repr=False)` so secrets never appear in logs or tracebacks.

### 3. OpenRouter Direct Integration, Model Validation & `/effort` (`providers/`)
- Calls OpenRouter directly via the official `openai` SDK with `extra_body={"usage": {"include": True}}` so token usage, reasoning tokens, elapsed time, and USD cost are captured without a proxy.
- **Pre-flight catalog check (`models.py`):** Validates model availability and `"tools"` support via OpenRouter's free `/api/v1/models` endpoint (with graceful offline fallback) and translates runtime provider errors into actionable messages.
- **Reasoning effort control (`/effort`):** Maps `default`, `off`, `low`, `medium`, `high` onto OpenRouter's unified `reasoning` parameter (`{"effort": "none" | "low" | "medium" | "high"}`, or omitted for `default`), tracks reported `reasoning_tokens` in turn metrics, and warns if the active model does not advertise `reasoning` support.
- **Thread-safe `httpx` pre-import:** Because the OpenAI SDK lazy-imports `httpx` on the first API call while the background FastEmbed thread also imports `httpx` via `huggingface_hub`, `OpenRouterClient.__init__()` pre-imports `httpx` on the main thread to prevent a concurrent-import race condition.
- **Respan tracing (`tracing.py`):** Instruments `OpenAIInstrumentor()` only (quiet startup) with `is_batching_enabled=False` so `Ctrl+C` never drops completed spans.

### 4. Resilient Atomic Unified Diff Patching (`editing/patching.py`)
- **Reference line numbers:** `read_file`, `read_lines`, and `diff_edit` present 1-based line numbers so models generate accurate hunk locations.
- **Pre-approval safety checks:** Before prompting `[y/N]`, Diffy verifies workspace boundaries, checks a SHA-256 read snapshot (`StaleFileError` if modified externally), and dry-runs `git apply --check --recount --unidiff-zero` in a temp directory.
- **Atomic writes:** Files are written back to the workspace only after the entire patch succeeds in the temp directory—failed patches never leave partial edits.
- **LLM quirk tolerance:** Automatically prepends missing `diff --git` file separators (so multi-file patches work cleanly under `--recount`), normalizes whitespace-only blank context lines without altering Python indentation, allows zero-trailing-context mid-file hunks (`--unidiff-zero`), and appends actual surrounding lines from disk whenever a patch fails so the model can self-correct.

### 5. Native Tool Loop & Context Management (`runtime/agent.py`, `runtime/context.py`, `runtime/tools.py`)
- **Progressive discovery toolset:** `list_files`, `search_text`, `semantic_search`, `read_lines`, `read_file`, `write_file`, `apply_diff`, and `run_tests` let the model navigate multi-file repos without dumping entire codebases into the prompt.
- **Bounded turns & context:** Enforces a configurable `max_model_calls` cap (always printing calls used, limit, and stop reason), truncates oversized tool outputs (head + tail), and compacts conversation history automatically past `DIFFY_MAX_CONTEXT_TOKENS` or manually via `/compact` while keeping tool-call/tool-result pairs intact.

### 6. Isolated Docker Test Sandbox & Anti-Cheat Self-Repair (`sandbox.Dockerfile`, `runtime/test_runner.py`)
- **Why Docker instead of host subprocesses:** Running LLM-generated code directly on the developer's machine exposes local files, `.env` secrets, and outbound network access. Docker enforces clean **privilege separation**: Diffy stays on the host (with network + API keys), while generated code and tests run inside a fresh disposable container built from `app/sandbox.Dockerfile`:
  - `--rm --network none --read-only --tmpfs /tmp:rw,size=64m --memory 256m --cpus 1`
  - Non-root `sandbox` user, workspace mounted read-only from a clean temp copy with all secrets excluded (`Workspace.copy_clean_to()`).
  - Hard timeout enforcement with `docker rm -f` cleanup on hangs.
- **Staged hidden acceptance tests:** `DockerTestRunner.run(..., extra_files=..., test_command=...)` injects external acceptance tests from `evals/` purely into the disposable container without ever touching the target workspace on disk.
- **Fail-closed verification & test lock:** Every edit automatically triggers the full unit test suite before reporting success. Zero tests collected, Docker/command errors, or timeouts immediately mark the edit `UNVERIFIED`. Failing tests activate a per-turn `repair_lock` blocking `apply_diff` and `write_file` on test files during repair (and `/protect-tests on` locks test files session-wide).

### 7. Asynchronous Background Warmup & Two-Tier Caching (`runtime/test_runner.py`, `retrieval/semantic_index.py`)
- **Why async warmup on daemon threads:** Cold-starting Docker Desktop, building `diffy-test-sandbox:latest`, or downloading/loading the 180 MB FastEmbed ONNX model can take several seconds. On CLI launch, Diffy performs fast synchronous checks (announcing status *before* `diffy> ` so output never collides with user typing), spawns background daemon threads for both Docker and the embedder, and returns the prompt immediately—blocking lazily only when a command actually needs Docker (`handle_prompt`, `/test`) or embeddings (`semantic_search`, `/reindex`).
- **Two-tier caching for fast restarts and clean repos:**
  1. **User-level model weights cache (`~/.cache/diffy/models`, overridable via `DIFFY_MODEL_CACHE_DIR`):** Keeps downloaded ONNX weights outside the repository and submission ZIP, persistent across workspaces and reboots. `FastEmbedder.is_cached_locally()` inspects this folder with a pure filesystem `.onnx` check so startup avoids eagerly importing `fastembed` on the main thread.
  2. **Workspace-level incremental vector cache (`<workspace>/.diffy_cache/`):** Persists AST chunk metadata (`index_meta.json`) and unit-normalized `float32` vectors (`embeddings.npz`) keyed by per-file SHA-256 digests. Unchanged files reuse cached vectors with zero re-embedding on restart, while added, edited, or deleted files update incrementally (and `.diffy_cache/` is excluded from `workspace.py`, `.gitignore`, and Docker staging).

### 8. Hybrid Code Retrieval & Local Embeddings (`retrieval/`)
- **Grep + semantic search side-by-side:** `search_text` (`rg --sort path` → `grep` → Python fallback) handles exact identifiers and strings deterministically, while `semantic_search` handles plain-English conceptual queries and returns `(path, start_line-end_line)` so the model inspects code with `read_lines`.
- **Why `fastembed` + `numpy`:** Runs quantized local ONNX models on CPU (~180 MB weights, fast startup, no 2–3 GB PyTorch dependency, no local daemon). Exact cosine similarity over a normalized `float32` matrix runs in `< 1 ms` for workspace-sized repos.
- **AST-aware chunking:** Splits Python files along `ast` function/method/class boundaries (falling back to overlapping line windows for non-Python files or temporary syntax errors), prepending file path + symbol metadata so short methods keep context.

---

## 6. Commands

### CLI Options (`diffy [OPTIONS]`)

| Flag | Default | Description |
| --- | --- | --- |
| `-w, --workspace <path>` | `.` | Target project directory the agent is allowed to read and edit. |
| `-m, --model <id>` | `DIFFY_DEFAULT_MODEL` | OpenRouter model ID to use. |
| `--mode <mode>` | `agent` | Edit mode: `agent`, `auto`, `diff`, or `whole-file`. |
| `--max-calls <int>` | `8` | Maximum LLM calls allowed per agent turn. |
| `--auto-approve` | `false` | Apply validated diffs automatically without `[y/N]` confirmation. |
| `--effort <level>` | `default` | Reasoning effort: `default`, `off`, `low`, `medium`, or `high`. |
| `--test-timeout <sec>` | `30.0` | Timeout in seconds for each Docker test run. |
| `--test-cmd <cmd>` | `pytest` | Override test command executed inside the Docker container. |
| `-v, --version` | — | Print Diffy version and exit. |

### Interactive Slash Commands (inside `diffy> `)

| Command | Description |
| --- | --- |
| `/help` | Show all available slash commands and usage. |
| `/model [id\|number]` | List suggested models or switch model (validates availability & tool support). |
| `/effort [default\|off\|low\|medium\|high]` | Show or change OpenRouter reasoning effort for subsequent turns. |
| `/mode [agent\|auto\|diff\|whole-file]` | Show or switch the editing mode. |
| `/auto-approve [on\|off]` | Toggle automatic diff application without `[y/N]` prompts. |
| `/limit [n]` | Show or change the maximum model calls per agent turn. |
| `/protect-tests [on\|off]` | Toggle session-wide lock preventing edits to test files (repair lock is always automatic). |
| `/test` | Run the workspace unit tests immediately inside the isolated Docker sandbox. |
| `/timeout [seconds]` | Show or change the unit test sandbox timeout. |
| `/files` | List non-excluded files in the workspace. |
| `/reindex` | Refresh the local semantic code index (`.diffy_cache/`). |
| `/context` | Show current conversation turns, message count, and approximate token usage vs. cap. |
| `/compact` | Manually summarize/compact conversation history using the active model. |
| `/clear` | Clear conversation history. |
| `/exit` *(alias `/quit`)* | Exit the interactive session. |

---

## 7. Benchmarks

Diffy includes three generic, project-agnostic benchmark subcommands under `app/src/diffy/benchmarks/`. Demo-specific inputs live outside `demo/` in `evals/`.

### 1. Whole-File vs. Unified Diff (`diffy compare`)
Runs the same edit request in both `whole-file` and `diff` modes on two clean copies of a workspace and prints output tokens, elapsed time, cost, attempts, and pass/fail results:

```bash
uv --directory app run diffy compare \
  --workspace ../demo \
  --file expenses.py \
  --prompt "Add a count command that prints the total number of expenses." \
  --test "python -m pytest"
```

### 2. Grep vs. Local Semantic Embeddings (`diffy search-compare` — `$0` API Cost)
Compares `search_text` (grep) against `semantic_search` (local FastEmbed ONNX model) on pre-marked lookup questions (defaults to `../evals/demo_lookup_questions.json` if present):

```bash
# Run the full multi-question comparison table (no OpenRouter API key needed)
uv --directory app run diffy search-compare --workspace ../demo

# Or test a single semantic query interactively
uv --directory app run diffy search-compare \
  --workspace ../demo \
  --query "where does the app recover from missing or corrupt json"
```

### 3. Multi-Model Comparison with Hidden Acceptance Test (`diffy model-compare`)
Extracts two identical clean copies of the workspace from a baseline Git commit (via `git archive`), runs two tool-capable models from different families with the exact same prompt, tools, visible tests, and call limit, and after **both** runs stop, evaluates both saved copies inside the **same sealed Docker sandbox** against:
1. The workspace's **visible unit tests**
2. An external **hidden acceptance test** staged only inside the disposable container (never written into the workspace)

```bash
# Uses ../evals/demo_average_task.json (git baseline f30af72 + evals/test_average_acceptance.py)
uv --directory app run diffy model-compare \
  --workspace ../demo \
  --model-a z-ai/glm-5.3-flash \
  --model-b openai/gpt-5-mini \
  --max-calls 12

# Optional: pass --save-dir <path> to preserve both edited workspace copies for inspection,
# or pass --prompt / --revision / --acceptance-test to benchmark any other repository.
```
