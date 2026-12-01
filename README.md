# Diffy

**Diffy** is a Python terminal coding harness powered by OpenRouter, with atomic unified-diff patching, hybrid grep + local semantic code search, Respan tracing, and an isolated no-network Docker test sandbox.

> **Full documentation:** See **[`app/README.md`](app/README.md)** for complete installation instructions, startup options, dependencies, architectural design choices, slash commands, and benchmark guides.

## Repository Layout

| Folder | Purpose |
| --- | --- |
| [`app/`](app/README.md) | Project-agnostic Diffy CLI harness (`uv`-managed), Docker sandbox image, generic benchmark engines, and 107 offline unit + integration tests. |
| [`demo/`](demo/) | Multi-file `ExpenseTracker` target project and visible unit tests used to demonstrate Diffy. |
| [`evals/`](evals/) | External demo evaluation inputs (lookup benchmark questions, task spec, and hidden acceptance test) kept strictly outside `demo/`. |

## Quick Start

```bash
# Install dependencies and configure API keys (copy app/.env.example -> app/.env)
uv --directory app sync

# Launch an interactive coding session on the demo workspace
uv --directory app run diffy --workspace ../demo

# Run the offline harness test suite ($0 API cost)
uv --directory app run --offline python -m pytest
```

## Component Flow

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
