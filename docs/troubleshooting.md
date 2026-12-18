# Troubleshooting

Common problems and their fixes.

## Installation

### `No matching distribution found for genome-memory`

pip says this, and nothing about versions, when the Python running it is outside GENOME's range: 3.11 to 3.14. Homebrew's `python3` is 3.15 at the time of writing, and macOS's own `/usr/bin/python3` is 3.9. **Fix:** create the environment with a supported Python.

```bash
python3 --version                 # outside 3.11-3.14?
python3.12 -m venv .venv          # brew install python@3.12 if missing; or: uv venv -p 3.12
source .venv/bin/activate
pip install genome-memory
```

### `error: externally-managed-environment` (macOS, Homebrew)

Homebrew's Python refuses `pip install` outside a virtual environment (PEP 668). **Fix:** install into a venv as above. `--break-system-packages` would install into Homebrew's own Python, which a `brew upgrade` can then break.

### `command not found: pip` (macOS)

macOS and Homebrew provide `pip3`, not `pip`. Inside an activated venv, `pip` exists. Outside one, `python3 -m pip` always names the pip of the Python you are running.

### `ResolutionImpossible` installing on an Intel Mac

PyTorch publishes no Intel Mac (x86_64) wheels after 2.2.2, and 2.2.2 has wheels for Python 3.8 to 3.12 only, so on Python 3.13 or 3.14 there is no torch to install. **Fix:** use Python 3.11 or 3.12. `python3 -c "import platform; print(platform.machine())"` prints `x86_64` on an Intel Mac, or under Rosetta.

### `NameError: name 'nn' is not defined` on an Intel Mac

GENOME 1.3.2 and older let pip pair torch 2.2.2, the last Intel Mac release, with NumPy 2 and transformers 5, which it cannot run with: the install succeeded and `Memory()` failed, after `A module that was compiled using NumPy 1.x cannot be run in NumPy 2` and `Disabling PyTorch because PyTorch >= 2.6 is required`. **Fix:** upgrade GENOME, which pins the working set on Intel Macs. On an older GENOME, pin it yourself: `pip install "numpy<2" "transformers<5" "sentence-transformers>=3.4.1,<5.4"`, and `"cryptography<49"` with the `mcp` extra.

### `ImportError: genome-memory[postgres] requires psycopg`

You imported `PostgresMemoryStore` without installing the extra.
**Fix:** `pip install "genome-memory[postgres]"`.

### `ImportError: genome.server requires fastapi`

**Fix:** `pip install "genome-memory[fastapi]"` or `pip install "genome-memory[all]"`.

### `ImportError: cannot import name 'eval_type_backport'` when `genome-mcp` starts

mcp 1.21.0 and older cannot be imported with pydantic 2.14 or newer. GENOME 1.3.2 and later require mcp 1.21.1 or newer, so upgrading fixes it.
**Fix:** `pip install -U "genome-memory[mcp]"`. That moves mcp to its newest release; add `"mcp<2"` to stay on 1.x. If another package in the environment needs mcp below 1.21.1, skip the upgrade and keep pydantic below 2.14 instead: `pip install "pydantic<2.14"`.

### An MCP client cannot start `genome-mcp` (GENOME in a virtual environment)

A client starts the server with its own PATH, and a virtual environment's `bin` directory is on PATH only while the environment is active in a terminal, so `"command": "genome-mcp"` names nothing the client can find. Measured with Claude Desktop 19 on macOS: it passes servers the login shell's PATH, on which Homebrew's `uvx` is found and a venv's `genome-mcp` is not.
**Fix:** run `genome-mcp --print-config` and paste its output into `~/Library/Application Support/Claude/claude_desktop_config.json`, then restart the app. It names the interpreter by absolute path. On a GENOME older than the release that added the flag, write the same entry by hand, with the interpreter from the environment GENOME is installed in:

```bash
python -c "import sys; print(sys.executable)"   # use this as "command"
```

```json
{ "mcpServers": { "genome": { "command": "/absolute/path/to/python", "args": ["-P", "-m", "genome.mcp.server"] } } }
```

## First-run

### Embedding model download hangs or fails

The default provider downloads `sentence-transformers/all-MiniLM-L6-v2` (~80 MB) on first use.
- Confirm you have network access.
- On air-gapped systems, pre-download with `huggingface-cli download sentence-transformers/all-MiniLM-L6-v2`. Once the model is in the cache, GENOME loads it with no network calls (from 1.3.0; older releases contact the Hub on every start unless `HF_HUB_OFFLINE=1` is set).
- Set `HF_HOME=/path/to/cache` if you want a custom cache location.

### First `m.add()` takes 30-60 seconds

Normal. The model is being loaded into memory. Subsequent calls are fast.

### Slow on Windows + no Developer Mode

You'll see:
> `huggingface_hub` cache-system uses symlinks by default ... your machine does not support them ...

This is a warning, not an error. Caching still works (just uses more disk). Enable Developer Mode in Windows Settings if you want symlinks.

## Retrieval

### My search returns parents of synthesized memories instead of the hybrids

This is caused by *not* using parent filtering (default is ON).
**Fix:** use `m.search(..., filter_parents=True)` or omit the argument. If you explicitly want the parents, pass `filter_parents=False`.

### Retrieval quality seems bad

- **Check the embedding model**: `all-MiniLM-L6-v2` is fast but not SOTA. Try `all-mpnet-base-v2` (slower, better).
- **Check your query**: embedding-space queries work best with full sentences, not keywords.
- **Check for scope mismatch**: is the `user_id` you're querying the same one you stored under?
- **Run the benchmark**: `python -m genome.memory_benchmark` shows expected metrics against the baseline.

### Search returns the same item repeatedly across queries (cache too eager)

Typically not a cache issue -- the cache invalidates on add/update/delete. If you're sure the cache is wrong:
```python
m.clear_cache()
```
Or disable: `Memory(enable_cache=False)`.

## Performance

### SQLite write throughput is low at high concurrency

SQLite serializes writes. For write-heavy workloads with many concurrent writers, switch to Postgres:
```python
from genome.memory.postgres_store import PostgresMemoryStore
store = PostgresMemoryStore(dsn="postgresql://...", embedding_dim=384)
m = Memory(storage=store)
```

### Search is O(n) over the user's memories

The SQLite backend does naive cosine scan -- fine up to ~100k memories per user. Beyond that, use Postgres + pgvector (HNSW index, sub-second on millions).

### Cache hit rate is low

The cache is scope-fingerprinted: it invalidates on every add/update/delete. If your agent mutates memory between every search, the cache won't help. Consider batching adds.

## Data integrity

### "memory not found" after deleting a parent

Expected behavior. If you `delete()` a memory that's a parent of a synthesized hybrid, edges are cleaned up but the hybrid's `parents` list still references the now-gone id. The hybrid itself is valid (its embedding is still useful); only explicit references to the dead parent fail.

### My edges disappeared

Edge cascade-deletes when *either* endpoint is deleted. This is intentional for referential integrity. If you need to preserve an edge, delete it explicitly or re-link to a new target.

## Postgres-specific

### "extension vector does not exist"

Enable pgvector in your Postgres:
```sql
CREATE EXTENSION vector;
```
Or use the `pgvector/pgvector:pg16` Docker image which ships it enabled.

### "dimension mismatch: got N expected M"

The pgvector column type is fixed at `vector(N)` where `N = embedding_dim`. If you change your embedding model, you must either:
- Drop and recreate the table.
- Start with a fresh schema/database.

Use `PostgresMemoryStore(dsn=..., embedding_dim=<new_dim>)` and make sure the embedding provider matches.

### Connection pooling

`PostgresMemoryStore` opens a single connection. For high-concurrency servers, wrap it in your own pool (psycopg's built-in pool or pgbouncer). Future versions will ship a pooled store.

## REST API

### `/health` returns 200 but no data stored

The health check only confirms the store responds. Ensure you're POSTing to `/v1/memories`, not `/memories`. The `v1` prefix is required.

### `401 Unauthorized` in browser

`GENOME_API_KEY` is set. Include `X-API-Key: <value>` in every request, or unset the env var.

### CORS errors in browser apps

genome doesn't add CORS middleware by default. Add it yourself:
```python
from fastapi.middleware.cors import CORSMiddleware
from genome.server.app import create_app

app = create_app()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## Docker

### Container OOMs on startup

The default Dockerfile pre-downloads the embedding model at build time (~80 MB), and loading it into RAM needs ~500 MB. Give the container at least 1 GB:
```yaml
deploy:
  resources:
    limits:
      memory: 1G
```

### Can't connect to Postgres from genome container

In docker-compose, the genome service talks to `postgres:5432` (the service name, not `localhost`). Verify your `GENOME_STORAGE` env is:
```
postgresql://genome:genome@postgres:5432/memory
```

## Still stuck?

Internal contact: info@northtek.io. Include:
- Python version + OS
- Minimal reproduction script
- Full traceback
- `pip list | grep -E "genome|sentence|torch|psycopg|fastapi"`
