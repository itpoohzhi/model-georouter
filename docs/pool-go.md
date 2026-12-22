# `/pool-go/v1` — per-request pool key route (opt-in)

## Purpose

Clients that cache their API key in memory (e.g. Vibe) keep sending a stale key after
the pool rotates the real key in a file. The `opencode-pool` adapter declares a
dedicated prefix `/pool-go/v1/*` that mirrors the built-in `/go/v1/*` paths, but on every
request reads the current key **fresh from a configurable file** and substitutes it into the
outgoing `Authorization` header. The incoming cached `Authorization` (and any other
credential header) is ignored and stripped. Rotation takes effect on the very next request —
no gateway restart, no client restart.

### Rotation contract (read this before rotating)

The **supported** rotation procedure is atomic: write the new value to a temporary file next
to the key (`mode 0600`) and `rename()` it over the key file. With atomic rename the reader
opens either the old or the new file — there is no window with a partial value.

**Rewriting the key file in place is unsupported.** The reader's consistency checks
(single `fstat` + single `read` with size comparison) turn most torn states into a local 503
(`fail-closed`), but they cannot distinguish a paused in-place writer that has already
written a *valid ASCII prefix* from a complete key: such a truncated prefix can briefly be
accepted and sent upstream. This is a property of any in-place rewrite, not of this reader;
use atomic rotation and the window does not exist.

## Configuration (opt-in, off by default)

The adapter is not part of the built-in defaults: without it `/pool-go/v1/*` resolves to a
local 404. Enable it by declaring `opencode-pool` in `adapters` (JSON has no comments, so the
block below is the canonical copy — `config.example.json` stays untouched):

```json
{
  "adapters": {
    "opencode-pool": {
      "prefixes": ["/pool-go/v1"],
      "upstream": "opencode-ai",
      "key_file": "~/.config/opencode/opencode-go.key"
    }
  }
}
```

Strict invariants (validated on load and on every hot-reload, and by
`python -m model_georouter.config_guard <config>`):

- `prefixes` must be exactly `["/pool-go/v1"]`, `upstream` must be `opencode-ai`;
- `key_file` is required for `opencode-pool` and is **forbidden for every other adapter**;
- after `~`-expansion `key_file` must be an absolute path and must not point under `/dev/`.

## Behaviour

- **Fresh read per request.** The key file is opened and read once per HTTP request
  (one bounded read, no gateway-side cache, no env fallback). Retries/replays within the
  same logical request reuse the same key; the next request reads the file again.
- **Fail-closed.** Missing file, empty content, non-regular file (FIFO/directory),
  non-private permissions (`group`/`other` bits set), wrong owner, size above 8 KiB,
  read error, or a format violation (NUL, line breaks, inner whitespace, control
  characters) → local `503 {"error":{"type":"pool_key_unavailable","retryable":true}}`.
  The request never reaches the upstream, never falls back to the incoming
  `Authorization`, and no alternative key source is consulted.
- **Credential scrubbing.** All known credential headers of the incoming request are
  removed case-insensitively (`authorization`, `proxy-authorization`, `x-api-key`,
  `anthropic-api-key`, `api-key`, `x-goog-api-key`, `x-auth-token`, `x-access-token`,
  `cookie`) and exactly one `Authorization: Bearer <key>` is added at the upstream
  request boundary. A non-empty query string on a pool route is rejected locally
  (it could carry credential parameters).
- **Cache bypass.** Pool routes bypass the metadata cache entirely: the secret never
  becomes part of a cache key.
- **Streaming untouched.** Bodies and streaming frames are relayed exactly as before.

## Secret hygiene

The key value never appears in logs, error messages, metrics, admin endpoints
(`/health`, `/metrics`, `/route-proof`) or `argv`. Only fixed reason codes
(`open_failed`, `not_regular`, `not_private`, `wrong_owner`, `empty`, `too_large`,
`read_failed`, `close_failed`, `invalid_format`, `invalid_request`) are counted in metrics
(`pool_key_ok`, `pool_key_unavailable_<reason>`).

## Kill-switch

Remove the `opencode-pool` entry from the config and let the hot-reload apply the
snapshot: `/pool-go/v1/*` returns to a local 404 without a restart, and `/go/v1/*`
keeps its previous behaviour throughout.
