# Online Play

The Worker serves Play and sends same-origin WebSocket connections to a Durable Object per room. Two shared inference objects load Echo #794 and Pop #49 in FP16 on demand. Model assets are available through an internal binding. Keep `run_worker_first` enabled so public requests always pass through the file allowlist.

A room link admits spectators and lets guests claim open lobby seats. A secure, HttpOnly browser cookie identifies the device. The room stores a hash scoped to its code. Each action checks ownership, turn, revision and legality as applicable. Hosts can replace a player with a bot. A connected seated player can inherit the host controls after 45 seconds offline. Private games support undo. Clearing site data loses seat access.

Rooms store original deals, accepted actions and player names for recovery. Rejoining uses the same site, browser profile and room link. The room expires after six hours without a saved change. The dashboard and training data stay local.

In Workers Logs, search for a room code to find connection, lifecycle and failure events. The server writes the exact `roomCode`. Log readers can use live multiplayer codes to spectate or claim open lobby seats, so restrict log access and exports. Keep query redaction enabled and exclude names, cards, messages and seat credentials from custom logs.

## Build

Use Node 24, Zig, a Python environment with NumPy and the original checkpoints under `runs/Echo/` and `runs/Population/`. From the repository root, run the following in PowerShell.

```powershell
npm install --prefix .cache/play --no-save qrcode-generator@1.4.4 wrangler@4.177.0
zig cc -target wasm32-freestanding -msimd128 -nostdlib -O3 '-Wl,--no-entry' '-Wl,--export-memory' -o .cache/matvec.wasm tools/browser/matvec.c
python online/build.py --qr .cache/play/node_modules/qrcode-generator/qrcode.js
node tests/test_online.mjs 100
node --test tests/test_pace.mjs
.cache/play/node_modules/.bin/wrangler.cmd dev --config online/wrangler.json
```

The test compares seeded matches against Python, including every legal choice, the model inputs, completed-hand memory, scores and winners. Browser sessions need HTTPS or localhost for secure cookies.

Deploy with `wrangler deploy --config online/wrangler.json` and attach the custom domain in Cloudflare. The hostname is managed outside Git. The build contains the private inference assets. Never serve the build directory directly.
