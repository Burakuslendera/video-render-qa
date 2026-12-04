# External code rules

No code from another project has been imported into this repository for the Blender bridge. This page
holds the permanent rules for the day one is. The rules are enforced by
`modules/mjbx/tools/external_code_guard.py` (tests: `modules/mjbx/tools/tests/test_external_code_guard.py`).

Why this exists: the F4g survey of `ahujasid/blender-mcp` (MIT) found a server that opens an
unauthenticated socket and runs arbitrary Python. Nothing in it matched a real need of the clip pipeline
(see "Survey result" below), so nothing was taken. The owner allowed useful pieces to be taken in
principle, on these conditions.

## Rules

1. **No socket, no server.** Imported code must not import or use `socket`, `socketserver`, `http`,
   `asyncio`, `ssl`, `xmlrpc`, `ftplib`, `smtplib`, `websockets` or any other network or server module, and
   must not start a listener, a timer loop that polls a port, or an RPC endpoint.
2. **No arbitrary code execution.** No `exec`, `eval`, `compile`, `__import__`, `runpy`, `importlib` loading by
   name, and no command that takes code text from a client or a file the run did not write itself.
   `ast.literal_eval` on a quoted literal is allowed.
3. **`blender -b` is required.** Every imported Blender-side file checks `bpy.app.background` and refuses to run
   when it is false. Runs use `blender -b --factory-startup`.
4. **Provenance in the file and in the registry.** Each imported file carries an `external-code: <id>` marker
   comment and has an entry in `docs/external_code.json` with: `source` (URL), `version` (tag or commit),
   `spdx` licence id (on the guard's allow list, e.g. MIT), the licence text kept in the file header, the
   `files` it occupies, and the `tests` and `mutation_tests` files that cover it.
5. **Own tests and mutation tests.** Every imported piece gets tests written here and mutation tests that
   break the piece on purpose and must be caught. Upstream tests do not count.
6. **Optimise only when measured.** A change away from the upstream code needs an `optimisations` entry in the
   registry with the measurement (file under `docs/` or a run record) that justifies it.
7. **Asset download off by default.** No network fetch of models, textures or add-ons. A piece that can
   download carries `"downloads": false` in the registry and the guard rejects `true`. Turning it on needs
   the owner's written approval and a new rule here.
8. **No code is fetched by an agent.** A piece that is not already on disk is described in a plan and waits
   for the owner's approval of the exact source and version.

## Survey result (F4g-2, 4 Dec 2026)

The survey notes were web-only; no copy of the repository was on disk, and rule 8 forbids fetching it.

| piece of `blender-mcp` | real need here | decision |
| --- | --- | --- |
| add-on socket server and command loop | none: batch runs under `blender -b`; the add-on returns early in background mode | rejected (rule 1, 3) |
| `execute_code` tool | none | rejected (rule 2) |
| scene and object info | covered by the read-only `scene_probe.py` (`mjbx-scene/1`, read by the D4 gates) | rejected, own code exists |
| viewport screenshot | needs a GUI viewport | rejected |
| PolyHaven / Sketchfab / Hyper3D downloads | no asset need in the clip pipeline | rejected (rule 7) |

Result: rules and enforcement only, no imported code. The registry is empty on purpose; the guard also
fails if a file carries the marker without an entry.
