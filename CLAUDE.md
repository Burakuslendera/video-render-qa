# Agent rules for this repository

- Technical content only. Do not commit personal notes, reviews, quotes, renders,
  or absolute machine paths. See docs/PRIVACY.md.
- All text in this repository is English.
- All repository text is English: code, comments, identifiers, docs, logs and stored records. Human
  confirmations given in any language are stored as an English rendering; the original wording never
  enters the repository.
- Never bypass the hooks (`--no-verify`). If leak-guard blocks a commit, remove the
  private material instead.
- The maintainer keeps a separate record of every change outside this repository;
  report each change (what, why, commit hash) back to the orchestrating session.
- Code from other projects follows `docs/EXTERNAL_CODE.md` (no socket or server, no code execution, `blender -b`
  only, registry entry with licence, source and version, own tests and mutation tests). Do not fetch it without the
  maintainer's approval; run `modules/mjbx/tools/external_code_guard.py`.
