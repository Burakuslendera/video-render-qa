# Privacy model

This repository is written as if it were public, even while it is private.

- **What belongs here:** generic render/QA tooling, the style-library *mechanism*
  (schema, loader, validator), synthetic test scenes, technical rules.
- **What never belongs here:** the maintainer's own videos, renders, test reviews,
  feedback, personal notes, absolute machine paths, personal identifiers.
  Those live in the private studio repository (scenes, the channel's own style) or
  in the maintainer's personal notes outside git (feedback, decisions, reviews).
- Technical lessons may be committed only as neutral rules
  ("ink lines must not cast shadows"), never as quotes or reviews.

## leak-guard

`tools/leak-guard/leak-guard.mjs` runs as `pre-commit`, `commit-msg` and `pre-push` hooks (and as an `audit` over the whole history, as `ci` over
the commits of every PR and push to main, and as `doctor`, a check of the clone itself; see the README):

```sh
git config core.hooksPath .githooks
```

It blocks: non-noreply author e-mails, render/audio/scene file types, files over the size
limit, e-mail addresses, absolute user/drive paths, repo patterns from
`leak-guard.config.json`, and the maintainer's private patterns.

Private patterns are **not** stored in any repository. They are read from
`$LEAK_GUARD_PATTERNS` or `~/.config/leak-guard/patterns.txt` (one case-insensitive regex
per line). Without that file the hook refuses to commit (only `ci` may run without it, with
`--no-private-patterns`, and says so). Matched text is never printed,
only the file, line and rule.
