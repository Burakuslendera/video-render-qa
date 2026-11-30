"""pipeline-run: run a declared list of stages with a provenance cache, a GPU lock and atomic outputs.

See docs/PIPELINE.md. Modules: ``manifest`` (TOML parsing and validation), ``atomic`` (temp file + rename),
``keying`` (what goes into a stage's cache key), ``runner`` (cache decision, execution, state), ``report``
(result table) and ``cli`` (the ``pipeline-run`` command).
"""
