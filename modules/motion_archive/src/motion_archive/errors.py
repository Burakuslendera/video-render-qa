"""Exit codes and the error types that map to them (docs: README, exit-code table)."""
from __future__ import annotations

EXIT_OK = 0
EXIT_FAIL = 1       # a gate FAILed or was not measured, empty result
EXIT_USAGE = 2      # usage error, unparsable or schema-violating input, malformed catalog line
EXIT_IO = 3         # I/O error, missing file, missing tool
EXIT_INTERNAL = 4
EXIT_LOCK = 75      # writer lock not acquired in time
EXIT_INTERRUPT = 130


class ArchiveError(Exception):
    """Base class. ``code`` is the process exit code. Messages never contain matched or user text."""

    code = EXIT_INTERNAL

    def __init__(self, message: str, *, code: int | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code


class UsageError(ArchiveError):
    code = EXIT_USAGE


class ConfigError(UsageError):
    pass


class CatalogError(UsageError):
    """A catalog line is malformed (folding commands exit 2)."""


class GateFailure(ArchiveError):
    code = EXIT_FAIL


class LintFailure(GateFailure):
    """Text rejected by lint. ``violations`` is a list of (rule, location); the text is never kept."""

    def __init__(self, violations):
        self.violations = list(violations)
        rules = sorted({v[0] for v in self.violations})
        super().__init__(f"lint rejected {len(self.violations)} location(s); rules: {', '.join(rules)}")


class IOFailure(ArchiveError):
    code = EXIT_IO


class LockTimeout(ArchiveError):
    code = EXIT_LOCK
