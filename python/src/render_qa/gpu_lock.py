"""GPU lock (OPT-IN): one GPU job at a time across the agents and checkouts that use the same folder.

The lock is OFF by default. It is used only when the user sets a folder explicitly: the environment variable
RENDER_QA_GPU_LOCK, the config key paths.gpu_lock, or a tool's own flag (gpu-run --lock DIR, pipeline-run
--gpu-lock DIR). Without any of these every job runs unlocked and does not wait, fail or warn; any number of
jobs may share the GPU. There is no built-in default folder (a per-user default used to turn the lock on by
itself and was removed).

The lock is a directory created atomically with mkdir. It holds `owner.json`:
  token        random id of this acquisition; only the holder of the token may update or release it
  pid, create_time, name   the lock-holding process
  tree         processes doing the GPU work (e.g. the render started by resource-sampler), kept up to date
               by the holder; [{pid, create_time, name}]

A lock is *stale* only when the holder AND every recorded tree process are gone. Every change of the owner
file and of the lock directory (writing the owner, updating the tree, breaking a stale lock, releasing)
happens under a short mutex and re-checks the token under it, so two waiters cannot both take over a stale
lock and a slow holder can never delete a lock that someone else owns now. The mutex is an OS file lock on
`<lock>.mutex` (msvcrt on Windows, flock on POSIX): the OS drops it when its holder dies, so a killed
process can never leave it behind. The mutex file itself is never deleted.

Other writers of this lock (the studio render script, the Blender runner, a manual `mkdir` lock) only write
`sahip.txt`, a human-readable note. A directory holding `sahip.txt` and no usable `owner.json` is *held*, at any
age: it is reported (with its age) but never broken automatically, because without a process record there is
no way to know that its writer is gone. We write both files ourselves.

A directory with neither file (lock just created) counts as held for STALE_NO_OWNER_S; an owner file that
exists but cannot be read (e.g. briefly locked by a scanner) always counts as held.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import signal
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import config
from .config import RC_LOCK_SETUP, LockSetupError  # noqa: F401  (re-exported: callers catch it from here)

OWNER_FILE = "owner.json"
HOLDER_NOTE_FILE = "sahip.txt"  # plain-text holder note written by every kind of lock holder (name kept for compatibility)
STALE_NO_OWNER_S = 60.0
UNREADABLE = object()  # sentinel: owner file exists but could not be read
HELD_ENV = "STUDIO_GPU_LOCK_HELD"  # "<lock dir>|<nonce>": a parent holds this lock for the child (nested use)


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def gpu_lock_dir() -> Path | None:
    """The lock folder the user set (env var or config key), or None: there is no default and no lock."""
    return config.gpu_lock_setting()


def _resolve(lock) -> Path | None:
    return Path(lock) if lock else gpu_lock_dir()


def process_record(pid: int | None = None) -> dict:
    """Identity of a process for the owner file: pid, start time and name."""
    import psutil
    p = psutil.Process(pid) if pid is not None else psutil.Process()
    rec = {"pid": p.pid}
    try:
        rec["create_time"] = p.create_time()
    except psutil.Error:
        pass
    try:
        rec["name"] = p.name()
    except psutil.Error:
        pass
    return rec


def read_lock_owner(lock: Path | None = None):
    """None if the lock is free, {} if it has no owner file yet, UNREADABLE if the file cannot be read,
    else the owner record."""
    lock = _resolve(lock)
    if lock is None or not lock.exists():
        return None
    f = lock / OWNER_FILE
    if not f.exists():
        return None if not lock.exists() else {}
    for _ in range(3):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else UNREADABLE
        except FileNotFoundError:
            return {} if lock.exists() else None
        except (OSError, ValueError):
            time.sleep(0.02)
    return UNREADABLE


ALIVE, DEAD, UNKNOWN = "alive", "dead", "unknown"


def _record_state(rec) -> str:
    """Liveness of the process a record names: ALIVE, DEAD or UNKNOWN.
    DEAD only when nothing can be that process: a pid that cannot name a process (<= 0, bool, not a number),
    no such process, a start time that is a number and differs, a zombie. UNKNOWN when the operating system
    could not be asked (an unexpected OSError / ValueError from psutil). The lock breaker treats UNKNOWN as held
    (a lock is never broken on a guess); ownership (`held_by_ancestor`) accepts only ALIVE."""
    import psutil
    if not isinstance(rec, dict):
        return DEAD
    try:
        if isinstance(rec["pid"], bool):
            return DEAD
        pid = int(rec["pid"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return DEAD
    if pid <= 0:
        return DEAD               # no process has this pid: a malformed record, never an exception
    try:
        p = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return DEAD
    except psutil.AccessDenied:
        return ALIVE
    except (ValueError, OverflowError, OSError):
        return UNKNOWN
    try:
        ct = p.create_time()
        try:
            rec_ct = None if rec.get("create_time") is None else float(rec["create_time"])
            if rec_ct is not None and rec_ct != rec_ct:
                rec_ct = None     # NaN
        except (TypeError, ValueError, OverflowError):
            rec_ct = None         # a start time that is not a number cannot be compared: the pid decides
        if rec_ct is not None and abs(ct - rec_ct) > 1.0:
            return DEAD           # the pid now belongs to another process
    except psutil.NoSuchProcess:
        return DEAD
    except psutil.AccessDenied:
        # start time hidden (other user / system process): fall back to the process name
        try:
            name = p.name()
            if rec.get("name") and name.lower() != str(rec["name"]).lower():
                return DEAD
        except psutil.NoSuchProcess:
            return DEAD
        except psutil.AccessDenied:
            pass
        except (OSError, ValueError):
            return UNKNOWN
    except (OSError, ValueError):
        return UNKNOWN
    try:
        return DEAD if p.status() == psutil.STATUS_ZOMBIE else ALIVE
    except psutil.NoSuchProcess:
        return DEAD
    except psutil.AccessDenied:
        return ALIVE
    except (OSError, ValueError):
        return UNKNOWN


def _record_alive(rec) -> bool:
    """True only when the record's process is measured to be running (UNKNOWN is not)."""
    return _record_state(rec) == ALIVE


def _tree(owner) -> list:
    """The recorded process tree of an owner record; anything that is not a list is no tree."""
    t = owner.get("tree") if isinstance(owner, dict) else None
    return t if isinstance(t, list) else []


def descends_from(owner: dict) -> bool:
    """True if this process is a descendant of the lock owner or of a process recorded in its tree: the parent
    chain of this process contains it (same pid AND same start time, so a reused pid does not count; a record without a start
    time never matches).
    A nonce copied out of the world-readable owner file by an unrelated process does not pass this."""
    import psutil
    targets = [r for r in [owner, *_tree(owner)] if isinstance(r, dict) and "pid" in r]
    try:
        parents = psutil.Process().parents()
    except (psutil.Error, OSError, ValueError):
        return False
    for par in parents:
        for rec in targets:
            try:
                if isinstance(rec["pid"], bool) or int(rec["pid"]) != par.pid:
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
            ct = rec.get("create_time")
            if ct is None:
                continue                      # a pid alone proves nothing (pids are reused): not a descendant
            try:
                if abs(par.create_time() - float(ct)) <= 1.0:
                    return True
            except (psutil.Error, OSError, TypeError, ValueError, OverflowError):
                continue
    return False


def held_by_ancestor(lock: Path | None = None, *, require_ancestor: bool = True) -> bool:
    """True if ``HELD_ENV`` names this lock, the lock is held right now by the process that set it, AND this
    process descends from that holder (parent-pid walk with a start-time check).
    ``require_ancestor=False`` skips the descent check (path + nonce + liveness only; a copied environment is
    then enough, so it exists for compatibility and tests only). When the ancestor chain cannot be measured
    (access denied, process gone, no start time recorded) the answer is False: the caller waits normally.
    Contract shared with the studio scripts: the holder puts ``[nonce]`` in the owner text of the lock and
    ``<abs lock dir>|<nonce>`` in the environment of its children, so a child does not wait for its parent."""
    v = os.environ.get(HELD_ENV, "")
    if "|" not in v:
        return False
    d, nonce = v.rsplit("|", 1)
    lock = _resolve(lock)
    if lock is None:
        return False           # no lock folder is set here: nothing can be held for us

    def norm(x) -> str:
        x = os.path.abspath(str(x))
        return x.lower() if os.name == "nt" else x
    if not nonce or norm(d) != norm(lock):
        return False
    owner = read_lock_owner(lock)
    if not isinstance(owner, dict) or f"[{nonce}]" not in str(owner.get("owner", "")):
        return False
    return _record_alive(owner) and (descends_from(owner) if require_ancestor else True)


def alive_holders(owner: dict) -> list[str]:
    """Descriptions of the owner process and recorded tree processes that are still running or whose state could
    not be measured (the breaker treats those as held)."""
    out = []
    if "pid" in owner and _record_state(owner) != DEAD:      # unknown counts as held: never break on a guess
        out.append(f"holder pid {owner['pid']}")
    for rec in _tree(owner):
        if isinstance(rec, dict) and _record_state(rec) != DEAD:
            out.append(f"{rec.get('name', 'process')} pid {rec.get('pid')}")
    return out


def lock_is_stale(lock: Path | None = None) -> tuple[bool, str]:
    lock = _resolve(lock)
    owner = read_lock_owner(lock)
    if lock is None or owner is None:
        return False, "free"
    if owner is UNREADABLE:
        return False, "owner file unreadable; treated as held"
    if "pid" not in owner:
        try:
            age = time.time() - lock.stat().st_mtime
        except OSError:
            return False, "free"
        if (lock / HOLDER_NOTE_FILE).exists():
            # no age in the text: the waiter logs a line only when this text changes
            return False, f"held by a writer that left only {HOLDER_NOTE_FILE} (no {OWNER_FILE}); never broken automatically"
        if age > STALE_NO_OWNER_S:
            return True, f"no owner file for {age:.0f} s"
        return False, "no owner file yet"
    alive = alive_holders(owner)
    if alive:
        return False, "held: " + ", ".join(alive)
    return True, f"holder pid {owner.get('pid')} and its recorded processes are gone"


@contextmanager
def _mutex(lock: Path, timeout_s: float = 10.0):
    """Short critical section for writing, breaking, updating and releasing the lock (OS file lock)."""
    m = lock.with_name(lock.name + ".mutex")
    m.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(m, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        start = time.time()
        while not _try_lock_fd(fd):
            if time.time() - start > timeout_s:
                raise TimeoutError(f"lock mutex busy: {m}")
            time.sleep(0.005)
        try:
            yield
        finally:
            _unlock_fd(fd)
    finally:
        os.close(fd)


if sys.platform == "win32":
    import msvcrt

    def _try_lock_fd(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock_fd(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock_fd(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # per open file: also excludes other threads
            return True
        except OSError:
            return False

    def _unlock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _remove_lock_dir(lock: Path) -> None:
    grave = lock.with_name(f"{lock.name}.gone-{uuid.uuid4().hex[:8]}")
    for i in range(40):
        try:
            os.rename(lock, grave)  # the lock disappears atomically
            break
        except PermissionError:
            # Windows: a waiter is reading owner.json right now, which blocks renaming the directory
            if i == 39:
                raise
            time.sleep(0.005 * (i + 1))
    shutil.rmtree(grave, ignore_errors=True)


def break_stale_lock(lock: Path, expected_token) -> bool:
    """Break the lock only if, under the mutex, it is still stale and still carries `expected_token`
    (the token the caller saw when it decided). False if anything changed in between."""
    with _mutex(lock):
        owner = read_lock_owner(lock)
        if owner is None or owner is UNREADABLE:
            return False
        if owner.get("token") != expected_token:
            return False
        stale, _ = lock_is_stale(lock)
        if not stale:
            return False
        try:
            _remove_lock_dir(lock)
        except OSError:
            return False
        return True


def _write_owner(lock: Path, record: dict) -> None:
    tmp = lock / f"{OWNER_FILE}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
    for i in range(20):
        try:
            os.replace(tmp, lock / OWNER_FILE)
            return
        except PermissionError:  # a reader has the file open (Windows)
            time.sleep(0.01 * (i + 1))
    os.replace(tmp, lock / OWNER_FILE)


def _write_holder_note(lock: Path, record: dict) -> None:
    """Plain-text holder note, the format every other lock writer uses."""
    text = "".join(f"{k}: {record.get(k, '')}" + chr(10) for k in ("owner", "pid", "acquired_at", "token"))
    tmp = lock / f"{HOLDER_NOTE_FILE}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(text, encoding="utf-8")
    for i in range(20):
        try:
            os.replace(tmp, lock / HOLDER_NOTE_FILE)
            return
        except PermissionError:  # a reader has the file open (Windows)
            time.sleep(0.01 * (i + 1))
    os.replace(tmp, lock / HOLDER_NOTE_FILE)


def _has_holder_note(lock: Path) -> bool:
    return (Path(lock) / HOLDER_NOTE_FILE).exists()


def _timeout_hint(lock: Path) -> str:
    if _has_holder_note(lock) and not (Path(lock) / OWNER_FILE).exists():
        return (f"{chr(10)}The lock directory holds only {HOLDER_NOTE_FILE} (written by another tool, no process record), "
                f"so it is never broken automatically. If its writer is gone, check {HOLDER_NOTE_FILE} inside it, "
                f"then remove the directory by hand.")
    return ""


def _dir_identity(path: Path):
    """Identity of a directory instance: (device, inode, creation or change time).
    A directory that was deleted and created again by someone else has a different identity.
    The inode alone is not enough: Linux file systems hand a freed inode number to the next mkdir, so a replaced
    directory can carry the same (device, inode). Where no creation time exists (Linux) the change time stands in:
    an ownerless directory we just created is empty and nothing of ours touches it before we write owner.json,
    so its change time stays put, while a replacement made later gets a later one."""
    st = os.stat(path)
    born = getattr(st, "st_birthtime_ns", None)
    if born is None:
        born = st.st_ctime_ns  # creation time on Windows; last change time on Linux
    return (st.st_dev, st.st_ino, born)


def release_gpu_lock(lock: Path, token: str, ownerless_ok: bool = False, created_id=None) -> bool:
    """Remove the lock if it is still ours. Never removes a lock that carries another token.
    `ownerless_ok`: the caller created the directory itself and may not have written owner.json yet. An
    ownerless directory is removed only if it is that very directory: `created_id` (from `_dir_identity`
    right after our mkdir) must match, so a directory another process created in the meantime is left alone."""
    lock = Path(lock)
    try:
        with _mutex(lock):
            owner = read_lock_owner(lock)
            if owner is None:
                return False
            if owner == {} and ownerless_ok:
                try:
                    ours = created_id is not None and _dir_identity(lock) == created_id
                except OSError:
                    ours = False
                if not ours:
                    print("[lock] not released: the ownerless lock directory is not the one we created",
                          file=sys.stderr)
                    return False
                _remove_lock_dir(lock)
                return True
            if owner is UNREADABLE or owner.get("token") != token:
                print("[lock] not released: the lock now belongs to someone else", file=sys.stderr)
                return False
            _remove_lock_dir(lock)
            return True
    except (OSError, TimeoutError) as e:
        print(f"[lock] could not release: {e}", file=sys.stderr)
        return False


class GpuLock:
    """Handle of an acquired lock."""

    def __init__(self, path: Path, token: str, record: dict, waited_s: float):
        self.path, self.token, self.record, self.waited_s = path, token, record, waited_s

    def set_tree(self, records: list[dict]) -> bool:
        """Record the processes doing the GPU work, so the lock is not reclaimed while they run."""
        try:
            with _mutex(self.path):
                owner = read_lock_owner(self.path)
                if owner is UNREADABLE or not owner or owner.get("token") != self.token:
                    return False
                self.record = dict(self.record, tree=records)
                _write_owner(self.path, self.record)
                return True
        except (OSError, TimeoutError):
            return False


class _TerminationSignal(SystemExit):
    pass


@contextmanager
def _exit_on_termination_signals():
    """Turn catchable termination signals into SystemExit so `finally` blocks (lock release) run:
    SIGTERM and SIGHUP on POSIX, SIGBREAK (Ctrl+Break) on Windows. Not catchable anywhere: SIGKILL, and on
    Windows TerminateProcess (`taskkill /F`, os.kill(pid, SIGTERM)); those leave a lock that is reclaimed
    once its holder and recorded processes are gone. Only possible in the main thread."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {}

    def handler(signum, _frame):
        raise _TerminationSignal(128 + signum)

    for n in ("SIGTERM", "SIGBREAK", "SIGHUP"):
        s = getattr(signal, n, None)
        if s is None:
            continue
        try:
            previous[s] = signal.signal(s, handler)
        except (ValueError, OSError):
            pass
    try:
        yield
    finally:
        for s, h in previous.items():
            try:
                signal.signal(s, h)
            except (ValueError, OSError):
                pass


def _created_identity(lock: Path):
    """Identity of the directory we just created, or None if it cannot be read. A few quick retries: a stat that
    fails right after mkdir is usually transient (a scanner holds the folder). None means the lock is not written."""
    for i in range(5):
        try:
            return _dir_identity(lock)
        except OSError:
            time.sleep(0.02 * (i + 1))
    return None


def _ensure_parent(lock: Path) -> None:
    """Create the folder that holds the lock. A parent that cannot be created (a file in the way, no permission,
    a drive that is not there) stops the run: with the lock opted in, running without it is never the fallback."""
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise LockSetupError(f"cannot create the GPU lock folder {lock.parent}: {e}") from None


def _mkdir_lock(lock: Path) -> None:
    """os.mkdir(lock). FileExistsError means somebody holds it (the caller looks at it); any other error is
    retried briefly (Windows reports a folder that is being deleted as "access denied") and then stops the run
    with LockSetupError (exit 3): never a hang, never an unlocked run."""
    for i in range(20):
        try:
            os.mkdir(lock)
            return
        except FileExistsError:
            raise
        except PermissionError as e:
            if i == 19:
                raise LockSetupError(f"cannot create the GPU lock {lock}: {e}") from None
            time.sleep(0.05)
        except OSError as e:
            raise LockSetupError(f"cannot create the GPU lock {lock}: {e}") from None


GHOST_LIMIT = 200   # consecutive "mkdir says it exists, but nothing is there" rounds before the run is stopped


@contextmanager
def gpu_lock(owner: str, wait_s: float = 30.0, max_s: float = 3600.0, enabled: bool = True,
             lock: Path | None = None, required: bool = False):
    """Acquire the lock (waiting `wait_s` between attempts, at most `max_s`); yields a GpuLock, or None when no
    lock is used. Always released on exit, but only if it is still ours.
    The lock is opt-in. It is used when `lock` is given (a tool flag) or a folder is set (RENDER_QA_GPU_LOCK /
    paths.gpu_lock). With neither, yields None at once: the job runs unlocked and nothing waits, fails or warns.
    `required=True` is for a caller that was explicitly asked for the lock (`--gpu-lock`): with no folder to use
    it raises LockSetupError (exit 3) instead of silently running unlocked.
    A folder that cannot be created raises LockSetupError (exit 3): never an unlocked run, never a hang."""
    if not enabled:
        yield None
        return
    lock = _resolve(lock)
    if lock is None:
        if required:
            raise LockSetupError("the GPU lock was requested but no lock folder is set: set RENDER_QA_GPU_LOCK or "
                                 "paths.gpu_lock in render-qa.toml (the lock has no default folder)")
        yield None
        return
    start = time.time()
    ghosts = 0
    last_why = None
    token = uuid.uuid4().hex
    created = False
    created_id = None
    with _exit_on_termination_signals():
        try:
            while True:
                while True:
                    try:
                        _ensure_parent(lock)
                        _mkdir_lock(lock)
                        if not lock.is_dir():     # unmeasurable never passes: a lock that cannot be verified is not held
                            raise LockSetupError(f"the GPU lock folder {lock} does not exist after it was created")
                        created = True
                        created_id = _created_identity(lock)
                        break
                    except FileExistsError:
                        seen = read_lock_owner(lock)
                        stale, why = lock_is_stale(lock)
                        if seen is None:
                            # released in the meantime: try again at once. But mkdir said "exists" and nothing is
                            # there round after round (a quirk of the filesystem, a mock): stop, do not spin.
                            ghosts += 1
                            if ghosts > GHOST_LIMIT:
                                raise LockSetupError(f"cannot take the GPU lock {lock}: creating it reports that it "
                                                     f"exists, but it cannot be seen") from None
                            time.sleep(0.01)
                            continue
                        if lock.is_file():
                            raise LockSetupError(f"the GPU lock path {lock} is a file, not a folder") from None
                        ghosts = 0
                        if why == "free":
                            # transient filesystem error while looking at the lock: do not spin, honour max_s
                            if time.time() - start > max_s:
                                raise SystemExit(f"GPU lock not acquired within {max_s:.0f} s: {lock}")
                            time.sleep(min(wait_s, 0.05))
                            continue
                        if stale and isinstance(seen, dict):
                            try:
                                if break_stale_lock(lock, seen.get("token")):
                                    print(f"[lock] reclaimed stale GPU lock ({why})", file=sys.stderr, flush=True)
                                continue
                            except (OSError, TimeoutError) as e:
                                why = f"stale, but could not break it yet: {e}"
                        if time.time() - start > max_s:
                            raise SystemExit(f"GPU lock not acquired within {max_s:.0f} s: {lock}" + _timeout_hint(lock))
                        if why != last_why:
                            print(f"[lock] busy ({why}); retrying every {wait_s:g} s", file=sys.stderr, flush=True)
                            last_why = why
                        # a lock that was just created gets its owner file within moments: look again soon.
                        # A holder-note-only lock is a settled foreign lock: normal poll interval.
                        nap = min(wait_s, 0.2) if seen == {} and not _has_holder_note(lock) else wait_s
                        time.sleep(max(0.0, min(nap, start + max_s - time.time())))   # never sleep past max_s
                record = {"token": token, "owner": owner, **process_record(), "acquired_at": _now_iso(), "tree": []}
                with _mutex(lock):
                    # the directory may have been taken for abandoned and replaced while we were stalled
                    # Without a known identity of the directory we created, nothing proves it is still ours (a foreign
                    # holder-note-only lock may have replaced it): never write into it. A holder note means a
                    # foreign writer. release_gpu_lock applies the same rule when it removes an ownerless directory.
                    try:
                        mine = (created_id is not None and _dir_identity(lock) == created_id
                                and read_lock_owner(lock) == {} and not _has_holder_note(lock))
                    except OSError:
                        mine = False
                    if mine:
                        _write_owner(lock, record)  # first: a kill before the note leaves a breakable lock
                        _write_holder_note(lock, record)
                if not mine:
                    if created_id is None:
                        print("[lock] could not read the identity of our fresh lock directory, so nothing was written; "
                              f"the empty directory is reclaimed after {STALE_NO_OWNER_S:.0f} s; starting over",
                              file=sys.stderr, flush=True)
                    else:
                        print("[lock] our fresh lock directory was replaced before we wrote the owner; starting over",
                              file=sys.stderr, flush=True)
                    created = False
                    created_id = None
                    continue
                break
            yield GpuLock(lock, token, record, time.time() - start)
        finally:
            if created:
                # also removes our directory if an error or signal came before owner.json was written
                release_gpu_lock(lock, token, ownerless_ok=True, created_id=created_id)
