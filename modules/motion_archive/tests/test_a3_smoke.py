from __future__ import annotations

from a3_helpers import make_a3, write_clip
from conftest import TERMINAL, open_archive


def test_plan_approve_apply(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    write_clip(a.legacy, "bad", bad=True)
    r = a.plan()
    print(r)
    assert r.code == 0, r
    sha = a.plan_sha(r)
    from conftest import FakeTTY
    r2 = a.env.run("import-legacy", "approve", "--plan", sha, stdin=FakeTTY(sha[:8] + "\n"), stdout=FakeTTY())
    print(r2)
    r3 = a.env.run("import-legacy", "apply", "--plan", sha)
    print(r3)
    assert r3.code == 0, r3
    v = a.env.run("verify")
    print(v)
    print(a.env.run("ls"))
    print(sorted(p.name for p in a.zips.iterdir()))
