"""Build a Blender rig from a MuJoCo rig description (run inside Blender 5.x).

Thin wrapper: the implementation lives in ``modules/mjbx/blender/mjbx_blender/rig.py`` (package D5, the
single source). This file only keeps the old path and command line working:
``blender -b -P build_rig.py -- ...``. ``build(desc, materials="none")`` (texture-free rig) and ``build_rig`` are
re-exported for scripts that import this file.
"""
import os
import sys

_BRIDGE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mjbx", "blender"))
sys.path.insert(0, _BRIDGE)
from mjbx_blender.rig import build, build_rig, main  # noqa: E402,F401

if __name__ == "__main__":
    main()
