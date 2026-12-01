"""Key a clip onto a fresh rig (run inside Blender 5.x).

Thin wrapper: the implementation lives in ``modules/mjbx/blender/mjbx_blender/apply_clip.py`` (package D5, the
single source). This file only keeps the old path and command line working:
``blender -b -P apply_clip.py -- ...``.
"""
import os
import sys

_BRIDGE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mjbx", "blender"))
sys.path.insert(0, _BRIDGE)
from mjbx_blender.apply_clip import main  # noqa: E402

if __name__ == "__main__":
    main()
