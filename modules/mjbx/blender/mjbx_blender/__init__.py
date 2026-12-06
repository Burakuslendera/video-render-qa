# SPDX-License-Identifier: GPL-3.0-or-later
"""mjbx_blender: the MuJoCo to Blender glue (package D5) and, since package D6, the Blender 5.3 extension ``mjbx``.

As an extension this package is imported as ``bl_ext.<repo>.mjbx`` and its numeric half is the ``mjbx._native``
module of the wheel that ships inside the extension. Importing the package imports nothing heavy (no ``bpy``, no
``numpy``): the modules ``apply_clip``, ``export_clip`` and ``archive_export`` are imported by name when they are
used. ``register`` is the install-time gate: it refuses to enable the extension when the wheel is missing or is
not the version this glue was written for, so a broken install is an error and never a silent run on another
backend.

``apply_clip`` and ``export_clip`` are modules here, not functions: the single source of the importer and of the
exporter stays in ``apply_clip.py`` and ``export_clip.py`` (rule R1).
"""

bl_info = {
    "name": "mjbx: MuJoCo to Blender transfer",
    "blender": (5, 3, 0),
    "category": "Import-Export",
}

_STATE = {"registered": False, "native_version": None}


def native_version():
    """The version of the ``mjbx._native`` module that ``register`` accepted (None before ``register``)."""
    return _STATE["native_version"]


def register():
    """Check the native module (BridgeError when it is missing or of another version) and remember its version."""
    if __package__:
        from . import bridge
    else:
        import bridge
    mod = bridge.native_module()
    _STATE["native_version"] = mod.__version__
    _STATE["registered"] = True


def unregister():
    """Forget the registration; nothing else was installed into Blender."""
    _STATE["registered"] = False
    _STATE["native_version"] = None
