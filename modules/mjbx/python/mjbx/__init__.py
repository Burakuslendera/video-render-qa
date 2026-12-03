"""mjbx: the numeric half of the MuJoCo to Blender transfer, as a Python extension module (package D6).

``mjbx._native`` is the compiled module (crate ``mjbx-py``). The functions below are its public face; none of
them has a Python fallback, so a failure is an exception and never a quiet different result:

* ``blender_run(args)``: one ``mjbx-blender`` command line in process; returns ``(exit_code, stdout, stderr)``.
* ``sample_json(request)``: the reference sampler; request and result are the JSON of ``mjbx sample``.
"""
from . import _native
from ._native import InternalError, MjbxError, SamplerError, SchemaError, blender_run, sample_json

__version__ = _native.__version__

__all__ = ["InternalError", "MjbxError", "SamplerError", "SchemaError", "__version__", "blender_run", "sample_json"]
