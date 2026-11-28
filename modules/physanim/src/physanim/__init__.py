"""physanim: a clip format for physics-checked character animation, MuJoCo <-> Blender tools, and
feasibility metrics.

Pure-NumPy parts (``physanim.clip``, ``physanim.spline``) import without MuJoCo; everything that needs a
model (``physanim.model``, ``physanim.verify``, ``physanim.feasibility``) imports ``mujoco``.
"""
__version__ = "0.1.0"
