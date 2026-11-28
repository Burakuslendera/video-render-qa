"""A tiny synthetic biped for the tests (no external assets).

Root body "pelvis" with a free joint; two legs (hip pitch + roll in one body, knee, ankle), a torso with
one arm and a "tip" site. At qpos0 the soles touch the floor (z = 0). Every hinge has a motor.
"""
from __future__ import annotations

ROOT_Z = 0.86


def leg(side: str, y: float) -> str:
    return f"""
      <body name="thigh_{side}" pos="0 {y} 0">
        <joint name="hip_pitch_{side}" axis="0 1 0" range="-1.5 1.5"/>
        <joint name="hip_roll_{side}" axis="1 0 0" range="-0.8 0.8"/>
        <geom name="thigh_{side}_geom" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05" mass="5"/>
        <body name="shin_{side}" pos="0 0 -0.4">
          <joint name="knee_{side}" axis="0 1 0" range="0 2.5"/>
          <geom name="shin_{side}_geom" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.04" mass="3"/>
          <body name="foot_{side}" pos="0 0 -0.4">
            <joint name="ankle_{side}" axis="0 1 0" range="-1 1"/>
            <geom name="sole_{side}" type="capsule" fromto="-0.05 0 -0.03 0.12 0 -0.03" size="0.03" mass="1"/>
          </body>
        </body>
      </body>"""


def xml(shoulder_limit: float = 100.0, arm_quat: str = "0.9238795 0 0 0.3826834", shoulder_actuator: str | None = None,
        shoulder_joint_attrs: str = "", spine_ref: float = 0.0) -> str:
    joints = ["hip_pitch_r", "hip_roll_r", "knee_r", "ankle_r", "hip_pitch_l", "hip_roll_l", "knee_l", "ankle_l",
              "spine"]
    shoulder = shoulder_actuator or (f'<motor name="m_shoulder" joint="shoulder" ctrlrange="-{shoulder_limit} '
                                     f'{shoulder_limit}" ctrllimited="true"/>')
    motors ="\n".join(f'    <motor name="m_{j}" joint="{j}" ctrlrange="-200 200" ctrllimited="true"/>' for j in joints)
    return f"""<mujoco model="toy_biped">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="prop" pos="2 0 0.5"><geom name="prop_geom" type="box" size="0.1 0.1 0.1"/></body>
    <body name="pelvis" pos="0 0 {ROOT_Z}">
      <freejoint name="root"/>
      <geom name="pelvis_geom" type="capsule" fromto="0 -0.1 0 0 0.1 0" size="0.08" mass="10"/>
      <body name="torso" pos="0 0 0.1">
        <joint name="spine" axis="0 1 0" range="-0.5 0.5" ref="{spine_ref}"/>
        <geom name="torso_geom" type="capsule" fromto="0 0 0 0 0 0.4" size="0.08" mass="15"/>
        <geom name="badge" type="sphere" pos="0.09 0 0.2" size="0.02" contype="0" conaffinity="0" mass="0.01"/>
        <body name="arm" pos="0 0.15 0.35" quat="{arm_quat}">
          <joint name="shoulder" axis="0 1 0" range="-3 3" {shoulder_joint_attrs}/>
          <geom name="arm_geom" type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="2"/>
          <site name="tip" pos="0.42 0 0"/>
        </body>
      </body>{leg("r", -0.1)}{leg("l", 0.1)}
    </body>
  </worldbody>
  <actuator>
{motors}
    {shoulder}
  </actuator>
</mujoco>"""


FEET = {"right": {"body": "foot_r"}, "left": {"body": "foot_l"}}
