# References

Background for the metrics in this module and for the planned feasibility optimizer. No code from these
works is included; the metrics are implemented from their definitions. Links point to the authors' or
publishers' pages where known.

## Software

- **MuJoCo.** E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control,"
  IEEE/RSJ IROS 2012. Maintained by Google DeepMind, Apache-2.0. <https://github.com/google-deepmind/mujoco>
  Used here for model loading, forward kinematics (`mj_kinematics`), inverse dynamics (`mj_inverse`) and
  geom distances (`mj_geomDistance`). Installed as a dependency, not vendored.
- **Blender** (GPL). Only scripted through its Python API (`bpy`); the scripts in `blender/` run inside it.

## Spacetime and momentum-based motion synthesis

- A. Witkin, M. Kass, "Spacetime Constraints," SIGGRAPH 1988.
  Character motion as one constrained optimization over the whole time span (poses, forces, physics).
- C. K. Liu, Z. Popović, "Synthesis of Complex Dynamic Character Motion from Simple Animations,"
  SIGGRAPH 2002. <https://grail.cs.washington.edu/projects/charanim/phylter.html>
  Makes rough animation plausible with linear and angular momentum constraints only (ballistic centre of
  mass and constant angular momentum in flight). Basis of the air residual metrics.
- A. Safonova, J. K. Hodgins, N. S. Pollard, "Synthesizing Physically Realistic Human Motion in
  Low-Dimensional, Behavior-Specific Spaces," SIGGRAPH 2004.
  <https://www.ri.cmu.edu/publications/synthesizing-physically-realistic-human-motion-in-low-dimensional-behavior-specific-spaces>
  Spacetime optimization in a low-dimensional space learned from example motion.

## Centroidal dynamics

- D. E. Orin, A. Goswami, S.-H. Lee, "Centroidal dynamics of a humanoid robot," Autonomous Robots, 2013.
  The centroidal momentum matrix: a linear map from joint velocities to whole-body momentum.
- H. Dai, A. Valenzuela, R. Tedrake, "Whole-body motion planning with centroidal dynamics and full
  kinematics," IEEE-RAS Humanoids 2014. <https://groups.csail.mit.edu/robotics-center/public_papers/Dai14.pdf>
  Plans with centroidal dynamics, explicit contact forces and friction cones plus full kinematics.
- A. Herzog, S. Schaal, L. Righetti, "Structured contact force optimization for kino-dynamic motion
  generation," IEEE/RSJ IROS 2016. <https://arxiv.org/abs/1605.08571>
  Alternates between a contact-force problem and a kinematic problem around centroidal dynamics.
- B. Ponton, A. Herzog, A. Del Prete, S. Schaal, L. Righetti, "On Time Optimization of Centroidal
  Momentum Dynamics," IEEE ICRA 2018. <https://arxiv.org/abs/1709.09265>
  Adds the durations of contact phases as optimization variables.

## Contact-implicit trajectory optimization

- I. Mordatch, E. Todorov, Z. Popović, "Discovery of Complex Behaviors through Contact-Invariant
  Optimization," SIGGRAPH 2012. <https://homes.cs.washington.edu/~zoran/behavior-discovery.pdf>
  Continuous contact variables let the optimizer choose when and where contacts happen.
- M. Posa, C. Cantu, R. Tedrake, "A direct method for trajectory optimization of rigid bodies through
  contact," International Journal of Robotics Research, 2014. <https://dspace.mit.edu/handle/1721.1/90907>
  Contact forces and complementarity constraints as decision variables of a direct transcription.
- V. Kurtz, A. Castro, A. O. Onol, H. Lin, "Inverse Dynamics Trajectory Optimization for Contact-Implicit
  Model Predictive Control," arXiv:2309.01813, 2023 (revised 2025). <https://arxiv.org/abs/2309.01813>
  Optimizes over generalized positions and recovers forces by inverse dynamics with a compliant contact
  model.

## Where they apply in this module

| metric / plan | related work |
| --- | --- |
| `air_force_resid_bw`, `air_moment_resid_nm` | Liu & Popović 2002; Orin et al. 2013 |
| `stance_fz_min_bw`, `cop_outside_*` | Dai et al. 2014; Herzog et al. 2016 |
| free-floating inverse dynamics (`mj_inverse`) | Kurtz et al. 2023 |
| planned optimizer (low-dimensional correction, phase timing) | Witkin & Kass 1988; Safonova et al. 2004; Ponton et al. 2018 |
| planned contact-timing refinement | Mordatch et al. 2012; Posa et al. 2014 |

## Flight solver and batch selection

- S. Kajita, F. Kanehiro, K. Kaneko, K. Fujiwara, K. Harada, K. Yokoi, H. Hirukawa, "Biped walking pattern
  generation by using preview control of zero-moment point," IEEE ICRA 2003.
  The cart-table relation between the CoM path and the ZMP used by the planning stage of `physanim.flight`.
- K. Nishiwaki, S. Kagami, Y. Kuniyoshi, M. Inaba, H. Inoue, "Online generation of humanoid walking motion
  based on a fast generation method of motion pattern that follows desired ZMP," IEEE/RSJ IROS 2002.
  Iterative ZMP compensation; the CoP target rows that were measured and replaced by the two-stage solve.
- J.-B. Mouret, J. Clune, "Illuminating search spaces by mapping elites," arXiv 1504.04909, 2015.
  Elite-per-cell archive over behaviour descriptors (only that part is used, without the mutation loop).
- T. F. Gonzalez, "Clustering to minimize the maximum intercluster distance," Theoretical Computer Science
  38, 1985. Greedy farthest-point selection (2-approximation of k-center).
