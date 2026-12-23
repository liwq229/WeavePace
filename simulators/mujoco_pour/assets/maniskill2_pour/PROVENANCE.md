Original bottle.glb and beaker.glb from ManiSkill v0.5.3, commit
493be36121a9dd06071a57172274babe617b789f.
https://github.com/haosulab/ManiSkill/tree/v0.5.3/mani_skill2/assets/deformable_manipulation

Licensed under the repository Apache-2.0 license (included). No changes to GLB files.
Derived OBJ meshes preserve source geometry; scale 0.025 for bottle and 0.04 for
beaker, matching upstream Pour-v0. MuJoCo materials approximate original glass;
its rasterizer does not reproduce SAPIEN transmission/refraction.

upstream_pour_env.py is a reference copy, not an executed environment.
The CPU PBF implementation is new code and is not the upstream CUDA MPM solver.
