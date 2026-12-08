# SuperMimic G1 asset

Copied from HybridRobotics/mjlab_research, commit `379c55e88b1dec73f93943e524a879b2ebbf45c5`,
`src/mjlab/asset_zoo/robots/unitree_g1/xmls` (Unitree G1 29-DOF revision 1.0).
The upstream repository distributes these files under Apache-2.0; see LICENSE.

Training loads the preconverted `usd/g1.usda` with native `UsdFileCfg`.
USD was generated with Isaac Lab `MjcfConverter`, isaacsim-asset-isolated 6.2.0.0,
and mujoco-usd-converter 0.6.1. It contains 29 revolute joints.
Native USD joint frames supply the differentiable FK/IK topology.

Reproduce the conversion from the repository root (conversion requires the importers extra):

```python
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

converter = MjcfConverter(MjcfConverterCfg(
    asset_path="src/rslab/assets/robots/g1/mjcf/g1.xml",
    usd_dir="/tmp/supermimic-g1-native",
    self_collision=True,
    fix_base=False,
))
print(converter.usd_path)
```

Copy the resulting `g1/` directory to `usd/` when deliberately regenerating this asset.
Perform conversion before launching a simulation: the current kitless Newton runtime
can initialize USD without the PhysxJointAPI schema required by the importer.
