# G1 Motion Data

## LocoMuJoCo

Source: [robfiras/loco-mujoco-datasets](https://huggingface.co/datasets/robfiras/loco-mujoco-datasets),
`DefaultDatasets/mocap/UnitreeG1/walk.npz`.
Source license: [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

| Path | Content |
| --- | --- |
| `database/loco_walk.npz` | Original 23-joint motion: 35,198 frames at 40 Hz |
| `dataset/loco_walk.pkl` | Complete converted motion for the existing 37-joint G1 USD skeleton |

The G1 DeepMimic task uses `dataset/loco_walk.pkl`. Each frame contains root position,
root rotation as an exponential map, and 37 joint positions in `USDCharModel` traversal order.

Conversion maps 23 body joints by name and holds 14 finger joints at `G1_CFG` defaults:

| Source joint | Target joint |
| --- | --- |
| `waist_yaw_joint` | `torso_joint` |
| `*_elbow_joint` | `*_elbow_pitch_joint` |
| `*_wrist_roll_joint` | `*_elbow_roll_joint` |
| Remaining body joints | Same name |

Corresponding local joint axes agree. All mapped positions satisfy the target joint limits.
The source and target skeletons have different link transforms; this conversion preserves joint
angles and adjusts root height to preserve the lower ankle's world height. Root height shifts
by -5.85 to -3.76 cm. It does not fit all body positions or orientations.

The complete 879.925-second trajectory retains all 35,198 frames at 40 Hz and uses `CLAMP`
playback. Its initial horizontal position is normalized to zero.
