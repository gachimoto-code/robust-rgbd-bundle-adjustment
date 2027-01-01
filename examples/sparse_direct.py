"""Sparse direct solver on a synthetic RGB-D bundle adjustment problem.

Builds a small synthetic problem (no dataset or weights needed),
perturbs the initial poses/landmarks, and runs the sparse direct
solver (first-derivative Huber weights, landmark elimination via the
Schur complement, sparse direct solve of the reduced pose system)
for paper losses A and B, alongside SciPy TRF--LSMR with
no-curvature Huber for comparison.

    python examples/sparse_direct.py
"""
import numpy as np

from robust_rgbd_ba import RGBDBundleAdjustment, solve_sparse_direct


def build_problem(seed=1, n_poses=12, n_lm=300):
    rng = np.random.default_rng(seed)
    poses = np.tile(np.eye(4), (n_poses, 1, 1))
    poses[:, 0, 3] = np.linspace(0, 1.1, n_poses)
    poses[:, 1, 3] = 0.05 * np.sin(np.linspace(0, 3, n_poses))
    landmarks = np.column_stack([
        rng.uniform(-0.5, 1.6, n_lm),
        rng.uniform(-0.6, 0.6, n_lm),
        rng.uniform(1.5, 4.0, n_lm),
    ])
    obs_pose, obs_lm, obs_uv, obs_z = [], [], [], []
    for i in range(n_poses):
        pc = landmarks - poses[i, :3, 3]
        obs_pose += [i] * n_lm
        obs_lm += list(range(n_lm))
        obs_uv.append(np.column_stack([
            500 * pc[:, 0] / pc[:, 2] + 320,
            500 * pc[:, 1] / pc[:, 2] + 240,
        ]) + rng.normal(0, 0.3, (n_lm, 2)))
        obs_z.append(pc[:, 2] + rng.normal(0, 0.005, n_lm))
    ba = RGBDBundleAdjustment(
        fx=500, fy=500, cx=320, cy=240,
        obs_pose=np.array(obs_pose), obs_landmark=np.array(obs_lm),
        obs_uv=np.vstack(obs_uv), obs_depth=np.concatenate(obs_z),
    )
    return ba, poses, landmarks


def main():
    ba, poses, landmarks = build_problem()
    rng = np.random.default_rng(3)
    poses_init = poses.copy()
    poses_init[1:, :3, 3] += rng.normal(0, 0.02, (len(poses) - 1, 3))
    lm_init = landmarks + rng.normal(0, 0.02, landmarks.shape)

    for loss in ("A", "B"):
        poses_out, _, info = solve_sparse_direct(
            ba, poses_init, lm_init, loss=loss, max_nfev=130
        )
        err = np.max(np.abs(poses_out[:, :3, 3] - poses[:, :3, 3]))
        print(
            f"sparse_direct loss {loss}: objective={info['objective']:.4f} "
            f"iterations={info['iterations']} accepted={info['accepted']} "
            f"nfev={info['nfev']} elapsed={info['elapsed_s']:.3f}s "
            f"termination={info['termination']} max_pose_err={err:.4f} m"
        )

    poses_out, _, result = ba.solve(poses_init, lm_init,
                                    loss="no_curvature", max_nfev=130)
    err = np.max(np.abs(poses_out[:, :3, 3] - poses[:, :3, 3]))
    print(
        f"scipy trf-lsmr no_curvature (loss A): nfev={result.nfev} "
        f"max_pose_err={err:.4f} m"
    )


if __name__ == "__main__":
    main()
