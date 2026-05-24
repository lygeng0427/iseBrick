"""Run a brick-slide demo rollout with the oracle policy.

Uses the friction->highest lookup table inside SawyerBrickSlideV2Policy and
the rollout helpers from gen_dataset.py. Saves an mp4 of the interaction.

Usage:
    python run_brick_demo.py --friction 0.35
    python run_brick_demo.py --friction 0.30 --seed 1 --out my_videos
"""
import argparse, os, sys
from pathlib import Path

# Resolve the repo root from this file's location (no hard-coded paths).
HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))

import numpy as np
import imageio

from gen_dataset import make_policy, get_env, init_env, interact
from metaworld.policies.sawyer_brick_slide_v2_policy import SawyerBrickSlideV2Policy


def run(friction, seed, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    probe = SawyerBrickSlideV2Policy(p_friction=friction, highest=None)
    highest = probe.highest

    task = 'brick-slide-v2-goal-observable'
    policy = make_policy('brick_slide', task, friction, highest)
    env = get_env(task, seed, friction)
    obs, _, _, _, _ = init_env(env, (640, 480), 'corner', task)
    interaction = interact(env, obs, policy, (640, 480), 'corner')

    n = len(interaction)
    success = n < 500
    tag = 'Y' if success else 'N'
    out = os.path.join(
        out_dir,
        f'fric{friction:.3f}_h{highest:.3f}_seed{seed}_n{n}_{tag}.mp4',
    )
    imageio.mimsave(out, interaction[::4], fps=16)

    print(f'fric={friction:.3f}  highest={highest:.3f}  seed={seed}  '
          f'len={n}  success={success}')
    print(f'  -> {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--friction', type=float, required=True,
                    help='friction value, e.g. 0.35 (env samples in [0.27, 0.40])')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='./demo_videos',
                    help='output directory (relative to script dir or absolute)')
    args = ap.parse_args()
    run(args.friction, args.seed, args.out)


if __name__ == '__main__':
    main()