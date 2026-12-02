"""Shared Pi runtime setup for Level 3 production and fixture entry points."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / 'v3_dev_rpc')]

import p3_explore as cfg
from verify_common import PI
from evolveengine.v3_level3_guest import runtime_for
from evolveengine.v3_runner import Images

PACKAGE_LOCK = ROOT / 'experiments/p2_os_boundary/package-lock.json'


def active_pi_images():
    pi_env = os.environ.get('EE_L3_PI_IMAGE', '').strip()
    br_env = os.environ.get('EE_L3_BRIDGE_IMAGE', '').strip()
    if pi_env or br_env:
        return Images(pi_env or PI.pi, br_env or PI.bridge)
    return PI


def profile_and_runtime(limits, system, tools=None, *, resources=None):
    profile = dict(cfg.p3.pilot_profile(), maxTokens=limits.per_turn_output)
    return profile, runtime_for(active_pi_images(), PACKAGE_LOCK.read_bytes(), profile, system, tools, resources=resources)
