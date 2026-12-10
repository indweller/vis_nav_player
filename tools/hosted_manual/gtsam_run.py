"""Portable practice GTSAM artifact loading."""

from portable_assets import create_run as create_private_run
from portable_assets import load_agent as load_private_agent
from portable_assets import verify_profile


def verify_reference():
    return verify_profile("practice_gtsam")


def create_run(label="gtsam_manual"):
    return create_private_run("practice_gtsam", label)


def load_agent(data):
    return load_private_agent(data, "practice_gtsam")
