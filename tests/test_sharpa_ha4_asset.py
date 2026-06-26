import re
from pathlib import Path

import pytest

from dex_retargeting.robot_wrapper import RobotWrapper

REPO = Path(__file__).resolve().parents[1]
URDF = REPO / "robots" / "sharpa_ha4" / "left_sharpa_wave_with_wrist.urdf"


def test_ha4_urdf_loads_with_22_dof():
    robot = RobotWrapper(str(URDF))
    assert robot.dof == 22
    assert len(robot.dof_joint_names) == 22


def test_ha4_mesh_refs_are_relative_and_exist():
    text = URDF.read_text()
    assert "package://" not in text
    filenames = re.findall(r'filename="([^"]+)"', text)
    assert filenames, "no mesh filenames found"
    for fn in filenames:
        assert (URDF.parent / fn).exists(), f"missing mesh: {fn}"


def test_ha4_has_five_fingertip_links():
    robot = RobotWrapper(str(URDF))
    for tip in [
        "left_thumb_fingertip", "left_index_fingertip", "left_middle_fingertip",
        "left_ring_fingertip", "left_pinky_fingertip",
    ]:
        assert tip in robot.link_names
