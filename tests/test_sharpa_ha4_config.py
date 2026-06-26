from pathlib import Path

from dex_retargeting.constants import (
    RobotName, RetargetingType, HandType, get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig
from dex_retargeting.seq_retarget import SeqRetargeting

REPO = Path(__file__).resolve().parents[1]


def test_sharpa_ha4_config_builds():
    RetargetingConfig.set_default_urdf_dir(str(REPO / "robots"))
    cfg_path = get_default_config_path(
        RobotName.sharpa_ha4, RetargetingType.vector, HandType.left
    )
    retargeting = RetargetingConfig.load_from_file(cfg_path).build()
    assert isinstance(retargeting, SeqRetargeting)
    assert retargeting.optimizer.robot.dof == 22
    assert len(retargeting.optimizer.robot.dof_joint_names) == 22
    assert abs(retargeting.optimizer.scaling - 1.25) < 1e-9
