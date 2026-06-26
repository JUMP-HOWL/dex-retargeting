from dex_retargeting.constants import (
    RobotName, RetargetingType, HandType, ROBOT_NAME_MAP, get_default_config_path,
)


def test_sharpa_ha4_enum_and_map():
    assert RobotName.sharpa_ha4 in ROBOT_NAME_MAP
    assert ROBOT_NAME_MAP[RobotName.sharpa_ha4] == "sharpa_ha4"


def test_sharpa_ha4_config_path():
    p = get_default_config_path(
        RobotName.sharpa_ha4, RetargetingType.vector, HandType.left
    )
    assert p.name == "sharpa_ha4_left.yml"
    assert p.parent.name == "teleop"
