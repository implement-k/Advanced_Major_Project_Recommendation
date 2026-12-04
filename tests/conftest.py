import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ASSIGNMENT_WEEK = 2   # 지금까지 공개된 주차


def pytest_configure(config):
    config.addinivalue_line("markers", "week(n): n주차 과제 테스트 (표시 없으면 1주차)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        m = item.get_closest_marker("week")
        week = m.args[0] if m else 1
        if week > ASSIGNMENT_WEEK:
            item.add_marker(pytest.mark.skip(reason=f"{week}주차 과제 (아직 공개 전)"))
