"""一次性負向驗證：故意失敗，用來確認主分支規則會擋下合併。不可合併。"""

import unittest


class TestRulesetNegativeControl(unittest.TestCase):
    def test_intentional_failure(self) -> None:
        self.fail("intentional failure for ruleset negative control")
