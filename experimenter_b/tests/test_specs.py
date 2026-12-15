"""Deterministic spec check on CONSTRUCTED strings (not results)."""

import unittest

from m2a_b import specs as SP


class SpecTest(unittest.TestCase):
    def test_parse(self):
        s = SP.parse_specs(["clip 2: Exact quantity: one wooden sword, one dark scabbard bag.",
                            "clip 4: Exact quantity: one wooden sword, one small stick."])
        self.assertEqual([(x["noun"], x["material"]) for x in s], [("sword", "wooden"), ("sword", "wooden")])

    def test_conflict_and_no_conflict(self):
        s = SP.parse_specs(["Exact quantity: one wooden sword."])
        self.assertTrue(SP.conflicts(s, "女性：双手握着一把刀，刀柄为深色木质，刀身为银灰色金属"))
        self.assertFalse(SP.conflicts(s, "木刀：女子右手，木制，棕色"))
        self.assertFalse(SP.conflicts(s, "背景有金属栏杆。女生拿着木刀。"))      # metal far from the sword word


if __name__ == "__main__":
    unittest.main()
