"""Pure-Python checks for the compact img2img preset dropdown."""

from __future__ import annotations

import unittest

from moss_gateway.ui import _EDIT_EXAMPLES, _EDIT_PRESETS, _apply_edit_preset


class EditPresetTests(unittest.TestCase):
    def test_every_preset_returns_prompt_and_strength_from_examples(self) -> None:
        self.assertEqual(len(_EDIT_PRESETS), len(_EDIT_EXAMPLES))
        for label, value in _EDIT_PRESETS:
            self.assertTrue(label)
            prompt, strength = _apply_edit_preset(value)
            self.assertTrue(prompt)
            self.assertGreaterEqual(strength, 0.05)
            self.assertLessEqual(strength, 0.95)

    def test_default_style_preset_is_0_8(self) -> None:
        prompt, strength = _apply_edit_preset("0:0.8")
        self.assertIn("水彩", prompt)
        self.assertEqual(strength, 0.8)

    def test_presets_stay_at_or_below_safe_strength(self) -> None:
        # On the 8-step fast profile 0.85+ drops into near-full regeneration
        # (sigma 0.968) and empirically lost the subject in a background swap.
        for label, value in _EDIT_PRESETS:
            _prompt, strength = _apply_edit_preset(value)
            self.assertLessEqual(strength, 0.8, label)

    def test_cleared_or_unknown_choice_leaves_fields_untouched(self) -> None:
        self.assertEqual(_apply_edit_preset(None), (None, None))
        self.assertEqual(_apply_edit_preset(""), (None, None))


if __name__ == "__main__":
    unittest.main()
