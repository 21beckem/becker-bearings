import unittest

from interface.settings import LensContext, SettingsRegistry
from lenses.best_guess_navigator import BestGuessNavigatorLens


class BestGuessNavigatorLensTests(unittest.TestCase):
    def _lens(self, **changes):
        settings = SettingsRegistry()
        settings.register(BestGuessNavigatorLens.manifest)
        for key, value in changes.items():
            settings.set("best_guess_navigator", key, value)
        lens = BestGuessNavigatorLens()
        lens.start(LensContext(settings, None))
        return lens

    def test_apartment_is_the_default_profile(self):
        lens = self._lens()
        self.assertEqual(lens._profile(), "apartment")
        self.assertEqual(lens._selection_options(), {"profile": "apartment"})

    def test_custom_profile_exposes_destination_acceptance_options(self):
        lens = self._lens(
            destination_profile="custom",
            minimum_target_distance_m=0.6,
            minimum_clearance_m=0.1,
            preferred_clearance_m=0.4,
            open_space_radius_m=0.3,
            allow_unknown_approach=False,
        )
        self.assertEqual(
            lens._selection_options(),
            {
                "profile": "apartment",
                "min_distance_m": 0.6,
                "min_clearance_m": 0.1,
                "preferred_clearance_m": 0.4,
                "open_space_radius_m": 0.3,
                "allow_unknown_path": False,
            },
        )

    def test_custom_clearance_settings_are_validated(self):
        self.assertIsNone(
            BestGuessNavigatorLens.validate_settings(
                {"minimum_clearance_m": 0.1, "preferred_clearance_m": 0.2}
            )
        )
        self.assertIsNotNone(
            BestGuessNavigatorLens.validate_settings(
                {"minimum_clearance_m": 0.3, "preferred_clearance_m": 0.2}
            )
        )


if __name__ == "__main__":
    unittest.main()
