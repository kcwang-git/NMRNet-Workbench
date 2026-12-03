from __future__ import annotations

import unittest
from unittest.mock import patch

from nmr_workbench.compute_config import (
    clamp_settings_to_host,
    normalize_compute_settings,
    validate_host_resources,
)


TEST_LIMITS = {
    "min_nproc_shared": 1,
    "max_nproc_shared": 12,
    "min_memory_gb": 0.1,
    "max_memory_gb": 14.8,
}


class ComputeConfigTests(unittest.TestCase):
    @patch("nmr_workbench.compute_config.host_resource_limits", return_value=TEST_LIMITS)
    def test_host_limits_reject_excess_resources(self, _limits) -> None:
        with self.assertRaisesRegex(ValueError, "12"):
            validate_host_resources(
                normalize_compute_settings({"nproc_shared": 24, "memory_gb": 8})
            )
        with self.assertRaisesRegex(ValueError, "14.8"):
            validate_host_resources(
                normalize_compute_settings({"nproc_shared": 12, "memory_gb": 16})
            )

    @patch("nmr_workbench.compute_config.host_resource_limits", return_value=TEST_LIMITS)
    def test_legacy_resources_are_clamped_to_current_host(self, _limits) -> None:
        settings = clamp_settings_to_host(
            normalize_compute_settings({"nproc_shared": 24, "memory_gb": 32})
        )
        self.assertEqual(settings["nproc_shared"], 12)
        self.assertEqual(settings["memory_gb"], 14.8)

    def test_resources_cannot_be_zero_or_negative(self) -> None:
        with self.assertRaises(ValueError):
            normalize_compute_settings({"nproc_shared": 0})
        with self.assertRaises(ValueError):
            normalize_compute_settings({"memory_gb": 0})


if __name__ == "__main__":
    unittest.main()
