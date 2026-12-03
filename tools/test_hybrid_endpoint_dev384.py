"""Verify parent pairing and receipt rules without running model inference."""
import unittest
import numpy as np
from tools.hybrid_endpoint_dev384 import paired_delta, milestone_matches


class PairingTests(unittest.TestCase):
    def test_paired_differences_follow_aligned_parents(self):
        parents = np.array([101, 102])
        previous = {"pd": np.array([[0., 1., 0.], [1., 0., 1.]])}
        current = {"pd": np.ones((2, 3))}
        result = paired_delta(previous, current, parents, parents)
        np.testing.assert_array_equal(result["pd"], [[1, 0, 1], [0, 1, 0]])
        with self.assertRaisesRegex(ValueError, "parent"):
            paired_delta(previous, current, parents, parents[::-1])

    def test_milestone_and_recovery_require_same_registered_bytes(self):
        complete = {"milestones": {"384": "h"}, "recovery_sha256": {"384": "h"}}
        self.assertTrue(milestone_matches("h", "h", "h", complete))
        self.assertFalse(milestone_matches("h", "wrong", "h", complete))
        self.assertFalse(milestone_matches("h", "h", "h", {"milestones": {"384": "wrong"}}))


if __name__ == "__main__":
    unittest.main()
