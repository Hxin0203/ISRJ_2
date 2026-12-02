"""Exercise device authorization without touching server data or initializing CUDA."""
import tempfile
import unittest
from pathlib import Path

from tools import run_recovp_hybrid_continue512_memory_worker as worker
from tools.durable_io import atomic_json
from tools.server_gpu_admission import GPU_UUIDS
from tools.stable_hash import sha


class DeviceRebindTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name) / "CONFIG.json"
        atomic_json(self.config, {"execution": {"physical_gpu_index": 0, "gpu_uuid": GPU_UUIDS[0]}})
        self.anchor = self.config.parent / "seed_97/recovery/epoch_279.pt"
        self.anchor.parent.mkdir(parents=True)
        self.anchor.write_bytes(b"checkpoint-anchor")
        atomic_json(self.anchor.with_suffix(".json"),
                    {"epoch": 279, "checkpoint_sha256": sha(self.anchor)})
        self.authorization = self.config.parent / "GPU_REBIND_20261202.json"
        self.record = {"seed": 97, "from_gpu": 0, "from_gpu_uuid": GPU_UUIDS[0],
                       "to_gpu": 1, "to_gpu_uuid": GPU_UUIDS[1], "last_verified_epoch": 279,
                       "target_epoch": 512, "config_sha256": sha(self.config),
                       "checkpoint_sha256": sha(self.anchor), "user_authorized": True}

    def test_only_seed97_can_adopt_gpu1_and_no_config_bytes_change(self):
        atomic_json(self.authorization, self.record)
        self.assertEqual(worker.runtime_binding(97, self.config, verify_checkpoint=True),
                         (0, 1, self.record))
        self.assertEqual(worker.runtime_binding(79, self.config), (0, 0, None))
        self.assertEqual(sha(self.config), self.record["config_sha256"])

    def test_anchor_or_frozen_config_drift_refuses_dispatch(self):
        atomic_json(self.authorization, self.record)
        self.anchor.write_bytes(b"wrong-checkpoint")
        with self.assertRaisesRegex(RuntimeError, "checkpoint SHA"):
            worker.runtime_binding(97, self.config, verify_checkpoint=True)
        atomic_json(self.config, {"execution": {"physical_gpu_index": 0, "gpu_uuid": GPU_UUIDS[0]},
                                  "unexpected": True})
        with self.assertRaisesRegex(RuntimeError, "authorization"):
            worker.runtime_binding(97, self.config)


if __name__ == "__main__":
    unittest.main()
