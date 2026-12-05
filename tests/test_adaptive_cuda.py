# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(
    os.getenv("HERETIC_TEST_CUDA_OOM") == "1",
    "Set HERETIC_TEST_CUDA_OOM=1 for the bounded CUDA probe",
)
class AdaptiveCudaTests(unittest.TestCase):
    def test_real_cuda_allocation_failure_recovers_in_a_child_process(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("cuda_oom_probe.py"))],
            env={**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(report["oom_batches"], [8, 4])
        self.assertEqual(report["batch_size"], 2)
        self.assertEqual(report["processed"], 10)
