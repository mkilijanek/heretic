# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run only in an explicitly enabled, isolated CUDA validation process."""

import json
import os
from types import SimpleNamespace
from typing import Any, cast

import torch

from heretic.model import Model
from heretic.utils import Prompt


def main():
    if os.getenv("PYTORCH_NO_CUDA_MEMORY_CACHING") != "1":
        raise RuntimeError("This probe requires uncached CUDA allocations")
    model = Model.__new__(Model)
    model.settings = cast(
        Any, SimpleNamespace(batch_size=8, max_batch_size=100, reproduce=None)
    )
    model._batch_sizes = {}
    calls = []
    failures = []
    elements = 2 * 1024 * 1024
    total = torch.cuda.get_device_properties(0).total_memory

    def allocate(batch):
        calls.append(len(batch))
        try:
            # Requests above physical capacity fail without exhausting VRAM.
            # After reduction, at most 16 MiB plus a 4 KiB workspace is used.
            workspace = torch.empty(
                total + 1 if len(batch) >= 4 else 4096, dtype=torch.uint8, device="cuda"
            )
            value = torch.ones(
                (len(batch), elements), dtype=torch.float32, device="cuda"
            )
            result = value.sum(dim=1).cpu().tolist()
            del workspace
            return result
        except RuntimeError as error:
            if (
                not isinstance(error, torch.cuda.OutOfMemoryError)
                and "out of memory" not in str(error).lower()
            ):
                raise
            failures.append(len(batch))
            raise

    prompts = [Prompt(system="", user=str(i)) for i in range(10)]
    values = [
        item
        for batch in model._batched(prompts, "responses", allocate)
        for item in batch
    ]
    assert values == [float(elements)] * 10
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "calls": calls,
                "oom_batches": failures,
                "batch_size": model._batch_sizes["responses"],
                "processed": len(values),
            }
        )
    )


if __name__ == "__main__":
    main()
