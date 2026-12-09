"""Measure a YOLO training batch on a disposable MPS model before starting the run."""

from __future__ import annotations

import gc
import logging
import math
import multiprocessing
import os
import sys
from collections.abc import Callable
from heapq import nlargest
from multiprocessing.connection import Connection
from tempfile import TemporaryDirectory
from typing import Any

TARGET_FRACTION = 0.90
GIB = 1 << 30


def largest_fitting_batch(dataset_size: int, fits: Callable[[int], bool]) -> int:
    """Double to bracket the limit, then test integer sizes within that bracket."""
    if dataset_size < 1:
        raise ValueError("MPS batch sizing requires at least one training image.")
    best, upper = 0, dataset_size + 1
    candidate = 1
    while best + 1 < upper:
        if fits(candidate):
            best = candidate
        else:
            upper = candidate
        if upper == dataset_size + 1:
            candidate = min(2 * candidate, dataset_size)
        else:
            candidate = (best + upper) // 2
    if best == 0:
        raise RuntimeError("Even one training image exceeds the MPS probe’s memory budget.")
    return best


def _measure_step(trainer, samples, batch_size: int) -> int:
    import torch
    from ultralytics.utils.torch_utils import autocast

    # YOLO's collator adds the image index to each batch_idx tensor in place.
    items = []
    for i in range(batch_size):
        sample = samples[i % len(samples)]
        items.append({**sample, "batch_idx": sample["batch_idx"].clone()})
    batch = trainer.train_loader.dataset.collate_fn(items)
    torch.accelerator.reset_peak_memory_stats()
    # Metal also allocates outside PyTorch's caching allocator (e.g. MPSGraph).
    other = max(0, torch.mps.driver_allocated_memory() - torch.accelerator.memory_reserved())
    with autocast(torch.bfloat16 if trainer.args.amp == "bf16" else trainer.amp, device="mps"):
        batch = trainer.preprocess_batch(batch)
        loss, _ = trainer.model(batch)
        loss = loss.sum()
    torch.mps.synchronize()
    driver_peak = torch.mps.driver_allocated_memory()
    trainer.scaler.scale(loss).backward()
    torch.mps.synchronize()
    driver_peak = max(driver_peak, torch.mps.driver_allocated_memory())
    trainer.optimizer_step()
    torch.mps.synchronize()
    return max(
        driver_peak,
        torch.mps.driver_allocated_memory(),
        other + torch.accelerator.max_memory_reserved(),
    )


def _profile(trainer_type: Any, overrides: dict, send: Callable[[dict], None]) -> int:
    import torch
    from ultralytics.utils import LOGGER

    LOGGER.setLevel(logging.WARNING)
    if not torch.backends.mps.is_available():
        raise RuntimeError("Cannot size the training batch because MPS is unavailable.")
    recommended = torch.mps.recommended_max_memory()
    if recommended <= 0:
        raise RuntimeError("Metal did not report a recommended working-set size.")
    configured = float(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0"))
    fraction = min(TARGET_FRACTION, configured) if configured > 0 else TARGET_FRACTION
    budget = int(recommended * fraction)
    torch.mps.set_per_process_memory_fraction(fraction)
    send(
        {
            "message": f"MPS batch budget {budget / GIB:.2f} GiB "
            f"({fraction * 100:g}% of {recommended / GIB:.2f} GiB recommended by Metal).",
            "budget_bytes": budget,
            "recommended_bytes": recommended,
        }
    )

    # Reuse the installed task trainer's model, data, precision, optimizer and EMA setup.
    # Probe setup must never start experiment trackers or publish training callbacks.
    class Probe(trainer_type):
        def run_callbacks(self, event):
            pass

    trainer = Probe(overrides=overrides)
    if trainer.args.multi_scale:
        trainer.args.imgsz = math.ceil(trainer.args.imgsz * (1 + trainer.args.multi_scale))
        trainer.args.multi_scale = 0.0  # setup aligns the maximum size to the model stride
    trainer._setup_train()
    trainer._model_train()
    for group in trainer.optimizer.param_groups:
        group["lr"] = 0.0

    dataset = trainer.train_loader.dataset
    indices = nlargest(4, range(len(dataset)), key=lambda i: len(dataset.labels[i]["cls"]))
    samples = sorted((dataset[i] for i in indices), key=lambda s: len(s["cls"]), reverse=True)

    def fits(batch_size: int) -> bool:
        peak = None
        try:
            peak = _measure_step(trainer, samples, batch_size)
            if batch_size == 1 and peak <= budget:
                # Optimizer state is allocated lazily on the first step.
                peak = max(peak, _measure_step(trainer, samples, batch_size))
        except RuntimeError as exc:
            detail = str(exc).lower()
            if not (
                isinstance(exc, torch.OutOfMemoryError)
                or "mps backend out of memory" in detail
                or "kiogpucommandbuffercallbackerroroutofmemory" in detail
            ):
                raise
        # Leave the except block before clearing cached storage: the traceback
        # otherwise retains the failed batch and its computation graph.
        trainer.optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.mps.empty_cache()
        reading = "MPS allocation limit reached" if peak is None else f"{peak / GIB:.2f} GiB"
        send(
            {
                "message": f"Tested MPS batch {batch_size}: {reading}.",
                "batch": batch_size,
                "peak_bytes": peak,
            }
        )
        return peak is not None and peak <= budget

    return largest_fitting_batch(len(dataset), fits)


def _probe_process(trainer_type: type, overrides: dict, output: Connection) -> None:
    # Some dependency loggers capture stdout at import time. The training
    # worker owns stdout exclusively for JSON events, including in its children.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with output:
        try:
            batch = _profile(trainer_type, overrides, output.send)
        except Exception as exc:
            output.send({"error": str(exc)})
        else:
            output.send({"selected": batch})


def select_mps_batch(
    model, params: dict, report: Callable[[dict], None], check_cancel: Callable[[], None]
) -> int:
    """Keep the probe's memory cap, Metal caches and model state out of the real run."""
    context = multiprocessing.get_context("spawn")
    with TemporaryDirectory(prefix="squeakpose-mps-batch-") as scratch:
        overrides = {
            **model.overrides,
            **params,
            "mode": "train",
            "batch": 1,
            "project": scratch,
            "save_dir": scratch,
            "plots": False,
            "cache": False,
            "workers": 0,
            "rect": False,
        }
        reader, writer = context.Pipe(duplex=False)
        process = context.Process(
            target=_probe_process, args=(model.task_map[model.task]["trainer"], overrides, writer)
        )
        with reader, writer:
            process.start()
            writer.close()
            try:
                while True:
                    check_cancel()
                    if not reader.poll(0.1):
                        continue
                    try:
                        event = reader.recv()
                    except EOFError as exc:
                        raise RuntimeError("The MPS batch probe exited without a result.") from exc
                    if "error" in event:
                        raise RuntimeError(f"MPS batch sizing failed: {event['error']}")
                    if "selected" in event:
                        process.join(timeout=1.0)
                        return int(event["selected"])
                    report({"event": "batch_sizing", **event})
            finally:
                # On cancel (including during model setup), release Metal before returning.
                if process.is_alive():
                    process.terminate()
                process.join()
                process.close()
