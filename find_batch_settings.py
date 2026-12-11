"""
Find a BATCH_SIZE and NUM_WORKERS that fit this computer.

1. Batch size: runs a few real training steps (forward, backward, optimizer step)
   on real samples for each candidate batch size, and measures the time per
   sample and the GPU memory used. Stops at the first size that runs out of
   memory or uses more than 80% of the memory limit. Picks the largest size that
   fits, unless it is more than 10% slower per sample than the fastest one.
2. Workers: for the chosen batch size, measures how fast the DataLoader delivers
   batches with different numbers of workers, and picks the smallest number that
   keeps up with the training step (so the GPU is not waiting for data). With 0
   workers, loading adds to every step, so 0 is only chosen if loading is almost free.

Prints a summary and the two lines to put in PARAMETERS.py. Takes a few minutes.

Usage (from the repository root, after preprocess.py):
    python find_batch_settings.py
    python find_batch_settings.py --batch-sizes 4 8 16 32 64 --workers 0 2 4 8
"""

import argparse
import gc
import os
import time

from torch.utils.data import DataLoader, Subset
from torch.utils.data._utils.collate import default_collate

from PARAMETERS import *
from dataloader import create_dataloaders
from Model.model import FullModel


# Use at most this share of the GPU memory limit, to leave room for the
# validation pass, other programs and fragmentation
MEMORY_HEADROOM = 0.8

# The largest batch size that fits is chosen, unless it is more than this much
# slower per sample than the fastest one (e.g. because memory starts swapping)
MAX_SLOWDOWN = 1.10

TIMED_STEPS = 3        # training steps timed per batch size (after one warm-up step)
TIMED_BATCHES = 15     # batches loaded per worker setting (after the first)


# ============================== Device helpers ==============================

def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def empty_cache():
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE.type == "mps":
        torch.mps.empty_cache()


def memory_limit_gb():
    """Memory the GPU may use, or None if unknown (CPU)."""
    if DEVICE.type == "cuda":
        return torch.cuda.get_device_properties(DEVICE).total_memory / 1e9
    if DEVICE.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        return torch.mps.recommended_max_memory() / 1e9
    return None


def reset_peak_memory():
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb():
    """Memory used by the training steps, or None if it cannot be measured (CPU)."""
    if DEVICE.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if DEVICE.type == "mps":
        # Memory the MPS allocator holds, which includes the peak of the steps
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def is_out_of_memory(error):
    message = str(error).lower()
    return "out of memory" in message or "mps backend out of memory" in message


# ============================== Batch size ==============================

def time_training_steps(samples, batch_size):
    """Seconds per training step and memory used, for one batch size."""
    batch = default_collate(samples[:batch_size])
    _, images, weather, labels = batch
    images, weather, labels = images.to(DEVICE), weather.to(DEVICE), labels.to(DEVICE)

    model = FullModel().to(DEVICE)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    def step():
        optimizer.zero_grad()
        loss = LOSS_FUNCTION(model(images, weather), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

    try:
        reset_peak_memory()
        step()  # warm-up: first step allocates memory and compiles kernels
        synchronize()

        start = time.perf_counter()
        for _ in range(TIMED_STEPS):
            step()
        synchronize()
        seconds = (time.perf_counter() - start) / TIMED_STEPS
        memory = peak_memory_gb()
    finally:
        del model, optimizer, images, weather, labels, batch
        empty_cache()

    return seconds, memory


def find_batch_size(dataset, batch_sizes):
    limit = memory_limit_gb()
    print(f"\nDevice: {DEVICE}" + (f", memory limit {limit:.1f} GB" if limit else ""))

    # Real samples, read once and reused for every batch size
    print(f"Reading {max(batch_sizes)} samples ...")
    samples = [dataset[i] for i in range(max(batch_sizes))]

    print("\nBATCH SIZE")
    print(f"{'batch':>6} {'s/step':>8} {'ms/sample':>10} {'memory':>9}  note")
    results = []
    for batch_size in sorted(batch_sizes):
        try:
            seconds, memory = time_training_steps(samples, batch_size)
        except RuntimeError as error:
            if not is_out_of_memory(error):
                raise
            empty_cache()
            print(f"{batch_size:>6} {'':>8} {'':>10} {'':>9}  out of memory, larger sizes skipped")
            break

        too_big = limit is not None and memory is not None and memory > MEMORY_HEADROOM * limit
        memory_text = f"{memory:.1f} GB" if memory is not None else "n/a"
        note = f"over {MEMORY_HEADROOM:.0%} of the limit, larger sizes skipped" if too_big else ""
        print(f"{batch_size:>6} {seconds:>8.2f} {1000 * seconds / batch_size:>10.1f} {memory_text:>9}  {note}")
        if too_big:
            break
        results.append((batch_size, seconds))

    if not results:
        raise SystemExit("Even the smallest batch size does not fit. Try --batch-sizes 1 2")

    # Largest batch size that fits and is not clearly slower per sample.
    # Larger batches give less noisy gradients, so prefer them when speed is similar.
    fastest = min(seconds / batch_size for batch_size, seconds in results)
    for batch_size, seconds in reversed(results):
        if seconds / batch_size <= MAX_SLOWDOWN * fastest:
            return batch_size, seconds


# ============================== Workers ==============================

def time_loading(dataset, batch_size, workers):
    """Seconds per batch for the DataLoader, excluding worker start-up."""
    options = {"batch_size": batch_size, "shuffle": True, "num_workers": workers}
    if workers > 0:
        options["prefetch_factor"] = 2
    loader = iter(DataLoader(dataset, **options))

    start = time.perf_counter()
    next(loader)  # includes starting the worker processes
    startup = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(TIMED_BATCHES):
        next(loader)
    seconds = (time.perf_counter() - start) / TIMED_BATCHES
    del loader
    return seconds, startup


def find_workers(dataset, batch_size, step_seconds, worker_counts):
    print(f"\nWORKERS (batch size {batch_size}, a training step takes {step_seconds:.2f} s)")
    print(f"{'workers':>8} {'s/batch':>8} {'start-up':>9}  note")

    # Enough batches for start-up plus the timed ones
    n_samples = min(len(dataset), batch_size * (TIMED_BATCHES + 1 + 2 * max(worker_counts)))
    subset = Subset(dataset, range(n_samples))

    # Read the samples once first, so every setting is timed with the images
    # already in the file cache (as they are after the first training epoch)
    for i in range(n_samples):
        subset[i]

    results = []
    for workers in sorted(worker_counts):
        seconds, startup = time_loading(subset, batch_size, workers)
        if workers == 0:
            # Loading happens in the training loop itself and adds to every step
            keeps_up = seconds < 0.1 * step_seconds
            note = (f"adds {100 * seconds / step_seconds:.0f}% to each step"
                    + (" (negligible)" if keeps_up else ""))
        else:
            # Workers load the next batches while the model trains
            keeps_up = seconds < step_seconds
            note = "keeps up with training" if keeps_up else "slower than training, GPU waits"
        print(f"{workers:>8} {seconds:>8.2f} {startup:>8.1f}s  {note}")
        results.append((workers, seconds, keeps_up))

    # Fewest workers that keep up; otherwise the fastest setting
    for workers, _, keeps_up in results:
        if keeps_up:
            return workers
    return min(results, key=lambda r: r[1])[0]


# ============================== Main ==============================

def main():
    cpus = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--workers", type=int, nargs="+",
                        default=sorted({w for w in [0, 2, 4, 6, 8] if w <= cpus}))
    args = parser.parse_args()

    train_dataloader, _, _ = create_dataloaders()
    dataset = train_dataloader.dataset  # Subset of the training data, normalised

    batch_size, step_seconds = find_batch_size(dataset, args.batch_sizes)
    workers = find_workers(dataset, batch_size, step_seconds, args.workers)

    print("\nRECOMMENDATION")
    print(f"  BATCH_SIZE = {batch_size}")
    print(f"  NUM_WORKERS = {workers}")
    print(f"\nCurrent values in PARAMETERS.py: BATCH_SIZE = {BATCH_SIZE}, NUM_WORKERS = {NUM_WORKERS} "
          f"({cpus} CPU cores)")
    print("Note: a different batch size also changes how the model trains, so compare "
          "validation losses, not only speed. If you double the batch size, the learning "
          "rate can often be raised a little.")


if __name__ == "__main__":
    main()
