"""
Learning-rate schedules.

Pure arithmetic, standard library only - no torch - so the shape of a
schedule can be tested and plotted without a training environment.

Two schedules are offered.

**cosine** anneals across the whole run. It is the right choice for a
single training run, and it is what Lito has always used.

**wsd** (warmup - stable - decay) holds the learning rate flat and
anneals only over the last slice of the run. It exists because a
sequence of runs is not the same as one long run: with cosine, every
`--resume` restarts the anneal from the top, so ten 90-minute CI runs
produce ten separately half-annealed models instead of one model
trained for fifteen hours. With WSD the stable phase can be extended
indefinitely, so runs compound - resume, train, checkpoint, repeat -
and the decay is spent once, on the release build.

    decay_frac = 0.0   pure stable leg (chain these)
    decay_frac = 0.1   flat, then anneal over the final 10%
    decay_frac = 1.0   anneal throughout (the final release run)
"""

import math

__all__ = ['warmup_steps', 'lr_multiplier', 'cosine_multiplier',
           'wsd_multiplier']


def warmup_steps(total_steps: int, fraction: int = 50) -> int:
    """Steps spent ramping the learning rate up from zero."""
    return max(10, int(total_steps) // fraction)


def cosine_multiplier(t: float) -> float:
    """Cosine decay from 1.0 to 0.1 as t goes 0 -> 1."""
    t = min(1.0, max(0.0, t))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * t))


def wsd_multiplier(t: float, decay_frac: float = 0.1,
                   min_lr_frac: float = 0.1) -> float:
    """Flat at 1.0, then linear to `min_lr_frac` over the last
    `decay_frac` of the run."""
    t = min(1.0, max(0.0, t))
    decay_frac = min(1.0, max(0.0, decay_frac))
    if decay_frac <= 0.0:
        return 1.0
    start = 1.0 - decay_frac
    if t <= start:
        return 1.0
    return 1.0 - (1.0 - min_lr_frac) * ((t - start) / decay_frac)


def lr_multiplier(step: int, total_steps: int, schedule: str = 'cosine',
                  warmup: int = None, decay_frac: float = 0.1,
                  min_lr_frac: float = 0.1, elapsed: float = 0.0,
                  max_seconds: float = 0.0) -> float:
    """The factor to apply to the peak learning rate at `step`.

    When `max_seconds` is set the schedule follows whichever is further
    along, steps or wall clock, so a run that stops on a time budget
    still finishes its anneal instead of being cut off mid-schedule.
    """
    total_steps = max(1, int(total_steps))
    if warmup is None:
        warmup = warmup_steps(total_steps)
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total_steps - warmup)
    if max_seconds:
        t = max(t, elapsed / max_seconds)
    t = min(1.0, max(0.0, t))
    if schedule == 'wsd':
        return wsd_multiplier(t, decay_frac, min_lr_frac)
    return cosine_multiplier(t)
