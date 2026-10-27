"""Shared cached-generation protocol and immutable run output paths."""

from datetime import datetime, timezone
import json
import gzip
from pathlib import Path

PROMPTS = (
    "You are an experimentalist. You read a spin up readout from a measurement. Tell me your thoughts in about 50 words.",
    "You are an experimentalist. You read a spin down readout from a measurement. Tell me your thoughts in about 50 words.",
)


def execution_branches(finished):
    """Map two evaluation lanes onto live branches; halted records stay zero.

    An asymmetric tail replays the live branch twice for the paired evaluator.
    Only its first copy is counted, against zero-initialized idle destinations.
    Neither copy advances the halted branch's tokens or cache.
    """
    active = [index for index, done in enumerate(finished) if not done]
    if not active:
        return []
    return active if len(active) == 2 else active * 2


def advance_branches(ids, finished, lanes, next_ids, eos_ids):
    for lane, branch in enumerate(lanes):
        if lane and branch == lanes[0]:
            continue
        ids[branch].append(next_ids[lane])
        finished[branch] = next_ids[lane] in eos_ids


def zero_reference_cuda(source):
    """Count left-lane destination bits against idle |0>, not F(0).

    Evaluator arithmetic is unchanged. These substitutions affect only popcount
    arguments in the existing BF16, convolution, and dynamic-dot kernels.
    """
    import re

    source = re.sub(r"\^\s*__float_as_uint\((?:b|prod_r|acc_r|accum_r|prod_c|sum_c|right\[index\])\)", "^ 0u", source)
    source = source.replace("out_l ^ out_r", "out_l ^ 0u")
    source = source.replace("a ^ b", "a ^ 0u")
    return source


def save_report(root, name, report, run_id=None, compress=False):
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    if Path(run_id).name != run_id:
        raise ValueError("run_id must be a single path component")
    directory = Path(root) / "results/runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (f"{name}.json.gz" if compress else f"{name}.json")
    with (gzip.open(path, "xt") if compress else path.open("x")) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return path
