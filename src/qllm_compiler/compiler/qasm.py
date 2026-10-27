"""Lower the shared integer LLM program to flat OpenQASM 3.

Output contains only x/cx/ccx, without measurements, resets, opaque oracles,
classical runtime arithmetic, or prompt-specific specialization. Each scalar
result uses a compute-copy-uncompute block with shared, clean scratch.
"""

import gzip
import hashlib
import io
import json
import multiprocessing
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..quant_forward import forward_program
from .boolean import ZERO, Boolean


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _make_scalar(cfg, params, tables, input_bits):
    token_bits = max(1, (cfg.vocab - 1).bit_length())
    known = {}
    lookup_templates = {}

    def word(reg, index, width=64):
        base = input_bits + int(reg.base[index])
        bits = [known.get(base + bit, base + bit) for bit in range(reg.bits)]
        return Boolean.resize(bits, width)

    def scalar(node, index, b):
        op, args, attrs = node["opcode"], node["args"], node["attrs"]
        out = node["output"]
        width = out.bits
        if op == "embedding":
            address = list(range(index[0] * token_bits, (index[0] + 1) * token_bits))
            return b.lookup(
                address, params["transformer.wte.weight"][:, index[1]], width
            )
        if op == "position":
            return b.const(params["transformer.wpe.weight"][index], width)
        if op in ("sum", "maximum"):
            words = [word(args[0], (index[0], j)) for j in range(args[0].shape[1])]
            result = words[0]
            for other in words[1:]:
                result = (
                    b.add(result, other)
                    if op == "sum"
                    else b.select(b.slt(result, other), other, result)
                )
            return b.resize(result, width)
        if op in ("linear", "matmul"):
            result = b.const(0, 64)
            if op == "linear":
                weights = params[attrs["weight"]]
                weights = weights.T if attrs["transpose"] else weights
            for k in range(args[0].shape[1]):
                a = word(args[0], (index[0], k))
                if op == "linear":
                    other = b.const(weights[k, index[1]], 64)
                else:
                    loc = (index[1], k) if attrs.get("transpose") else (k, index[1])
                    other = word(args[1], loc)
                result = b.add(result, b.mul(a, other))
            return b.resize(result, width)
        if op == "argmax":
            row = args[0].shape[0] - 1
            best = word(args[0], (row, 0))
            result = b.const(0, width)
            for j in range(1, args[0].shape[1]):
                candidate = word(args[0], (row, j))
                better = b.slt(best, candidate)
                best = b.select(better, candidate, best)
                result = b.select(better, b.const(j, width), result)
            return result
        values = []
        for reg in args:
            loc = tuple(0 if size == 1 else i for i, size in zip(index, reg.shape))
            values.append(word(reg, loc))
        a = values[0]
        if op == "add":
            result = b.add(a, values[1])
        elif op == "subtract":
            result = b.sub(a, values[1])
        elif op == "square":
            result = b.mul(a, a)
        elif op in ("add_constant", "multiply_constant", "divide_constant"):
            c = b.const(attrs["constant"], 64)
            result = {
                "add_constant": b.add,
                "multiply_constant": b.mul,
                "divide_constant": b.divide,
            }[op](a, c)
        elif op in ("add_parameter", "multiply_parameter"):
            param = np.broadcast_to(params[attrs["parameter"]], out.shape)[index]
            result = (b.add if op == "add_parameter" else b.mul)(a, b.const(param, 64))
        elif op == "round_bias":
            denominator = values[1]
            half = denominator[1:] + [denominator[-1]]
            result = b.add(a, half)
        elif op == "divide":
            result = b.divide(a, values[1])
        elif op == "isqrt":
            result = b.isqrt(a)
        elif op == "shift_left":
            result = ([ZERO] * attrs["shift"] + a)[:64]
        elif op == "saturate":
            return b.saturate(a, width)
        elif op == "causal_mask":
            result = b.const(attrs["constant"], 64) if index[1] > index[0] else a
        elif op == "lookup":
            address = b.saturate(a, cfg.b_a)
            # Signed table order starts at -2^(b_a-1): flip the sign bit.
            address[-1] = b.inv(address[-1])
            key = (attrs["table"], width)
            if key not in lookup_templates:
                template = Boolean(cfg.b_a)
                outputs = template.lookup(list(range(cfg.b_a)), tables[key[0]], width)
                lookup_templates[key] = (template, outputs)
            template, outputs = lookup_templates[key]
            return b.import_graph(template, address, outputs)
        else:
            raise ValueError(f"No gate lowering for {op}")
        return b.resize(result, width)

    return scalar, known


def _emit_chunk(scalar, known, node, indices, input_bits, scratch_base):
    counts, updates, peak = Counter(), {}, 0
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=1, mtime=0) as body:
        for index in indices:
            b = Boolean(scratch_base)
            result = scalar(node, index, b)
            base = input_bits + int(node["output"].base[index])
            targets = list(range(base, base + node["output"].bits))
            gates, scratch = b.synthesize(result, targets)
            peak = max(peak, scratch)
            for bit, target in zip(result, targets):
                if bit < 0:
                    updates[target] = known[target] = bit
            lines = []
            nx = ncx = nccx = 0
            for gate in gates:
                if gate[0] == "x":
                    nx += 1
                    lines.append(f"x q[{gate[1]}];\n")
                elif gate[0] == "cx":
                    if gate[1] == gate[2]:
                        raise AssertionError(f"Aliased gate: {gate}")
                    ncx += 1
                    lines.append(f"cx q[{gate[1]}], q[{gate[2]}];\n")
                elif gate[0] == "ccx":
                    if gate[1] == gate[2] or gate[1] == gate[3] or gate[2] == gate[3]:
                        raise AssertionError(f"Aliased gate: {gate}")
                    nccx += 1
                    lines.append(f"ccx q[{gate[1]}], q[{gate[2]}], q[{gate[3]}];\n")
                else:
                    raise AssertionError(f"Unsupported gate: {gate}")
            body.write("".join(lines).encode("ascii"))
            counts.update(x=nx, cx=ncx, ccx=nccx)
    return buffer.getvalue(), counts, updates, peak


_WORKER = None


def _worker_init(cfg, params, tables, input_bits, scratch_base):
    global _WORKER
    scalar, known = _make_scalar(cfg, params, tables, input_bits)
    _WORKER = scalar, known, input_bits, scratch_base


def _worker_chunk(node, indices, constants):
    scalar, known, input_bits, scratch_base = _WORKER
    known.clear()
    known.update(constants)
    return _emit_chunk(scalar, known, node, indices, input_bits, scratch_base)


def compile_qasm(
    cfg, params, tables, length, output, through=None, progress=None, workers=1
):
    """Compile all prompts of this length; optional prefix ends at a named node.

    The input register is external and is not initialized by the circuit.
    Parallel jobs keep the same scalar order and reuse the same scratch wires.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    _, _, program = forward_program(
        cfg, T=length, params=params, tables=tables, capture_ir=True
    )
    nodes = program.nodes
    if through is not None:
        matches = [i for i, node in enumerate(nodes) if node["name"] == through]
        if len(matches) != 1:
            raise ValueError(f"Unknown prefix endpoint: {through}")
        nodes = nodes[: matches[0] + 1]
    records = program.records[: len(nodes)]
    retained = sum(r["allocated_bits"] for r in records)
    token_bits = max(1, (cfg.vocab - 1).bit_length())
    input_bits = length * token_bits
    scratch_base = input_bits + retained
    scalar, known = _make_scalar(cfg, params, tables, input_bits)
    gate_counts, node_reports, scratch_peak = Counter(), [], 0
    start = time.monotonic()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    heavy = {"linear", "matmul", "divide", "square", "lookup", "isqrt"}

    # Concatenated gzip members let workers deliver bounded, ordered chunks.
    # The qubit declaration is prepended after the exact scratch peak is known.
    with ExitStack() as stack:
        raw_body = stack.enter_context(tempfile.TemporaryFile(mode="w+b"))
        pool = (
            stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_worker_init,
                    initargs=(cfg, params, tables, input_bits, scratch_base),
                )
            )
            if workers > 1
            else None
        )
        for node_index, node in enumerate(nodes):
            record = dict(records[node_index])
            record["base"] = input_bits + int(node["output"].base.flat[0])
            before = sum(gate_counts.values())
            local_peak = 0
            indices = list(np.ndindex(node["output"].shape))
            chunk_size = 4 if node["opcode"] in heavy else 64
            chunks = [
                indices[i : i + chunk_size] for i in range(0, len(indices), chunk_size)
            ]
            parallel = pool is not None and node["opcode"] in heavy and len(chunks) > 1
            width = workers if parallel else 1
            for offset in range(0, len(chunks), width):
                batch = chunks[offset : offset + width]
                if parallel:
                    futures = [
                        pool.submit(_worker_chunk, node, chunk, known)
                        for chunk in batch
                    ]
                    results = [future.result() for future in futures]
                else:
                    results = [
                        _emit_chunk(
                            scalar, known, node, batch[0], input_bits, scratch_base
                        )
                    ]
                for compressed, counts, updates, peak in results:
                    raw_body.write(compressed)
                    gate_counts.update(counts)
                    known.update(updates)
                    local_peak = max(local_peak, peak)
                if progress:
                    progress(
                        node_index + 1,
                        len(nodes),
                        node["name"],
                        sum(gate_counts.values()),
                    )
            raw_body.write(
                gzip.compress(
                    f"// checkpoint {node_index} {record['base']} {record['allocated_bits']}\n".encode(
                        "ascii"
                    ),
                    compresslevel=1,
                    mtime=0,
                )
            )
            scratch_peak = max(scratch_peak, local_peak)
            record.update(
                opcode=node["opcode"],
                gates=sum(gate_counts.values()) - before,
                scratch_peak=local_peak,
            )
            node_reports.append(record)
        raw_body.seek(0)
        header = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            f"qubit[{scratch_base + scratch_peak}] q;\n"
            "// Input token wires precede retained ancillas and reusable scratch.\n"
        ).encode("ascii")
        with open(output, "wb") as stream:
            if output.suffix == ".gz":
                stream.write(gzip.compress(header, compresslevel=1, mtime=0))
                shutil.copyfileobj(raw_body, stream, 1024 * 1024)
            else:
                stream.write(header)
                with gzip.GzipFile(fileobj=raw_body, mode="rb") as source:
                    shutil.copyfileobj(source, stream, 1024 * 1024)
    manifest = {
        "format": "OpenQASM 3.0, flat x/cx/ccx only",
        "config": asdict(cfg),
        "length": length,
        "scope": "full inference" if through is None else "inference prefix",
        "through": nodes[-1]["name"],
        "input_token_bits": token_bits,
        "input_qubits": input_bits,
        "retained_ancillas": retained,
        "scratch_base": scratch_base,
        "scratch_peak": scratch_peak,
        "total_qubits": scratch_base + scratch_peak,
        "gates": dict(gate_counts),
        "gate_count": sum(gate_counts.values()),
        "nodes": node_reports,
        "invalid_input_extension": "Out-of-vocabulary embedding addresses and division by zero map to zero; sqrt treats its word as unsigned.",
        "seconds": time.monotonic() - start,
        "compilation_workers": workers,
        "qasm_sha256": file_sha256(output),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest
