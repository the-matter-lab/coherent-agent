"""A small Python DSL for coherent finite-bit floating-point programs.

Each expression writes a fresh named qubit register. Inputs and constants are
not ancillary; intermediate results stay available until the inverse program.
Every scalar node lowers independently to X/CX/CCX and returns its temporary
Boolean scratch to zero before the next node.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .boolean import Boolean
from . import float as ieee
from .e8p import decompress_packed_e8p_bits


@dataclass(frozen=True)
class Value:
    program: "FloatProgram"
    name: str
    width: int
    constant_bits: int | None = None

    def __add__(self, other):
        return self.program.add(self, other)

    def __sub__(self, other):
        return self.program.subtract(self, other)

    def __mul__(self, other):
        return self.program.multiply(self, other)

    def __truediv__(self, other):
        return self.program.divide(self, other)

    def __neg__(self):
        return self.program.negate(self)

    def sqrt(self):
        return self.program.square_root(self)

    def rsqrt(self):
        return self.program.reciprocal_sqrt(self)

    def exp(self):
        return self.program.exp_approx(self)

    def silu(self):
        return self.program.silu_approx(self)

    def cast(self, width):
        return self.program.cast(self, width)

    def bfloat_to_float(self):
        return self.program.bfloat_to_float(self)

    def float_to_bfloat(self):
        return self.program.float_to_bfloat(self)

    def lt(self, other):
        return self.program.less_than(self, other)


@dataclass(frozen=True)
class Node:
    opcode: str
    args: tuple[Value, ...]
    output: Value


class FloatProgram:
    def __init__(self):
        self.inputs: list[Value] = []
        self.nodes: list[Node] = []
        self.names: set[str] = set()
        self.outputs: set[str] = set()

    def _name(self, name):
        name = name or f"r{len(self.nodes)}"
        if name in self.names:
            raise ValueError(f"duplicate register: {name}")
        self.names.add(name)
        return name

    def input(self, name, width):
        ieee._format(width)
        value = Value(self, self._name(name), width)
        self.inputs.append(value)
        return value

    def const_bits(self, bits, width):
        ieee._format(width)
        if not 0 <= bits < (1 << width):
            raise ValueError("constant bit pattern is out of range")
        return Value(self, f"const_{width}_{bits:x}", width, bits)

    def const(self, number, width):
        ieee._format(width)
        code = "<e" if width == 16 else "<f"
        raw = "<H" if width == 16 else "<I"
        return self.const_bits(struct.unpack(raw, struct.pack(code, number))[0], width)

    def _value(self, value, width):
        if not isinstance(value, Value):
            value = self.const(value, width)
        if value.program is not self or value.width != width:
            raise ValueError("operands must belong to this program and match widths")
        return value

    def _node(self, opcode, args, width, name=None):
        output = Value(self, self._name(name), width)
        self.nodes.append(Node(opcode, tuple(args), output))
        return output

    def _binary(self, opcode, a, c, name=None):
        a = self._value(a, a.width)
        c = self._value(c, a.width)
        return self._node(opcode, (a, c), a.width, name)

    def add(self, a, c, name=None):
        return self._binary("add", a, c, name)

    def subtract(self, a, c, name=None):
        return self._binary("subtract", a, c, name)

    def multiply(self, a, c, name=None):
        return self._binary("multiply", a, c, name)

    def divide(self, a, c, name=None):
        return self._binary("divide", a, c, name)

    def less_than(self, a, c, name=None):
        a = self._value(a, a.width)
        c = self._value(c, a.width)
        return self._node("less_than", (a, c), 1, name)

    def select(self, flag, yes, no, name=None):
        if not isinstance(flag, Value) or flag.program is not self or flag.width != 1:
            raise ValueError("select flag must be a one-qubit register")
        if not isinstance(yes, Value):
            raise TypeError("select requires a typed yes operand")
        yes = self._value(yes, yes.width)
        no = self._value(no, yes.width)
        return self._node("select", (flag, yes, no), yes.width, name)

    def negate(self, value, name=None):
        value = self._value(value, value.width)
        return self._node("negate", (value,), value.width, name)

    def square_root(self, value, name=None):
        value = self._value(value, value.width)
        return self._node("square_root", (value,), value.width, name)

    def reciprocal_sqrt(self, value, name=None):
        value = self._value(value, value.width)
        return self.divide(self.const(1, value.width), self.square_root(value), name)

    def bit_and(self, a, c, name=None):
        if a.width != 1 or c.width != 1:
            raise ValueError("bit_and requires one-bit registers")
        return self._node("bit_and", (a, c), 1, name)

    def bit_or(self, a, c, name=None):
        if a.width != 1 or c.width != 1:
            raise ValueError("bit_or requires one-bit registers")
        return self._node("bit_or", (a, c), 1, name)

    def bit_not(self, value, name=None):
        if value.width != 1:
            raise ValueError("bit_not requires a one-bit register")
        return self._node("bit_not", (value,), 1, name)

    def is_nan(self, value, name=None):
        value = self._value(value, value.width)
        return self._node("is_nan", (value,), 1, name)

    def is_infinity(self, value, name=None):
        value = self._value(value, value.width)
        return self._node("is_infinity", (value,), 1, name)

    def signbit(self, value, name=None):
        value = self._value(value, value.width)
        return self._node("signbit", (value,), 1, name)

    def _polynomial(self, value, degree):
        result = self.const(1 / math.factorial(degree), 32)
        for power in reversed(range(degree)):
            result = self.add(self.multiply(result, value),
                              1 / math.factorial(power))
        return result

    def exp_approx(self, value, name=None):
        value = self._value(value, value.width)
        width = value.width
        x = self.cast(value, 32) if width == 16 else value
        near = self._polynomial(x, 12)
        far = self._polynomial(self.multiply(x, 1 / 256), 8)
        for _ in range(8):
            far = self.multiply(far, far)
        outside = self.bit_or(self.less_than(x, -1),
                              self.less_than(self.const(1, 32), x))
        result = self.select(outside, far, near)
        upper, lower = (12, -18) if width == 16 else (89, -105)
        result = self.select(self.less_than(self.const(upper, 32), x),
                             self.const_bits(ieee.BINARY32.infinity, 32), result)
        result = self.select(self.less_than(x, lower), self.const(0, 32), result)
        infinity = self.select(self.signbit(x), self.const(0, 32),
                               self.const_bits(ieee.BINARY32.infinity, 32))
        result = self.select(self.is_infinity(x), infinity, result)
        result = self.select(self.is_nan(x),
                             self.const_bits(ieee.BINARY32.quiet_nan, 32), result)
        result = self.cast(result, 16) if width == 16 else result
        if name is not None:
            return self._node("copy", (result,), result.width, name)
        return result

    def silu_approx(self, value, name=None):
        value = self._value(value, value.width)
        return self.divide(value, self.add(self.const(1, value.width),
                                           self.exp_approx(self.negate(value))), name)

    def cast(self, value, width, name=None):
        value = self._value(value, value.width)
        ieee._format(width)
        return self._node("cast", (value,), width, name)

    def bfloat_to_float(self, value, name=None):
        if value.program is not self or value.width != 16:
            raise ValueError("BF16 input must be a 16-bit register in this program")
        return self._node("bfloat_to_float", (value,), 32, name)

    def float_to_bfloat(self, value, name=None):
        if value.program is not self or value.width != 32:
            raise ValueError("BF16 output requires a 32-bit FP32 register")
        return self._node("float_to_bfloat", (value,), 16, name)

    def mark_output(self, value):
        if value.program is not self or value.name not in self.names:
            raise ValueError("output must be a register in this program")
        self.outputs.add(value.name)

    def linear(self, vector, weights):
        """Matrix-vector product with static row-major floating-point weights."""
        if not vector or not weights:
            raise ValueError("nonempty vector and weights required")
        width = vector[0].width
        result = []
        for row in weights:
            if len(row) != len(vector):
                raise ValueError("matrix and vector sizes differ")
            terms = [self.multiply(x, self.const(w, width)) for x, w in zip(vector, row)]
            total = terms[0]
            for term in terms[1:]:
                total = self.add(total, term)
            result.append(total)
        return result

    def dot(self, left, right):
        """Ordered floating-point dot product of two dynamic vectors."""
        if not left or len(left) != len(right):
            raise ValueError("dot-product dimensions differ")
        products = [self.multiply(a, c) for a, c in zip(left, right)]
        total = products[0]
        for term in products[1:]:
            total = self.add(total, term)
        return total

    def matmul(self, left, right):
        """Dynamic matrix product; rows of both operands are Value lists."""
        if not left or not right or not right[0]:
            raise ValueError("nonempty matrices required")
        inner, columns = len(left[0]), len(right[0])
        if not inner or any(len(row) != inner for row in left) or len(right) != inner:
            raise ValueError("matrix inner dimensions differ")
        if any(len(row) != columns for row in right):
            raise ValueError("matrix columns differ")
        return [[self.dot(row, [right[k][column] for k in range(inner)])
                 for column in range(columns)] for row in left]

    def packed_2bit_linear(self, vector, packed, rows, codebook):
        """Static 2-bit scalar-codebook weights, four indices per byte.

        This is a generic two-bit linear layer, not QuIP# E8P12's coupled
        eight-dimensional lattice decoder.
        """
        if len(codebook) != 4 or rows * len(vector) > len(packed) * 4:
            raise ValueError("invalid two-bit packed matrix")
        weights = []
        for row in range(rows):
            weights.append([
                codebook[(packed[index // 4] >> (2 * (index % 4))) & 3]
                for index in range(row * len(vector), (row + 1) * len(vector))
            ])
        return self.linear(vector, weights)

    def e8p_linear(self, vector, packed_words, packed_abs_grid, rows,
                   selected_rows=None, output_width=32):
        """Compile QuIP# E8P12 packed weights as fixed FP32 controls.

        The codebook and indices are decoded at compile time. The FP32 dot
        product has a specified sequential accumulation order; CUDA tensor
        cores may use a different reduction tree and rounding sequence.
        QuIP#'s single-token GEMV returns FP32, while multi-token GEMM
        returns FP16 before the model casts it back to FP32.
        """
        if len(vector) == 0 or len(vector) % 64:
            raise ValueError("E8P12 input width must be a multiple of 64")
        if output_width not in (16, 32):
            raise ValueError("E8P12 output width must be 16 or 32")
        decoded = decompress_packed_e8p_bits(
            packed_words, packed_abs_grid, rows, len(vector),
        )
        indices = range(rows) if selected_rows is None else selected_rows
        activations = [self.cast(value, 32) if value.width == 16 else value
                       for value in vector]
        results = []
        for row in indices:
            if not 0 <= row < rows:
                raise ValueError("selected E8P12 row is out of range")
            weights = [struct.unpack("<e", struct.pack("<H", bits))[0]
                       for bits in decoded[row]]
            result = self.linear(activations, [weights])[0]
            results.append(self.cast(result, 16) if output_width == 16 else result)
        return results

    def bfloat_linear(self, vector, weight_bits, selected_rows=None, bias_bits=None):
        """Compile fixed BF16 weights with FP32 ordered dots and BF16 outputs."""
        if not vector or any(value.program is not self or value.width != 16 for value in vector):
            raise ValueError("BF16 linear input must contain 16-bit registers")
        if bias_bits is not None and len(bias_bits) != len(weight_bits):
            raise ValueError("BF16 bias length differs from output rows")
        indices = range(len(weight_bits)) if selected_rows is None else selected_rows
        activations = [self.bfloat_to_float(value) for value in vector]
        results = []
        for row in indices:
            if not 0 <= row < len(weight_bits) or len(weight_bits[row]) != len(vector):
                raise ValueError("BF16 matrix shape differs from input")
            terms = [self.multiply(x, self.const_bits(int(bits) << 16, 32))
                     for x, bits in zip(activations, weight_bits[row])]
            total = terms[0]
            for term in terms[1:]:
                total = self.add(total, term)
            if bias_bits is not None:
                total = self.add(total, self.const_bits(int(bias_bits[row]) << 16, 32))
            results.append(self.float_to_bfloat(total))
        return results

    def hadamard(self, vector):
        if not vector or len(vector) & (len(vector) - 1):
            raise ValueError("Hadamard length must be a power of two")
        result = list(vector)
        stride = 1
        while stride < len(vector):
            updated = list(result)
            for start in range(0, len(vector), 2 * stride):
                for offset in range(stride):
                    a, c = result[start + offset], result[start + stride + offset]
                    updated[start + offset] = self.add(a, c)
                    updated[start + stride + offset] = self.subtract(a, c)
            result = updated
            stride *= 2
        scale = 1 / math.sqrt(len(vector))
        return [self.multiply(x, scale) for x in result]

    def rope(self, vector, cosines, sines):
        """RoPE half-rotation with fixed position-dependent sine/cosine data."""
        if len(vector) == 0 or len(vector) % 2 or len(cosines) != len(vector) or len(sines) != len(vector):
            raise ValueError("RoPE dimensions differ")
        half = len(vector) // 2
        rotated = [-value for value in vector[half:]] + list(vector[:half])
        return [self.add(self.multiply(x, cos), self.multiply(y, sin))
                for x, y, cos, sin in zip(vector, rotated, cosines, sines)]

    def rmsnorm(self, vector, weights=None, epsilon=1e-6):
        if not vector:
            raise ValueError("RMSNorm requires a nonempty vector")
        width = vector[0].width
        values = [self.cast(x, 32) for x in vector] if width == 16 else list(vector)
        squared = [self.multiply(x, x) for x in values]
        total = squared[0]
        for x in squared[1:]:
            total = self.add(total, x)
        mean = self.multiply(total, 1 / len(vector))
        inverse = self.reciprocal_sqrt(self.add(mean, epsilon))
        normalized = [self.multiply(x, inverse) for x in values]
        normalized = [self.cast(x, 16) for x in normalized] if width == 16 else normalized
        if weights is not None:
            if len(weights) != len(vector):
                raise ValueError("RMSNorm weight size differs")
            normalized = [self.multiply(x, self._value(weight, width))
                          for x, weight in zip(normalized, weights)]
        return normalized

    def softmax(self, vector):
        if not vector:
            raise ValueError("softmax requires a nonempty vector")
        width = vector[0].width
        values = [self.cast(x, 32) for x in vector] if width == 16 else list(vector)
        maximum = values[0]
        for value in values[1:]:
            maximum = self.select(self.less_than(maximum, value), value, maximum)
        exponentials = [self.exp_approx(self.subtract(value, maximum)) for value in values]
        total = exponentials[0]
        for value in exponentials[1:]:
            total = self.add(total, value)
        result = [self.divide(value, total) for value in exponentials]
        return [self.cast(x, 16) for x in result] if width == 16 else result

    def attention(self, query, keys, values):
        """One causal attention query over the supplied visible prefix."""
        if not query or not keys or len(keys) != len(values):
            raise ValueError("attention dimensions differ")
        value_width = len(values[0])
        if not value_width or any(len(key) != len(query) for key in keys) or any(len(row) != value_width for row in values):
            raise ValueError("attention dimensions differ")
        scale = 1 / math.sqrt(len(query))
        scores = [self.multiply(self.dot(query, key), scale) for key in keys]
        probabilities = self.softmax(scores)
        result = [self.dot(probabilities, [row[column] for row in values])
                  for column in range(value_width)]
        return result, probabilities

    def argmax(self, vector):
        """Index of the first maximal element, as a little-endian bit register."""
        if not vector or len(vector) > 65536:
            raise ValueError("argmax requires 1..65536 elements")
        best, index = vector[0], self.const_bits(0, 16)
        if len(vector) == 1:
            return self._node("copy", (index,), 16)
        for position, value in enumerate(vector[1:], 1):
            greater = self.less_than(best, value)
            best = self.select(greater, value, best)
            index = self.select(greater, self.const_bits(position, 16), index)
        return index

    def _layout(self):
        offsets = {}
        cursor = 0
        for value in self.inputs:
            offsets[value.name] = cursor
            cursor += value.width
        input_bits = cursor
        for node in self.nodes:
            offsets[node.output.name] = cursor
            cursor += node.output.width
        return offsets, input_bits, cursor

    def iter_gate_nodes(self):
        offsets, input_bits, scratch_base = self._layout()
        for node in self.nodes:
            builder = Boolean(scratch_base)
            args = [
                builder.const(arg.constant_bits, arg.width)
                if arg.constant_bits is not None
                else list(range(offsets[arg.name], offsets[arg.name] + arg.width))
                for arg in node.args
            ]
            if node.opcode == "cast":
                result = ieee.cast(builder, args[0], node.output.width)
            elif node.opcode == "bfloat_to_float":
                result = ieee.bfloat_to_float(builder, args[0])
            elif node.opcode == "float_to_bfloat":
                result = ieee.float_to_bfloat(builder, args[0])
            elif node.opcode == "less_than":
                result = [ieee.less_than(builder, *args)]
            elif node.opcode == "is_nan":
                result = [ieee._decode(builder, args[0], ieee._format(node.args[0].width))["nan"]]
            elif node.opcode == "is_infinity":
                result = [ieee._decode(builder, args[0], ieee._format(node.args[0].width))["infinity"]]
            elif node.opcode == "signbit":
                result = [args[0][-1]]
            elif node.opcode == "bit_and":
                result = [builder.and_(args[0][0], args[1][0])]
            elif node.opcode == "bit_or":
                result = [builder.or_(args[0][0], args[1][0])]
            elif node.opcode == "bit_not":
                result = [builder.inv(args[0][0])]
            elif node.opcode == "select":
                result = builder.select(args[0][0], args[1], args[2])
            elif node.opcode == "negate":
                result = args[0][:-1] + [builder.inv(args[0][-1])]
            elif node.opcode == "copy":
                result = args[0]
            else:
                result = getattr(ieee, node.opcode)(builder, *args)
            gates, scratch = builder.synthesize(
                result,
                list(range(offsets[node.output.name],
                           offsets[node.output.name] + node.output.width)),
            )
            yield node, offsets[node.output.name], gates, scratch

    def compare_basis_inputs(self, left, right):
        """Run the emitted gates on two basis inputs and count record bits.

        ``left`` and ``right`` map input register names to raw IEEE bit
        patterns. Each qubit stores two simulation lanes as bits 0 and 1.
        Reusable scratch is checked after every node and excluded from the
        differing-ancilla count.
        """
        offsets, input_bits, scratch_base = self._layout()
        names = {value.name for value in self.inputs}
        if set(left) != names or set(right) != names:
            raise ValueError("both branches must supply every input register")
        state = bytearray(scratch_base)
        for value in self.inputs:
            for lane, supplied in enumerate((left, right)):
                word = supplied[value.name]
                if not isinstance(word, int) or not 0 <= word < (1 << value.width):
                    raise ValueError(f"invalid raw input bits for {value.name}")
                for bit in range(value.width):
                    state[offsets[value.name] + bit] |= ((word >> bit) & 1) << lane
        initial_inputs = state[:input_bits]
        scratch_peak = gate_count = retained = differing = 0
        output_bits = differing_outputs = 0
        records = []
        for node, offset, gates, scratch in self.iter_gate_nodes():
            if scratch > scratch_peak:
                state.extend(bytes(scratch - scratch_peak))
                scratch_peak = scratch
            for gate, *wires in gates:
                if gate == "x":
                    state[wires[0]] ^= 3
                elif gate == "cx":
                    state[wires[1]] ^= state[wires[0]]
                elif gate == "ccx":
                    state[wires[2]] ^= state[wires[0]] & state[wires[1]]
                else:
                    raise AssertionError(f"unsupported gate: {gate}")
            gate_count += len(gates)
            if any(state[scratch_base:]):
                raise AssertionError(f"scratch not clean after {node.output.name}")
            difference = sum(state[offset + bit] in (1, 2)
                             for bit in range(node.output.width))
            is_output = node.output.name in self.outputs
            if is_output:
                output_bits += node.output.width
                differing_outputs += difference
            else:
                retained += node.output.width
                differing += difference
            records.append({
                "name": node.output.name,
                "opcode": node.opcode,
                "kind": "output" if is_output else "ancilla",
                "bits": node.output.width,
                "differing_bits": difference,
                "left_hex": f"{sum(((state[offset + bit] & 1) << bit) for bit in range(node.output.width)):x}",
                "right_hex": f"{sum((((state[offset + bit] >> 1) & 1) << bit) for bit in range(node.output.width)):x}",
            })
        if state[:input_bits] != initial_inputs:
            raise AssertionError("generated gates modified the inputs")
        return {
            "input_qubits": input_bits,
            "retained_ancilla_qubits": retained,
            "differing_ancilla_bits": differing,
            "output_qubits": output_bits,
            "differing_output_bits": differing_outputs,
            "scratch_peak": scratch_peak,
            "total_qubits": scratch_base + scratch_peak,
            "gate_count": gate_count,
            "nodes": records,
        }

    def write_qasm(self, path):
        """Emit a full gate-level program and its named-register manifest."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        offsets, input_bits, scratch_base = self._layout()
        scratch_peak = gate_count = 0
        node_reports = []
        with tempfile.TemporaryFile(mode="w+b") as body:
            for node, offset, gates, scratch in self.iter_gate_nodes():
                scratch_peak = max(scratch_peak, scratch)
                gate_count += len(gates)
                node_reports.append({
                    "name": node.output.name,
                    "opcode": node.opcode,
                    "sources": [arg.name for arg in node.args],
                    "offset": offset,
                    "bits": node.output.width,
                    "kind": "output" if node.output.name in self.outputs else "ancilla",
                    "gates": len(gates),
                    "scratch_peak": scratch,
                })
                for gate, *wires in gates:
                    if len(set(wires)) != len(wires):
                        raise AssertionError(f"aliased gate: {gate} {wires}")
                    body.write((gate + " " + ", ".join(f"q[{wire}]" for wire in wires) + ";\n").encode("ascii"))
                del gates
            body.seek(0)
            digest = hashlib.sha256()
            with path.open("wb") as out:
                header = ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
                          f"qubit[{scratch_base + scratch_peak}] q;\n").encode("ascii")
                out.write(header)
                digest.update(header)
                while chunk := body.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
        manifest = {
            "input_qubits": input_bits,
            "retained_ancilla_qubits": sum(n["bits"] for n in node_reports if n["kind"] == "ancilla"),
            "output_qubits": sum(n["bits"] for n in node_reports if n["kind"] == "output"),
            "scratch_base": scratch_base,
            "scratch_peak": scratch_peak,
            "total_qubits": scratch_base + scratch_peak,
            "gate_count": gate_count,
            "qasm_sha256": digest.hexdigest(),
            "nodes": node_reports,
        }
        path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
