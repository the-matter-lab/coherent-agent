"""Reversible signed INT8 phase dots with one retained accumulator per row.

An update computes into a temporary word, swaps it with the accumulator, and
uncomputes the old value using the inverse arithmetic. All temporary wires are
clean after each update. The dot retains its final accumulator, not its history.
"""

from functools import lru_cache
from pathlib import Path

from .boolean import Boolean


def inplace_add_gates(source, accumulator, scratch_base, subtract=False):
    width = len(accumulator)
    if len(source) != 8 or width < 8:
        raise ValueError("an INT8 source and an accumulator of at least eight bits are required")
    extended = source + [source[-1]] * (width - 8)
    temporary = list(range(scratch_base, scratch_base + width))
    first = Boolean(scratch_base + width)
    result = first.sub(accumulator, extended) if subtract else first.add(accumulator, extended)
    forward, first_peak = first.synthesize(result, temporary)
    swaps = []
    for a, b in zip(accumulator, temporary):
        swaps.extend((("cx", a, b), ("cx", b, a), ("cx", a, b)))
    second = Boolean(scratch_base + width)
    old = second.add(accumulator, extended) if subtract else second.sub(accumulator, extended)
    inverse, second_peak = second.synthesize(old, temporary)
    return forward + swaps + inverse, width + max(first_peak, second_peak)


@lru_cache(None)
def scratch_peak(width=32):
    return max(inplace_add_gates(list(range(8)), list(range(8, 8 + width)),
                                8 + width, subtract)[1] for subtract in (False, True))


class Int8PhaseProgram:
    def __init__(self, weights, accumulator_bits=32):
        self.weights = [list(row) for row in weights]
        if not self.weights or not self.weights[0]:
            raise ValueError("a nonempty matrix is required")
        self.columns = len(self.weights[0])
        if any(len(row) != self.columns or any(w not in (-1, 0, 1) for w in row) for row in self.weights):
            raise ValueError("phase components must be a rectangular matrix of -1, 0, +1")
        if accumulator_bits < 8 or 128 * self.columns >= 1 << (accumulator_bits - 1):
            raise ValueError("accumulator cannot represent the full signed INT8 dot range")
        self.width = accumulator_bits
        self.input_bits = 8 * self.columns
        self.retained_bits = self.width * len(self.weights)
        self.scratch_base = self.input_bits + self.retained_bits

    def iter_updates(self):
        for row, weights in enumerate(self.weights):
            accumulator = list(range(self.input_bits + row * self.width,
                                     self.input_bits + (row + 1) * self.width))
            for col, weight in enumerate(weights):
                if weight:
                    gates, peak = inplace_add_gates(list(range(8 * col, 8 * (col + 1))),
                                                   accumulator, self.scratch_base, weight < 0)
                    yield row, col, gates, peak

    def compare_basis_inputs(self, left, right):
        branches = (left, right)
        if any(len(values) != self.columns or any(not -128 <= x <= 127 for x in values)
               for values in branches):
            raise ValueError("inputs must be signed INT8 vectors of the right length")
        state = bytearray(self.scratch_base)
        for lane, values in enumerate(branches):
            for col, value in enumerate(values):
                for bit in range(8):
                    state[col * 8 + bit] |= ((value >> bit) & 1) << lane
        initial = state.copy()
        updates = list(self.iter_updates())
        peak = max((item[3] for item in updates), default=0)
        state.extend(bytes(peak))

        def apply(gates):
            for gate, *wires in gates:
                if gate == "x":
                    state[wires[0]] ^= 3
                elif gate == "cx":
                    state[wires[1]] ^= state[wires[0]]
                elif gate == "ccx":
                    state[wires[2]] ^= state[wires[0]] & state[wires[1]]
                else:
                    raise AssertionError(gate)

        for _, _, gates, _ in updates:
            apply(gates)
            if any(state[self.scratch_base:]):
                raise AssertionError("integer addition left dirty scratch")
        outputs = [[], []]
        for row in range(len(self.weights)):
            for lane in range(2):
                word = sum(((state[self.input_bits + row * self.width + bit] >> lane) & 1) << bit
                           for bit in range(self.width))
                outputs[lane].append(word - (1 << self.width) if word >> (self.width - 1) else word)
        differing = sum(bit in (1, 2) for bit in state[self.input_bits:self.scratch_base])
        if state[:self.input_bits] != initial[:self.input_bits]:
            raise AssertionError("integer dot modified its inputs")
        for _, _, gates, _ in reversed(updates):
            apply(reversed(gates))
        if state != initial + bytes(peak):
            raise AssertionError("inverse integer dot did not restore the initial state")
        return {"input_qubits": self.input_bits, "retained_ancilla_qubits": self.retained_bits,
                "differing_ancilla_bits": differing, "scratch_peak": peak,
                "gate_count": sum(len(item[2]) for item in updates), "integer_updates": len(updates),
                "outputs": outputs, "clean_scratch": True, "inverse_restores_inputs": True}

    def write_qasm(self, path):
        peak = scratch_peak(self.width)
        path = Path(path)
        count = 0
        with path.open("x") as stream:
            stream.write('OPENQASM 3.0;\ninclude "stdgates.inc";\n')
            stream.write(f"qubit[{self.scratch_base + peak}] q;\n")
            for row, col, gates, _ in self.iter_updates():
                stream.write(f"// accumulator {row}, input {col}\n")
                for opcode, *wires in gates:
                    stream.write(opcode + " " + ", ".join(f"q[{wire}]" for wire in wires) + ";\n")
                count += len(gates)
        return {"input_qubits": self.input_bits, "retained_ancilla_qubits": self.retained_bits,
                "scratch_peak": peak, "gate_count": count}
