"""Bit-exact Boolean arithmetic, synthesized to phase-free X/CX/CCX gates.

Bits -1/-2 are constants 0/1. Nonnegative bits are wire identifiers. Each
Boolean intermediate gets a scratch wire; compute-copy-uncompute clears it.
Only expressions needed by the output are emitted. No input values are used
to specialize a circuit.
"""

ZERO, ONE = -1, -2


class Boolean:
    def __init__(self, scratch_base):
        self.base = scratch_base
        self.nodes = []
        self.cache = {}

    def node(self, op, *args):
        key = (op, *args)
        if key not in self.cache:
            self.cache[key] = self.base + len(self.nodes)
            self.nodes.append(key)
        return self.cache[key]

    def inv(self, a):
        if a < 0:
            return ONE if a == ZERO else ZERO
        if a >= self.base and self.nodes[a - self.base][0] == "not":
            return self.nodes[a - self.base][1]
        return self.node("not", a)

    def xor(self, a, b):
        if a == b:
            return ZERO
        if a == ZERO:
            return b
        if b == ZERO:
            return a
        if a == ONE:
            return self.inv(b)
        if b == ONE:
            return self.inv(a)
        if self.complements(a, b):
            return ONE
        return self.node("xor", *sorted((a, b)))

    def complements(self, a, b):
        return (a >= self.base and self.nodes[a - self.base] == ("not", b)) or (
            b >= self.base and self.nodes[b - self.base] == ("not", a)
        )

    def and_(self, a, b):
        if ZERO in (a, b):
            return ZERO
        if a == b or b == ONE:
            return a
        if a == ONE:
            return b
        if self.complements(a, b):
            return ZERO
        return self.node("and", *sorted((a, b)))

    def or_(self, a, b):
        return self.xor(self.xor(a, b), self.and_(a, b))

    def select_bit(self, flag, yes, no):
        return self.xor(no, self.and_(flag, self.xor(yes, no)))

    def select(self, flag, yes, no):
        return [self.select_bit(flag, a, b) for a, b in zip(yes, no)]

    @staticmethod
    def const(value, width):
        return [ONE if int(value) >> i & 1 else ZERO for i in range(width)]

    @staticmethod
    def resize(a, width, signed=True):
        return (a + [a[-1] if signed else ZERO] * max(0, width - len(a)))[:width]

    def add(self, a, b, carry=ZERO):
        result = []
        for i, (x, y) in enumerate(zip(a, b)):
            t = self.xor(x, y)
            result.append(self.xor(t, carry))
            if i < len(a) - 1:
                carry = self.xor(self.and_(x, y), self.and_(t, carry))
        return result

    def neg(self, a):
        return self.add([self.inv(x) for x in a], [ZERO] * len(a), ONE)

    def sub(self, a, b):
        if a == b:
            return [ZERO] * len(a)
        return self.add(a, [self.inv(x) for x in b], ONE)

    def ult(self, a, b):
        """Unsigned less-than via borrow propagation."""
        borrow = ZERO
        for x, y in zip(a, b):
            borrow = self.or_(
                self.and_(self.inv(x), y), self.and_(self.inv(self.xor(x, y)), borrow)
            )
        return borrow

    def slt(self, a, b):
        return self.select_bit(self.xor(a[-1], b[-1]), a[-1], self.ult(a, b))

    def nonzero(self, a):
        result = ZERO
        for bit in a:
            result = self.or_(result, bit)
        return result

    def mul(self, a, b):
        n = len(a)
        if all(bit < 0 for bit in b):
            value = sum((bit == ONE) << i for i, bit in enumerate(b))
            if value > (1 << (n - 1)):
                return self.neg(self.mul(a, self.const((1 << n) - value, n)))
        if all(bit < 0 for bit in a) and any(bit >= 0 for bit in b):
            return self.mul(b, a)
        result = [ZERO] * n
        for i, bit in enumerate(b):
            if bit == ZERO:
                continue
            term = [ZERO] * i + [self.and_(bit, v) for v in a[: n - i]]
            result = self.add(result, term)
        return result

    def udiv(self, a, b):
        n = len(a)
        remainder = [ZERO] * (n + 1)
        divisor = b + [ZERO]
        quotient = [ZERO] * n
        for i in reversed(range(n)):
            remainder = [a[i]] + remainder[:n]
            flag = self.inv(self.ult(remainder, divisor))
            remainder = self.select(flag, self.sub(remainder, divisor), remainder)
            quotient[i] = flag
        return quotient, remainder[:n]

    def divide(self, a, b):
        """Two's-complement floor division. Division by zero maps to zero.

        The latter totalizes the circuit on invalid basis inputs. Valid model
        inference has positive nonzero denominators. INT_MIN / -1 wraps.
        """
        n = len(a)
        if all(bit < 0 for bit in b):
            value = sum((bit == ONE) << i for i, bit in enumerate(b))
            if 0 < value < (1 << (n - 1)) and value & (value - 1) == 0:
                shift = value.bit_length() - 1
                return a[shift:] + [a[-1]] * shift
        magnitude_a = self.select(a[-1], self.neg(a), a)
        magnitude_b = self.select(b[-1], self.neg(b), b)
        q, remainder = self.udiv(magnitude_a, magnitude_b)
        negative_q = self.sub(self.neg(q), [self.nonzero(remainder)] + [ZERO] * (n - 1))
        result = self.select(self.xor(a[-1], b[-1]), negative_q, q)
        return self.select(self.nonzero(b), result, [ZERO] * n)

    def isqrt(self, a):
        """Restoring unsigned integer square root (model inputs nonnegative)."""
        return self.isqrt_with_remainder(a)[0]

    def isqrt_with_remainder(self, a):
        """Return the integer root and the exact nonnegative remainder."""
        n = len(a)
        padded = a + ([ZERO] if n % 2 else [])
        root, remainder = [ZERO], [ZERO]
        for i in reversed(range(len(padded) // 2)):
            remainder = padded[2 * i : 2 * i + 2] + remainder
            trial = [ONE, ZERO] + root
            width = max(len(remainder), len(trial))
            remainder = self.resize(remainder, width, False)
            trial = self.resize(trial, width, False)
            flag = self.inv(self.ult(remainder, trial))
            remainder = self.select(flag, self.sub(remainder, trial), remainder)
            root = [flag] + root
        return self.resize(root, n, False), remainder

    def saturate(self, a, width):
        if width >= len(a):
            return self.resize(a, width)
        overflow = self.nonzero([self.xor(bit, a[-1]) for bit in a[width - 1 :]])
        limit = [self.inv(a[-1])] * (width - 1) + [a[-1]]
        return self.select(overflow, limit, a[:width])

    def lookup(self, address, values, width):
        """Shannon mux tree for a fixed classical table; invalid addresses -> 0."""

        # Recursion skips constant address bits and folds equal table subtrees.
        def visit(level, offset):
            if offset >= len(values):
                return [ZERO] * width
            if level < 0:
                return self.const(values[offset], width)
            bit = address[level]
            if bit == ZERO:
                return visit(level - 1, offset)
            if bit == ONE:
                return visit(level - 1, offset + (1 << level))
            low = visit(level - 1, offset)
            high = visit(level - 1, offset + (1 << level))
            return self.select(bit, high, low)

        return visit(len(address) - 1, 0)

    def import_graph(self, template, inputs, outputs):
        """Instantiate a previously synthesized Boolean expression template."""
        mapped = list(inputs)
        for op, *args in template.nodes:
            values = [mapped[x] if x >= 0 else x for x in args]
            fn = {"not": self.inv, "xor": self.xor, "and": self.and_}[op]
            mapped.append(fn(*values))
        return [mapped[x] if x >= 0 else x for x in outputs]

    def synthesize(self, outputs, targets):
        """Return elementary gates and clean scratch peak for this scalar node."""
        live, stack = set(), [b for b in outputs if b >= self.base]
        while stack:
            wire = stack.pop()
            if wire in live:
                continue
            live.add(wire)
            stack.extend(x for x in self.nodes[wire - self.base][1:] if x >= self.base)
        mapping = {wire: self.base + i for i, wire in enumerate(sorted(live))}
        gates = []
        for wire in sorted(live):
            op, *args = self.nodes[wire - self.base]
            args = [mapping.get(x, x) for x in args]
            target = mapping[wire]
            if op == "and":
                gates.append(("ccx", *args, target))
            else:
                if op == "not":
                    gates.append(("x", target))
                gates.extend(("cx", x, target) for x in args)
        copy = []
        for bit, target in zip(outputs, targets):
            if bit == ONE:
                copy.append(("x", target))
            elif bit != ZERO:
                copy.append(("cx", mapping.get(bit, bit), target))
        return gates + copy + gates[::-1], len(live)
