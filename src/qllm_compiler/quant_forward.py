"""Integer LLM and its shared, shape-executable register program.

Every recorded result is a fresh retained register. Inputs to narrowing,
division, masking, and nonlinear operations remain available, making each
node embeddable as (inputs, 0) -> (inputs, result). The ledger counts these
registers, not a lowered gate circuit or its reusable temporary scratch.
Floating point is used only to quantize weights and construct fixed tables.
"""

from dataclasses import dataclass
import math

import numpy as np


def qsat(x, bits):
    if bits == 64:
        return np.asarray(x, dtype=np.int64)
    return np.clip(x, -(1 << (bits - 1)), (1 << (bits - 1)) - 1).astype(np.int64)


def parameter_bits(name, cfg):
    return (
        cfg.b_a
        if (
            name.endswith(".bias")
            or ".ln_" in name
            or name.startswith("transformer.ln_f.")
            or name in ("transformer.wte.weight", "transformer.wpe.weight")
        )
        else cfg.b_w
    )


@dataclass
class Register:
    shape: tuple
    bits: int
    value: object = None
    base: object = None  # scalar-word offsets in the retained qubit allocation


class RegisterProgram:
    def __init__(
        self,
        cfg,
        params=None,
        tables=None,
        retain_values=False,
        capture_ir=False,
        evaluate=None,
    ):
        self.cfg, self.params, self.tables = cfg, params, tables
        self.evaluate = params is not None if evaluate is None else evaluate
        self.retain_values = retain_values
        self.records = []
        self.values = {}
        self.names = set()
        self.capture_ir, self.nodes, self.allocated_bits = capture_ir, [], 0

    def emit(
        self,
        name,
        shape,
        bits,
        compute,
        kind="arithmetic",
        opcode=None,
        args=(),
        attrs=None,
    ):
        if name in self.names:
            raise ValueError(f"Duplicate register: {name}")
        self.names.add(name)
        value = np.asarray(compute(), dtype=np.int64) if self.evaluate else None
        if value is not None:
            if value.shape != tuple(shape):
                raise ValueError(f"Shape mismatch for {name}: {value.shape} != {shape}")
            if bits < 64 and (
                np.any(value < -(1 << (bits - 1)))
                or np.any(value > (1 << (bits - 1)) - 1)
            ):
                raise OverflowError(f"{name} exceeds signed {bits}-bit register")
        self.records.append(
            dict(
                name=name,
                shape=list(shape),
                bits=bits,
                allocated_bits=math.prod(shape) * bits,
                kind=kind,
            )
        )
        if self.retain_values and value is not None:
            self.values[name] = value
        base = None
        if self.capture_ir:
            if opcode is None:
                raise ValueError(f"Missing gate-lowering opcode: {name}")
            base = (
                self.allocated_bits + np.arange(math.prod(shape), dtype=np.int64) * bits
            ).reshape(shape)
        result = Register(tuple(shape), bits, value, base)
        if self.capture_ir:
            self.nodes.append(
                dict(
                    name=name,
                    opcode=opcode,
                    args=args,
                    attrs=attrs or {},
                    output=result,
                )
            )
        self.allocated_bits += math.prod(shape) * bits
        return result

    def op(
        self,
        name,
        *args,
        fn,
        shape=None,
        bits=None,
        kind="arithmetic",
        opcode=None,
        attrs=None,
    ):
        shape = (
            shape
            if shape is not None
            else np.broadcast_shapes(*(a.shape for a in args))
        )
        return self.emit(
            name,
            shape,
            bits or self.cfg.b_acc,
            lambda: fn(*(a.value for a in args)),
            kind,
            opcode=opcode,
            args=args,
            attrs=attrs,
        )

    def narrow(self, name, x, bits=None):
        bits = bits or self.cfg.b_a
        return self.op(
            name,
            x,
            fn=lambda v: qsat(v, bits),
            bits=bits,
            kind="activation",
            opcode="saturate",
        )

    def rounded_divide(self, name, x, denominator):
        # Nearest integer, with exact half cases rounded toward +infinity.
        if isinstance(denominator, Register):
            biased = self.op(
                name + "/rounded_numerator",
                x,
                denominator,
                fn=lambda a, b: a + b // 2,
                opcode="round_bias",
            )
            return self.op(
                name, biased, denominator, fn=lambda a, b: a // b, opcode="divide"
            )
        biased = self.op(
            name + "/rounded_numerator",
            x,
            fn=lambda a: a + denominator // 2,
            opcode="add_constant",
            attrs={"constant": denominator // 2},
        )
        return self.op(
            name,
            biased,
            fn=lambda a: a // denominator,
            opcode="divide_constant",
            attrs={"constant": denominator},
        )

    def lookup(self, name, x, table):
        c = self.cfg
        return self.emit(
            name,
            x.shape,
            c.b_a if table == "gelu" else c.b_acc,
            lambda: self.tables[table][
                np.clip(x.value, -(1 << (c.b_a - 1)), (1 << (c.b_a - 1)) - 1)
                + (1 << (c.b_a - 1))
            ],
            "activation" if table == "gelu" else "arithmetic",
            opcode="lookup",
            args=(x,),
            attrs={"table": table},
        )

    def linear(
        self, name, x, weight, out_width, bias=None, weight_frac=None, out_bits=None
    ):
        c = self.cfg
        frac = c.frac_w if weight_frac is None else weight_frac
        acc = self.emit(
            name + "/accumulator",
            (x.shape[0], out_width),
            c.b_acc,
            lambda: (
                x.value
                @ (self.params[weight].T if name == "lm_head" else self.params[weight])
            ),
            opcode="linear",
            args=(x,),
            attrs={"weight": weight, "transpose": name == "lm_head"},
        )
        shifted = self.rounded_divide(name + "/rescaled", acc, 1 << frac)
        if bias:
            shifted = self.op(
                name + "/biased",
                shifted,
                fn=lambda a: a + self.params[bias],
                opcode="add_parameter",
                attrs={"parameter": bias},
            )
        return self.narrow(name + "/output", shifted, out_bits)

    def layernorm(self, name, x, gain, bias):
        c = self.cfg
        shape = (x.shape[0], 1)
        total = self.op(
            name + "/sum",
            x,
            fn=lambda a: a.sum(axis=1, keepdims=True),
            shape=shape,
            opcode="sum",
        )
        mean = self.rounded_divide(name + "/mean", total, x.shape[1])
        centered = self.op(
            name + "/centered", x, mean, fn=lambda a, b: a - b, opcode="subtract"
        )
        squared = self.op(
            name + "/squared", centered, fn=lambda a: a * a, opcode="square"
        )
        sumsq = self.op(
            name + "/sum_squared",
            squared,
            fn=lambda a: a.sum(axis=1, keepdims=True),
            shape=shape,
            opcode="sum",
        )
        variance = self.rounded_divide(name + "/variance", sumsq, x.shape[1])
        eps = max(1, round(c.eps * (1 << (2 * c.frac_a))))
        regularized = self.op(
            name + "/regularized",
            variance,
            fn=lambda a: a + eps,
            opcode="add_constant",
            attrs={"constant": eps},
        )
        std = self.op(
            name + "/std",
            regularized,
            fn=lambda a: np.array(
                [math.isqrt(int(v)) for v in a.flat], dtype=np.int64
            ).reshape(a.shape),
            opcode="isqrt",
        )
        numerator = self.op(
            name + "/numerator",
            centered,
            fn=lambda a: a << c.frac_a,
            opcode="shift_left",
            attrs={"shift": c.frac_a},
        )
        normalized = self.rounded_divide(name + "/normalized", numerator, std)
        scaled = self.op(
            name + "/gain_product",
            normalized,
            fn=lambda a: a * self.params[gain],
            opcode="multiply_parameter",
            attrs={"parameter": gain},
        )
        shifted = self.rounded_divide(name + "/rescaled", scaled, 1 << c.frac_a)
        shifted = self.op(
            name + "/biased",
            shifted,
            fn=lambda a: a + self.params[bias],
            opcode="add_parameter",
            attrs={"parameter": bias},
        )
        return self.narrow(name + "/output", shifted)

    def softmax(self, name, scores, causal=False):
        c = self.cfg
        row_shape = (scores.shape[0], 1)
        if causal:
            scores = self.op(
                name + "/masked",
                scores,
                fn=lambda a: np.where(
                    np.triu(np.ones(a.shape, dtype=bool), 1), -(1 << (c.b_a - 1)), a
                ),
                bits=c.b_a,
                opcode="causal_mask",
                attrs={"constant": -(1 << (c.b_a - 1))},
            )
        maximum = self.op(
            name + "/maximum",
            scores,
            fn=lambda a: a.max(axis=1, keepdims=True),
            shape=row_shape,
            opcode="maximum",
        )
        shifted = self.op(
            name + "/shifted", scores, maximum, fn=lambda a, b: a - b, opcode="subtract"
        )
        exps = self.lookup(name + "/exponentials", shifted, "exp")
        if causal:
            exps = self.op(
                name + "/causal_exponentials",
                exps,
                fn=lambda a: np.where(np.triu(np.ones(a.shape, dtype=bool), 1), 0, a),
                opcode="causal_mask",
                attrs={"constant": 0},
            )
        denom = self.op(
            name + "/denominator",
            exps,
            fn=lambda a: a.sum(axis=1, keepdims=True),
            shape=row_shape,
            opcode="sum",
        )
        numerator = self.op(
            name + "/numerator",
            exps,
            fn=lambda a: a << c.frac_prob,
            opcode="shift_left",
            attrs={"shift": c.frac_prob},
        )
        divided = self.rounded_divide(name + "/normalized", numerator, denom)
        return self.narrow(name + "/output", divided, c.b_prob)


def forward_program(
    cfg,
    tokens=None,
    T=None,
    params=None,
    tables=None,
    retain_values=False,
    capture_ir=False,
):
    """The same allocation program runs with values or with shapes alone."""
    c = cfg
    T = len(tokens) if tokens is not None else T
    if not T or T > c.ctx or c.h % c.n_head or c.b_acc != 64:
        raise ValueError("Require valid context/head dimensions and 64-bit arithmetic")
    p = RegisterProgram(
        c,
        params,
        tables,
        retain_values,
        capture_ir,
        evaluate=params is not None and tokens is not None,
    )
    emb = p.emit(
        "embed/token",
        (T, c.h),
        c.b_a,
        lambda: params["transformer.wte.weight"][tokens],
        "activation",
        opcode="embedding",
    )
    pos = p.emit(
        "embed/position",
        (T, c.h),
        c.b_a,
        lambda: params["transformer.wpe.weight"][np.arange(T)],
        "activation",
        opcode="position",
    )
    x = p.narrow(
        "embed/output", p.op("embed/sum", emb, pos, fn=lambda a, b: a + b, opcode="add")
    )
    for i in range(c.L):
        layer, key = f"h{i}", f"transformer.h.{i}."
        h1 = p.layernorm(layer + "/ln_1", x, key + "ln_1.weight", key + "ln_1.bias")
        qkv = p.linear(
            layer + "/qkv",
            h1,
            key + "attn.c_attn.weight",
            3 * c.h,
            key + "attn.c_attn.bias",
        )
        heads = []
        hd = c.h // c.n_head
        scale = round((1 << c.frac_a) / math.sqrt(hd))
        for head in range(c.n_head):
            name = layer + f"/head{head}"

            # Slices and concatenation are wire views and allocate no registers.
            def view(offset):
                return Register(
                    (T, hd),
                    c.b_a,
                    None
                    if qkv.value is None
                    else qkv.value[
                        :, offset * c.h + head * hd : offset * c.h + (head + 1) * hd
                    ],
                    None
                    if qkv.base is None
                    else qkv.base[
                        :, offset * c.h + head * hd : offset * c.h + (head + 1) * hd
                    ],
                )

            q, k, v = view(0), view(1), view(2)
            dot = p.op(
                name + "/scores/dot",
                q,
                k,
                fn=lambda a, b: a @ b.T,
                shape=(T, T),
                opcode="matmul",
                attrs={"transpose": True},
            )
            scaled = p.op(
                name + "/scores/scaled",
                dot,
                fn=lambda a: a * scale,
                opcode="multiply_constant",
                attrs={"constant": scale},
            )
            shifted = p.rounded_divide(
                name + "/scores/rescaled", scaled, 1 << (2 * c.frac_a)
            )
            scores = p.narrow(name + "/scores/output", shifted)
            att = p.softmax(name + "/softmax", scores, causal=True)
            dot = p.op(
                name + "/weighted_values/dot",
                att,
                v,
                fn=lambda a, b: a @ b,
                shape=(T, hd),
                opcode="matmul",
            )
            shifted = p.rounded_divide(
                name + "/weighted_values/rescaled", dot, 1 << c.frac_prob
            )
            heads.append(p.narrow(name + "/weighted_values/output", shifted))
        combined = Register(
            (T, c.h),
            c.b_a,
            None
            if not p.evaluate
            else np.concatenate([a.value for a in heads], axis=1),
            None if not capture_ir else np.concatenate([a.base for a in heads], axis=1),
        )
        proj = p.linear(
            layer + "/attn_proj",
            combined,
            key + "attn.c_proj.weight",
            c.h,
            key + "attn.c_proj.bias",
        )
        x = p.narrow(
            layer + "/residual_1/output",
            p.op(
                layer + "/residual_1/sum", x, proj, fn=lambda a, b: a + b, opcode="add"
            ),
        )
        h2 = p.layernorm(layer + "/ln_2", x, key + "ln_2.weight", key + "ln_2.bias")
        f1 = p.linear(
            layer + "/mlp_fc", h2, key + "mlp.c_fc.weight", c.ffn, key + "mlp.c_fc.bias"
        )
        f1 = p.lookup(layer + "/gelu/output", f1, "gelu")
        f2 = p.linear(
            layer + "/mlp_proj",
            f1,
            key + "mlp.c_proj.weight",
            c.h,
            key + "mlp.c_proj.bias",
        )
        x = p.narrow(
            layer + "/residual_2/output",
            p.op(layer + "/residual_2/sum", x, f2, fn=lambda a, b: a + b, opcode="add"),
        )
    xf = p.layernorm("ln_f", x, "transformer.ln_f.weight", "transformer.ln_f.bias")
    logits = p.linear(
        "lm_head",
        xf,
        "transformer.wte.weight",
        c.vocab,
        weight_frac=c.frac_a,
        out_bits=c.b_logits,
    )
    p.emit(
        "argmax/output",
        (1,),
        (c.vocab - 1).bit_length() + 1,
        lambda: np.array([np.argmax(logits.value[-1])]),
        "activation",
        opcode="argmax",
        args=(logits,),
    )
    return x, logits, p


class QuantGPT:
    def __init__(self, cfg):
        self.cfg, self.p, self.luts = cfg, {}, {}
        self.trace_log, self.trace_values = [], {}

    def load_state_dict(self, sd):
        c = self.cfg
        for name, tensor in sd.items():
            bits = parameter_bits(name, c)
            frac = c.frac_a if bits == c.b_a else c.frac_w
            self.p[name] = qsat(
                np.rint(tensor.detach().cpu().numpy().astype(np.float64) * (1 << frac)),
                bits,
            )
        c.L = sum(k.endswith("attn.c_attn.weight") for k in sd)
        c.vocab, c.h = sd["transformer.wte.weight"].shape
        c.ctx = sd["transformer.wpe.weight"].shape[0]
        c.ffn = sd["transformer.h.0.mlp.c_fc.weight"].shape[1]

    def build_luts(self):
        c = self.cfg
        if c.lut_in_bits != c.b_a or c.softmax_denom != "divide":
            raise ValueError(
                "This program uses full activation-domain LUTs and integer division"
            )
        x = np.arange(-(1 << (c.b_a - 1)), 1 << (c.b_a - 1), dtype=np.float64) / (
            1 << c.frac_a
        )
        self.luts["exp"] = np.rint(np.exp(np.minimum(x, 0)) * (1 << c.frac_lut)).astype(
            np.int64
        )
        # Match torch.nn.GELU's default exact (erf) nonlinearity.
        erf = np.array([math.erf(float(v) / math.sqrt(2)) for v in x])
        self.luts["gelu"] = qsat(np.rint(0.5 * x * (1 + erf) * (1 << c.frac_a)), c.b_a)

    def softmax(self, scores):
        p = RegisterProgram(self.cfg, self.p, self.luts)
        return p.softmax("softmax", Register(scores.shape, self.cfg.b_a, scores)).value

    def forward(self, tokens, retain_records=False):
        x, logits, p = forward_program(
            self.cfg,
            np.asarray(tokens, dtype=np.int64),
            params=self.p,
            tables=self.luts,
            retain_values=retain_records,
        )
        self.trace_log, self.trace_values = p.records, p.values
        return x.value, logits.value

    def next_token(self, tokens):
        _, logits = self.forward(tokens)
        return int(np.argmax(logits[-1]))
