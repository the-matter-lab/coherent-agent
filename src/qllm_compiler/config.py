"""Quantization configuration: explicit bit-widths and fixed-point semantics.

Every ancilla number the compiler emits is conditioned on one of these
configs, so bit-widths are first-class, sweepable, and auditable.
"""

from dataclasses import dataclass


@dataclass
class QuantConfig:
    b_w: int = 8  # weight bit-width (signed)
    b_a: int = 16  # activation bit-width (signed)
    b_acc: int = 64  # retained arithmetic intermediates (signed)
    b_logits: int = 32  # final logit register bit-width
    frac_w: int = 6  # weight fractional bits
    frac_a: int = 7  # activation range [-256, 256)
    b_prob: int = 16  # separately scaled attention probabilities
    frac_prob: int = 14
    frac_lut: int = 16  # fractional bits for exp-LUT outputs
    lut_in_bits: int = 16  # full activation-domain GELU/exp tables
    softmax_denom: str = "divide"  # exact integer normalization
    eps: float = 1e-5

    # ---- model shape (filled in by the model; used by estimators) ----
    L: int = 0  # layers
    h: int = 0  # hidden width (n_embd)
    n_head: int = 0
    ffn: int = 0  # FFN inner width (4*h for nanoGPT)
    vocab: int = 0
    ctx: int = 0  # block size / max context

    def fxp_w(self, x):
        return int(round(float(x) * (1 << self.frac_w)))

    def fxp_a(self, x):
        return int(round(float(x) * (1 << self.frac_a)))

    def float_w(self, q):
        return q / float(1 << self.frac_w)

    def float_a(self, q):
        return q / float(1 << self.frac_a)

    def summary(self):
        return (
            f"b_w={self.b_w} b_a={self.b_a} b_acc={self.b_acc} "
            f"frac_w={self.frac_w} frac_a={self.frac_a} "
            f"model(L={self.L},h={self.h},ffn={self.ffn},v={self.vocab},ctx={self.ctx})"
        )
